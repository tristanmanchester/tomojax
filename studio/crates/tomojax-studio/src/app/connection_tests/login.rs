//! Exercise the same headless helper SSH invokes and capture the waiting main window.
use super::*;
use studio_core::connection::Challenge;

const ASKED_AGAIN: &str = "SSH asked again. Check your answer and try again.";

const GATEWAY: &str = "scientist@gateway.example";
const DATA: &str = "scientist@beamline.example";
const KEY: &str = "SHA256:gcp0O4oNHsCuFIeHSfNdNeb4JL/8w8Pq4Z3ZBoIitHQ";
const SSH: &str = r#"#!/bin/sh
set -eu
base=$TOMOJAX_CONNECTION_FIXTURE
case "$1" in -G) echo "hostname $3"; exit;; esac
case "$*" in
*' -O check '*) for host do :; done; test -e "$base/master-$host"; exit;;
*' -O stop '*) for host do :; done; rm -f "$base/master-$host"; exit;;
esac
test -n "${SSH_ASKPASS:-}" || exit 255
if test "$TOMOJAX_LOGIN_HOP" = 1; then
    if test "$TOMOJAX_CONNECTION_SCENE" = prompt-changed; then
        echo 'WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!' >&2
        echo 'The fingerprint for the ED25519 key sent by the remote host is' >&2
        echo 'SHA256:Xq3d0wW1vU8tJk7mR2bN9cF4hL6pS5aZ1eY0oT3iK8g.' >&2
        echo "  ssh-keygen -f '$HOME/.ssh/known_hosts' -R 'gateway.example'" >&2
        exit 255
    fi
    answer=$("$SSH_ASKPASS" "The authenticity of host 'gateway.example' can't be established.
ED25519 key fingerprint is SHA256:gcp0O4oNHsCuFIeHSfNdNeb4JL/8w8Pq4Z3ZBoIitHQ.
Are you sure you want to continue connecting (yes/no/[fingerprint])?")
    test "$answer" = yes
    question="scientist@gateway.example's password:"
    answer=$("$SSH_ASKPASS" "$question")
    if test "$answer" != accepted; then
        # The connector relays SSH's stderr, so the reason can reach Studio after the
        # repeated question. Hold it until the test has started typing the new answer.
        (for _ in $(seq 300); do test -e "$base/reason-now" && break; sleep 0.05; done
         echo "Permission denied, please try again." >&2) &
        answer=$("$SSH_ASKPASS" "$question")
    fi
    test "$answer" = accepted
else
    test "$("$SSH_ASKPASS" 'Verification code:')" = 123456
    test "$("$SSH_ASKPASS" "Enter passphrase for key 'beamline':")" = local-key
fi
touch "$base/master-$TOMOJAX_LOGIN_HOST"
"#;

fn questions() -> [(&'static str, Challenge, &'static str); 5] {
    [
        ("trust", Challenge::Trust(KEY.into()), ""),
        (
            "password",
            Challenge::Answer(format!("{GATEWAY}'s password:")),
            "wrong",
        ),
        (
            "retry",
            Challenge::Answer(format!("{GATEWAY}'s password:")),
            "accepted",
        ),
        (
            "code",
            Challenge::Answer("Verification code:".into()),
            "123456",
        ),
        (
            "passphrase",
            Challenge::Answer("Enter passphrase for key 'beamline':".into()),
            "local-key",
        ),
    ]
}

pub(super) fn exercise(mut state: AppState, tx: &mut Tx, root: &Path, scene: &str) {
    executable(&root.join("ssh"), SSH);
    state.file_action(Action::NewConnection, tx).unwrap();
    state.files.editor[1] = rune::TextEdit::new(DATA);
    state.files.gateway = rune::TextEdit::new(GATEWAY);
    state
        .file_action(Action::Setup(files::SetupAction::Connect), tx)
        .unwrap();
    let start = Instant::now();
    let mut rt = rune::Runtime::new(
        state,
        crate::ui::view,
        (1440., 900.),
        rune::Env::new(false, 1.),
    );
    rt.frame(0.);
    for (step, expected, reply) in questions() {
        let until = Instant::now() + Duration::from_secs(15);
        while rt.state.files.prompt.is_none() && rt.state.files.error.is_none() {
            rt.update(|s, tx| {
                s.poll_connection_form(tx);
                s.poll_ssh_prompt(tx);
            });
            rt.frame(start.elapsed().as_secs_f64());
            assert!(Instant::now() < until, "{step} timed out");
            std::thread::sleep(Duration::from_millis(5));
        }
        if let Some(reason) = &rt.state.files.error {
            assert_eq!(scene, "prompt-changed", "{reason}");
            assert!(
                reason.starts_with(GATEWAY) && reason.contains("different key than before"),
                "{reason}"
            );
            assert!(!reason.contains("WARNING") && rt.state.files.prompt.is_none());
            return snap(rt.state, scene);
        }
        let prompt = rt.state.files.prompt.as_ref().unwrap();
        let (hop, host) = if matches!(step, "code" | "passphrase") {
            (2, DATA)
        } else {
            (1, GATEWAY)
        };
        assert_eq!(
            (prompt.hop, prompt.total, prompt.host.as_str()),
            (hop, 2, host)
        );
        assert_eq!(prompt.challenge, expected);
        if step == "trust" {
            assert!(
                rt.elements()
                    .iter()
                    .any(|e| e.key.as_deref() == Some("close-files")
                        && e.focus_visible
                        && e.focused)
            );
        }
        assert!(rt.state.files.answer.is_secure() && rt.state.files.answer.text.is_empty());
        if step == "retry" {
            type_before_the_reason(&mut rt, root, reply, start, until);
        }
        if scene.strip_prefix("prompt-") == Some(step) {
            return snap(rt.state, scene);
        }
        if scene == "prompt-cancel-test" && step == "code" {
            cancel_on_second_hop(&mut rt, root, until);
            return;
        }
        if matches!(expected, Challenge::Answer(_)) {
            if step != "retry" {
                rt.key(text_key(rune::Key::Text(reply.into())));
            }
            rt.frame(start.elapsed().as_secs_f64());
            assert_eq!(
                rt.state.files.answer.text, reply,
                "field should receive typing immediately"
            );
            rt.key(text_key(rune::Key::Enter));
            rt.frame(start.elapsed().as_secs_f64());
        } else {
            rt.update(|s, tx| s.file_action(Action::AnswerSsh, tx).unwrap());
        }
        assert!(rt.state.files.prompt.is_none() && rt.state.files.answer.text.is_empty());
    }
}

fn text_key(key: rune::Key) -> rune::KeyEvent {
    rune::KeyEvent {
        key,
        mods: Default::default(),
    }
}

/// The fixture holds SSH's reason until the answer is being typed, so the reason fills in the
/// open question's note late and must leave the typing in place.
fn type_before_the_reason(
    rt: &mut rune::Runtime<AppState>,
    root: &Path,
    reply: &str,
    start: Instant,
    until: Instant,
) {
    let retry =
        |rt: &rune::Runtime<AppState>| rt.state.files.prompt.as_ref().unwrap().retry.clone();
    assert_eq!(retry(rt).as_deref(), Some(ASKED_AGAIN));
    rt.key(text_key(rune::Key::Text(reply.into())));
    fs::write(root.join("reason-now"), "").unwrap();
    while retry(rt).as_deref() == Some(ASKED_AGAIN) {
        rt.update(|s, tx| {
            s.poll_ssh_prompt(tx);
        });
        rt.frame(start.elapsed().as_secs_f64());
        assert!(Instant::now() < until, "SSH's reason never arrived");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        retry(rt).as_deref(),
        Some("Permission denied, please try again.")
    );
    assert_eq!(
        rt.state.files.answer.text, reply,
        "the late reason kept the typing"
    );
}

fn cancel_on_second_hop(rt: &mut rune::Runtime<AppState>, root: &Path, until: Instant) {
    rt.update(|s, tx| s.file_action(Action::Close, tx).unwrap());
    assert!(rt.state.files.prompt.is_none() && rt.state.files.setup.is_none());
    assert!(matches!(rt.state.files.panel, Panel::Editor));
    assert_eq!(rt.state.files.editor[1].text, DATA);
    assert_eq!(rt.state.files.gateway.text, GATEWAY);
    let master = root.join(format!("master-{GATEWAY}"));
    while master.exists() {
        assert!(
            Instant::now() < until,
            "gateway master survived cancellation"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(!Profile::catalog().unwrap().contains_key("beamline.example"));
}

#[test]
fn cancelling_on_the_second_hop_releases_the_first_login() {
    let test =
        "app::connection_tests::login::cancelling_on_the_second_hop_releases_the_first_login";
    if let Ok(root) = std::env::var("TOMOJAX_CONNECTION_FIXTURE") {
        exercise(
            AppState::init(),
            &mut Tx::default(),
            Path::new(&root),
            "prompt-cancel-test",
        );
    } else {
        isolated_scene(test, "prompt-cancel-test");
    }
}
