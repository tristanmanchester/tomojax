//! A connection project before its results folder can be used: Studio leads to choosing the
//! folder, waits while it is checked, and lets each message last as long as its condition.
use super::*;

/// Scenes run by the test below and captured by `just studio-verify`.
pub(super) const SCENES: [&str; 4] = [
    "results-unanswered",
    "results-checking",
    "results-unusable",
    "prepare-empty",
];

#[test]
#[ignore = "drives the native worker through a relay that can hold the results check"]
fn a_project_waits_for_its_results_folder_instead_of_refusing() {
    if let Ok(root) = std::env::var("TOMOJAX_CONNECTION_FIXTURE") {
        let scene = std::env::var("TOMOJAX_CONNECTION_SCENE").unwrap_or_default();
        return exercise(Path::new(&root), &scene);
    }
    for scene in SCENES.into_iter().chain(["typed-results"]) {
        isolated_scene(
            "app::connection_tests::results::a_project_waits_for_its_results_folder_instead_of_refusing",
            scene,
        );
    }
}

/// A relay to the worker that holds the project's results check until `release-check` exists
/// in the fixture: a check in flight on a slow link, as long as the test needs it.
const GATE: &str = r#"
import os, subprocess, sys, threading, time
fixture = os.environ["TOMOJAX_CONNECTION_FIXTURE"]
child = subprocess.Popen(sys.argv[1:], stdin=subprocess.PIPE, stdout=sys.stdout)
for line in sys.stdin.buffer:
    if b'"project_results"' in line and b'"verify"' in line:
        open(os.path.join(fixture, "check-held"), "w").close()
        while not os.path.exists(os.path.join(fixture, "release-check")):
            time.sleep(0.02)
    child.stdin.write(line)
    child.stdin.flush()
child.stdin.close()
child.wait()
"#;

pub(super) fn exercise(root: &Path, scene: &str) {
    let data = root.join("Beamline scans");
    fs::create_dir(&data).unwrap();
    scan(&data.join("rotation.nxs"), 0.);
    let fallback = root.join("Processing");
    fs::create_dir(&fallback).unwrap();
    let python = std::env::var("TOMOJAX_TEST_PYTHON").unwrap();
    let profile: Profile =
        serde_json::from_value(json!({"python":python,"results":fallback})).unwrap();
    Profile::save("Beamline", None, &profile).unwrap();
    let gate = root.join("gate.py");
    fs::write(&gate, GATE).unwrap();
    let relay = root.join("relay");
    executable(
        &relay,
        &format!(
            "#!/bin/sh\nexec \"$TOMOJAX_TEST_PYTHON\" {} \"$TOMOJAX_TEST_WORKER\" \"$@\"\n",
            gate.display()
        ),
    );
    let local = root.join("Mount review");
    let mut state = AppState::init();
    let mut tx = Tx::default();
    state.files.new_connection = Some("Beamline".into());
    if scene == "typed-results" {
        state.files.project_name = rune::TextEdit::new("Mount review");
        state.files.results_path = rune::TextEdit::new(fallback.display().to_string());
        state.file_action(Action::CreateProject, &mut tx).unwrap();
    } else {
        state.open_project(&local, true).unwrap();
    }
    let held = root.join("check-held");
    match scene {
        // A folder chosen before, still to be checked; or one this project can't use.
        "results-checking" | "results-unusable" => {
            let project = state.project.as_mut().unwrap();
            project.document.results = Some(WorkerPath::from(fallback.as_path()));
            project.changed().unwrap();
            project.flush().unwrap();
            if scene == "results-unusable" {
                fs::write(root.join("release-check"), "").unwrap();
            } else {
                // A folder this project claimed before: the check passes once released.
                let id = &project.document.id;
                fs::write(fallback.join(format!(".tomojax-project-{id}")), "").unwrap();
            }
        }
        _ => fs::write(root.join("release-check"), "").unwrap(),
    }
    state.engine = session::Session::Named {
        owner: Box::new(Owner::new(
            relay,
            "Beamline".into(),
            &["project_results", "list", "fetch"],
            state.wake.clone(),
        )),
        verified: false,
    };
    state.poll();
    match scene {
        "typed-results" => {
            wait(&mut state, "the typed results parent", |s| {
                !s.data_offline()
            });
            let folder = fallback.join("Mount review");
            assert!(folder.join("jobs").is_dir());
            assert_eq!(state.project.as_ref().unwrap().data_root(), folder);
            assert_eq!(state.model.error, None);
        }
        "results-unanswered" | "prepare-empty" => unanswered(state, &mut tx, scene),
        "results-checking" => checking(state, &mut tx, root, &held, scene),
        "results-unusable" => unusable(state, &mut tx, scene),
        _ => unreachable!("{scene}"),
    }
}

fn capturing() -> bool {
    std::env::var_os("TOMOJAX_CONNECTION_CAPTURES").is_some()
}

/// The results question closed unanswered, then Add scans: it leads to the folder, then on.
fn unanswered(mut state: AppState, tx: &mut Tx, scene: &str) {
    wait(&mut state, "the results question", |s| {
        matches!(&s.files.panel, Panel::Browser(Purpose::Results)) && s.files.listing.is_some()
    });
    state.close_file_panel(tx);
    assert_eq!(state.model.error, None);
    assert_eq!(
        state.connection_status(),
        "Choose a results folder on Beamline"
    );
    if scene == "prepare-empty" {
        // A usable project with nothing in it yet: its form shows no errors, only that
        // inputs are needed.
        state.choose_results().unwrap();
        wait(&mut state, "the results folder listing", |s| {
            s.files.listing.is_some() && !s.files.loading
        });
        state.file_action(Action::Accept, tx).unwrap();
        wait(&mut state, "the folder to pass", |s| !s.data_offline());
        state.set_workspace(Workspace::Reconstruct);
        for _ in 0..20 {
            state.poll();
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(state.model.validation.issues.is_empty());
        assert_ne!(state.model.validation.phase, validation::Phase::Invalid);
        if capturing() {
            snap(state, scene);
        }
        return;
    }
    if capturing() {
        return snap(state, scene);
    }
    state
        .file_action(Action::Browse(Purpose::Import), tx)
        .unwrap();
    assert_eq!(state.model.error, None);
    assert!(matches!(
        &state.files.panel,
        Panel::Browser(Purpose::Results)
    ));
    wait(&mut state, "the results folder listing", |s| {
        s.files.listing.is_some() && !s.files.loading
    });
    state.file_action(Action::Accept, tx).unwrap();
    wait(&mut state, "the scan browser", |s| {
        matches!(&s.files.panel, Panel::Browser(Purpose::Import))
    });
    assert_eq!(state.model.error, None);
    wait(&mut state, "the session to start", |s| {
        s.connection_status() == "Connected to Beamline"
    });
}

/// A check held in flight: Add scans waits for it, without an error, and opens when it passes.
fn checking(mut state: AppState, tx: &mut Tx, root: &Path, held: &Path, scene: &str) {
    wait(&mut state, "the results check", |_| held.exists());
    state.poll();
    assert_eq!(
        state.connection_status(),
        "Checking the results folder on Beamline…"
    );
    // Add scans waits for the check, without an error, and opens when it passes.
    state
        .file_action(Action::Browse(Purpose::Import), tx)
        .unwrap();
    assert_eq!(state.model.error, None);
    if capturing() {
        return snap(state, scene);
    }
    fs::write(root.join("release-check"), "").unwrap();
    wait(&mut state, "the scan browser", |s| {
        matches!(&s.files.panel, Panel::Browser(Purpose::Import))
    });
    assert_eq!(state.model.error, None);
}

/// A failed check: its message lasts until another folder passes.
fn unusable(mut state: AppState, tx: &mut Tx, scene: &str) {
    // The folder was never made for this project: the check fails and says so.
    wait(&mut state, "the failed check", |s| s.model.error.is_some());
    assert_eq!(
        state.connection_status(),
        "Studio can't use the results folder on Beamline. Choose another."
    );
    // The connection's row offers the one thing it needs.
    let mut rt = rune::Runtime::new(
        state,
        crate::ui::view,
        (1440., 900.),
        rune::Env::new(false, 1.),
    );
    rt.frame(0.);
    assert!(
        rt.elements()
            .iter()
            .any(|e| e.key.as_deref() == Some("results"))
    );
    let mut state = rt.state;
    if capturing() {
        return snap(state, scene);
    }
    // A failed claim in the folder picker also belongs to this condition.
    state.file_reply(super::super::files::FileReply::Claimed(
        "/missing".into(),
        Err("The chosen folder is missing".into()),
    ));
    assert_eq!(
        state.model.error.as_deref(),
        Some("The chosen folder is missing")
    );
    // Once a folder passes, the message about the folder goes with the problem.
    state.choose_results().unwrap();
    wait(&mut state, "a writable suggestion", |s| {
        s.files.listing.is_some() && !s.files.loading
    });
    state.file_action(Action::Accept, tx).unwrap();
    wait(&mut state, "the folder to pass", |s| !s.data_offline());
    state.poll();
    assert_eq!(state.model.error, None);
    wait(&mut state, "the session to start", |s| {
        s.connection_status() == "Connected to Beamline"
    });
}
