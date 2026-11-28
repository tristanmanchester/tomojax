use super::*;
use studio_core::connection::Challenge;

pub(super) fn screen(state: &AppState, name: &str) -> El {
    let mut body = col().max_w(600.).w_full().gap(14.);
    let Some(prompt) = &state.files.prompt else {
        return body.child(strong(format!("Connecting to {name}…"), 17., ink()));
    };
    if prompt.total > 1 {
        let role = if prompt.hop < prompt.total {
            "Gateway"
        } else {
            "Data host"
        };
        body = body.child(label(
            format!("{role} · Step {} of {}", prompt.hop, prompt.total),
            12.,
            muted(),
        ));
    }
    body = body.child(strong(&prompt.host, 20., ink()));
    if let Some(reason) = &prompt.retry {
        body = body.child(label(reason, 13., error()).wrap());
    }
    let button = match &prompt.challenge {
        Challenge::Trust(fingerprint) => {
            body = body.child(help(format!("This is your first connection to {}. Verify its host key fingerprint with your site before continuing.",prompt.host)))
                .child(rune::text(fingerprint).key("ssh-fingerprint").font(type_style(14.,450.).mono())
                    .selectable(true).wrap().padding(12.).fill(paper()).radius(5.).color(ink()));
            "Trust and continue"
        }
        Challenge::Answer(question) => {
            body = body.child(submit_field(
                "ssh-answer",
                &state.files.answer,
                question,
                UiAction::Files(Action::AnswerSsh),
                |s| &mut s.files.answer,
            ));
            "Continue"
        }
        Challenge::Confirm(question) => {
            body = body.child(help(question));
            "Continue"
        }
        Challenge::Notice(message) => return body.child(help(message)),
    };
    body.child(
        row()
            .gap(10.)
            .child(action("ssh-submit", button, true, true, Action::AnswerSsh).press_on_return()),
    )
}
