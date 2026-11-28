//! One question from one computer at a time, named by the computer and the step.
use super::*;
use studio_core::connection::Challenge;

pub(super) fn screen(state: &AppState, name: &str) -> El {
    let mut body = col().max_w(600.).w_full().gap(14.);
    let Some(prompt) = &state.files.prompt else {
        return body
            .gap(8.)
            .child(strong(format!("Connecting to {name}…"), 17., ink()))
            .child(help(
                "If the computer asks for a password, a code or a key passphrase, the question appears here.",
            ));
    };
    let mut heading = col().gap(4.);
    if prompt.total > 1 {
        let role = if prompt.hop < prompt.total {
            "Gateway"
        } else {
            "Data host"
        };
        heading = heading.child(label(
            format!("Step {} of {} · {role}", prompt.hop, prompt.total),
            12.,
            muted(),
        ));
    }
    body = body.child(heading.child(strong(&prompt.host, 20., ink()).wrap()));
    if let Some(reason) = &prompt.retry {
        body = body.child(problem("ssh-retry", reason));
    }
    let actions = row().gap(8.).pt(2.);
    let actions = match &prompt.challenge {
        Challenge::Trust(fingerprint) => {
            body = body
                .child(help(
                    "This is your first connection to this computer. Check that its host key fingerprint below matches the one your site publishes before you trust it.",
                ))
                .child(
                    rune::text(fingerprint)
                        .key("ssh-fingerprint")
                        .font(type_style(14., 450.).mono())
                        .selectable(true)
                        .wrap_anywhere()
                        .padding(12.)
                        .fill(paper())
                        .border(1., line())
                        .radius(5.)
                        .color(ink()),
                );
            // Cancel is the default: Return must never trust an unverified key.
            actions
                .child(action(
                    "ssh-submit",
                    "Trust and continue",
                    true,
                    true,
                    Action::AnswerSsh,
                ))
                .child(action("ssh-cancel", "Cancel", false, true, Action::Close).press_on_return())
        }
        Challenge::Answer(question) => {
            body = body.child(submit_field(
                "ssh-answer",
                &state.files.answer,
                question_label(question),
                UiAction::Files(Action::AnswerSsh),
                |s| &mut s.files.answer,
            ));
            actions.child(
                action("ssh-submit", "Continue", true, true, Action::AnswerSsh).press_on_return(),
            )
        }
        Challenge::Confirm(question) => {
            body = body.child(help(question));
            actions
                .child(action(
                    "ssh-submit",
                    "Continue",
                    true,
                    true,
                    Action::AnswerSsh,
                ))
                .child(action("ssh-cancel", "Cancel", false, true, Action::Close).press_on_return())
        }
        Challenge::Notice(message) => return body.child(help(message)),
    };
    body.child(actions)
}

/// The computer's own question as a field label: SSH ends prompts with a colon.
fn question_label(question: &str) -> &str {
    question.trim().trim_end_matches(':').trim_end()
}
