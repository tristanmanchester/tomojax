//! Ask an agent: open the person's Claude Code or Codex beside Studio with a first prompt
//! about what they were doing, or copy that prompt for another agent.
use super::{controls::*, tokens::*};
use crate::AppState;
use crate::app::asking::Ask;
use rune::{El, ScrollSpec, col, el, row};
use studio_core::agents::{self, Agent, Readiness};

/// The button that offers an agent about `ask`'s subject.
pub(super) fn ask_button(key: &str, ask: Ask) -> El {
    button(key, "Ask an agent", false, true, move |s, tx| {
        s.ask(ask.clone(), tx)
    })
}

pub(super) fn dialog(state: &AppState) -> Option<El> {
    let situation = state.asking.open.as_ref()?;
    let place = situation.connection.as_deref().unwrap_or("this computer");
    let mut dialog = col()
        .key("ask-agent-dialog")
        .role("dialog")
        .label("Ask an agent")
        .w(620.)
        .padding(24.)
        .gap(16.)
        .radius(12.)
        .fill(paper())
        .shadow(14., 44., ink().alpha(0.2))
        .modal(true, |s: &mut AppState| s.asking.open = None)
        .child(
            row()
                .gap(12.)
                .items_center()
                .child(strong("Ask an agent", 20., ink()))
                .child(spacer())
                .child(icon_button(
                    "close-ask-agent",
                    "Close",
                    Icon::Close,
                    true,
                    |s, tx| s.ask(Ask::Close, tx),
                )),
        )
        .child(
            label(
                format!(
                    "Studio opens your own agent in a terminal window. It can read and use this window, and work with your data, jobs and connection. It runs commands on {place} as you, and asks before it submits jobs, changes files or saves a connection."
                ),
                13.,
                ink(),
            )
            .wrap(),
        )
        .child(label("It starts with this message:", 12., muted()))
        .child(
            col()
                .key("agent-prompt")
                .w_full()
                .max_h(180.)
                .padding(12.)
                .radius(8.)
                .fill(panel())
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .child(
                    label(agents::prompt(situation), 12., ink())
                        .wrap()
                        .w_full()
                        .min_w(0.),
                ),
        )
        .children([Agent::Claude, Agent::Codex].map(|a| agent_row(a, state.asking.readiness.get(&a))))
        .child(choice(
            button("copy-agent-prompt", "Copy prompt", false, true, |s, tx| {
                s.ask(Ask::Copy, tx)
            }),
            label(
                "For another agent: the prompt and how to add Studio's tools.",
                12.,
                muted(),
            ),
        ));
    if let Some(said) = &state.asking.said {
        let (text, color, role) = match said {
            Ok(text) => (text.as_str(), forest(), "status"),
            Err(text) => (text.as_str(), error(), "alert"),
        };
        dialog = dialog.child(
            label(text, 12., color)
                .key("ask-agent-said")
                .role(role)
                .wrap(),
        );
    }
    Some(
        el().w_full()
            .h_full()
            .absolute(0., 0.)
            .fill(ink().alpha(0.12))
            .center()
            .child(dialog),
    )
}

/// Open Claude or Open Codex, with whether it can be opened or what to do first.
fn agent_row(agent: Agent, readiness: Option<&Readiness>) -> El {
    let (note, ready) = match readiness {
        None => ("Checking…".to_owned(), false),
        Some(Readiness::Ready) => (
            format!(
                "Signed in. Host names, file paths and what Studio shows go to {}.",
                agent.provider()
            ),
            true,
        ),
        Some(Readiness::NotReady(why)) => ((*why).to_owned(), false),
    };
    let name = agent.name().to_lowercase();
    choice(
        button(
            &format!("open-agent-{name}"),
            &format!("Open {}", agent.name()),
            agent == Agent::Claude,
            ready,
            move |s, tx| s.ask(Ask::Agent(agent), tx),
        ),
        label(note, 12., muted()).key(format!("agent-note-{name}")),
    )
}

/// One way to ask: its button, and beside it what it does or needs.
fn choice(button: El, note: El) -> El {
    row()
        .gap(14.)
        .items_center()
        .child(button.w(150.))
        .child(note.wrap().grow(1.).min_w(0.))
}

#[cfg(test)]
mod tests {
    use super::super::tests::{click, runtime, viewing_state};
    use crate::ui::model::{JobStatus, JobView, Workspace};

    #[test]
    fn asking_about_a_failed_job_starts_from_its_error() {
        let (_dir, mut state) = viewing_state();
        state.ui.workspace = Workspace::Jobs;
        state.model.jobs = vec![JobView {
            id: "j1".into(),
            name: "Reconstruct · FBP".into(),
            operation: "Reconstruct".into(),
            status: JobStatus::Failed,
            state_label: "Failed",
            error: Some("Out of GPU memory while reconstructing slice 1200".into()),
            ..Default::default()
        }];
        let mut rt = runtime(state, (1540., 980.));
        click(&mut rt, "ask-agent-job-j1");
        let tree = crate::agent::tree::outline(&rt.accessibility_json(), false);
        assert!(tree.contains("dialog [ask-agent-dialog]"), "{tree}");
        let prompt = studio_core::agents::prompt(rt.state.asking.open.as_ref().unwrap());
        assert!(
            prompt.contains("I was running the job Reconstruct · FBP (Reconstruct). Studio says: \"Out of GPU memory while reconstructing slice 1200\""),
            "{prompt}"
        );
        click(&mut rt, "close-ask-agent");
        assert!(rt.state.asking.open.is_none());
    }
}
