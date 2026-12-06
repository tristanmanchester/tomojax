//! The start screen, shown while no project is open.
use super::{controls::*, model::*, tokens::*};
use crate::AppState;
use rune::{El, col, el, row};

/// What the start screen says while TomoJAX is not running on this computer, so the demo
/// button is never disabled without a reason: why, what still works, and when it stopped,
/// the way to a computer that has it.
fn without_tomojax(state: &AppState) -> Option<El> {
    let backend = &state.model.backend;
    if backend.ready {
        return None;
    }
    use crate::app::session::ExecutorRun;
    let (ExecutorRun::Stopped(reason) | ExecutorRun::Failed(reason)) = state.executor_run() else {
        return Some(
            help("The demo opens once TomoJAX is running on this computer.").key("without-tomojax"),
        );
    };
    Some(
        col()
            .key("without-tomojax")
            .gap(8.)
            .child(help(format!(
                "TomoJAX isn't running on this computer ({reason}), so the demo can't run here. You can still open and view projects, or connect to another computer that has TomoJAX."
            )).wrap())
    )
}

pub(super) fn welcome(state: &AppState) -> El {
    let mut content = col()
        .w(520.)
        .max_w(650.)
        .gap(20.)
        .child(brand_mark(46.))
        .child(strong("TomoJAX Studio", 30., ink()))
        .child(
            row()
                .gap(10.)
                .pt(7.)
                .child(
                    action_button(
                        "new-project",
                        "Create a project",
                        true,
                        true,
                        UiAction::NewProject,
                    )
                    .h(42.),
                )
                .child(
                    action_button(
                        "open-project-welcome",
                        "Open project",
                        false,
                        true,
                        UiAction::OpenProject,
                    )
                    .h(42.),
                )
                .child(
                    action_button(
                        "open-demo",
                        "Try a demo project",
                        false,
                        state.model.backend.ready,
                        UiAction::OpenDemo,
                    )
                    .h(42.),
                ),
        );
    // Left-aligned under the buttons above, as a quiet link to the other way in.
    content = content.child(row().w_full().child(connect_button()));
    if let Some(note) = without_tomojax(state) {
        content = content.child(note);
    }
    if !state.model.recent_projects.is_empty() {
        content = content
            .child(separator().mt(18.))
            .child(strong("Recent projects", 13., ink()));
        for recent in state.model.recent_projects.iter().take(5) {
            let path = recent.path.clone();
            content = content.child(
                row()
                    .key(format!("recent-{}", recent.path))
                    .role("button")
                    .label(&recent.name)
                    .focusable(true)
                    .w_full()
                    .py(9.)
                    .gap(12.)
                    .items_center()
                    .radius(5.)
                    .hover(forest().alpha(0.04))
                    .focus_ring(1.5, 1., forest())
                    .on_press_tx(move |s: &mut AppState, tx| {
                        s.dispatch(UiAction::OpenRecent(path.clone()), tx)
                    })
                    .child(icon(Icon::Folder, 18., muted()))
                    .child(
                        col()
                            .grow(1.)
                            .min_w(0.)
                            .gap(4.)
                            .child(strong(&recent.name, 12., ink()))
                            .child(label(&recent.path, 11., muted()).truncate_middle()),
                    )
                    .child(icon(
                        if recent.available {
                            Icon::Right
                        } else {
                            Icon::Link
                        },
                        15.,
                        muted(),
                    )),
            );
        }
    }
    el().key("welcome")
        .grow(1.)
        .min_w(0.)
        .min_h(0.)
        .center()
        .padding(40.)
        .child(content)
}

fn connect_button() -> El {
    quiet_button(
        "connect-elsewhere",
        "Connect to a computer",
        false,
        |s, tx| {
            s.dispatch(
                UiAction::Files(crate::app::files::Action::NewConnection),
                tx,
            )
        },
    )
    .h(32.)
}
