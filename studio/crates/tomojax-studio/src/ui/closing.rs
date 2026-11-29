//! What the window says while it waits for a running job before closing: a checkpoint being
//! saved, or a job without one being stopped.
use super::{controls::*, model::*, tokens::*};
use crate::AppState;
use rune::{El, col, el, row};

/// Shown once the worker says a checkpoint is being saved, or after a moment without word,
/// so a close that needs no wait never flashes it. Without that word the job has no
/// checkpoint to save: it is being stopped and will have to be run again.
pub(super) fn panel(state: &AppState) -> Option<El> {
    let closing = state.model.closing.as_ref()?;
    if !closing.saving && closing.seconds < 1 {
        return None;
    }
    let what = match closing.jobs.as_slice() {
        [one] => one.clone(),
        many => many.join(", "),
    };
    let elapsed = format!(
        "Waiting {}:{:02}",
        closing.seconds / 60,
        closing.seconds % 60
    );
    let (title, body, quit) = if closing.saving {
        (
            "Saving progress before closing",
            format!(
                "{what} is saving its progress so you can resume it later. Studio closes by itself once the save is done, within about 2 minutes."
            ),
            "Quit now keeps the project and the progress saved last time; the work since then is lost.",
        )
    } else {
        (
            "Stopping a running job before closing",
            format!(
                "{what} can't save its progress, so Studio is stopping it and you will need to run it again. Studio closes by itself once it has stopped, within a few seconds."
            ),
            "Quit now stops it at once.",
        )
    };
    let dialog = col()
        .key("closing-dialog")
        .role("dialog")
        .label(title)
        .w(520.)
        .padding(24.)
        .gap(14.)
        .radius(12.)
        .fill(paper())
        .shadow(14., 44., ink().alpha(0.2))
        .modal(false, |_: &mut AppState| {})
        .child(strong(title, 20., ink()))
        .child(label(body, 13., ink()).wrap())
        .child(label(elapsed, 12., muted()).key("closing-elapsed"))
        .child(
            row()
                .gap(12.)
                .items_center()
                .child(label(quit, 11., muted()).wrap().grow(1.).min_w(0.))
                .child(action_button(
                    "quit-now",
                    "Quit now",
                    false,
                    true,
                    UiAction::QuitNow,
                )),
        );
    Some(
        el().w_full()
            .h_full()
            .absolute(0., 0.)
            .fill(ink().alpha(0.12))
            .center()
            .child(dialog),
    )
}
