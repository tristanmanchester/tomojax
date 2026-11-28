//! What the window says while it waits for a solve's checkpoint before closing.
use super::{controls::*, model::*, tokens::*};
use crate::AppState;
use rune::{El, col, el, row};

/// Shown once the worker says a checkpoint is being saved, or after a moment without word,
/// so a close that needs no wait never flashes it.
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
    let dialog = col()
        .key("closing-dialog")
        .role("dialog")
        .label("Saving a checkpoint before closing")
        .w(520.)
        .padding(24.)
        .gap(14.)
        .radius(12.)
        .fill(paper())
        .shadow(14., 44., ink().alpha(0.2))
        .modal(false, |_: &mut AppState| {})
        .child(strong("Saving a checkpoint before closing", 20., ink()))
        .child(
            label(
                format!(
                    "{what} is saving its progress so it can be resumed later. Studio closes by itself once it is saved, usually when the solver finishes its current iteration, and within about 2 minutes."
                ),
                13.,
                ink(),
            )
            .wrap(),
        )
        .child(label(elapsed, 12., muted()).key("closing-elapsed"))
        .child(
            row()
                .gap(12.)
                .items_center()
                .child(
                    label(
                        "Quit now keeps the project and the last saved checkpoint; the iterations since then are lost.",
                        11.,
                        muted(),
                    )
                    .wrap()
                    .grow(1.)
                    .min_w(0.),
                )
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
