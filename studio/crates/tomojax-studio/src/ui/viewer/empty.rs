//! A project with nothing in it yet: add scans or simulate one.
use rune::{El, col, el, row};

use super::super::{controls::*, model::*, tokens::*};
use crate::AppState;

/// What an empty project offers in place of an image.
pub(super) fn empty_project(state: &AppState) -> El {
    // While the connection needs something, the bar above leads and adding scans waits.
    let lead = super::super::files::next_step(state).is_none();
    el().key("empty-project")
        .grow(1.)
        .min_h(0.)
        .min_w(0.)
        .center()
        .padding(36.)
        .child(
            col()
                .max_w(480.)
                .gap(18.)
                .child(icon(Icon::Folder, 36., forest()))
                .child(strong("No scans in this project", 27., ink()))
                .child(
                    row()
                        .gap(10.)
                        .child(action_button(
                            "empty-add-scans",
                            "Add scans",
                            lead,
                            true,
                            UiAction::ImportFiles,
                        ))
                        .child(action_button(
                            "empty-add-folder",
                            "Add a folder as a series",
                            false,
                            true,
                            UiAction::ImportFolder,
                        )),
                )
                .child(separator().mt(10.))
                .child(
                    row()
                        .gap(12.)
                        .items_center()
                        .child(
                            action_button(
                                "empty-simulate",
                                "Simulate a scan",
                                false,
                                state.model.backend.ready,
                                UiAction::Simulate,
                            )
                            .max_w(190.),
                        )
                        // TomoJAX makes the scan, so the button waits for it and says so.
                        .children(
                            (!state.model.backend.ready)
                                .then(|| help(state.tomojax_wait()).key("empty-simulate-wait")),
                        ),
                ),
        )
}
