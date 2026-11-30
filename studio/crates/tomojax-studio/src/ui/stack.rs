//! The one question a TIFF stack needs: are these images projections or slices of a volume?
use super::inspector::heading::{Heading, frame};
use super::{controls::*, model::UiAction, tokens::*};
use crate::AppState;
use rune::{El, col, row};

pub(super) fn question(state: &AppState) -> El {
    let edit = &state.ui.stack;
    let mut roles = col()
        .role("radiogroup")
        .label("Image contents")
        .gap(8.)
        .w_full();
    for (key, title, detail, volume) in [
        (
            "stack-projections",
            "Projections",
            "One image per rotation angle. TomoJAX asks for the angles, and for flats and \
             darks if they are separate files.",
            false,
        ),
        (
            "stack-volume",
            "Slices of a volume",
            "One image per height, already reconstructed. Opens in the three-plane view.",
            true,
        ),
    ] {
        roles = roles.child(radio_card(
            key,
            title,
            "",
            detail,
            edit.volume == volume,
            move |s, tx| {
                if !s.ui.stack.reading {
                    s.dispatch(UiAction::StackRole(volume), tx)
                }
            },
        ));
    }
    let settings = settings(edit);
    let ready = !edit.reading && (edit.volume || !edit.angles.text.trim().is_empty());
    let mut footer = col().px(22.).py(18.).gap(8.).w_full().fill(paper());
    if let Some(error) = &edit.error {
        footer = footer.child(problem("stack-error", error));
    }
    if !edit.volume && edit.angles.text.trim().is_empty() {
        footer = footer.child(help(
            "Give the rotation angles to open these as projections.",
        ));
    }
    footer = footer.child(
        action_button(
            "open-stack",
            if edit.reading {
                "Reading images…"
            } else if edit.volume {
                "Open as a volume"
            } else {
                "Open as projections"
            },
            true,
            ready,
            UiAction::OpenStack,
        )
        .w_full()
        .h(40.),
    );
    frame(
        "stack-question",
        Heading::new(
            "What do these images hold?",
            "TIFF files don't record it. Asked once; you can change the answer later from \
             the file's row.",
        ),
        col()
            .gap(18.)
            .w_full()
            .child(roles)
            .child(separator())
            .child(settings),
        col().w_full().child(separator()).child(footer),
    )
}

/// What the chosen role needs, in the same place under the choice so the footer never moves.
fn settings(edit: &crate::app::stack::Draft) -> El {
    if edit.volume {
        col()
            .gap(14.)
            .w_full()
            .child(strong("For a volume", 13., ink()))
            .child(
                col()
                    .gap(7.)
                    .w_full()
                    .child(label("Slice order", 11., muted()))
                    .child(
                        row()
                            .role("radiogroup")
                            .label("Slice order")
                            .gap(4.)
                            .w_full()
                            .child(order(
                                edit.reverse,
                                "slice-order-bottom",
                                "First is the bottom",
                                false,
                            ))
                            .child(order(
                                edit.reverse,
                                "slice-order-top",
                                "First is the top",
                                true,
                            )),
                    ),
            )
            .child(field_hint(
                "stack-pitch",
                &edit.pitch,
                "Voxel size",
                "mm",
                "Leave empty for pixels",
                |s| &mut s.ui.stack.pitch,
            ))
            .child(field_hint(
                "stack-unit",
                &edit.unit,
                "Units of the values",
                "",
                "Leave empty for raw values",
                |s| &mut s.ui.stack.unit,
            ))
            .child(help(
                "Voxel size and units set the scale bars and measurements. Leave them empty \
                 to work in pixels and raw values.",
            ))
    } else {
        col()
            .gap(14.)
            .w_full()
            .child(strong("For projections", 13., ink()))
            .child(field_hint(
                "stack-angles",
                &edit.angles,
                "Rotation angles, in degrees",
                "",
                "Full path to a NumPy file",
                |s| &mut s.ui.stack.angles,
            ))
            .child(field_hint(
                "stack-flats",
                &edit.flats,
                "Flat fields",
                "",
                "Optional file or folder",
                |s| &mut s.ui.stack.flats,
            ))
            .child(field_hint(
                "stack-darks",
                &edit.darks,
                "Dark fields",
                "",
                "Optional file or folder",
                |s| &mut s.ui.stack.darks,
            ))
    }
}

/// One side of the slice order: whether the first file is the top slice.
fn order(current: bool, key: &str, title: &str, reverse: bool) -> El {
    choice_with(
        key,
        title,
        current == reverse,
        true,
        move |s: &mut AppState, _| s.ui.stack.reverse = reverse,
    )
}
