use super::{controls::*, model::UiAction, tokens::*};
use crate::AppState;
use rune::{El, ScrollSpec, col};

pub(super) fn question(state: &AppState) -> El {
    let edit = &state.ui.stack;
    let mut panel = col()
        .key("stack-question").w(320.).h_full().fill(paper()).padding(20.).gap(14.)
        .scroll(ScrollSpec {stick_bottom:false})
        .child(strong("What do these images hold?",20.,ink()))
        .child(help("Choose projections for one image per rotation angle, or slices for one image per height."));
    let mut roles = col().role("radiogroup").label("Image contents").gap(6.);
    for (key, title, volume) in [
        ("stack-projections", "Projections", false),
        ("stack-volume", "Slices of a volume", true),
    ] {
        roles = roles.child(choice(
            key,
            title,
            edit.volume == volume,
            !edit.reading,
            UiAction::StackRole(volume),
        ));
    }
    panel = panel.child(roles);
    // Keep the settings and footer in place when changing the role.
    if edit.volume {
        panel = panel
            .child(
                col()
                    .gap(6.)
                    .child(label("Slice order", 12., ink()))
                    .child(button(
                        "slice-order",
                        if edit.reverse {
                            "First image is the top slice"
                        } else {
                            "First image is the bottom slice"
                        },
                        false,
                        true,
                        |s, _| s.ui.stack.reverse = !s.ui.stack.reverse,
                    )),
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
                "Value units",
                "",
                "Leave empty for raw values",
                |s| &mut s.ui.stack.unit,
            ));
    } else {
        panel = panel
            .child(field_hint(
                "stack-angles",
                &edit.angles,
                "Rotation angles",
                "°",
                "Full path to a NumPy array",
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
            ));
    }
    panel.child(action_button(
        "open-stack",
        if edit.reading {
            "Reading images…"
        } else if edit.volume {
            "Open as a volume"
        } else {
            "Open as projections"
        },
        true,
        !edit.reading && (edit.volume || !edit.angles.text.trim().is_empty()),
        UiAction::OpenStack,
    ))
}
