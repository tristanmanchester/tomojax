//! What was read from a scan's file, and what describes the scan beyond it: the right-hand
//! panel of the Scans page.
use rune::{El, ScrollSpec, col, el, row};
use serde_json::Value;

use super::super::{controls::*, model::*, tokens::*};
use crate::AppState;
use crate::app::scan_facts::recorded_geometry;

pub(crate) fn panel(state: &AppState) -> El {
    let Some(scan) = state.page_scan() else {
        return col()
            .key("scan-read")
            .w(304.)
            .h_full()
            .padding(22.)
            .fill(paper())
            .child(help("Choose a scan to see what was read from its file."));
    };
    let body = col()
        .gap(18.)
        .w_full()
        .px(22.)
        .py(20.)
        .child(strong("What was read", 15., ink()))
        .child(crate::ui::viewer::frames(state))
        .child(file_facts(scan))
        .child(
            button(
                "look-through-frames",
                "Look through frames, flats and darks",
                false,
                true,
                {
                    let id = scan.id.clone();
                    move |s, tx| {
                        s.dispatch(
                            UiAction::SelectAsset {
                                id: id.clone(),
                                extend: false,
                            },
                            tx,
                        );
                        s.dispatch(UiAction::SetWorkspace(Workspace::Explore), tx);
                        s.dispatch(UiAction::SetMainView(PlaneKind::Projection), tx);
                    }
                },
            )
            .w_full(),
        )
        .child(separator())
        .child(section("Geometry", geometry_editor(state, scan)))
        .child(section("Centre of rotation", centre(state, scan)));
    col()
        .key("scan-read")
        .w(304.)
        .h_full()
        .min_h(0.)
        .fill(paper())
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(body)
}

/// The length unit of the scan's detector pixels, as people read it.
fn pixel_unit(scan: &crate::project::Asset) -> String {
    scan.projections()
        .and_then(|p| p.axes.last())
        .map(|a| crate::ui::unit_name(&a.unit).to_owned())
        .unwrap_or_default()
}

/// What TomoJAX read from the scan's file.
fn file_facts(scan: &crate::project::Asset) -> El {
    let report = &scan.inspection;
    let count = |pointer: &str| report.pointer(pointer).and_then(Value::as_u64);
    let mut facts = col().key("load-facts").gap(7.).w_full();
    // A raw stack's image key separates its sample frames from its flats and darks.
    if let Some(views) = count("/flats_darks/sample_count").or_else(|| count("/projection/n_views"))
    {
        facts = facts.child(property("Projections", views.to_string()));
    }
    if let (Some(low), Some(high)) = (
        report.pointer("/angles/min").and_then(Value::as_f64),
        report.pointer("/angles/max").and_then(Value::as_f64),
    ) {
        facts = facts.child(property(
            "Angles",
            format!(
                "{}° to {}°",
                crate::ui::compact_number(low),
                crate::ui::compact_number(high)
            ),
        ));
    }
    if report.pointer("/flats_darks").is_some() {
        let frames = |kind: &str| match count(&format!("/flats_darks/{kind}_count")) {
            Some(0) | None => "None".to_owned(),
            Some(n) => n.to_string(),
        };
        facts = facts
            .child(property("Flat fields", frames("flat")))
            .child(property("Dark fields", frames("dark")));
    }
    let projections = scan.projections();
    if let Some(shape) = projections.map(|p| &p.shape).filter(|s| s.len() == 3) {
        facts = facts.child(property(
            "Detector",
            format!("{} columns × {} rows", shape[2], shape[1]),
        ));
    }
    if let Some(axis) = projections.and_then(|p| p.axes.last())
        && let crate::protocol::Coordinates::Uniform { spacing, .. } = axis.coordinates
    {
        // Pixels counted in pixels are the file saying nothing of their size.
        facts = facts.child(property(
            "Pixel size",
            if axis.unit == "pixel" {
                "Not recorded in the file".to_owned()
            } else {
                crate::ui::length(spacing.abs(), &axis.unit)
            },
        ));
    }
    facts
        .child(property(
            "Geometry in the file",
            // Until TomoJAX has read the file, nothing is known of what it records.
            if scan.inspection.is_null() {
                "Not read yet"
            } else {
                recorded_geometry(scan).map_or("Not recorded", geometry_name)
            },
        ))
        .child(property_wrap("File", scan.path.to_string()))
}

/// Why no geometry is shown: the file is not read yet, or records none.
fn unshown_geometry(scan: &crate::project::Asset) -> &'static str {
    if scan.inspection.is_null() {
        "TomoJAX hasn't read the file yet. What it records shows here once it has."
    } else {
        "The file doesn't say how this scan was taken. Choose its geometry to run it."
    }
}

/// Parallel, cone or laminography, and the values the chosen geometry needs.
fn geometry_editor(state: &AppState, scan: &crate::project::Asset) -> El {
    let missing = crate::app::scan_facts::geometry_missing(scan);
    let recorded = recorded_geometry(scan);
    let unit = pixel_unit(scan);
    let edit = &state.ui.geometry;
    let shown = edit.shown(recorded);
    let editable = scan.kind != "simulation";
    let mut kinds = row()
        .key("geometry-kind")
        .role("radiogroup")
        .gap(4.)
        .w_full();
    for kind in ["parallel", "cone", "lamino"] {
        kinds = kinds.child(choice(
            &format!("geometry-{kind}"),
            geometry_name(kind),
            shown == kind,
            editable,
            UiAction::SetGeometryKind(kind.to_owned()),
        ));
    }
    let hint = if Some(shown) == recorded {
        "From the file"
    } else {
        ""
    };
    let mut geometry = col().gap(12.).w_full().child(kinds);
    if !editable {
        geometry = geometry.child(help(
            "A simulated scan keeps the geometry it was made with.",
        ));
    } else if shown.is_empty() {
        geometry = geometry.child(help(unshown_geometry(scan)));
    }
    match shown {
        "lamino" => {
            let needed = missing.is_some();
            let mut tilt = field_hint(
                "geometry-tilt",
                &edit.tilt,
                if needed {
                    "Tilt of the rotation axis, needed"
                } else {
                    "Tilt of the rotation axis"
                },
                "°",
                if needed { "Enter the tilt" } else { hint },
                |s| &mut s.ui.geometry.tilt,
            );
            if needed {
                tilt = col().gap(8.).w_full().child(tilt).child(help(
                    "Laminography files often don't record the tilt. Use the angle the stage \
                     was set to for this scan; the beamline's logbook will have it.",
                ));
            }
            geometry = geometry.child(tilt);
        }
        "cone" => {
            let needed = missing.is_some();
            for (key, title, value, edit_of) in [
                (
                    "geometry-source-to-axis",
                    "Source to rotation axis",
                    &edit.source_to_axis,
                    (|s: &mut AppState| &mut s.ui.geometry.source_to_axis)
                        as fn(&mut AppState) -> &mut rune::TextEdit,
                ),
                (
                    "geometry-source-to-detector",
                    "Source to detector",
                    &edit.source_to_detector,
                    |s: &mut AppState| &mut s.ui.geometry.source_to_detector,
                ),
            ] {
                geometry = geometry.child(field_hint(
                    key,
                    value,
                    title,
                    &unit,
                    if needed && value.text.trim().is_empty() {
                        "Needed"
                    } else {
                        hint
                    },
                    edit_of,
                ));
            }
            if needed {
                geometry = geometry.child(help(
                    "Cone-beam runs need both distances. The scanner's report or the file's \
                     header lists them.",
                ));
            }
        }
        _ => {}
    }
    geometry
}

/// The centre of rotation runs take, or the one they fit, and how to pin one.
fn centre(state: &AppState, scan: &crate::project::Asset) -> El {
    let mut body = col().key("scan-centre").gap(10.).w_full();
    if let Some(column) = crate::app::scan_facts::pinned_column(scan) {
        return body
            .child(property("Pinned at column", crate::ui::column(column)))
            .child(help("Runs take this centre and do not fit it."))
            .child(
                button(
                    "unpin-centre",
                    "Fit the centre again",
                    false,
                    true,
                    |s, tx| s.dispatch(UiAction::PinCentre(None), tx),
                )
                .w_full(),
            );
    }
    let found = state.found_centre(scan);
    body = body.child(help(match found {
        Some(_) => "Runs fit the centre. Pin the one found to keep it for every run.",
        None => "Runs fit the centre. Pin a column to keep one for every run.",
    }));
    if let Some(column) = found {
        body = body.child(
            button(
                "pin-found-centre",
                &format!("Pin column {}", crate::ui::column(column)),
                false,
                true,
                move |s, tx| s.dispatch(UiAction::PinCentre(Some(column)), tx),
            )
            .w_full(),
        );
    }
    let typed = state.ui.geometry.centre.text.trim().parse::<f64>().ok();
    body.child(
        row()
            .gap(8.)
            .items_end()
            .w_full()
            .child(
                field(
                    "centre-column",
                    &state.ui.geometry.centre,
                    "Detector column",
                    "",
                    |s| &mut s.ui.geometry.centre,
                )
                .grow(1.)
                .min_w(0.),
            )
            .child(
                action_button(
                    "pin-centre-column",
                    "Pin",
                    false,
                    typed.is_some(),
                    UiAction::PinCentre(typed),
                )
                .h(34.),
            ),
    )
    .child(el())
}

fn geometry_name(kind: &str) -> &'static str {
    match kind {
        "cone" => "Cone",
        "lamino" => "Laminography",
        _ => "Parallel",
    }
}
