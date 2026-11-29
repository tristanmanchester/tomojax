//! The Load step: what TomoJAX read from the file, and the geometry to use.
use rune::{El, col, el, row};
use serde_json::Value;

use super::super::{controls::*, model::*};
use crate::AppState;

/// The Load step: what TomoJAX read from the file, and the geometry to use where the file
/// says nothing or says it wrong.
pub fn load_section(state: &AppState) -> El {
    let Some(scan) = state.recipe_scan() else {
        return el();
    };
    let intro = if state.geometry_missing(scan).is_some() {
        "TomoJAX read the frames from the file. One geometry value is missing; everything else came from the file."
    } else {
        "TomoJAX read the frames and geometry from the file. Check these before correcting."
    };
    col()
        .key("load-section")
        .gap(18.)
        .w_full()
        .child(help(intro))
        .child(section("From the file", file_facts(scan)))
        .child(section("Geometry", geometry_editor(state, scan)))
        .child(separator())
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
    if let Some(views) = count("/projection/n_views") {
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
    let unit = pixel_unit(scan);
    if let Some(axis) = projections.and_then(|p| p.axes.last())
        && let crate::protocol::Coordinates::Uniform { spacing, .. } = axis.coordinates
    {
        facts = facts.child(property(
            "Pixel size",
            format!("{} {unit}", crate::ui::compact_number(spacing.abs()))
                .trim_end()
                .to_owned(),
        ));
    }
    let recorded = crate::app::recipe::recorded_geometry(scan);
    facts.child(property("Geometry in the file", geometry_name(recorded)))
}

/// Parallel, cone or laminography, and the values the chosen geometry needs.
fn geometry_editor(state: &AppState, scan: &crate::project::Asset) -> El {
    let missing = state.geometry_missing(scan);
    let recorded = crate::app::recipe::recorded_geometry(scan);
    let unit = pixel_unit(scan);
    let edit = &state.ui.geometry;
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
            edit.kind == kind,
            editable,
            UiAction::SetGeometryKind(kind.to_owned()),
        ));
    }
    let from_file = edit.kind == recorded;
    let hint = if from_file { "From the file" } else { "" };
    let mut geometry = col().gap(12.).w_full().child(kinds);
    if !editable {
        geometry = geometry.child(help(
            "A simulated scan keeps the geometry it was made with.",
        ));
    }
    match edit.kind.as_str() {
        "lamino" => {
            let needed = missing.is_some();
            let title = if needed {
                "Tilt of the rotation axis, needed"
            } else {
                "Tilt of the rotation axis"
            };
            let mut tilt = field_hint(
                "geometry-tilt",
                &edit.tilt,
                title,
                "°",
                if needed { "Enter the tilt" } else { hint },
                |s| &mut s.ui.geometry.tilt,
            );
            if needed {
                tilt = col().gap(8.).w_full().child(tilt).child(super::note(
                    "Laminography files often don't record the tilt. Use the angle the \
                         stage was set to for this scan; the beamline's logbook will have it.",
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
                geometry = geometry.child(super::note(
                    "Cone-beam runs need both distances. The scanner's report or the file's \
                     header lists them.",
                ));
            }
        }
        _ => {}
    }
    geometry
}

fn geometry_name(kind: &str) -> &'static str {
    match kind {
        "cone" => "Cone",
        "lamino" => "Laminography",
        _ => "Parallel",
    }
}
