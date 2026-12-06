//! Measurements and the linked cursor on the selected volume slice.
use super::{
    compact_number,
    controls::*,
    model::*,
    tokens::{muted, number},
    unit_name,
};
use crate::AppState;
use rune::{El, col};

pub(super) fn box_values(state: &AppState) -> El {
    let stats = state.plane_box.stats.as_ref();
    let value =
        |f: fn(&Statistics) -> f64| stats.map_or_else(|| "—".into(), |s| compact_number(f(s)));
    let dimensions = state.model.planes.get(&state.ui.main_view).map(|p| {
        let [a, b] = state.box_points();
        let size = |i: usize, n: usize| {
            let [lo, hi] = [a[i].min(b[i]), a[i].max(b[i])].map(|v| v as f64 * n as f64 - 0.5);
            (hi.floor().min(n as f64 - 1.) - lo.ceil().max(0.) + 1.).max(0.) as usize
        };
        format!(
            "{} × {} voxels",
            size(0, p.pixel_shape[1]),
            size(1, p.pixel_shape[0])
        )
    });
    section(
        "Values in the box",
        col()
            .key("plane-box-values")
            .gap(8.)
            .child(property("Box", dimensions.unwrap_or_else(|| "—".into())))
            .child(property("Mean", value(|s| s.mean)))
            .child(property("Standard deviation", value(|s| s.std)))
            .child(property("Minimum", value(|s| s.min)))
            .child(property("Maximum", value(|s| s.max)))
            .child(property(
                "Voxels with values",
                stats.map_or_else(|| "—".into(), |s| crate::ui::count(s.sampled_pixels)),
            ))
            .child(
                action_button(
                    "draw-volume-box",
                    "Draw a box",
                    false,
                    state
                        .model
                        .planes
                        .get(&state.ui.main_view)
                        .is_some_and(|p| p.available),
                    UiAction::SetInspectTool(InspectTool::Region),
                )
                .help("Drag on the large plane to select the voxels to measure."),
            ),
    )
}

/// The pointer when over a plane, otherwise the intersection of the linked planes.
fn read_cursor(state: &AppState) -> Option<(String, String, String)> {
    let (kind, hovered) = match state.ui.probe {
        Some((9, p)) => (
            state.ui.main_view,
            Some(state.display_settings().source_uv(p)),
        ),
        Some((mark @ 1..=3, p)) => (
            [PlaneKind::Axial, PlaneKind::Coronal, PlaneKind::Sagittal][mark as usize - 1],
            Some(p),
        ),
        _ => (state.ui.main_view, None),
    };
    let plane = state.imaging.plane(kind.mark())?;
    let axis_index = |name: &str| ["z", "y", "x"].iter().position(|&n| n == name);
    let uv = if let Some(point) = hovered {
        if !point.iter().all(|v| (0. ..=1.).contains(v)) {
            return None;
        }
        point
    } else {
        let fraction = |axis: usize| {
            Some(
                (state.ui.display.indices[axis_index(&plane.axes[axis].name)?] as f32 + 0.5)
                    / plane.source_shape[axis] as f32,
            )
        };
        [fraction(1)?, fraction(0)?]
    };
    let layer = plane.layer_at(uv);
    let texel = layer.texel(uv);
    let mut positions = [String::new(), String::new(), String::new()];
    let mut indices = [0; 3];
    let mut set = |name: &str, i: usize, value: f64, unit: &str| -> Option<()> {
        let k = 2 - axis_index(name)?;
        indices[k] = i;
        positions[k] = format!("{} {}", compact_number(value), unit_name(unit))
            .trim()
            .to_owned();
        Some(())
    };
    let source = plane.displayed_index(uv);
    for (i, a) in layer.axes.iter().enumerate() {
        set(&a.name, source[i], a.coordinate(texel[i] as f64), &a.unit)?;
    }
    let fixed = plane.fixed.iter().find(|a| axis_index(&a.name).is_some())?;
    set(&fixed.name, fixed.index, fixed.coordinate, &fixed.unit)?;
    let value = layer.sample(texel[0], texel[1]).map_or_else(
        || "—".into(),
        |v| {
            format!(
                "{} {}",
                compact_number(v.into()),
                unit_name(&plane.value_unit)
            )
            .trim()
            .to_owned()
        },
    );
    Some((
        positions.join(", "),
        indices.map(|i| i.to_string()).join(", "),
        value,
    ))
}

pub(super) fn cursor(state: &AppState) -> El {
    let (position, voxel, value) =
        read_cursor(state).unwrap_or_else(|| ("—".into(), "—".into(), "—".into()));
    section(
        "Cursor",
        col()
            .key("volume-cursor")
            .gap(8.)
            .child(property_wrap("Position (X, Y, Z)", position))
            .child(property("Voxel (X, Y, Z)", voxel))
            .child(property("Value", value)),
    )
}
pub(super) fn readouts(state: &AppState, kind: PlaneKind) -> Vec<El> {
    let mut sections = Vec::new();
    if super::viewer::shows_volume(state)
        && kind.axis().is_some()
        && state.ui.volume_mode == VolumeMode::Planes
    {
        sections.push(box_values(state));
        sections.push(cursor(state));
        // An open result record already gives the file.
        let recorded = state.ui.result_record_open
            && state
                .model
                .active_asset
                .as_ref()
                .and_then(|id| state.project.as_ref()?.document.asset(id))
                .is_some_and(|a| a.made.is_some());
        if let Some(asset) = state.model.active().filter(|_| !recorded) {
            sections.push(section(
                "File",
                number(&asset.path, 11., muted()).wrap().selectable(true),
            ));
        }
    } else if let Some(plane) = state.model.planes.get(&kind)
        && let Some(stats) = &plane.statistics
    {
        sections.push(section(
            "Values in view",
            col()
                .gap(10.)
                .child(property("Minimum", compact_number(stats.min)))
                .child(property("Maximum", compact_number(stats.max)))
                .child(property("Mean", compact_number(stats.mean)))
                .child(property("Standard deviation", compact_number(stats.std)))
                .child(help(format!(
                    "{} {}",
                    crate::ui::count(stats.sampled_pixels),
                    if kind == PlaneKind::Volume {
                        "voxels"
                    } else {
                        "pixels"
                    }
                ))),
        ));
    }
    sections
}
