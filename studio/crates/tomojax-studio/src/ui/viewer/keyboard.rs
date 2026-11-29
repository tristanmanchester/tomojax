use super::*;
use rune::{Key, Tx};

/// I/J/K/L move one source pixel while the existing arrow shortcuts change slice or angle.
pub(super) fn surface(surface: El, kind: PlaneKind, mark: u32, comparison: bool) -> El {
    surface
        .focusable(true)
        .focus_ring(1.5, -2., forest())
        .help(
            "I, J, K and L move the cursor. Hold Shift to pan. Enter sets a measurement endpoint.",
        )
        .on_key(move |s: &mut AppState, event, tx| {
            if event.mods.cmd || event.mods.ctrl || event.mods.alt || event.mods.logo {
                return false;
            }
            let point =
                s.ui.probe
                    .filter(|(shown, _)| *shown == mark)
                    .map_or([0.5; 2], |(_, p)| p);
            let measuring = kind.axis().is_some()
                && !comparison
                && mark != 12
                && s.ui.inspect_tool != InspectTool::Navigate;
            if measuring && event.key == Key::Enter {
                endpoint(s, kind, point, tx);
                return true;
            }
            let Key::Text(key) = &event.key else {
                return false;
            };
            let delta = match key.to_ascii_lowercase().as_str() {
                "i" => [0., -1.],
                "j" => [-1., 0.],
                "k" => [0., 1.],
                "l" => [1., 0.],
                _ => return false,
            };
            if event.mods.shift {
                s.dispatch(
                    UiAction::Pan {
                        delta: delta.map(|x| x * 0.04),
                    },
                    tx,
                );
            } else if kind != PlaneKind::Volume {
                let shape = s
                    .model
                    .planes
                    .get(&kind)
                    .map_or([256; 2], |p| p.pixel_shape);
                let zoom = s.ui.display.zoom;
                let pos = std::array::from_fn(|i| {
                    (point[i] + delta[i] * zoom / shape[1 - i].max(1) as f32).clamp(0., 1.)
                });
                s.ui.probe = Some((mark, pos));
                let uv = s.display_settings().source_uv(pos).map(|v| v.clamp(0., 1.));
                if mark == 12 {
                    s.dispatch(UiAction::SetCompareSplit(uv[0]), tx);
                } else if comparison {
                    s.ui.compare_cursor = uv;
                } else if !measuring && kind.axis().is_some() && shows_volume(s) {
                    s.dispatch(
                        UiAction::SetCrosshair {
                            plane: kind,
                            position: uv,
                        },
                        tx,
                    );
                }
            } else {
                return false;
            }
            true
        })
}

fn endpoint(state: &mut AppState, plane: PlaneKind, end: [f32; 2], tx: &mut Tx) {
    let draft = state.model.measurements.iter().find(|m| {
        m.id == "draft"
            && m.plane == plane
            && Some(&m.asset) == state.model.active_asset.as_ref()
            && m.tool == state.ui.inspect_tool
            && state
                .model
                .planes
                .get(&plane)
                .is_some_and(|p| p.index == m.index)
    });
    let start = draft.map_or(end, |m| {
        drawn(
            Fit::WHOLE,
            m.points[0],
            state.ui.display.zoom,
            state.ui.display.pan,
        )
    });
    state.dispatch(
        UiAction::MeasureDrag {
            plane,
            start,
            end,
            finished: draft.is_some(),
        },
        tx,
    );
}
