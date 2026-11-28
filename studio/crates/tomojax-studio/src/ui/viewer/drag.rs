use super::*;
use rune::{Drag, Phase, Tx};

pub(super) fn handle(
    s: &mut AppState,
    (kind, mark, fit): (PlaneKind, u32, Fit),
    comparison: bool,
    drag: &mut Drag,
    tx: &mut Tx,
) {
    // Middle-drag pans, as in ParaView and 3D Slicer; Shift-drag does too, for a trackpad.
    let pan = tx.button() == PointerButton::Middle || tx.mods().shift;
    let size = [drag.w.max(1.), drag.h.max(1.)];
    let position = fit.to_frame([
        (drag.x / size[0]).clamp(0., 1.),
        (drag.y / size[1]).clamp(0., 1.),
    ]);
    if kind != PlaneKind::Volume && s.ui.inspect_tool == InspectTool::Navigate {
        s.ui.probe = (drag.phase != Phase::Up && !pan).then_some((mark, position));
    }
    if drag.phase == Phase::Down {
        s.ui.drag_last = [0.; 2];
    }
    let delta = [drag.dx - s.ui.drag_last[0], drag.dy - s.ui.drag_last[1]];
    s.ui.drag_last = [drag.dx, drag.dy];
    if !comparison && kind.axis().is_some() && s.ui.inspect_tool != InspectTool::Navigate && !pan {
        if drag.phase == Phase::Up && drag.cancelled() {
            s.dispatch(UiAction::CancelMeasurement, tx);
        } else {
            s.dispatch(
                UiAction::MeasureDrag {
                    plane: kind,
                    start: fit.to_frame([
                        (drag.start_x / size[0]).clamp(0., 1.),
                        (drag.start_y / size[1]).clamp(0., 1.),
                    ]),
                    end: position,
                    finished: drag.phase == Phase::Up,
                },
                tx,
            );
        }
    } else if matches!(drag.phase, Phase::Down | Phase::Move) {
        if pan {
            s.dispatch(
                UiAction::Pan {
                    delta: fit.frame_distance(delta, size),
                },
                tx,
            );
        } else if mark == 12 {
            let u = position[0];
            let split = (u - 0.5 - s.ui.display.pan[0]) / s.ui.display.zoom + 0.5;
            s.dispatch(UiAction::SetCompareSplit(split), tx);
        } else if comparison {
            s.ui.compare_cursor = std::array::from_fn(|i| {
                ((position[i] - 0.5 - s.ui.display.pan[i]) / s.ui.display.zoom + 0.5).clamp(0., 1.)
            });
        } else if kind == PlaneKind::Volume {
            s.dispatch(
                UiAction::CameraDrag {
                    travel: delta,
                    view: [drag.w, drag.h],
                },
                tx,
            );
        } else if kind.axis().is_some()
            && s.model
                .active()
                .is_some_and(|asset| asset.kind == AssetKind::Volume)
        {
            s.dispatch(
                UiAction::SetCrosshair {
                    plane: kind,
                    position,
                },
                tx,
            );
        }
    }
    tx.instant();
}
