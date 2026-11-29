use super::*;
use rune::{Drag, Phase, Tx};

/// What an interactive pane answers: drags, the wheel, a pinch, a double press, and the pointer
/// resting over a 2D image, which reads the pixel under it whatever tool is chosen.
fn interactive(surface: El, (kind, mark, fit): (PlaneKind, u32, Fit), comparison: bool) -> El {
    let surface = surface
        .focusable(true)
        .focus_ring(1.5, -2., axis(kind.axis().unwrap_or(0)))
        .pointer_buttons([PointerButton::Middle])
        .on_drag(move |s: &mut AppState, event, tx| {
            handle(s, (kind, mark, fit), comparison, event, tx)
        })
        .on_wheel(wheel::on_wheel(kind, mark, fit))
        .on_magnify(wheel::on_magnify(mark, fit))
        .on_double_press_tx(|s: &mut AppState, tx| s.dispatch(UiAction::FitView, tx));
    if kind == PlaneKind::Volume {
        return surface;
    }
    surface
        .on_pointer_move_local(move |s: &mut AppState, p, tx| {
            if !p.pressing {
                let at = [p.x / p.w.max(1.), p.y / p.h.max(1.)];
                s.ui.probe = Some((mark, fit.to_frame(at)));
                crate::latency::input("hover", tx.input_time(), || crate::latency::Shows::Change);
            }
        })
        .on_hover_change(move |s: &mut AppState, over, _| {
            if !over && s.ui.probe.is_some_and(|(shown, _)| shown == mark) {
                s.ui.probe = None;
            }
        })
}

/// What a pane answers: the large pane everything, a volume's side planes the crosshair.
pub(super) fn attach(
    state: &AppState,
    surface: El,
    (kind, mark, fit): (PlaneKind, u32, Fit),
    comparison: bool,
    interactive: bool,
) -> El {
    if interactive {
        self::interactive(
            keyboard::surface(surface, kind, mark, comparison),
            (kind, mark, fit),
            comparison,
        )
    } else if kind.axis().is_some() && super::shows_volume(state) {
        pointing(
            keyboard::surface(surface, kind, mark, comparison),
            kind,
            mark,
            fit,
        )
    } else {
        surface
    }
}

/// A plane beside the large one: pressing or dragging moves the crosshair, and the pointer
/// resting on it reads the voxel under it.
fn pointing(surface: El, kind: PlaneKind, mark: u32, fit: Fit) -> El {
    surface
        .on_drag(move |s: &mut AppState, drag, tx| {
            if matches!(drag.phase, Phase::Down | Phase::Move) {
                let position = fit.to_frame([
                    (drag.x / drag.w.max(1.)).clamp(0., 1.),
                    (drag.y / drag.h.max(1.)).clamp(0., 1.),
                ]);
                s.dispatch(
                    UiAction::SetCrosshair {
                        plane: kind,
                        position,
                    },
                    tx,
                );
                tx.instant();
            }
        })
        .on_pointer_move_local(move |s: &mut AppState, p, _| {
            if !p.pressing {
                s.ui.probe = Some((mark, fit.to_frame([p.x / p.w.max(1.), p.y / p.h.max(1.)])));
            }
        })
        .on_hover_change(move |s: &mut AppState, over, _| {
            if !over && s.ui.probe.is_some_and(|(shown, _)| shown == mark) {
                s.ui.probe = None;
            }
        })
}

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
    if kind != PlaneKind::Volume {
        s.ui.probe = (!pan).then_some((mark, position));
    }
    if drag.phase == Phase::Down {
        s.ui.drag_last = [0.; 2];
    }
    let delta = [drag.dx - s.ui.drag_last[0], drag.dy - s.ui.drag_last[1]];
    s.ui.drag_last = [drag.dx, drag.dy];
    if delta != [0.; 2] {
        let kind = match (pan, kind) {
            (true, _) => "pan",
            (false, PlaneKind::Volume) => "turn",
            _ => "drag",
        };
        crate::latency::input(kind, tx.input_time(), || crate::latency::Shows::Change);
    }
    if mark != 12
        && !comparison
        && kind.axis().is_some()
        && s.ui.inspect_tool != InspectTool::Navigate
        && !pan
    {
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
                    position: s.display_settings().source_uv(position),
                },
                tx,
            );
        }
    }
    tx.instant();
}
