use super::*;
use rune::{MagnifyEvent, Tx, WheelEvent};

/// Points of wheel travel in one notch of a mouse wheel, as Rune reports it.
const NOTCH: f32 = if cfg!(target_os = "linux") { 120. } else { 40. };
/// Points of trackpad travel that zoom as far as one notch.
const PRECISE_NOTCH: f32 = 50.;

/// The zoom factor for one wheel event. Rolling the wheel away from you (content moving down)
/// zooms in, as in ImageJ, napari, ParaView and web maps, and follows the system's natural
/// scrolling setting because Rune's deltas do. One notch matches the toolbar's 1.25× step.
fn zoom(event: &WheelEvent) -> f32 {
    let notches = event.dy / if event.precise { PRECISE_NOTCH } else { NOTCH };
    1.25f32.powf(notches.clamp(-4., 4.))
}

pub(super) fn handle(s: &mut AppState, kind: PlaneKind, event: &WheelEvent, tx: &mut Tx) -> bool {
    if event.mods.cmd || kind == PlaneKind::Volume {
        s.dispatch(UiAction::Zoom(zoom(event)), tx);
    } else if event.dy.abs() > 0.1 {
        let step = if event.dy > 0. { 1 } else { -1 };
        if let Some(axis) = kind.axis() {
            s.dispatch(UiAction::StepSlice { axis, delta: step }, tx);
        } else if kind == PlaneKind::Projection {
            let next =
                s.ui.display
                    .projection_index
                    .saturating_add_signed(step as isize);
            s.dispatch(UiAction::SetProjectionIndex(next), tx);
        } else {
            let next =
                s.ui.display
                    .sinogram_row
                    .saturating_add_signed(step as isize);
            s.dispatch(UiAction::SetSinogramRow(next), tx);
        }
    }
    tx.instant();
    true
}

pub(super) fn magnify(s: &mut AppState, event: MagnifyEvent, tx: &mut Tx) -> bool {
    s.dispatch(UiAction::Zoom((1. + event.delta).max(0.01)), tx);
    tx.instant();
    true
}
