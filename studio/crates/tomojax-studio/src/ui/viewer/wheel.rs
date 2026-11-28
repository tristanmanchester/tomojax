//! What the wheel, a trackpad's scroll and its pinch do over an image pane.
use super::*;
use rune::{GesturePhase, MagnifyEvent, Tx, WheelEvent};

/// One toolbar step, matching Rune’s Ctrl+wheel line gesture.
pub(crate) const ZOOM_STEP: f32 = 1.2;

/// Points of wheel travel in one notch of a mouse wheel, as Rune reports it.
const NOTCH: f32 = if cfg!(target_os = "linux") { 120. } else { 40. };
/// Points of trackpad travel that zoom as far as one notch.
const PRECISE_NOTCH: f32 = 50.;
/// Points of trackpad travel that move one image.
const PRECISE_IMAGE: f32 = 8.;

/// The zoom factor for one wheel event. Rolling the wheel away from you (content moving down)
/// zooms in, as in ImageJ, napari, ParaView and web maps, and follows the system's natural
/// scrolling setting because Rune's deltas do. One notch matches the toolbar step.
fn zoom(event: &WheelEvent) -> f32 {
    let notches = event.dy / if event.precise { PRECISE_NOTCH } else { NOTCH };
    ZOOM_STEP.powf(notches.clamp(-4., 4.))
}

/// Pane `mark`'s size as last laid out, read while the view builds.
fn pane_size(mark: u32) -> Option<[f32; 2]> {
    rune::memo::layout_size(&format!("scientific-canvas-{mark}"))
        .filter(|[w, h]| *w > 0. && *h > 0.)
}

/// Where the pointer is, as fractions of the fitted image frame in a pane of `size`.
fn anchor(size: Option<[f32; 2]>, fit: Fit, x: f32, y: f32) -> [f32; 2] {
    size.map_or([0.5; 2], |[w, h]| fit.to_frame([x / w, y / h]))
}

/// Over a picture the wheel steps through it (with Cmd, or Ctrl off macOS, it zooms); over
/// the 3D view it zooms. Rolling towards you moves to the next image, as ImageJ and a
/// scroll bar do: one image a notch, or one per few points of trackpad travel, carrying
/// the remainder so slow and fast scrolling cover the same distance.
pub(super) fn handle(
    s: &mut AppState,
    kind: PlaneKind,
    at: [f32; 2],
    event: &WheelEvent,
    tx: &mut Tx,
) -> bool {
    if event.mods.cmd || kind == PlaneKind::Volume {
        s.dispatch(
            UiAction::Zoom {
                factor: zoom(event),
                at,
            },
            tx,
        );
        crate::latency::input("zoom", tx.input_time(), || crate::latency::Shows::Change);
    } else {
        let images = -event.dy / if event.precise { PRECISE_IMAGE } else { NOTCH };
        let travel = &mut s.ui.wheel_travel;
        if event.phase == GesturePhase::Began || travel.signum() * images < 0. {
            *travel = 0.;
        }
        *travel += images;
        let delta = travel.trunc();
        *travel -= delta;
        if delta != 0. {
            s.dispatch(
                UiAction::StepImage {
                    view: kind,
                    delta: delta as i32,
                },
                tx,
            );
            crate::latency::input("scroll", tx.input_time(), || crate::latency::image(s, kind));
        }
    }
    tx.instant();
    true
}

/// A wheel handler for pane `mark` that knows where in the pane the pointer is.
pub(super) fn on_wheel(
    kind: PlaneKind,
    mark: u32,
    fit: Fit,
) -> impl Fn(&mut AppState, WheelEvent, &mut Tx) -> bool + 'static {
    let size = pane_size(mark);
    move |s, event, tx| handle(s, kind, anchor(size, fit, event.x, event.y), &event, tx)
}

/// Zoom about the pointer for Ctrl+wheel, or between the fingers for a pinch.
pub(super) fn on_magnify(
    mark: u32,
    fit: Fit,
) -> impl Fn(&mut AppState, MagnifyEvent, &mut Tx) -> bool {
    let size = pane_size(mark);
    move |s, event, tx| {
        s.dispatch(
            UiAction::Zoom {
                factor: (1. + event.delta).max(0.01),
                at: anchor(size, fit, event.x, event.y),
            },
            tx,
        );
        crate::latency::input("zoom", tx.input_time(), || crate::latency::Shows::Change);
        tx.instant();
        true
    }
}
