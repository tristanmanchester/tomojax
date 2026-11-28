//! How the viewer answers the hand: real pointer and wheel input through the native runtime,
//! judged by where the volume ends up on screen.
use rune::{Mods, PhysicalInput, PointerButton, Runtime, WheelEvent};

use super::{
    model::*,
    tests::{find, runtime, viewing_state},
};
use crate::AppState;

/// The test volume's physical size in x, y, z (its shape is z, y, x = 32, 40, 48).
const EXTENT: [f32; 3] = [48., 40., 32.];

fn volume_runtime() -> Runtime<AppState> {
    let (directory, mut state) = viewing_state();
    std::mem::forget(directory);
    state.ui.workspace = Workspace::Explore;
    state.ui.main_view = PlaneKind::Volume;
    runtime(state, (1440., 900.))
}

/// The 3D pane in window points.
fn pane(runtime: &Runtime<AppState>) -> [f32; 4] {
    find(runtime, "scientific-canvas-8").rect
}

/// Where a physical point of the volume, from its centre, is drawn in window points.
fn drawn(runtime: &Runtime<AppState>, point: [f32; 3]) -> [f32; 2] {
    let rect = pane(runtime);
    let state = &runtime.state;
    let settings = state.volume_settings(&state.display_settings());
    let [x, y] = crate::volume::screen_position(&settings, EXTENT, [rect[2], rect[3]], point)
        .expect("the point is in front of the camera");
    [rect[0] + x, rect[1] + y]
}

/// The points of the volume nearest and furthest from the viewer at mid-height, and the centre
/// of its top.
fn landmarks(runtime: &Runtime<AppState>) -> [[f32; 3]; 3] {
    let yaw = runtime.state.ui.display.azimuth.to_radians();
    let toward_viewer = [yaw.sin() * 15., -yaw.cos() * 15., 0.];
    [
        toward_viewer,
        toward_viewer.map(|v| -v),
        [0., 0., EXTENT[2] / 2.],
    ]
}

fn drag(runtime: &mut Runtime<AppState>, by: [f32; 2], button: PointerButton) {
    let rect = pane(runtime);
    let (x, y) = (rect[0] + rect[2] / 2., rect[1] + rect[3] / 2.);
    runtime.pointer_move(x, y);
    if button == PointerButton::Primary {
        runtime.pointer_down(x, y);
    } else {
        runtime.button_down(x, y, button);
    }
    for step in 1..=10 {
        let t = step as f32 / 10.;
        runtime.pointer_move(x + by[0] * t, y + by[1] * t);
        runtime.frame(1. / 60.);
    }
    if button == PointerButton::Primary {
        runtime.pointer_up(x + by[0], y + by[1]);
    } else {
        runtime.button_up(x + by[0], y + by[1], button);
    }
    runtime.frame(1. / 60.);
}

fn wheel(runtime: &mut Runtime<AppState>, dy: f32, precise: bool) {
    let rect = pane(runtime);
    runtime.wheel_event(
        WheelEvent::new(0., dy)
            .at(rect[0] + rect[2] / 2., rect[1] + rect[3] / 2.)
            .precise(precise),
    );
    runtime.frame(1. / 60.);
}

#[test]
fn dragging_right_carries_the_near_side_of_the_volume_right() {
    let mut runtime = volume_runtime();
    let [near, far, _] = landmarks(&runtime);
    let before = [drawn(&runtime, near), drawn(&runtime, far)];
    drag(&mut runtime, [80., 0.], PointerButton::Primary);
    let after = [drawn(&runtime, near), drawn(&runtime, far)];
    assert!(
        after[0][0] > before[0][0] + 5.,
        "near side {before:?} -> {after:?}"
    );
    assert!(
        after[1][0] < before[1][0] - 5.,
        "far side {before:?} -> {after:?}"
    );
    drag(&mut runtime, [-80., 0.], PointerButton::Primary);
    let back = drawn(&runtime, near);
    assert!(
        (back[0] - before[0][0]).abs() < 0.5 && (back[1] - before[0][1]).abs() < 0.5,
        "dragging back returns the volume to where it was: {before:?} -> {back:?}"
    );
}

#[test]
fn dragging_down_carries_the_near_side_down_and_tips_the_top_towards_you() {
    let mut runtime = volume_runtime();
    let [near, far, top] = landmarks(&runtime);
    let before = [near, far, top].map(|p| drawn(&runtime, p));
    drag(&mut runtime, [0., 60.], PointerButton::Primary);
    let after = [near, far, top].map(|p| drawn(&runtime, p));
    assert!(
        after[0][1] > before[0][1] + 3.,
        "near side {before:?} -> {after:?}"
    );
    assert!(
        after[1][1] < before[1][1] - 3.,
        "far side {before:?} -> {after:?}"
    );
    // More of the top faces the viewer: it is seen from higher up.
    assert!(runtime.state.ui.display.elevation > 25.);
    drag(&mut runtime, [0., -120.], PointerButton::Primary);
    let up = [near, far].map(|p| drawn(&runtime, p));
    assert!(
        up[0][1] < before[0][1] - 3.,
        "dragging up carries the near side up: {up:?}"
    );
}

#[test]
fn rolling_the_wheel_away_zooms_into_the_volume_one_step_a_notch() {
    let mut runtime = volume_runtime();
    let size = |runtime: &Runtime<AppState>| {
        let [a, b] = [[-24., -20., -16.], [24., 20., 16.]].map(|p| drawn(runtime, p));
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
    };
    let start = size(&runtime);
    // One notch of a mouse wheel rolled away from you: content moves down, as Rune reports it.
    let notch = if cfg!(target_os = "linux") { 120. } else { 40. };
    wheel(&mut runtime, notch, false);
    let closer = size(&runtime);
    assert!(
        closer > start * 1.1 && closer < start * 1.5,
        "one notch zooms in by one gentle step: {start} -> {closer}"
    );
    wheel(&mut runtime, -notch, false);
    assert!(
        (size(&runtime) - start).abs() < 0.5,
        "a notch back undoes it"
    );
    // A trackpad's small deltas add up to the same zoom.
    for _ in 0..10 {
        wheel(&mut runtime, 5., true);
    }
    assert!((size(&runtime) - closer).abs() < 0.5);
}

#[test]
fn middle_drag_and_shift_drag_move_the_volume_with_the_pointer() {
    let mut runtime = volume_runtime();
    let start = drawn(&runtime, [0.; 3]);
    let azimuth = runtime.state.ui.display.azimuth;
    drag(&mut runtime, [60., -30.], PointerButton::Middle);
    let moved = drawn(&runtime, [0.; 3]);
    assert!(
        (moved[0] - start[0] - 60.).abs() < 1. && (moved[1] - start[1] + 30.).abs() < 1.,
        "{start:?} -> {moved:?}"
    );
    runtime.physical_input(PhysicalInput::Modifiers(Mods {
        shift: true,
        ..Default::default()
    }));
    drag(&mut runtime, [-60., 30.], PointerButton::Primary);
    let back = drawn(&runtime, [0.; 3]);
    assert!((back[0] - start[0]).abs() < 1. && (back[1] - start[1]).abs() < 1.);
    assert_eq!(
        runtime.state.ui.display.azimuth, azimuth,
        "panning never turns the volume"
    );
}
