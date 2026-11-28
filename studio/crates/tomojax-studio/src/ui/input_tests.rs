//! How the viewer answers the hand: real pointer and wheel input through the native runtime,
//! judged by where the volume ends up on screen.
use rune::{Key, KeyEvent, MagnifyEvent, Mods, PhysicalInput, PointerButton, Runtime, WheelEvent};

use super::{
    model::*,
    tests::{click, find, runtime, viewing_state},
    viewer::fit::Fit,
};
use crate::AppState;

/// The test volume's physical size in x, y, z (its shape is z, y, x = 32, 40, 48).
const EXTENT: [f32; 3] = [48., 40., 32.];

fn volume_runtime() -> Runtime<AppState> {
    view_runtime(PlaneKind::Volume)
}

/// A stored array of `shape` along `axes`, as the file reader registers one.
fn array(axes: [&str; 3], shape: [usize; 3]) -> crate::protocol::ArrayDescriptor {
    let axes = axes.map(|name| {
        serde_json::json!({"name":name,"frame":"volume","unit":"mm",
            "coordinates":{"type":"uniform","origin":0.,"spacing":1.}})
    });
    serde_json::from_value(serde_json::json!({
        "storage":{"type":"npy","path":"missing.npy","artifact":null},"shape":shape,
        "dtype":"<f4","axes":axes,"unit":"1/mm","domain":"attenuation"
    }))
    .unwrap()
}

fn view_runtime(view: PlaneKind) -> Runtime<AppState> {
    let (directory, mut state) = viewing_state();
    std::mem::forget(directory);
    let asset = &mut state.project.as_mut().unwrap().document.assets[0];
    asset
        .arrays
        .insert("volume".into(), array(["z", "y", "x"], [32, 40, 48]));
    asset.arrays.insert(
        "projections".into(),
        array(["view", "v", "u"], [64, 40, 48]),
    );
    state.ui.workspace = Workspace::Explore;
    state.ui.main_view = view;
    runtime(state, (1440., 900.))
}

/// One notch of a mouse wheel, in Rune's points.
const NOTCH: f32 = if cfg!(target_os = "linux") { 120. } else { 40. };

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
    wheel_at(runtime, [0.5; 2], WheelEvent::new(0., dy).precise(precise));
}

/// A wheel event at a point given as fractions of the main pane.
fn wheel_at(runtime: &mut Runtime<AppState>, at: [f32; 2], event: WheelEvent) {
    let rect = main_pane(runtime);
    let planes = runtime.state.model.planes.clone();
    runtime.wheel_event(event.at(rect[0] + rect[2] * at[0], rect[1] + rect[3] * at[1]));
    runtime.frame(1. / 60.);
    // The fixture has no pixels to load: keep its pictures, as the app keeps the last image
    // on screen while the next one loads.
    runtime.state.model.planes = planes;
    runtime.invalidate();
    runtime.frame(1. / 60.);
}

/// The main pane's image in window points, whatever it shows.
fn main_pane(runtime: &Runtime<AppState>) -> [f32; 4] {
    let mark = runtime.state.ui.main_view.mark();
    let mark = if mark == 8 { 8 } else { 9 };
    find(runtime, &format!("scientific-canvas-{mark}")).rect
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
    let notch = NOTCH;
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

#[test]
fn rolling_the_wheel_towards_you_moves_to_the_next_slice_one_a_notch() {
    let mut runtime = view_runtime(PlaneKind::Axial);
    let start = runtime.state.ui.display.indices[0];
    for _ in 0..3 {
        wheel(&mut runtime, -NOTCH, false);
    }
    assert_eq!(runtime.state.ui.display.indices[0], start + 3);
    wheel(&mut runtime, NOTCH, false);
    assert_eq!(runtime.state.ui.display.indices[0], start + 2);
    assert_eq!(
        runtime.state.ui.display.zoom, 1.,
        "the wheel steps; it does not zoom"
    );
}

#[test]
fn a_trackpad_scroll_moves_as_many_slices_however_its_events_are_split() {
    let mut fine = view_runtime(PlaneKind::Axial);
    let mut coarse = view_runtime(PlaneKind::Axial);
    let start = fine.state.ui.display.indices[0];
    for _ in 0..20 {
        wheel(&mut fine, -2., true);
    }
    wheel(&mut coarse, -40., true);
    let moved = fine.state.ui.display.indices[0] - start;
    assert!(
        (3..=8).contains(&moved),
        "40 points of trackpad travel moved {moved} slices"
    );
    assert_eq!(coarse.state.ui.display.indices[0] - start, moved);
}

#[test]
fn the_next_image_key_steps_whatever_the_main_pane_shows() {
    for (view, shown) in [
        (
            PlaneKind::Projection,
            (|s: &AppState| s.ui.display.projection_index) as fn(&AppState) -> usize,
        ),
        (PlaneKind::Sinogram, |s: &AppState| {
            s.ui.display.sinogram_row
        }),
        (PlaneKind::Coronal, |s: &AppState| s.ui.display.indices[1]),
    ] {
        let mut runtime = view_runtime(view);
        runtime.update(|s, tx| s.dispatch(UiAction::SetMainView(view), tx));
        let start = shown(&runtime.state);
        runtime.update(|s, tx| s.dispatch(UiAction::RunCommand("next".into()), tx));
        assert_eq!(shown(&runtime.state), start + 1, "{view:?}");
        let axial = runtime.state.ui.display.indices[0];
        runtime.update(|s, tx| s.dispatch(UiAction::RunCommand("previous".into()), tx));
        assert_eq!(shown(&runtime.state), start, "{view:?}");
        assert_eq!(
            runtime.state.ui.display.indices[0], axial,
            "an unseen plane stays put"
        );
    }
}

/// Where the image sits in the main pane.
fn main_fit(runtime: &Runtime<AppState>) -> Fit {
    if runtime.state.ui.main_view == PlaneKind::Volume {
        return Fit::WHOLE;
    }
    let rect = main_pane(runtime);
    let aspect = runtime.state.model.planes[&runtime.state.ui.main_view].aspect();
    Fit::new(Some([rect[2], rect[3]]), aspect)
}

/// The image coordinate, as fractions of the image, under a point of the main pane given in
/// fractions of the pane.
fn under(runtime: &Runtime<AppState>, at: [f32; 2]) -> [f32; 2] {
    let frame = main_fit(runtime).to_frame(at);
    runtime.state.display_settings().source_uv(frame)
}

#[test]
fn a_wheel_pinch_and_the_toolbar_zoom_one_step_about_their_anchors() {
    let at = [0.3, 0.7];
    for view in [PlaneKind::Axial, PlaneKind::Volume] {
        let mut runtime = view_runtime(view);
        let rect = main_pane(&runtime);
        let x = rect[0] + rect[2] * at[0];
        let y = rect[1] + rect[3] * at[1];
        let before = under(&runtime, at);
        runtime.magnify_event(MagnifyEvent::new(0.2).wheel(true).at(x, y));
        runtime.frame(1. / 60.);
        assert!((runtime.state.shown_zoom() - 1.2).abs() < 1e-5, "{view:?}");
        let after = under(&runtime, at);
        assert!(
            (after[0] - before[0]).abs() < 1e-4 && (after[1] - before[1]).abs() < 1e-4,
            "{view:?} must zoom about the pointer: {before:?} -> {after:?}"
        );

        let centre = under(&runtime, [0.5; 2]);
        click(&mut runtime, "zoom-out");
        assert!(
            (runtime.state.shown_zoom() - 1.).abs() < 1e-5,
            "toolbar must undo one Rune wheel pinch"
        );
        click(&mut runtime, "zoom-in");
        assert!((runtime.state.shown_zoom() - 1.2).abs() < 1e-5, "{view:?}");
        let still = under(&runtime, [0.5; 2]);
        assert!((still[0] - centre[0]).abs() < 1e-4 && (still[1] - centre[1]).abs() < 1e-4);
    }
}

#[test]
fn an_arrow_key_on_the_image_slider_moves_one_slice() {
    let mut runtime = view_runtime(PlaneKind::Axial);
    let start = runtime.state.ui.display.indices[0];
    runtime.update(|_, tx| tx.focus("image-index", true));
    runtime.frame(1. / 60.);
    runtime.key(KeyEvent {
        key: Key::Right,
        mods: Mods::default(),
    });
    runtime.frame(1. / 60.);
    assert_eq!(runtime.state.ui.display.indices[0], start + 1);
}

#[test]
fn a_zoomed_image_reaches_the_edges_of_its_pane() {
    let mut runtime = view_runtime(PlaneKind::Axial);
    let pane = main_pane(&runtime);
    let aspect = runtime.state.model.planes[&PlaneKind::Axial].aspect();
    let drawn = |runtime: &Runtime<AppState>| {
        crate::imaging::image_rect(pane, aspect, &runtime.state.display_settings())
    };
    // At 100% the image fits; the wide pane leaves bands either side of it.
    let fitted = drawn(&runtime);
    assert!(fitted[0] > pane[0] + 50., "{fitted:?} in {pane:?}");
    for _ in 0..4 {
        wheel_at(
            &mut runtime,
            [0.5; 2],
            WheelEvent::new(0., NOTCH).precise(false).mods(Mods {
                cmd: true,
                ctrl: !cfg!(target_os = "macos"),
                ..Default::default()
            }),
        );
    }
    let zoomed = drawn(&runtime);
    assert!(
        zoomed[0] <= pane[0] && zoomed[0] + zoomed[2] >= pane[0] + pane[2],
        "the zoomed image covers the pane: {zoomed:?} in {pane:?}"
    );
    // A point near the pane's left edge, outside the square the image fitted, now shows
    // the image, and the pointer there reads it.
    let edge = under(&runtime, [0.03, 0.5]);
    assert!((0. ..=1.).contains(&edge[0]), "{edge:?}");
}

#[test]
fn panning_never_drags_the_image_out_of_its_pane() {
    let mut runtime = view_runtime(PlaneKind::Axial);
    let pane = main_pane(&runtime);
    let aspect = runtime.state.model.planes[&PlaneKind::Axial].aspect();
    let fitted = crate::imaging::image_rect(pane, aspect, &Default::default());
    for by in [[5000., 0.], [-9000., 4000.]] {
        let [x, y] = [pane[0] + pane[2] / 2., pane[1] + pane[3] / 2.];
        runtime.pointer_move(x, y);
        runtime.button_down(x, y, PointerButton::Middle);
        runtime.pointer_move(x + by[0], y + by[1]);
        runtime.button_up(x + by[0], y + by[1], PointerButton::Middle);
        runtime.frame(1. / 60.);
        let drawn = crate::imaging::image_rect(pane, aspect, &runtime.state.display_settings());
        // A quarter of the image still overlaps the square it fits at 100%.
        let overlap = |a: f32, aw: f32, b: f32, bw: f32| (a + aw).min(b + bw) - a.max(b);
        assert!(
            overlap(drawn[0], drawn[2], fitted[0], fitted[2]) >= fitted[2] * 0.249
                && overlap(drawn[1], drawn[3], fitted[1], fitted[3]) >= fitted[3] * 0.249,
            "{drawn:?} against {fitted:?}"
        );
    }
}

/// A one-slice volume of `height` × `width` whose every pixel holds `row * 10000 + column`.
fn numbered_runtime(height: usize, width: usize) -> Runtime<AppState> {
    use std::io::Write;
    let (directory, mut state) = viewing_state();
    let path = directory.path().join("numbered.npy");
    std::mem::forget(directory);
    let mut header =
        format!("{{'descr': '<f4', 'fortran_order': False, 'shape': (1, {height}, {width}), }}");
    while !(10 + header.len() + 1).is_multiple_of(64) {
        header.push(' ');
    }
    header.push('\n');
    let mut file = std::fs::File::create(&path).unwrap();
    file.write_all(b"\x93NUMPY\x01\x00").unwrap();
    file.write_all(&(header.len() as u16).to_le_bytes())
        .unwrap();
    file.write_all(header.as_bytes()).unwrap();
    for row in 0..height {
        for column in 0..width {
            file.write_all(&((row * 10000 + column) as f32).to_le_bytes())
                .unwrap();
        }
    }
    drop(file);
    let mut descriptor = array(["z", "y", "x"], [1, height, width]);
    descriptor.storage =
        serde_json::from_value(serde_json::json!({"type":"npy","path":path,"artifact":null}))
            .unwrap();
    let asset = &mut state.project.as_mut().unwrap().document.assets[0];
    asset.arrays.insert("volume".into(), descriptor);
    state.ui.workspace = Workspace::Explore;
    state.ui.main_view = PlaneKind::Axial;
    let mut runtime = runtime(state, (1440., 900.));
    runtime.update(|s, tx| s.dispatch(UiAction::SetMainView(PlaneKind::Axial), tx));
    let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !runtime.state.imaging.plane(1).is_some_and(|p| p.lossless) {
        assert!(std::time::Instant::now() < until, "the slice loads");
        runtime.state.poll();
        runtime.frame(1. / 60.);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    // The slice's arrival slides in the thumbnail strip; let it finish.
    for _ in 0..90 {
        runtime.invalidate();
        runtime.frame(1. / 60.);
    }
    runtime
}

/// Where the middle of pixel (`row`, `column`) of a `shape` image is drawn in the main pane.
fn pixel_at(runtime: &Runtime<AppState>, shape: [usize; 2], [row, column]: [usize; 2]) -> [f32; 2] {
    let pane = main_pane(runtime);
    let aspect = runtime.state.model.planes[&PlaneKind::Axial].aspect();
    let image = crate::imaging::image_rect(pane, aspect, &runtime.state.display_settings());
    [
        image[0] + image[2] * (column as f32 + 0.5) / shape[1] as f32,
        image[1] + image[3] * (row as f32 + 0.5) / shape[0] as f32,
    ]
}

fn readout(runtime: &Runtime<AppState>) -> Option<String> {
    runtime.state.probe_text(9, PlaneKind::Axial)
}

#[test]
fn hovering_over_a_slice_reads_the_stored_pixel_under_the_pointer() {
    let shape = [30, 40];
    let mut runtime = numbered_runtime(shape[0], shape[1]);
    let [x, y] = pixel_at(&runtime, shape, [7, 11]);
    runtime.pointer_move(x, y);
    runtime.frame(1. / 60.);
    let text = readout(&runtime).expect("hovering shows the value");
    assert!(text.contains("y[7]  x[11]   70011.00000"), "{text}");
    assert!(!text.contains(" in "), "every pixel is shown: {text}");
    // With a measuring tool chosen, the pointer still reads the image.
    runtime.state.ui.inspect_tool = InspectTool::Distance;
    let [x, y] = pixel_at(&runtime, shape, [20, 3]);
    runtime.pointer_move(x, y);
    runtime.frame(1. / 60.);
    let text = readout(&runtime).expect("hovering shows the value");
    assert!(text.contains("y[20]  x[3]   200003.00000"), "{text}");
    // Moving across the slice reads the pixels already on screen; it asks for nothing new.
    let shown = runtime.state.imaging.plane(1).unwrap().id;
    for column in 0..shape[1] {
        let [x, y] = pixel_at(&runtime, shape, [column % shape[0], column]);
        runtime.pointer_move(x, y);
        runtime.frame(1. / 60.);
        runtime.state.poll();
    }
    assert_eq!(runtime.state.imaging.plane(1).unwrap().id, shown);
    assert_eq!(
        runtime.state.imaging.status(1),
        &crate::imaging::ImagingStatus::Ready
    );
    // Leaving the pane takes the readout away.
    runtime.pointer_move(5., 5.);
    runtime.frame(1. / 60.);
    assert_eq!(readout(&runtime), None);
}

#[test]
fn a_slice_shown_one_pixel_in_several_says_so_under_the_pointer() {
    // Wider than the pane has pixels, so the overview keeps one stored pixel in three.
    let shape = [12, 3000];
    let mut runtime = numbered_runtime(shape[0], shape[1]);
    let stride = runtime.state.imaging.plane(1).unwrap().stride;
    assert!(stride > 1, "the overview is decimated");
    let [x, y] = pixel_at(&runtime, shape, [6, 1501]);
    runtime.pointer_move(x, y);
    runtime.frame(1. / 60.);
    let text = readout(&runtime).expect("hovering shows the value");
    // The value is a stored pixel's, named by its own index, and the readout says how sparse.
    let column = 1501 / stride * stride;
    assert!(
        text.contains(&format!("x[{column}]   {}.00000", 60000 + column)),
        "{text}"
    );
    assert!(text.contains(&format!("1 in {stride}")), "{text}");
}

