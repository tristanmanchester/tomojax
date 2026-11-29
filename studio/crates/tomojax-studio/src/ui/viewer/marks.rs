use super::*;

pub(super) fn curtain(fit: Fit, split: f32, zoom: f32, pan: [f32; 2]) -> El {
    let u = drawn(fit, [split, 0.5], zoom, pan)[0] * 100.;
    let mut shape = Shape::new().view_box(100., 100.);
    if (0.0..=100.).contains(&u) {
        shape = shape.stroke(vec![[u, 0.], [u, 100.]], 0.35, canvas_ink().alpha(0.85));
    }
    canvas(shape).w_full().h_full().absolute(0., 0.).inert()
}

pub(super) fn cursor_lines(
    fit: Fit,
    point: [f32; 2],
    zoom: f32,
    pan: [f32; 2],
    axes: [usize; 2],
) -> El {
    let [u, v] = drawn(fit, point, zoom, pan).map(|x| x * 100.);
    let [vertical, horizontal] = axes.map(|i| axis(i).alpha(0.85));
    let mut shape = Shape::new().view_box(100., 100.);
    if (0.0..=100.).contains(&u) {
        shape = shape.stroke(vec![[u, 0.], [u, 100.]], 0.18, vertical);
    }
    if (0.0..=100.).contains(&v) {
        shape = shape.stroke(vec![[0., v], [100., v]], 0.18, horizontal);
    }
    canvas(shape).w_full().h_full().absolute(0., 0.).inert()
}

pub(super) fn measurements(state: &AppState, fit: Fit, kind: PlaneKind, interactive: bool) -> El {
    let mut shape = Shape::new().view_box(100., 100.);
    let zoom = if interactive {
        state.ui.display.zoom
    } else {
        1.
    };
    let pan = if interactive {
        state.ui.display.pan
    } else {
        [0.; 2]
    };
    if interactive && shows_volume(state) {
        let [a, b] = state
            .box_points()
            .map(|p| drawn(fit, p, zoom, pan).map(|x| x * 100.));
        shape = shape.stroke(
            vec![a, [b[0], a[1]], b, [a[0], b[1]], a],
            0.28,
            canvas_ink(),
        );
    }
    for measurement in state.model.measurements.iter().filter(|m| {
        m.plane == kind
            && state.model.active_asset.as_ref() == Some(&m.asset)
            && state
                .model
                .planes
                .get(&kind)
                .is_some_and(|p| p.index == m.index)
    }) {
        let [a, b] = measurement
            .points
            .map(|point| drawn(fit, point, zoom, pan).map(|x| x * 100.));
        let path = if measurement.tool == InspectTool::Region {
            vec![a, [b[0], a[1]], b, [a[0], b[1]], a]
        } else {
            vec![a, b]
        };
        shape = shape.stroke(path, 0.28, color([0xE8, 0xD2, 0x96]));
    }
    canvas(shape).w_full().h_full().absolute(0., 0.).inert()
}
