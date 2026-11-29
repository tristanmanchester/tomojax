//! Appearance controls shared by the 3D and combined volume views.
use super::*;
use crate::volume::{OPACITY_POSITIONS, opacity_at};

pub(super) fn visible(state: &AppState) -> bool {
    state.ui.workspace == Workspace::Explore
        && (state.ui.main_view == PlaneKind::Volume
            || (crate::ui::viewer::shows_volume(state) && state.ui.volume_mode == VolumeMode::Both))
}

pub(super) fn sections(state: &AppState) -> [El; 3] {
    let display = &state.ui.display;
    let rendering = col()
        .gap(8.)
        .child(
            row()
                .gap(4.)
                .child(choice(
                    "render-full",
                    "Full",
                    !display.brightest,
                    true,
                    UiAction::SetBrightest(false),
                ))
                .child(choice(
                    "render-brightest",
                    "Brightest along the ray",
                    display.brightest,
                    true,
                    UiAction::SetBrightest(true),
                )),
        )
        .child(slider(
            "lighting",
            "Lighting",
            display.lighting,
            &format!("{:.0}%", display.lighting * 100.),
            true,
            UiAction::SetLighting,
        ));
    let has_box = state.slice_box().is_some();
    let clip = col()
        .gap(4.)
        .child(toggle(
            "only-box",
            "Show only the box",
            has_box && display.only_box,
            has_box,
            |s, tx| s.dispatch(UiAction::SetOnlyBox(!s.ui.display.only_box), tx),
        ))
        .child(help(
            "Use Region on a slice to draw a box. The latest box extends through the volume.",
        ));
    let appearance = col()
        .gap(8.)
        .child(curve(state))
        .child(
            row()
                .justify_between()
                .items_center()
                .child(
                    label("Drag points up to reveal more.", 12., muted())
                        .wrap()
                        .grow(1.)
                        .min_w(0.),
                )
                .child(action_button(
                    "auto-opacity",
                    "Auto",
                    false,
                    true,
                    UiAction::SetOpacityCurve(None),
                )),
        )
        .child(colormaps(state, true))
        .child(slider(
            "density",
            "Overall opacity",
            display.density / 4.,
            &format!("{:.2}×", display.density),
            true,
            |v| UiAction::SetDensity(v * 4.),
        ));
    [
        section("Opacity and colour", appearance),
        section("Rendering", rendering),
        section("Clip", clip),
    ]
}

fn curve(state: &AppState) -> El {
    let d = &state.ui.display;
    let alpha = |x| opacity_at(d.threshold, d.opacity_curve, x);
    let values = OPACITY_POSITIONS.map(alpha);
    let xy = |x| [x * 252., 74. - 68. * alpha(x)];
    let points = (0..=120).map(|i| xy(i as f32 / 120.)).collect::<Vec<_>>();
    let (background, range) = distribution(state);
    let mut shape = background.stroke(points, 2., forest());
    let mut handles = row().w_full().h_full();
    for (i, name) in ["Low values", "Middle values", "High values"]
        .into_iter()
        .enumerate()
    {
        let [x, y] = xy(OPACITY_POSITIONS[i]);
        shape = shape.rounded_rect([x - 4., y - 4., 8., 8.], 4., forest());
        let value = values[i];
        let change = move |y: f32| {
            let mut values = values;
            values[i] = y.clamp(0., 1.);
            UiAction::SetOpacityCurve(Some(values))
        };
        handles = handles.child(
            el().key(format!("opacity-point-{i}"))
                .role("slider")
                .label(format!("{name} opacity"))
                .focusable(true)
                .range_value(value as f64, 0., 1.)
                .range_step(0.01)
                .grow(1.)
                .h_full()
                .focus_ring(1., 0., forest())
                .on_drag(move |s: &mut AppState, drag, tx| {
                    if matches!(drag.phase, rune::Phase::Down | rune::Phase::Move) {
                        s.dispatch(change((74. - 80. * drag.y / drag.h) / 68.), tx);
                    }
                })
                .on_step(move |s: &mut AppState, steps, tx| {
                    s.dispatch(change(value + steps as f32 * 0.01), tx)
                })
                .on_step_limit(move |s: &mut AppState, end, tx| {
                    s.dispatch(change(if end { 1. } else { 0. }), tx)
                }),
        );
    }
    let graph = el()
        .w_full()
        .h(80.)
        .fill(panel())
        .child(canvas(shape).w_full().h_full().absolute(0., 0.).inert())
        .child(handles);
    col().gap(3.).child(graph).child(
        row()
            .justify_between()
            .child(number(range[0].clone(), 11., muted()))
            .child(number(range[1].clone(), 11., muted())),
    )
}

fn distribution(state: &AppState) -> (Shape, [String; 2]) {
    let mut shape = Shape::new().view_box(252., 80.);
    let Some(data) = state.imaging.volume(8) else {
        return (shape, Default::default());
    };
    let stats = &data.statistics;
    let window = state.window.applied().unwrap_or(stats.window);
    let span = window[1] - window[0];
    let bins = stats.histogram.len();
    let peak = stats.histogram.iter().copied().max().unwrap_or(0);
    if span > 0. && peak > 0 {
        let mut path = vec![[0., 74.]];
        for (i, count) in stats.histogram.iter().enumerate() {
            let edge = |j: usize| {
                let scalar = stats.min + (stats.max - stats.min) * j as f32 / bins as f32;
                ((scalar - window[0]) / span).clamp(0., 1.) * 252.
            };
            let (a, b) = (edge(i), edge(i + 1));
            if a < b {
                let y = 74. - 66. * *count as f32 / peak as f32;
                path.extend([[a, y], [b, y]]);
            }
        }
        path.push([252., 74.]);
        shape = shape.fill(path, forest().alpha(0.14));
    }
    (shape, window.map(|x| compact_number(f64::from(x))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::tests::{click, runtime, viewing_state};

    #[test]
    fn volume_controls_apply_the_curve_mode_and_registered_slice_box_in_both_views() {
        for mode in [VolumeMode::ThreeD, VolumeMode::Both] {
            let (_dir, mut state) = viewing_state();
            state.ui.volume_mode = mode;
            state.ui.main_view = if mode == VolumeMode::Both {
                PlaneKind::Axial
            } else {
                PlaneKind::Volume
            };
            let plane = state.model.planes.get_mut(&PlaneKind::Coronal).unwrap();
            plane.axes = ["x".into(), "z".into()];
            plane.reversed = [true, false];
            state.model.measurements.push(MeasurementView {
                asset: state.model.active_asset.clone().unwrap(),
                plane: PlaneKind::Coronal,
                tool: InspectTool::Region,
                points: [[0.75, 0.25], [0.25, 0.5]],
                ..Default::default()
            });
            let mut rt = runtime(state, (1440., 1280.));
            click(&mut rt, "opacity-point-0");
            click(&mut rt, "render-brightest");
            click(&mut rt, "only-box");
            let settings = rt.state.volume_settings(&rt.state.display_settings());
            assert!(settings.brightest);
            assert!(settings.opacity_curve.unwrap()[0] > 0.45);
            assert_eq!(settings.clip_min, [0.5, 0., 0.25]);
            assert_eq!(settings.clip_max, [0.75, 1., 0.75]);
            click(&mut rt, "auto-opacity");
            click(&mut rt, "only-box");
            let settings = rt.state.volume_settings(&rt.state.display_settings());
            assert_eq!(settings.opacity_curve, None);
            assert_eq!(settings.clip_min, [0.; 3]);
            assert_eq!(settings.clip_max, [1.; 3]);
        }
    }
}
