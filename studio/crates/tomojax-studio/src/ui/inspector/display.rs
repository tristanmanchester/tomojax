//! The Display section folded above a recipe step, and the histogram under the window.
use super::*;

/// The display window above a recipe step's settings, folded to one line until opened.
pub(super) fn display_section(state: &AppState) -> El {
    let open = state.ui.display_open;
    let (low, high) = (state.window.field(0), state.window.field(1));
    let unit = state
        .model
        .planes
        .get(&state.ui.main_view)
        .map(|p| unit_name(&p.units).to_owned())
        .unwrap_or_default();
    let mut colormap = state.ui.display.colormap.clone();
    if let Some(first) = colormap.get_mut(..1) {
        first.make_ascii_uppercase();
    }
    let summary = if low.text.is_empty() {
        colormap
    } else {
        format!("{colormap} · {} to {} {unit}", low.text, high.text)
    };
    let mut section = col().key("display-section").w_full().gap(10.).child(
        row()
            .key("display-toggle")
            .role("button")
            .label("Display")
            .focusable(true)
            .expanded(open)
            .w_full()
            .h(30.)
            .gap(8.)
            .items_center()
            .radius(6.)
            .hover(forest().alpha(0.05))
            .focus_ring(2., 0., forest())
            .on_press(|s: &mut AppState| s.ui.display_open = !s.ui.display_open)
            .child(strong("Display", 12., muted()))
            .child(spacer())
            .child(number(summary, 11.5, ink()).min_w(0.).truncate())
            .child(icon(if open { Icon::Up } else { Icon::Down }, 13., muted())),
    );
    if open {
        section = section.child(display(state));
    }
    section.child(separator())
}

pub(super) fn histogram(plane: &PlaneView) -> El {
    let max = plane.histogram.iter().copied().max().unwrap_or(1).max(1) as f32;
    let count = plane.histogram.len().max(2);
    let points: Vec<_> = plane
        .histogram
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            [
                i as f32 / (count - 1) as f32 * 100.,
                97. - v as f32 / max * 87.,
            ]
        })
        .collect();
    let mut fill = vec![[0., 100.]];
    fill.extend(points.iter().copied());
    fill.push([100., 100.]);
    let shape = Shape::new()
        .view_box(100., 100.)
        .fill(fill, forest().alpha(0.12))
        .stroke(points, 0.8, color([0x68, 0x8E, 0x6E]));
    col()
        .gap(5.)
        .child(
            canvas(shape)
                .h(74.)
                .w_full()
                .role("image")
                .label("Histogram"),
        )
        .child(
            row()
                .justify_between()
                .child(number(
                    compact_number(
                        plane
                            .histogram_edges
                            .first()
                            .copied()
                            .unwrap_or(plane.range[0]),
                    ),
                    11.,
                    muted(),
                ))
                .child(number(
                    compact_number(
                        plane
                            .histogram_edges
                            .last()
                            .copied()
                            .unwrap_or(plane.range[1]),
                    ),
                    11.,
                    muted(),
                )),
        )
}
