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
    section
}

/// Counts in equal-width bins from `low` to `high`, drawn with that range under it, and the
/// display `window` marked on it: the values between its edges get the grey ramp.
pub(super) fn histogram(counts: &[u64], [low, high]: [f64; 2], window: Option<[f32; 2]>) -> El {
    let max = counts.iter().copied().max().unwrap_or(1).max(1) as f32;
    let count = counts.len().max(2);
    let points: Vec<_> = counts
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
    let mut shape = Shape::new().view_box(100., 100.);
    if let Some(window) = window {
        let [from, to] = window.map(|edge| {
            ((edge as f64 - low) / (high - low).max(f64::EPSILON) * 100.).clamp(0., 100.) as f32
        });
        shape = shape
            .rect([from, 0., to - from, 100.], ink().alpha(0.05))
            .rect([from - 0.4, 0., 0.8, 100.], ink().alpha(0.45))
            .rect([to - 0.4, 0., 0.8, 100.], ink().alpha(0.45));
    }
    let shape =
        shape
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
                .child(number(compact_number(low), 11., muted()))
                .child(number(compact_number(high), 11., muted())),
        )
}

/// The histograms of `planes` on one range spanning them all, so a display window shared
/// by compared results falls on it. Each bin's count is shared among the bins it overlaps.
pub(crate) fn histogram_across<'a>(
    planes: impl IntoIterator<Item = &'a PlaneView>,
) -> Option<(Vec<u64>, [f64; 2])> {
    let planes: Vec<_> = planes
        .into_iter()
        .filter(|p| !p.histogram.is_empty())
        .collect();
    let range = |p: &PlaneView| [p.histogram_edges[0], p.histogram_edges[p.histogram.len()]];
    let [low, high] = planes
        .iter()
        .map(|p| range(p))
        .reduce(|[low, high], [l, h]| [low.min(l), high.max(h)])?;
    let bins = planes.iter().map(|p| p.histogram.len()).max()?;
    let scale = bins as f64 / (high - low).max(f64::EPSILON);
    let mut counts = vec![0.; bins];
    for plane in planes {
        for (i, &n) in plane.histogram.iter().enumerate() {
            let [start, end] = [i, i + 1].map(|edge| (plane.histogram_edges[edge] - low) * scale);
            let first = (start.floor() as usize).min(bins - 1);
            let last = (end.ceil() as usize).clamp(first + 1, bins);
            for (bin, total) in counts.iter_mut().enumerate().take(last).skip(first) {
                let overlap = end.min(bin as f64 + 1.) - start.max(bin as f64);
                *total += if end > start {
                    n as f64 * overlap.max(0.) / (end - start)
                } else {
                    n as f64
                };
            }
        }
    }
    Some((
        counts.iter().map(|c| c.round() as u64).collect(),
        [low, high],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::tests::{comparison_state, runtime};

    fn plane(counts: &[u64], [low, high]: [f64; 2]) -> PlaneView {
        let bins = counts.len();
        PlaneView {
            available: true,
            pixel_shape: [16, 16],
            spacing: [1., 1.],
            axes: ["y".into(), "x".into()],
            units: "1/mm".into(),
            index: 16,
            count: 32,
            histogram: counts.to_vec(),
            histogram_edges: (0..=bins)
                .map(|i| low + (high - low) * i as f64 / bins as f64)
                .collect(),
            ..Default::default()
        }
    }

    /// Compared results share one display window, and Auto spans every result's own window.
    /// The histogram under the window spans every result too, so the window's edges fall on
    /// it, and each result's counts sit where its values are.
    #[test]
    fn a_comparison_histogram_spans_every_compared_result() {
        let narrow = plane(&[0, 4, 4, 0], [-9., 10.]);
        let wide = plane(&[2, 2, 2, 2], [-26.25, 15.75]);
        assert_eq!(
            histogram_across([&narrow]),
            Some((vec![0, 4, 4, 0], [-9., 10.]))
        );
        // On the shared range the narrow result's values, -4.25 to 5.25, fill one bin.
        assert_eq!(
            histogram_across([&narrow, &wide]),
            Some((vec![2, 2, 10, 2], [-26.25, 15.75]))
        );

        let (_directory, mut state) = comparison_state(2);
        state.model.comparison_planes = vec![Some(narrow), Some(wide)];
        let runtime = runtime(state, (1540., 980.));
        let text: Vec<_> = runtime
            .elements()
            .into_iter()
            .filter_map(|element| element.text)
            .collect();
        for edge in ["-26.25", "15.75"] {
            assert!(text.iter().any(|t| t == edge), "{edge} in {text:?}");
        }
        assert!(!text.iter().any(|t| t == "-9" || t == "10"), "{text:?}");
    }
}
