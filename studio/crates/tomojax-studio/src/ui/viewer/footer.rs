//! The line under an image: its slider, or the 3D view's controls.
use super::*;

/// `main` is the large, zoomable pane; others name their slider after their plane.
pub(crate) fn image_footer(state: &AppState, kind: PlaneKind, main: bool) -> El {
    let info = state.model.planes.get(&kind);
    if kind == PlaneKind::Volume {
        let progress = state.imaging.volume_progress(8);
        let caption = progress.map_or_else(
            || info.map_or("", |p| p.quality.as_str()).to_owned(),
            |p| p.caption(),
        );
        return row()
            .h(34.)
            .w_full()
            .px(15.)
            .items_center()
            .gap(10.)
            .child(label(
                if main {
                    "Drag to turn · Scroll to zoom · Shift-drag to pan"
                } else {
                    "Drag to turn"
                },
                11.,
                canvas_muted(),
            ))
            .child(spacer())
            .child(label(caption, 11., canvas_muted()));
    }
    let (count, index) = if state.ui.workspace == Workspace::Compare {
        (state.model.comparison_count, state.model.comparison_index)
    } else {
        (info.map_or(0, |p| p.count), info.map_or(0, |p| p.index))
    };
    let value = if count > 1 {
        index as f32 / (count - 1) as f32
    } else {
        0.
    };
    let plane = if state.ui.workspace == Workspace::Compare {
        state.model.comparison_planes.iter().flatten().next()
    } else {
        info
    };
    // A side pane is too narrow for what the values are; the main pane leads with it.
    let caption = plane.map_or_else(String::new, |p| match p.domain.as_str() {
        domain if main && !domain.is_empty() => format!("{domain} · {}", p.quality),
        _ => p.quality.clone(),
    });
    // With no image yet the slider keeps its place but shows nothing to read.
    let shown = if count > 0 { 1. } else { 0. };
    // A raw scan's frames hold its flats and darks among the projections, so its slider
    // says which kind of frame is showing and counts within that kind.
    let raw = (kind == PlaneKind::Projection && state.ui.workspace != Workspace::Compare)
        .then(|| {
            state
                .model
                .active_asset
                .as_ref()
                .and_then(|id| state.project.as_ref()?.document.asset(id))
        })
        .flatten()
        .filter(|a| a.kind == "frames");
    let place = if count > 0 { index + 1 } else { 0 };
    let counter = match raw {
        Some(asset) => frame_role(&asset.inspection["flats_darks"]["frame_runs"], index)
            .map_or_else(
                || format!("Frame {place} / {count}"),
                |(role, n, total)| format!("{role} {n} / {total}"),
            ),
        None => format!("{place} / {count}"),
    };
    col()
        .px(15.)
        .py(7.)
        .fill(canvas_bg())
        .opacity(shown)
        .child(canvas_slider(
            &if main {
                "image-index".to_owned()
            } else {
                format!("image-index-{}", kind.title().to_lowercase())
            },
            kind.title(),
            &caption,
            (value, 1. / count.saturating_sub(1).max(1) as f32),
            &counter,
            count > 1,
            move |f| {
                let index = (f * count.saturating_sub(1) as f32).round() as usize;
                if let Some(axis) = kind.axis() {
                    UiAction::SetSlice { axis, index }
                } else if kind == PlaneKind::Projection {
                    UiAction::SetProjectionIndex(index)
                } else {
                    UiAction::SetSinogramRow(index)
                }
            },
        ))
}

/// Which kind of frame stored frame `index` is, its place among frames of that kind and how
/// many there are, from the header read's runs of `[first, count, kind]`.
pub(crate) fn frame_role(runs: &serde_json::Value, index: usize) -> Option<(String, usize, usize)> {
    let runs: Vec<(usize, usize, &str)> = runs
        .as_array()?
        .iter()
        .filter_map(|run| {
            Some((
                run[0].as_u64()? as usize,
                run[1].as_u64()? as usize,
                run[2].as_str()?,
            ))
        })
        .collect();
    let &(first, _, kind) = runs
        .iter()
        .find(|(first, count, _)| (*first..first + count).contains(&index))?;
    let same = runs.iter().filter(|run| run.2 == kind);
    let before: usize = same
        .clone()
        .filter(|run| run.0 < first)
        .map(|run| run.1)
        .sum();
    let mut word = kind.to_owned();
    word[..1].make_ascii_uppercase();
    Some((
        word,
        before + index - first + 1,
        same.map(|run| run.1).sum(),
    ))
}
