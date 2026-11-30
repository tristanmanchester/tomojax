//! The line under an image: its slider, or the 3D view's controls.
use super::*;

/// `main` is the large, zoomable pane; others name their slider after their plane.
pub(super) fn image_footer(state: &AppState, kind: PlaneKind, main: bool) -> El {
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
    } else if let Some((index, count)) = state.correction_cursor(kind) {
        (count, index)
    } else {
        (info.map_or(0, |p| p.count), info.map_or(0, |p| p.index))
    };
    let value = if count > 1 {
        index as f32 / (count - 1) as f32
    } else {
        0.
    };
    let caption = if state.ui.workspace == Workspace::Compare {
        state.model.comparison_planes[0]
            .as_ref()
            .map_or("", |p| p.quality.as_str())
    } else {
        info.map_or("", |p| p.quality.as_str())
    };
    // With no image yet the slider keeps its place but shows nothing to read.
    let shown = if count > 0 { 1. } else { 0. };
    let mut footer = col()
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
            caption,
            (value, 1. / count.saturating_sub(1).max(1) as f32),
            &format!("{} / {}", if count > 0 { index + 1 } else { 0 }, count),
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
        ));
    if main && let Some(note) = state.frame_omissions() {
        footer = footer.child(label(note, 11., canvas_muted()));
    }
    footer
}
