//! Segmented switches drawn on the dark image canvas.
use rune::{El, el, row};

use super::super::{model::*, tokens::*};
use crate::AppState;

/// One option of a segmented control drawn on the dark canvas.
pub(super) struct Segment {
    key: String,
    title: String,
    selected: bool,
    enabled: bool,
    action: UiAction,
}

impl Segment {
    pub(super) fn new(
        key: impl Into<String>,
        title: impl Into<String>,
        selected: bool,
        action: UiAction,
    ) -> Self {
        Self {
            key: key.into(),
            title: title.into(),
            selected,
            enabled: true,
            action,
        }
    }
    pub(super) fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }
}

pub(super) fn canvas_segments(segments: Vec<Segment>) -> El {
    let mut group = row().gap(2.).role("radiogroup");
    for segment in segments {
        let Segment {
            key,
            title,
            selected,
            enabled,
            action,
        } = segment;
        group = group.child(
            el().key(key)
                .role("radio")
                .label(&title)
                .checked(selected)
                .focusable(enabled)
                .disabled(!enabled)
                .focus_ring(1.5, 0., canvas_muted())
                .h(28.)
                .px(8.)
                .center()
                .radius(4.)
                .fill(if selected { forest() } else { canvas_bg() })
                .hover(canvas_ink().alpha(0.06))
                .opacity(if enabled { 1. } else { 0.4 })
                .on_press_tx(move |s: &mut AppState, tx| {
                    if enabled {
                        s.dispatch(action.clone(), tx)
                    }
                })
                .child(strong(title, 11., canvas_ink())),
        );
    }
    group
}
