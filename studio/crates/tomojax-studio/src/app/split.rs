//! Compare's Split: two registered images behind one curtain.
use super::*;

impl AppState {
    pub(super) fn refresh_split(&mut self) {
        let fraction = self.ui.compare_split;
        if self.ui.workspace == Workspace::Compare
            && self.ui.compare_mode == CompareMode::Split
            && let (Some(left), Some(right)) = (self.imaging.plane(6), self.imaging.plane(7))
        {
            let windows = [
                self.compare_window(6).unwrap_or(left.statistics.window),
                self.compare_window(7).unwrap_or(right.statistics.window),
            ];
            let key = (
                [left.content_id(), right.content_id()],
                fraction.to_bits(),
                windows.as_flattened().iter().map(|v| v.to_bits()).collect(),
            );
            if self.split.as_ref().is_none_or(|(old, _)| *old != key) {
                self.split = left
                    .split(right, fraction, windows)
                    .map(|plane| (key, std::sync::Arc::new(plane)));
            }
        } else {
            self.split = None;
        }
    }
}
