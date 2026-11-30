//! Before/after previews share the registered curtain used to compare volumes.
use super::*;

impl AppState {
    pub(crate) fn preview_curtain(&self) -> bool {
        use crate::previews::PreviewKind;
        use studio_core::recipe::Step;
        matches!(
            (
                self.current_step(),
                self.preview_context.active,
                self.ui.main_view
            ),
            (
                Some(Step::Correct),
                Some(PreviewKind::Corrections),
                PlaneKind::Axial | PlaneKind::Projection | PlaneKind::Sinogram
            ) | (
                Some(Step::Align),
                Some(PreviewKind::Align),
                PlaneKind::Axial | PlaneKind::Coronal | PlaneKind::Sagittal
            )
        )
    }

    pub(crate) fn split_right(&self) -> u32 {
        if self.preview_curtain() {
            self.ui.main_view.mark()
        } else {
            7
        }
    }

    pub(super) fn request_before(&mut self) {
        self.imaging.clear(7);
        let Some(array) = self
            .preview_context
            .shown
            .arrays()
            .and_then(|arrays| arrays.get("before"))
            .filter(|array| {
                self.current_step() != Some(studio_core::recipe::Step::Correct)
                    || (array.shape.len() == 2) == (self.ui.main_view == PlaneKind::Axial)
            })
        else {
            self.imaging.clear(6);
            return;
        };
        let (axis, index) = match self.ui.main_view {
            PlaneKind::Projection => (0, self.ui.display.projection_index),
            PlaneKind::Sinogram => (1, self.ui.display.sinogram_row),
            _ => (0, 0),
        };
        let index = if self.correction_cursor(self.ui.main_view).is_some() {
            0
        } else {
            index
        };
        if let Err(error) = self.view_plane(
            6,
            self.resolved(array),
            axis,
            index,
            self.pane_edges[self.ui.main_view.mark() as usize],
        ) {
            self.model.error = Some(error);
        }
    }

    pub(super) fn refresh_split(&mut self) {
        let preview = self.preview_curtain();
        let fraction = self.ui.compare_split;
        if (preview
            || (self.ui.workspace == Workspace::Compare
                && self.ui.compare_mode == CompareMode::Split))
            && let (Some(left), Some(right)) = (
                self.imaging.plane(6),
                self.imaging.plane(self.split_right()),
            )
        {
            let left_window = self.compare_window(6).unwrap_or(left.statistics.window);
            let right_window = if preview {
                self.current_window().unwrap_or(right.statistics.window)
            } else {
                self.compare_window(7).unwrap_or(right.statistics.window)
            };
            let windows = if self.current_step() == Some(studio_core::recipe::Step::Correct)
                && self.ui.main_view == PlaneKind::Axial
            {
                [right_window; 2]
            } else {
                [left_window, right_window]
            };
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
