//! What the panes draw with: display windows, colour maps and the 3D camera.
use super::*;
use crate::imaging::{ColorMap, DisplaySettings};
use crate::volume::VolumeSettings;

impl AppState {
    /// The plane the main pane shows: Compare's plane in Compare.
    pub(super) fn shown_view(&self) -> PlaneKind {
        if self.ui.workspace == Workspace::Compare {
            self.ui.compare_plane
        } else {
            self.ui.main_view
        }
    }

    pub(crate) fn display_settings(&self) -> DisplaySettings {
        DisplaySettings {
            window: self.window.applied(),
            colormap: match self.ui.display.colormap.as_str() {
                "viridis" => ColorMap::Viridis,
                "magma" => ColorMap::Magma,
                "bone" => ColorMap::Bone,
                _ => ColorMap::Gray,
            },
            invert: self.ui.display.invert,
            zoom: self.ui.display.zoom,
            pan: self.ui.display.pan,
        }
    }

    /// The 3D view's camera and rendering settings.
    pub(crate) fn volume_settings(&self, display: &DisplaySettings) -> VolumeSettings {
        VolumeSettings {
            yaw: self.ui.display.azimuth,
            pitch: self.ui.display.elevation,
            zoom: self.ui.display.zoom,
            pan: self.ui.display.pan,
            window: display.window,
            colormap: display.colormap,
            invert: display.invert,
            opacity: self.ui.display.density,
            threshold: self.ui.display.threshold,
            lighting: self.ui.display.lighting > 0.,
            diffuse: self.ui.display.lighting,
            clip_max: self.ui.display.clip,
            interacting: self.last_interaction.elapsed() < Duration::from_millis(160),
            ..Default::default()
        }
    }

    /// Turns the 3D view for pointer travel across a view of `view` points.
    pub(super) fn orbit(&mut self, travel: [f32; 2], view: [f32; 2]) {
        let display = &mut self.ui.display;
        [display.azimuth, display.elevation] =
            crate::volume::orbit([display.azimuth, display.elevation], travel, view);
        self.last_interaction = Instant::now();
    }

    /// Zooms by `factor` about the point at `at`, in fractions of the pane: what is under that
    /// point stays there, so zooming with the pointer over a feature closes in on it. The
    /// content's centre is drawn at the pane's centre plus `pan`, in pane fractions.
    pub(super) fn zoom(&mut self, factor: f32, at: [f32; 2]) {
        if !(factor.is_finite() && factor > 0.) {
            return;
        }
        let before = self.shown_zoom();
        // Zoom from what is on screen, so the 3D readout never runs past what the camera shows.
        self.ui.display.zoom = (before * factor).clamp(0.1, 20.);
        self.ui.display.zoom = self.shown_zoom();
        let ratio = self.ui.display.zoom / before;
        for (pan, at) in self.ui.display.pan.iter_mut().zip(at) {
            let offset = at - 0.5;
            if offset.is_finite() {
                *pan = offset - (offset - *pan) * ratio;
            }
        }
        self.keep_image_in_view();
        self.last_interaction = Instant::now();
    }

    /// However the view got here, the image stays in it (`ui::keep_in_view`).
    pub(super) fn keep_image_in_view(&mut self) {
        self.ui.display.pan = crate::ui::keep_in_view(self.ui.display.pan, self.ui.display.zoom);
    }
}
