//! What the panes draw with: display windows, colour maps and the 3D camera.
use super::*;
use crate::imaging::{ColorMap, DisplaySettings};
use crate::volume::VolumeSettings;

impl AppState {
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
}
