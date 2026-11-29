//! What the panes draw with: display windows, colour maps and the 3D camera.
use super::*;
use crate::imaging::{ColorMap, DisplaySettings};
use crate::volume::VolumeSettings;

impl AppState {
    /// The zoom in effect on screen: the 3D camera keeps to its own range.
    pub(crate) fn shown_zoom(&self) -> f32 {
        let zoom = self.ui.display.zoom;
        if self.ui.main_view == PlaneKind::Volume && self.ui.workspace != Workspace::Compare {
            zoom.clamp(crate::volume::ZOOM[0], crate::volume::ZOOM[1])
        } else {
            zoom
        }
    }

    /// Leaves the active image's zoom and pan with it and takes up `id`'s: each image keeps
    /// its own, and one not looked at yet opens fitted.
    pub(super) fn switch_zoom_and_pan(&mut self, id: &str) {
        if let Some(left) = self.model.active_asset.clone() {
            let display = &self.ui.display;
            self.views.insert(left, (display.zoom, display.pan));
        }
        (self.ui.display.zoom, self.ui.display.pan) =
            self.views.remove(id).unwrap_or((1., [0.; 2]));
    }

    /// The zoom and pan of each image still in the project, to save with it.
    pub(super) fn kept_views(&self) -> BTreeMap<String, (f32, [f32; 2])> {
        let document = self.project.as_ref().map(|p| &p.document);
        self.views
            .iter()
            .filter(|(id, _)| document.is_some_and(|d| d.asset(id).is_some()))
            .map(|(id, view)| (id.clone(), *view))
            .collect()
    }

    /// The plane the main pane shows: Compare's plane in Compare.
    pub(crate) fn shown_view(&self) -> PlaneKind {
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
        let bounds = self.ui.display.only_box.then(|| self.slice_box()).flatten();
        let (clip_min, clip_max) = bounds.unwrap_or(([0.; 3], [1.; 3]));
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
            clip_min,
            clip_max,
            brightest: self.ui.display.brightest,
            opacity_curve: self.ui.display.opacity_curve,
            interacting: self.last_interaction.elapsed() < Duration::from_millis(160),
            ..Default::default()
        }
    }

    /// The most recently drawn slice region extends through the volume on its third axis.
    pub(crate) fn slice_box(&self) -> Option<([f32; 3], [f32; 3])> {
        let region = self.model.measurements.iter().rev().find(|m| {
            m.tool == InspectTool::Region && self.model.active_asset.as_ref() == Some(&m.asset)
        })?;
        let plane = self.model.planes.get(&region.plane)?;
        let [a, b] = region.points;
        let mut low = [0.; 3];
        let mut high = [1.; 3];
        for (uv, index) in [1, 0].into_iter().enumerate() {
            let axis = ["x", "y", "z"]
                .iter()
                .position(|&name| plane.axes[index] == name)?;
            let physical = |v| if plane.reversed[index] { 1. - v } else { v };
            let (a, b) = (physical(a[uv]), physical(b[uv]));
            low[axis] = a.min(b);
            high[axis] = a.max(b);
        }
        Some((low, high))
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
