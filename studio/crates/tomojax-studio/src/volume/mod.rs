//! Scalar GPU image display and physically registered volume ray casting in Rune slots.
mod compositor;
mod gpu;
mod ray;
mod timer;

use crate::imaging::{ColorMap, DisplaySettings, PlaneData, VolumeData};
use std::sync::Arc;

pub use compositor::ScientificCompositor;

/// The 3D camera's zoom range; the view's controls keep to it.
pub const ZOOM: [f32; 2] = [0.25, 5.];

/// Degrees the volume turns for a drag across the shorter side of its view: half a turn, so
/// a small pane and a full-screen view turn the volume alike for the same hand movement.
const TURN_PER_VIEW: f32 = 180.;

/// The camera's yaw and pitch after the pointer travelled `travel` points (right and down
/// positive) across a view of `view` points. The volume follows the pointer, as in ParaView,
/// 3D Slicer, napari and three.js: dragging right carries its near side to the right, and
/// dragging down carries its near side down, tipping the top towards the viewer.
pub fn orbit(angles: [f32; 2], travel: [f32; 2], view: [f32; 2]) -> [f32; 2] {
    let degrees = TURN_PER_VIEW / view[0].min(view[1]).max(1.);
    [
        (angles[0] - travel[0] * degrees).rem_euclid(360.),
        (angles[1] + travel[1] * degrees).clamp(-89., 89.),
    ]
}

/// Where a physical point, measured from the volume's centre in x,y,z and in the units of
/// `extent`, appears in a view of `size` points: `[x, y]` from the view's top-left, `None`
/// behind the camera.
pub fn screen_position(
    settings: &VolumeSettings,
    extent: [f32; 3],
    size: [f32; 2],
    point: [f32; 3],
) -> Option<[f32; 2]> {
    let pose = ray::Pose::new(extent, settings, size);
    let scale = 2. / extent.into_iter().fold(0f32, f32::max);
    pose.project(glam::Vec3::from_array(point) * scale)
        .map(|[x, y]| [x * size[0], y * size[1]])
}

#[derive(Clone, Debug, PartialEq)]
pub struct TransferPoint {
    /// Position within the selected scalar window, from zero to one.
    pub position: f32,
    pub color: [f32; 3],
    pub opacity: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VolumeSettings {
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
    /// The view's offset as fractions of its width and height, right and down positive.
    pub pan: [f32; 2],
    pub window: Option<[f32; 2]>,
    pub colormap: ColorMap,
    /// Reverses the color ramp; opacity still follows the values, so dense
    /// material stays visible.
    pub invert: bool,
    pub threshold: f32,
    pub opacity: f32,
    /// An empty list selects the colormap/threshold ramp; sorted points define a custom LUT.
    pub transfer: Vec<TransferPoint>,
    pub lighting: bool,
    pub ambient: f32,
    pub diffuse: f32,
    pub specular: f32,
    /// Axis-aligned clipping fractions in physical x,y,z order.
    pub clip_min: [f32; 3],
    pub clip_max: [f32; 3],
    /// While the pointer moves the view, the framebuffer may drop below the pane's pixels to
    /// what the measured GPU time allows; ray steps stay the same, so only sharpness changes.
    pub interacting: bool,
}

impl Default for VolumeSettings {
    fn default() -> Self {
        Self {
            yaw: 35.,
            pitch: 22.,
            zoom: 1.,
            pan: [0.; 2],
            window: None,
            colormap: ColorMap::Bone,
            invert: false,
            threshold: 0.08,
            opacity: 1.,
            transfer: vec![],
            lighting: true,
            ambient: 0.3,
            diffuse: 0.65,
            specular: 0.2,
            clip_min: [0.; 3],
            clip_max: [1.; 3],
            interacting: false,
        }
    }
}

#[derive(Clone)]
pub enum RenderItem {
    Plane {
        mark: u32,
        data: Arc<PlaneData>,
        display: DisplaySettings,
    },
    Volume {
        mark: u32,
        data: Arc<VolumeData>,
        settings: VolumeSettings,
    },
}

#[cfg(test)]
mod tests;
