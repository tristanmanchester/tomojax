//! Scalar GPU image display and physically registered volume ray casting in Rune slots.
mod compositor;
mod gpu;
mod ray;
mod timer;
mod transfer;
pub use transfer::{OPACITY_POSITIONS, opacity_at};

use crate::imaging::{ColorMap, DisplaySettings, PlaneData, VolumeData};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// The display's refresh rate in millihertz, as the window last reported it; zero while unknown.
static REFRESH_MHZ: AtomicU32 = AtomicU32::new(0);
/// The last 3D picture drawn: its framebuffer's width and height, and whether it was moving.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Notes the refresh rate of the display the window is on, which paces its frames.
pub fn set_refresh(hz: Option<f64>) {
    let mhz = hz
        .filter(|hz| hz.is_finite() && *hz > 0.)
        .map_or(0, |hz| (hz * 1e3) as u32);
    REFRESH_MHZ.store(mhz, Ordering::Relaxed);
}

/// Milliseconds between the display's refreshes, 60 Hz while unknown.
fn refresh_period_ms() -> f32 {
    match REFRESH_MHZ.load(Ordering::Relaxed) {
        0 => 1000. / 60.,
        mhz => 1e6 / mhz as f32,
    }
}

fn note_drawn((width, height): (u32, u32), moving: bool) {
    let packed = (u64::from(width) << 33) | (u64::from(height) << 1) | u64::from(moving);
    DRAWN.store(packed, Ordering::Relaxed);
}

/// The size of the last 3D picture drawn and whether it was moving, once one has been.
pub fn drawn_picture() -> Option<((u32, u32), bool)> {
    let packed = DRAWN.load(Ordering::Relaxed);
    (packed != 0).then(|| {
        let size = ((packed >> 33) as u32, ((packed >> 1) & 0xffff_ffff) as u32);
        (size, packed & 1 == 1)
    })
}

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
    pub opacity_curve: Option<[f32; 3]>,
    pub brightest: bool,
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
            opacity_curve: None,
            brightest: false,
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
