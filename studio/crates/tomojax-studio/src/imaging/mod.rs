//! Asynchronous scalar data access and bounded caching, independent of numerical jobs.
/// Longest edge of the first 3D view, before the pane asks for its displayed size.
pub const INITIAL_VOLUME_EDGE: usize = 80;

mod data;
mod reader;
mod service;

pub use data::{
    AxisScale, ColorMap, DisplaySettings, PlaneData, Statistics, TableData, VolumeData, image_rect,
};
pub use reader::plane as read_preview_plane;
pub(crate) use reader::table as read_pose_table;
pub use service::{Imaging, ImagingStatus, LatencySample, PlanePriority};

#[cfg(test)]
mod tests;
