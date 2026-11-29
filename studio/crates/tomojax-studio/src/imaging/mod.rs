//! Asynchronous scalar data access and bounded caching, independent of numerical jobs.
mod data;
mod reader;
mod service;

pub use data::{
    AxisScale, ColorMap, DisplaySettings, PlaneData, Statistics, TableData, VolumeData, image_rect,
    residual_color,
};
pub use reader::plane as read_preview_plane;
pub(crate) use reader::table as read_pose_table;
pub use service::{Imaging, ImagingStatus, LatencySample};

#[cfg(test)]
mod tests;
