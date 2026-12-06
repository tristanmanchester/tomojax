//! How Studio describes project items in words: what they hold, their format and what is
//! happening to them.
use super::*;
use crate::project::{Job, JobStatus};

/// What an item holds, as people would say it.
pub(super) fn content(a: &Asset) -> &'static str {
    if a.kind == "image_stack" {
        "Images · needs one answer"
    } else if a.kind == "feature" {
        "Mask"
    } else if a.volume().is_some() {
        "Volume"
    } else if a.kind == "frames" {
        "Raw projections"
    } else if a.simulated {
        "Simulated projections"
    } else if a.projections().is_some() || a.kind == "scan" {
        "Projections"
    } else {
        "Result"
    }
}

/// The latest job on an item, while it is queued, running or needs attention. A live job
/// not yet confirmed since the project opened has no state to show until it is.
pub(super) fn activity(
    jobs: &[Job],
    id: &str,
    unconfirmed: impl Fn(&Job) -> bool,
) -> Option<ItemActivity> {
    jobs.iter()
        .filter(|job| job.inputs.iter().any(|i| i.asset == id))
        .max_by_key(|job| job.submitted)
        .filter(|job| !matches!(job.status, JobStatus::Completed | JobStatus::Canceled))
        .filter(|job| !unconfirmed(job))
        .map(|job| ItemActivity {
            status: job.status,
            progress: job.progress,
            reading: matches!(job.operation.as_str(), "inspect" | "open"),
        })
}

/// The format a project item was read from, named as people know it.
pub(super) fn file_format(path: &str, folder: bool) -> &'static str {
    let ext = path
        .rsplit_once('.')
        .map(|(_, ext)| ext.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "nxs" | "nx" => "NeXus",
        "h5" | "hdf" | "hdf5" => "HDF5",
        "tif" | "tiff" => "TIFF stack",
        _ if folder => "Image folder",
        "npy" => "NumPy",
        "xtekct" | "xtekvolume" => "Nikon",
        "txrm" | "txm" => "Zeiss",
        "log" => "SkyScan",
        "edf" => "ESRF EDF",
        "mat" => "MATLAB",
        _ => "",
    }
}

impl AppState {}
