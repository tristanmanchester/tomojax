//! Storage metadata and scalar hyperslabs served by the TomoJAX worker.
#[cfg(unix)]
mod file_rows;
pub mod metadata;
pub mod npy;
pub mod pixels;
