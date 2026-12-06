//! Studio's projects, worker protocol and job state, independent of the window, GPU and HDF5.
#![deny(
    clippy::dbg_macro,
    clippy::expect_used,
    clippy::todo,
    clippy::unused_self,
    clippy::unwrap_used
)]
pub mod agents;
pub mod connection;
pub mod engine;
pub mod opened;
pub mod operations;
pub mod pixels;
pub mod progress;
pub mod project;
pub mod protocol;
pub mod recipe;
pub mod sync;
pub mod transfer;
pub mod worker_path;

/// `text` with its first letter in upper case, as a label or a sentence starts:
/// "the middle" reads "The middle".
pub fn capitalized(text: &str) -> String {
    let mut chars = text.chars();
    chars
        .next()
        .map(|first| first.to_uppercase().chain(chars).collect())
        .unwrap_or_default()
}

/// Replace the file at `path` with `bytes` whole: written beside it under its name, synced,
/// then moved into place, so a crash leaves either the old file or the new one.
pub fn write_atomically(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let parent = path
        .parent()
        .ok_or_else(|| std::io::Error::other(format!("{} has no parent folder", path.display())))?;
    // Named after the file it replaces, so folder fingerprints can skip it.
    let mut temp = tempfile::Builder::new()
        .prefix(path.file_name().unwrap_or_default())
        .tempfile_in(parent)?;
    temp.write_all(bytes)?;
    temp.as_file().sync_all()?;
    temp.persist(path).map_err(|e| e.error)?;
    #[cfg(unix)]
    std::fs::File::open(parent)?.sync_all()?;
    Ok(())
}

/// Python package version paired with these native binaries.
pub const TOMOJAX_VERSION: &str = env!("TOMOJAX_VERSION");
pub use tomojax_jobs::resources;

pub mod series;
