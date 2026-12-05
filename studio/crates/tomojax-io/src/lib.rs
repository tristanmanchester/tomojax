//! Storage metadata and scalar hyperslabs served by the TomoJAX worker.
#[cfg(unix)]
mod file_rows;
pub mod metadata;
pub mod npy;
pub mod pixels;

/// Open an HDF5 file to read it, without taking HDF5's lock on it. Acquisition files are
/// read while a detector may still be writing them, and a lock can also outlive its owner:
/// a process that started while the file was open for writing inherits the descriptor
/// that holds it. A read takes nothing that needs the lock, so it does not ask for one.
/// Files an external link reaches are opened with the same settings.
pub fn open_to_read(path: impl AsRef<std::path::Path>) -> hdf5::Result<hdf5::File> {
    hdf5::File::with_options()
        .with_fapl(|access| access.file_locking(false))
        .open(path)
}
