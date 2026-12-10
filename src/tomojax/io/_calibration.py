"""Geometry-independent lazy flat and dark image loading."""

from dataclasses import replace
from pathlib import Path

import h5py

from tomojax._data import FrameStack
from tomojax.core.input_files import input_path

from ._hdf5_acquisition import hdf5_calibration
from ._tiff import TiffFrames, read_tiff_frames
from ._zeiss import read_zeiss_images
from .dataset_paths import HDF5_SUFFIXES


def read_calibration_frames(
    path: str | Path, *, like: object = None, image_key: int | None = None
) -> FrameStack:
    """Read a lazy calibration stack from HDF5, TIFF or Zeiss Xradia images.

    A dedicated detector stack supplies every frame. An HDF5 scan supplies the
    requested calibration from its frame labels or separate calibration datasets.

    Parameters
    ----------
    path : str or pathlib.Path
        HDF5 stack, TIFF file or folder, or Zeiss image container. Zeiss content
        is recognized independently of the filename.
    like : frame stack or None, optional
        Sample frames whose vendor TIFF panel orientation (Nikon, SkyScan) a
        TIFF calibration stack takes too.
    image_key : int or None, optional
        The requested HDF5 calibration (1 for flats, 2 for darks). None reads the
        whole stack.

    Returns
    -------
    FrameStack
        Lazy images in (frame, row, column) order, with their stored dtype.

    Raises
    ------
    ValueError
        If the donor scan lacks the requested calibration, or image dimensions,
        type or format are unsupported.
    OSError
        If the input cannot be read.
    """
    file = input_path(Path(path), container=True)
    zeiss = read_zeiss_images(file)
    if zeiss is not None:
        return zeiss
    if file.suffix.lower() in HDF5_SUFFIXES or (file.is_file() and h5py.is_hdf5(file)):
        return hdf5_calibration(file, image_key)
    frames = read_tiff_frames(file, lazy=True)
    if isinstance(like, TiffFrames):
        frames = replace(frames, flip_rows=like.flip_rows, flip_cols=like.flip_cols)
    return frames
