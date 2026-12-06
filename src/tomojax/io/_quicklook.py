"""Quicklook image writers for projection datasets."""

from __future__ import annotations

from pathlib import Path

import h5py

from tomojax._data import NXTOMO_FRAME_PATHS
from tomojax._typed_arrays import numpy_float32_array, write_image
from tomojax.core.input_files import reading
from tomojax.recon.quicklook import scale_to_uint8

type PathLike = str | Path


def save_projection_quicklook(input_path: PathLike, output_path: PathLike) -> Path:
    """Save a percentile-scaled central projection PNG.

    Parameters
    ----------
    input_path : str or pathlib.Path
        HDF5 projection dataset.
    output_path : str or pathlib.Path
        PNG output path; parent directories are created.

    Returns
    -------
    pathlib.Path
        Written preview path.

    Raises
    ------
    KeyError
        If projection data cannot be found.
    ValueError
        If projections are not a three-dimensional stack.
    OSError
        If input or output cannot be accessed.
    """
    in_path = Path(input_path)
    out_path = Path(output_path)
    with reading(in_path):
        with h5py.File(in_path, "r") as file:
            found = (file.get(path) for path in NXTOMO_FRAME_PATHS)
            dataset = next((d for d in found if isinstance(d, h5py.Dataset)), None)
            if dataset is None:
                raise KeyError("Could not find projections dataset under /entry")
            if dataset.ndim != 3:
                raise ValueError(
                    f"projection dataset must be 3D (n_views, nv, nu), got {dataset.shape}"
                )
            central = numpy_float32_array(dataset[int(dataset.shape[0]) // 2])
        write_image(out_path, scale_to_uint8(central))
    return out_path


__all__ = ["save_projection_quicklook"]
