from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict, Unpack

import h5py
import imageio.v3 as iio
import numpy as np

from tomojax.geometry import Detector, Grid
from tomojax.io import ProjectionDataset, save_dataset


def tiny_detector(*, nu: int = 4, nv: int = 2) -> Detector:
    return Detector(nu=nu, nv=nv, du=1.0, dv=1.0, center=(0.0, 0.0))


def tiny_grid(*, nx: int = 4, ny: int = 4, nz: int = 2) -> Grid:
    return Grid(nx=nx, ny=ny, nz=nz, vx=1.0, vy=1.0, vz=1.0)


def asymmetric_scan():
    """Distinct central planes and off-center structure for pixel comparisons."""
    import tomojax as tj

    grid = tj.Grid(16, 16, 16, 1, 1, 1, vol_origin=(-7.5, -7.5, -7.5))
    geometry = tj.ParallelGeometry(grid, tj.Detector(24, 24, 1, 1), np.arange(40) * 4.5)
    return tj.Scan(np.random.default_rng(42).random((40, 24, 24)).astype("f"), geometry)


def difference_matrices(shape: tuple[int, int, int]) -> np.ndarray:
    """One dense forward-difference matrix per storage axis, with zero terminal rows."""
    indices = np.arange(np.prod(shape)).reshape(shape)
    matrices = np.zeros((3, indices.size, indices.size))
    for axis, matrix in enumerate(matrices):
        lines = np.moveaxis(indices, axis, 0)
        left, right = lines[:-1].ravel(), lines[1:].ravel()
        matrix[left, left] = -1
        matrix[left, right] = 1
    return matrices


def make_projection_dataset(
    *,
    projections: np.ndarray | None = None,
    angles: np.ndarray | None = None,
    detector: Detector | None = None,
    grid: Grid | None = None,
    geometry_type: str = "parallel",
    geometry_metadata: dict[str, object] | None = None,
) -> ProjectionDataset:
    if projections is None:
        projections = np.arange(2 * 2 * 4, dtype=np.float32).reshape(2, 2, 4)
    if angles is None:
        angles = np.asarray([0.0, 90.0], dtype=np.float32)
    return ProjectionDataset(
        projections=np.asarray(projections, dtype=np.float32),
        angles=np.asarray(angles, dtype=np.float32),
        detector=detector
        or tiny_detector(nu=int(projections.shape[2]), nv=int(projections.shape[1])),
        grid=grid or tiny_grid(nz=int(projections.shape[1])),
        geometry_type=geometry_type,
        geometry_metadata=dict(geometry_metadata or {}),
        sample_name="fixture",
    )


class DatasetOptions(TypedDict, total=False):
    projections: np.ndarray
    angles: np.ndarray
    detector: Detector
    grid: Grid
    geometry_type: str
    geometry_metadata: dict[str, object]


def write_projection_dataset(path: Path, **kwargs: Unpack[DatasetOptions]) -> ProjectionDataset:
    dataset = make_projection_dataset(**kwargs)
    save_dataset(path, dataset)
    return dataset


def write_rc6_dataset(path: Path, **kwargs: Unpack[DatasetOptions]) -> ProjectionDataset:
    """Build an rc6 fixture from its documented paths, independent of the current writer."""
    dataset = make_projection_dataset(**kwargs)
    with h5py.File(path, "w") as file:
        entry = file.create_group("entry")
        entry["definition"] = "NXtomo"
        assert dataset.grid is not None
        entry.attrs["grid_meta_json"] = json.dumps(dataset.grid.to_dict())
        geom = entry.create_group("geometry")
        geom.attrs["type"] = dataset.geometry_type
        geom.attrs["geometry_meta_json"] = json.dumps(dataset.geometry_metadata)
        detector = entry.create_group("instrument/detector")
        assert dataset.detector is not None
        detector.attrs["detector_meta_json"] = json.dumps(dataset.detector.to_dict())
        detector["x_pixel_size"] = dataset.detector.du
        detector["y_pixel_size"] = dataset.detector.dv
        detector["data"] = dataset.projections
        detector["image_key"] = np.zeros(len(dataset.angles), np.int32)
        entry["data/projections"] = detector["data"]
        entry["sample/name"] = dataset.sample_name
        entry["sample/transformations/rotation_angle"] = dataset.angles
        entry["sample/transformations/rotation_angle"].attrs["units"] = "degree"
    return dataset


def write_tiff_stack(path: Path, values: list[float], *, shape: tuple[int, int] = (2, 2)) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for index, value in enumerate(values, start=1):
        iio.imwrite(path / f"{index:04d}.tif", np.full(shape, value, dtype=np.float32))


def write_angle_csv(path: Path, values: list[float]) -> None:
    path.write_text("angle\n" + "\n".join(str(value) for value in values) + "\n", encoding="utf-8")


def write_raw_nxtomo(path: Path) -> None:
    frames = np.stack(
        [
            np.full((2, 2), 5.0, dtype=np.float32),
            np.full((2, 2), 11.0, dtype=np.float32),
            np.full((2, 2), 9.0, dtype=np.float32),
            np.full((2, 2), 1.0, dtype=np.float32),
        ],
        axis=0,
    )
    image_key = np.asarray([0, 1, 0, 2], dtype=np.int32)
    angles = np.asarray([0.0, 0.0, 90.0, 0.0], dtype=np.float32)
    with h5py.File(path, "w") as handle:
        entry = handle.create_group("entry")
        entry.attrs["definition"] = "NXtomo"
        geometry = entry.create_group("geometry")
        geometry.attrs["type"] = "parallel"
        instrument = entry.create_group("instrument")
        detector = instrument.create_group("detector")
        detector.create_dataset("data", data=frames)
        detector.create_dataset("image_key", data=image_key)
        detector.create_dataset("x_pixel_size", data=np.asarray(1.0, dtype=np.float32))
        detector.create_dataset("y_pixel_size", data=np.asarray(1.0, dtype=np.float32))
        for pitch in ("x_pixel_size", "y_pixel_size"):
            detector[pitch].attrs["units"] = "mm"
        sample = entry.create_group("sample")
        sample.create_dataset("name", data="fixture")
        transformations = sample.create_group("transformations")
        rotation_angle = transformations.create_dataset("rotation_angle", data=angles)
        rotation_angle.attrs["units"] = "degree"


def eager_correction(frames, steps, *, batch=None, binning=1):
    """Reference correction using the array API on the same acquisition."""
    from tomojax.corrections import Rings, correct_frames

    bound = tuple(
        Rings(frames.geometry, views=s.views) if isinstance(s, Rings) and s.geometry is None else s
        for s in steps
    )
    return correct_frames(
        frames.counts,
        flats=frames.flats,
        darks=frames.darks,
        flat_positions=frames.flat_positions,
        view_positions=frames.view_positions,
        white_level=frames.white_level,
        epsilon=1e-6,
        steps=bound,
        views_per_batch=batch,
        binning=binning,
    )
