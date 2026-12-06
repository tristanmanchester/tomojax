"""CWI FleX-ray acquisitions distributed with per-view cone vectors."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re

import numpy as np

from tomojax._data.geometry_meta import describe
from tomojax.core.input_files import input_path
from tomojax.geometry import Grid

from ._acquisition import RawAcquisition
from ._datasets import ProjectionDataset
from ._tiff import TiffFrames

_GEOMETRIES = ("scan_geom_corrected.geom", "scan_geom_original.geom")


def geometry_files(path: Path) -> list[Path]:
    """Resolve an explicit table, one orbit, or the numbered orbits of an acquisition."""
    if not path.is_dir():
        return [path] if path.name in _GEOMETRIES else []
    for name in _GEOMETRIES:
        if (path / name).is_file():
            return [path / name]
    parent = path / "Projections" if (path / "Projections").is_dir() else path
    orbits = sorted(
        (
            (int(p.name[5:]), p)
            for p in parent.glob("tubeV[0-9]*")
            if p.name[5:].isdigit() and p.is_dir()
        ),
    )
    files = [next((p / n for n in _GEOMETRIES if (p / n).is_file()), None) for _, p in orbits]
    if not any(files):
        return []
    selected = []
    for (_, folder), file in zip(orbits, files, strict=True):
        if file is None:
            raise ValueError(f"{folder} has no FleX-ray geometry table")
        selected.append(file)
    return selected


def read_flexray(path: Path) -> RawAcquisition | None:
    files = geometry_files(path)
    if not files:
        return None
    from tomojax._data.cone_vectors import geometry_from_vectors

    samples, flats, darks, tables = [], [], [], []
    repeated_endpoints = 0
    for file in files:
        folder = file.parent
        vectors = np.loadtxt(input_path(file), ndmin=2)
        if vectors.shape[1] != 12 or len(vectors) < 2 or not np.isfinite(vectors).all():
            raise ValueError(
                f"{file} needs 12 finite source, detector and pixel-vector coordinates per view"
            )
        images = sorted(folder.glob("scan_*.tif"))
        expected = [folder / f"scan_{index:06d}.tif" for index in range(len(vectors))]
        if images != expected:
            missing = sorted(set(expected) - set(images))
            unmatched = missing or sorted(set(images) - set(expected))
            raise ValueError(
                f"{file.name} has {len(vectors)} geometry rows, one per scan_NNNNNN.tif, but "
                f"{folder} {'lacks' if missing else 'also holds'} {unmatched[0].name}"
                + (f" and {len(unmatched) - 1} more" if len(unmatched) > 1 else "")
            )
        # TIFF numbers run opposite to the vector rows. A closing exposure
        # repeats the first ray bundle to within the precision of the motors.
        closed = np.max(abs(vectors[0] - vectors[-1])) < 0.001 * np.linalg.norm(vectors[0, 6:9])
        repeated_endpoints += int(closed)
        tables.append(vectors[:-1] if closed else vectors)
        samples.append(images[:0:-1] if closed else images[::-1])
        for prefix, groups in (("io", flats), ("di", darks)):
            fields = sorted(
                f
                for f in folder.glob(f"{prefix}*.tif")
                if re.fullmatch(rf"{prefix}\d+\.tif", f.name)
            )
            groups.append(fields)

    def stack(parts: list[list[Path]]) -> TiffFrames:
        tiffs = TiffFrames.from_files(
            [f for group in parts for f in group], transpose=True, flip_rows=True
        )
        sizes = [len(group) for group in parts]
        if len(tiffs) != sum(sizes):
            raise ValueError("FleX-ray needs one detector image per TIFF")
        groups = np.repeat(np.arange(len(parts)), sizes) if len(parts) > 1 else None
        return replace(tiffs, groups=groups)

    counts = stack(samples)
    lengths = tuple(map(len, tables))
    grid = Grid(501, 501, 501, 0.1, 0.1, 0.1)
    geometry, reverse = geometry_from_vectors(
        np.concatenate(tables), (counts.rows, counts.cols), grid, trajectories=lengths
    )
    kind, meta, poses, _ = describe(geometry)
    record = ProjectionDataset(
        projections=np.broadcast_to(np.zeros((), counts.dtype), counts.shape),
        angles=np.asarray(geometry.angles),
        geometry_type=kind,
        grid=grid,
        detector=geometry.detector,
        align_params=None if poses is None else poses[0],
        align_gauge=None if poses is None else {"pose_translation_frame": poses[1]},
        geometry_metadata={
            **meta,
            "length_unit": "mm",
            "detector_center_status": "recorded",
            "acquisition": {
                "geometry_status": "recorded",
                "geometry_files": [str(f) for f in files],
                "repeated_endpoints": repeated_endpoints,
                "grid_source": "published reference grid (not recorded in the vector files)",
                "angles_path": ", ".join(str(f) for f in files),
            },
        },
        source_path=str(path),
        source_format="flexray",
        sample_name=path.name if path.is_dir() else path.parent.name,
    )
    return RawAcquisition(
        record,
        replace(counts, flip_rows=not reverse),
        flats=replace(stack(flats), flip_rows=not reverse) if any(flats) else None,
        darks=replace(stack(darks), flip_rows=not reverse) if any(darks) else None,
        view_positions=np.concatenate([np.arange(n) + 0.5 for n in lengths]),
    )
