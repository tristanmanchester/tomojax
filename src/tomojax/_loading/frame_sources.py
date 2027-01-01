"""Construct lazy detector frames from saved scans, recognized acquisitions or TIFF stacks."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from tomojax._loading.geometry import frame_geometry
from tomojax.errors import InvalidParameter

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from os import PathLike
    from pathlib import Path
    from typing import TypedDict

    from tomojax._loading.geometry import DeclaredGeometry
    from tomojax._loading.loader import Frames
    from tomojax._scan.model import Scan
    from tomojax._typed_arrays import FrameReader
    from tomojax.geometry import Detector, Grid, ScanGeometry
    from tomojax.io.projection_layout import ProjectionPixels

    class FrameOverrides(TypedDict, total=False):
        detector: Detector | None
        pixel_size: float | tuple[float, float] | None
        grid: Grid | None
        geometry: ScanGeometry | None
        declared: DeclaredGeometry | None

    class InputOptions(FrameOverrides, total=False):
        flats: np.ndarray | float | str | PathLike[str] | None
        darks: np.ndarray | float | str | PathLike[str] | None
        exposure_times: np.ndarray | float | None
        flat_exposure_times: np.ndarray | float | None
        data_path: str | None
        image_key_path: str | None
        angles_path: str | None
        angles: Sequence[float] | np.ndarray | None
        apply_poses: bool


def line_integral_frames(scan: Scan, stack: ProjectionPixels) -> Frames:
    """Pair lazy sample storage with the saved scan's geometry and acquisition positions."""
    from tomojax._loading.loader import Frames

    return Frames(
        stack,
        scan.geometry,
        name=scan.name,
        source=scan.source,
        input_files=scan.input_files,
        view_positions=scan.view_positions,
        corrections=scan.corrections,
    )


def tiff_frames(
    file: Path,
    *,
    angles: Sequence[float] | np.ndarray | None,
    detector: Detector | None = None,
    pixel_size: float | tuple[float, float] | None = None,
    grid: Grid | None = None,
    geometry: ScanGeometry | None = None,
    declared: DeclaredGeometry | None = None,
) -> Frames:
    from tomojax._loading.loader import Frames
    from tomojax.io import ProjectionDataset
    from tomojax.io.api import read_tiff_frames

    if geometry is not None and angles is None:
        angles = np.asarray(geometry.angles)
    if angles is None:
        raise InvalidParameter(
            "angles", f"{file} is a TIFF stack, which holds no angles: pass angles=... (degrees)"
        )
    counts = read_tiff_frames(file, lazy=True)
    views, rows, cols = counts.shape
    angles = np.asarray(angles, np.float32)
    if angles.shape != (views,):
        raise ValueError(f"{file} has {views} frames but {angles.size} angles")
    record = ProjectionDataset(
        projections=np.broadcast_to(np.float32(0), counts.shape),
        angles=angles,
        source_path=str(file),
        source_format="tiff_stack",
    )
    record, resolved = frame_geometry(
        record,
        detector=detector,
        pixel_size=pixel_size,
        grid=grid,
        geometry=geometry,
        declared=declared,
    )
    return Frames(counts, resolved, source=record)


def selected_frames(frames: Frames, kept: np.ndarray, counts: FrameReader | np.ndarray) -> Frames:
    """Attach selected sample storage while preserving calibration coordinates."""
    from tomojax._data import views_of
    from tomojax._scan.history import cut

    at = np.arange(frames.views) + 0.5 if frames.view_positions is None else frames.view_positions
    return replace(
        frames,
        counts=counts,
        geometry=views_of(frames.geometry, kept),
        view_positions=np.asarray(at, np.float64)[kept],
        exposure_times=(
            None
            if frames.exposure_times is None
            else np.broadcast_to(frames.exposure_times, (frames.views,))[kept]
        ),
        corrections=(*frames.corrections, cut("selected", views=kept.tolist())),
    )


def acquisition_parts(frames: Frames) -> Iterator[tuple[np.ndarray | None, Frames]]:
    """Match each selection of sample frames to its own flat and dark fields."""
    from tomojax._data import FrameStack

    counts = frames.counts
    if not isinstance(counts, FrameStack) or counts.groups is None:
        yield None, frames
        return
    groups = counts.groups[counts.frames]
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        part = selected_frames(frames, indices, counts.frames_at(indices))
        fields = {}
        for name in ("flats", "darks"):
            stack = getattr(frames, name)
            if isinstance(stack, FrameStack) and stack.groups is not None:
                kept = np.flatnonzero(stack.groups[stack.frames] == group)
                fields[name] = stack.frames_at(kept)
                if name == "flats":
                    if frames.flat_positions is not None:
                        fields["flat_positions"] = frames.flat_positions[kept]
                    if frames.flat_exposure_times is not None:
                        fields["flat_exposure_times"] = np.broadcast_to(
                            frames.flat_exposure_times, (len(stack),)
                        )[kept]
        yield indices, replace(part, **fields)
