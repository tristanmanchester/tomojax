"""Estimate the smooth exterior attenuation on the exposures used for joint alignment."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import distance_transform_edt, grey_opening

from tomojax import progress
from tomojax.core import checkpoint
from tomojax.core.multires import LinearAxis
from tomojax.recon.cgls import CGLSConfig
from tomojax.recon.exterior import outside_data, sampling_columns

if TYPE_CHECKING:
    from tomojax.geometry import Grid, ScanGeometry

    from ._fit import FitSchedule
    from ._neighbor import NeighborMotion
    from ._sampling import Binned


type SampleGeometry = Callable[[np.ndarray, int, tuple[int, int]], ScanGeometry]


def _edge_field(sample: np.ndarray, mass: np.ndarray | None) -> None:
    """Remove narrow positive column shadows from the estimate of extended material.

    The faint end of each column estimates its row-common part. An opening
    estimates the broad envelope under that profile. A square-root window
    grows with the number of columns while its share of the field tends to
    zero. The fine pose fit still receives every observed column.
    """
    for index, frame in enumerate(sample):
        if mass is not None:
            missing = mass[index] == 0
            if np.any(missing):
                nearest = distance_transform_edt(
                    missing, return_distances=False, return_indices=True
                )
                frame[missing] = frame[tuple(nearest[:, missing])]
        floor = np.quantile(frame, 0.05, axis=0)
        envelope = grey_opening(floor, size=2 * math.isqrt(len(floor)) + 1, mode="nearest")
        frame[:] -= (floor - envelope).astype(np.float32)[None, :]


def attenuation_gain(field: np.ndarray) -> float:
    """Reliability of an additive attenuation field estimated on the nominal rays.

    Matter outside the grid contributes positive line integrals. Misregistration
    and interpolation of a coarse image can also produce a signed residual.
    Its negative half estimates the error power where exterior signal is weak.
    Shrink the fixed field by mean attenuation squared over signal plus error
    power. A wholly positive field keeps unit gain at every intensity scale.
    """
    total = deficit = 0.0
    for start in range(0, len(field), 32):
        block = field[start : start + 32]
        total += float(np.sum(block, dtype=np.float64))
        negative = np.minimum(block, 0)
        deficit += float(np.sum(np.square(negative, dtype=np.float64)))
    intensity = max(0.0, total / field.size) ** 2
    power = intensity + 2 * deficit / field.size
    return intensity / power if power else 0.0


def remove_exterior(
    levels: Sequence[Binned],
    bins: Sequence[int],
    nodes: np.ndarray,
    positions: np.ndarray,
    base: int,
    grid: Grid,
    geometry_at: SampleGeometry,
) -> None:
    """Subtract the predicted exterior on the measured rays of each working level.

    Interpolate only inside a single acquisition. Both the detector block
    centres and the extent of the fitted volume are in physical coordinates.
    Missing rays can inform neither the edge field nor the subsequent pose fit.
    """
    from ._pose import ViewOrder

    data, mass = levels[bins.index(base)]
    n, h, w = data.shape
    window = (h * base, w * base)
    for start, stop in ViewOrder(n, positions).segments:
        ids = nodes[(nodes >= start) & (nodes < stop)]
        if mass is not None:
            ids = ids[np.any(mass[ids] > 0, axis=(1, 2))]
        if len(ids) < 2:
            continue
        sample = data[ids]
        _edge_field(sample, None if mass is None else mass[ids])
        geometry = geometry_at(ids, base, window)
        with checkpoint.scope(f"alignment-exterior-{start}-{stop}"):
            # A broad image pedestal suffices for reconstruction at known poses.
            # Pose derivatives are sensitive to errors left in the spatial variation
            # of that pedestal: remove the coarse data the fitted volume does not
            # explain with the exterior. Allow one Krylov step per resolved column.
            predicted, _ = outside_data(
                geometry,
                grid,
                geometry.detector,
                sample,
                CGLSConfig(),
                coarse_iterations=max(20, sampling_columns(w)),
                unexplained=True,
            )
        if predicted is None:
            continue
        field = np.asarray(predicted)
        field *= np.float32(attenuation_gain(field))
        for (images, _), width in zip(levels, bins, strict=True):
            rows, columns = images.shape[1:]
            vertical, horizontal = LinearAxis.cells(h, rows), LinearAxis.cells(w, columns)
            for lo in range(start, stop, 32):
                progress.check_canceled()
                sl = slice(lo, min(stop, lo + 32))
                time = positions[sl]
                hi = np.clip(np.searchsorted(positions[ids], time), 1, len(ids) - 1)
                before, after = positions[ids[hi - 1]], positions[ids[hi]]
                t = np.clip((time - before) / (after - before), 0, 1).astype(np.float32)[
                    :, None, None
                ]
                band = (1 - t) * field[hi - 1] + t * field[hi]
                if width != base:
                    band = vertical.interpolate(
                        horizontal.interpolate(band).swapaxes(1, 2)
                    ).swapaxes(1, 2)
                images[sl] -= band


@dataclass(frozen=True)
class DetectorSample:
    """Geometry of the held detector lattice used for exterior and relative motion."""

    grid: Grid
    width: int
    corners: np.ndarray | None
    pitch: tuple[float, float]
    geometry_at: SampleGeometry | None

    def prepare(
        self, levels: Sequence[Binned], bins: Sequence[int], ids: np.ndarray, positions: np.ndarray
    ) -> NeighborMotion | None:
        """Measure relative motion on original observations, then subtract the exterior."""
        from ._neighbor import NeighborMotion

        relative = None
        if self.corners is not None:
            data, mass = levels[bins.index(self.width)]
            with progress.preparing("measure_neighbor_motion"):
                relative = NeighborMotion.measure(data, mass, self.corners, positions, self.pitch)
        if self.geometry_at is not None:
            with progress.preparing("estimate_exterior_projection"):
                remove_exterior(
                    levels, bins, ids, positions, self.width, self.grid, self.geometry_at
                )
        return relative


def sample_workspace(
    schedule: FitSchedule,
    geometry: ScanGeometry,
    geometry_at: SampleGeometry,
    at: np.ndarray | None,
    frames: np.ndarray | None,
    *,
    survey: bool,
    local: bool,
    available: int | None,
) -> tuple[int, int]:
    """Bound the extra host and device storage for a sampled joint fit, without reading pixels."""
    from tomojax.core.geometry.views import host_view_poses
    from tomojax.recon.exterior import storage

    from ._neighbor import MAX_REFERENCES, SLAB_VIEWS, registration_workspace
    from ._projection import cropped_frames

    bins = [v.binning for v in schedule.levels]
    multiple = math.lcm(*bins)
    h, w = geometry.detector.nv, geometry.detector.nu
    n = len(geometry.angles)
    poses = host_view_poses(geometry, n)
    # Custom ray maps and data-selected supports have no exact image nodes
    # at plan time. All n exposures bound the size of their angular sample.
    ids = np.arange(n)
    if poses is not None and not survey:
        if frames is not None:
            frames = cropped_frames(
                frames, geometry.detector, high_u=w % multiple, high_v=h % multiple
            )
        ids = schedule.image_indices(
            poses,
            geometry.detector,
            frames,
            float(getattr(geometry, "detector_roll", 0)),
            at,
        )
        if len(ids) == n:
            return 0, 0
    level = schedule.detector_level(geometry.detector)
    h, w = h // multiple * multiple, w // multiple * multiple
    sampled = geometry_at(ids, level.binning, (h, w))
    extra, device = storage(sampled, level.grid, sampled.detector, len(ids), available)
    # Neighbor registration runs before the exterior. Bound the total number
    # of frames touched by one slab even with widely spaced, irregular views.
    area = sampled.detector.nu * sampled.detector.nv
    gathered = min(n, MAX_REFERENCES * SLAB_VIEWS)
    scratch = registration_workspace(n, area, gathered, n)[1] if local else 0
    image = 8 * len(ids) * sum((h // b) * (w // b) for b in bins)
    # The sparse temporal reference, high-pass and squared weights, and the
    # per-view 3-by-3 normals and eight-corner pose maps remain on the host.
    temporal = 3 * (MAX_REFERENCES + 1) * (8 + 4)
    maps = 8 * (8 * 2 * 6 + 12 * 9 + 3 * 16)
    return max(image, scratch, extra + 8 * len(ids) * area) + (
        (temporal + maps) * n if local else 0
    ), device
