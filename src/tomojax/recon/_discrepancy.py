"""Estimate the data discrepancy at the resolution of the reconstruction grid."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import TYPE_CHECKING, NamedTuple, Protocol, runtime_checkable

import numpy as np

from tomojax._typed_arrays import Float64Array, numpy_float64_array
from tomojax.core.geometry.base import grid_volume_origin
from tomojax.core.geometry.cone import cone_parts
from tomojax.core.robust import MAD_TO_SD

from .types import CalibratedSweep, SIRTReport

if TYPE_CHECKING:
    import jax

    from tomojax.core import checkpoint
    from tomojax.geometry import Detector, Geometry, Grid

    from ._cone_slabs import RowReader
    from .types import SIRTStopping


PATCHES = 1024


@runtime_checkable
class _Bands(Protocol):
    def band(self, first: int, stop: int) -> tuple[np.ndarray, int, int]: ...


def _patch(
    data: jax.Array | np.ndarray | _Bands, view: int, row: int, col: int, h: int, w: int
) -> Float64Array:
    if not isinstance(data, _Bands):
        return np.asarray(data[view, row : row + h, col : col + w], dtype=np.float64)
    pixels = np.empty((h, w), dtype=np.float64)
    for i in range(h):
        buffer, first, _ = data.band(row + i, row + i + 1)
        pixels[i] = buffer[view, first, col : col + w]
    return pixels


@lru_cache(maxsize=32)
def _cosines(size: int) -> Float64Array:
    """Orthonormal DCT-II on a detector patch with reflecting boundaries."""
    k = np.arange(size, dtype=np.float64)
    basis = numpy_float64_array(np.cos((np.pi / size) * k[:, None] * (k + 0.5)))
    basis *= np.sqrt(2 / size)
    basis[0] /= np.sqrt(2)
    return basis


def _gain(u: Float64Array, v: Float64Array, *, aligned: bool) -> Float64Array:
    """Power of interpolation phase fluctuations and unresolved frequencies."""
    second_u = (2 + np.cos(2 * np.pi * u)) / 3
    mean_u = np.sinc(u) ** 2
    second_v = 1 if aligned else (2 + np.cos(2 * np.pi * v)) / 3
    mean_v = 1 if aligned else np.sinc(v) ** 2
    variance = second_u * second_v - (mean_u * mean_v) ** 2
    inside_nyquist = u**2 + v**2 <= 0.25
    return np.where(inside_nyquist, variance, 1)


# A unit-norm second difference: blind to constant and linear signal, and no
# wider than three pixels, so a sharp edge reaches few coefficients.
_DETAIL = np.array([1.0, -2.0, 1.0]) / math.sqrt(6)


def _detail(patch: Float64Array) -> Float64Array:
    """Second differences at every other pixel, along every axis long enough to carry them.

    White noise keeps its variance; a locally linear profile, such as a smooth
    projection crossing a one-row patch, gives zero.
    """
    for axis in (0, 1):
        if patch.shape[axis] >= len(_DETAIL):
            patch = numpy_float64_array(
                np.apply_along_axis(np.convolve, axis, patch, _DETAIL, mode="valid")
            )
            patch = numpy_float64_array(np.take(patch, range(0, patch.shape[axis], 2), axis=axis))
    return patch.ravel()


class Calibration(NamedTuple):
    """Measurement SD and estimated total RMS error in projection units."""

    noise: float
    rms: float

    def target(self, size: int) -> float:
        return self.rms**2 * size


def estimate(
    data: np.ndarray | jax.Array | RowReader,
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    *,
    linear: bool = True,
    centered: bool = False,
) -> Calibration | None:
    """Estimate noise and resolution-limited power on at most 1,024 detector patches.

    Each patch's centered MAD of second differences estimates its local white measurement noise,
    and the noise power is the mean over patches: photon noise is larger behind
    dense material, and a median over the whole detector would give the typical
    pixel's noise instead of the mean power the residual carries. Below the
    isotropic voxel Nyquist frequency, use the variance of linear interpolation
    over a uniform subvoxel phase. Outside this band, count the full signal
    power. Subtract each patch's white noise from both estimates of signal
    power before adding its measurement variance. Frequencies use isocenter
    magnification and voxel pitches along the two detector axes. Other
    interpolation models use the measurement term alone.

    Patches lie on a tiling of the detector with a random offset, so every pixel
    is equally likely to be sampled; fewer patches miss the scan's mean noise
    power by several percent.
    """
    views, rows, cols = data.shape
    if rows * cols == 1:
        return None
    h, w = min(32, rows), min(32, cols)
    rng = np.random.default_rng(0)
    count = min(views * (rows // h) * (cols // w), PATCHES)
    selected = (np.arange(count) + rng.random(count)) * views / count
    rs = rng.integers(rows // h, size=count) * h + rng.integers(rows % h + 1, size=count)
    cs = rng.integers(cols // w, size=count) * w + rng.integers(cols % w + 1, size=count)
    parts = cone_parts(geometry, detector)
    ends = np.cumsum([n or views for n, _, _ in parts]) if parts else None
    fu, fv = np.arange(w) / (2 * w * detector.du), np.arange(h)[:, None] / (2 * h * detector.dv)
    pitch = np.array((grid.vx, grid.vy, grid.vz))
    row_offset = detector.center[1] - (detector.nv - 1) * detector.dv / 2
    first_z = grid_volume_origin(grid)[2]
    variance = 0.0
    model = 0.0
    for index in sorted(range(count), key=rs.__getitem__):
        i = int(selected[index])
        patch = _patch(data, i, int(rs[index]), int(cs[index]), h, w)
        detail = _detail(patch)
        local = (float(np.median(np.abs(detail - np.median(detail)))) * MAD_TO_SD) ** 2
        variance += local
        if linear:
            pose = np.asarray(geometry.pose_matrix(i), dtype=np.float64)
            rotation = pose[:3, :3]
            axes = rotation[[0, 2]]
            if parts and ends is not None:
                _, beam, det = parts[int(np.searchsorted(ends, i, side="right"))]
                _, u_dir, v_dir = beam.detector_frame(det)
                axes = beam.magnification * (np.stack([u_dir, v_dir]) @ rotation)
            pitches = numpy_float64_array(np.linalg.norm(axes * pitch, axis=1))
            u, v = float(pitches[0]), float(pitches[1])
            z = float(pose[2, 2])
            row_phase = (z * first_z + float(pose[2, 3]) - row_offset) / detector.dv
            aligned = (
                parts is None and abs(z) == 1 and detector.dv == grid.vz and row_phase.is_integer()
            )
            rejected = _gain(fu * u, fv * v, aligned=aligned)
            spectrum = _cosines(h) @ patch @ _cosines(w).T
            model += float(np.mean(rejected * (spectrum**2 - local)))
    sigma = math.sqrt(variance / count)
    noise_power = sigma**2 * (1 - int(centered) / (rows * cols))
    return Calibration(sigma, math.sqrt(noise_power + max(0, model / count)))


def sirt_stopping(
    count: int, energy: float | jax.Array | None, target: float | None, size: int
) -> SIRTStopping:
    """Discrepancy at the point projected for the last complete SIRT sweep."""
    reached = target is not None and energy is not None and float(energy) <= target
    return {
        "effective_iterations": count,
        "termination": "projection_discrepancy" if reached else "iteration_limit",
        "early_stop": reached,
        "projection_error_rms": None if target is None else (target / size) ** 0.5,
        "pre_update_residual_rms": None if energy is None else (float(energy) / size) ** 0.5,
    }


def restored_sirt(finished: checkpoint.Slabs) -> SIRTReport | None:
    """Recover the last fixed-budget sweep after the final slab was saved."""
    import msgspec

    if not finished.reports:  # Older fixed-budget checkpoints saved only planes.
        return None
    return msgspec.convert(finished.reports[max(finished.reports)], type=SIRTReport)


def sirt_slab_report(finished: checkpoint.Slabs) -> SIRTReport:
    """Summarize independent solves using a voxel-depth-weighted RMS."""
    import msgspec

    blocks = [
        (bounds, msgspec.convert(report, type=CalibratedSweep))
        for bounds, report in sorted(finished.reports.items())
    ]
    info: SIRTReport = {**blocks[0][1]}
    info["slab_stopping"] = [
        {"start": start, "stop": stop, **record} for (start, stop), record in blocks
    ]
    depth = sum(stop - start for (start, stop), _ in blocks)
    info["effective_iterations"] = max(record["effective_iterations"] for _, record in blocks)
    info["subset_updates"] = max(record["subset_updates"] for _, record in blocks)
    info["early_stop"] = all(record["early_stop"] for _, record in blocks)
    if any(record["termination"] == "iteration_limit" for _, record in blocks):
        info["termination"] = "iteration_limit"
    for name in ("projection_error_rms", "measurement_noise_rms", "pre_update_residual_rms"):
        energy = 0.0
        for (start, stop), record in blocks:
            value = record[name]
            if value is None:
                info[name] = None
                break
            energy += (stop - start) * value**2
        else:
            info[name] = (energy / depth) ** 0.5
    return info
