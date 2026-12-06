"""Angular sampling of the shared attenuation image and transfer back to measured poses."""

from __future__ import annotations

from itertools import pairwise, product
import math
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from tomojax import progress
from tomojax.core.geometry.base import grid_volume_origin

if TYPE_CHECKING:
    from tomojax.core.geometry.base import Detector, Grid

    from ._pose import ViewOrder


def _corners(
    grid: Grid, poses: NDArray[np.float32], frames: NDArray[np.float64] | None, roll: float
) -> NDArray[np.float64]:
    """Detector coordinates of the grid's eight physical corners in each view."""
    pitch = np.array([grid.vx, grid.vy, grid.vz])
    low = np.asarray(grid_volume_origin(grid)) - pitch / 2
    corners = low + np.array(list(product((0, 1), repeat=3))) * pitch * [grid.nx, grid.ny, grid.nz]
    points: NDArray[np.float64] = (
        corners @ poses[:, :3, :3].transpose(0, 2, 1) + poses[:, None, :3, 3]
    )
    if frames is None:
        angle = math.radians(roll)
        c, s = math.cos(angle), math.sin(angle)
        return points[:, :, [0, 2]] @ np.array([[c, -s], [s, c]])
    center, u, v, source = (frames[:, i] for i in range(4))
    normal = np.cross(u, v)
    rays = points - source[:, None]
    depth = np.asarray(np.einsum("nki,ni->nk", rays, normal), dtype=np.float64)
    distance = np.asarray(np.einsum("ni,ni->n", center - source, normal), dtype=np.float64)
    # A grid that intersects the source plane has unbounded detector bandwidth.
    with np.errstate(divide="ignore", invalid="ignore"):
        hit: NDArray[np.float64] = (
            rays * (distance[:, None] / depth)[:, :, None] + (source - center)[:, None]
        )
        pixels = np.asarray(
            np.einsum("nki,nji->nkj", hit, np.stack((u, v), axis=1)), dtype=np.float64
        )
    pixels[np.min(depth * distance[:, None], axis=1) <= 0] = np.inf
    return pixels


def image_cells(
    grid: Grid,
    detector: Detector,
    binning: int,
    poses: NDArray[np.float32],
    frames: NDArray[np.float64] | None,
    roll: float,
    order: ViewOrder,
) -> NDArray[np.intp]:
    """Partition the acquisition into cells whose widest corner displacement is one working pixel.

    An odd stride centers a group of exposures on a measured view. Keep the
    endpoints of each acquisition and both sides of any unresolved gap as
    individual measurements, so their intensities never require extrapolation.
    Return the exclusive boundaries, including zero and the view count.
    A stationary sequence retains its independent image measurements.
    """
    pixels = _corners(grid, poses, frames, roll) / (binning * np.array([detector.du, detector.dv]))
    with np.errstate(invalid="ignore"):
        steps: NDArray[np.float64] = np.asarray(
            np.linalg.norm(np.diff(pixels, axis=0), axis=-1), dtype=np.float64
        ).max(axis=1)
    breaks = ~order.linked | ~(steps <= 1)
    bounds = [0]
    for group in np.split(np.arange(len(poses), dtype=np.intp), np.flatnonzero(breaks) + 1):
        fastest = float(steps[group[:-1]].max(initial=0.0))
        stride = max(1, int(min(len(group), 1 / fastest))) if fastest else 1
        stride -= 1 - stride % 2
        # Both endpoints constrain the interpolation of the measured poses.
        last = int(group[-1])
        bounds.append(bounds[-1] + 1)
        while bounds[-1] < last:
            width = min(stride, last - bounds[-1])
            bounds.append(bounds[-1] + width - (1 - width % 2))
        if bounds[-1] == last:
            bounds.append(last + 1)
    return np.asarray(bounds, dtype=np.intp)


def angular_observations(
    data: np.ndarray,
    precision: np.ndarray | None,
    bounds: NDArray[np.intp],
    positions: np.ndarray,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate each node's projection and the reliability of its measured rays.

    Within an angular cell, regress intensity on acquisition time. The intercept
    is the signal at the node, including at the ends of the trajectory. The
    residual variance measures variation that the locally linear projection
    misses, such as a moving obstruction. Missing pixels carry zero precision.
    """
    shape = (len(bounds) - 1, *data.shape[1:])
    values = np.empty(shape, np.float32)
    weights = np.empty(shape, np.float32)
    for i, (lo, hi) in enumerate(pairwise(bounds)):
        progress.check_canceled()
        node = (lo + hi - 1) // 2
        if hi - lo == 1:
            values[i] = data[node]
            weights[i] = 1 if precision is None else precision[node]
            continue
        t = np.asarray(positions[lo:hi], np.float64) - positions[node]
        t /= max(np.max(np.abs(t)), 1.0)
        # Bound the working set when many slowly changing views share a cell.
        moments = np.zeros((7, *data.shape[1:]), np.float64)
        for start in range(lo, hi, 16):
            end = min(start + 16, hi)
            y = data[start:end]
            w = np.ones((len(y), 1, 1)) if precision is None else precision[start:end]
            dt = t[start - lo : end - lo, None, None]
            wy = np.multiply(w, y, dtype=np.float64)
            moments[6] += np.count_nonzero(w, axis=0)
            moments[0] += w.sum(axis=0, dtype=np.float64)
            moments[1] += (dt * w).sum(axis=0)
            moments[2] += (dt**2 * w).sum(axis=0)
            moments[3] += wy.sum(axis=0, dtype=np.float64)
            moments[4] += (dt * wy).sum(axis=0)
            moments[5] += np.einsum("ijk,ijk->jk", wy, y, dtype=np.float64)
        mass, time, time2, signal, cross, power, rays = moments
        observed = np.where(mass > 0, mass, 1)
        mean = signal / observed
        spread = np.maximum(0, time2 - time**2 / observed)
        covariance = cross - time * mean
        slope = np.divide(
            covariance, spread, out=np.zeros_like(spread), where=(rays >= 2) & (spread > 0)
        )
        values[i] = mean - slope * time / observed
        variance = np.maximum(0, power - signal * mean - slope * covariance) / np.maximum(
            1, rays - 2
        )
        # Roundoff in a constant projection is not excess variance.
        noise = np.maximum(sigma**2, np.finfo(np.float32).eps ** 2 * power / observed)
        excess = np.divide(noise, variance, out=np.ones_like(noise), where=variance > noise)
        # Inverse prediction variance for a weighted line evaluated at the node.
        # A lone off-node ray cannot determine the slope. A direct ray can
        # measure the intercept on its own.
        effective = np.divide(mass * spread, time2, out=mass.copy(), where=time2 > 0)
        effective = np.where((rays < 2) & (time2 > 0), 0, effective)
        weights[i] = effective * excess / (hi - lo)
    return values, weights


def transfer_poses(
    parameters: NDArray[np.float64], selected: NDArray[np.intp], nlocal: int, order: ViewOrder
) -> NDArray[np.float64]:
    """Interpolate the starting local poses in acquisition time, copying the shared border."""
    measured = len(selected) * nlocal
    local = parameters[:measured].reshape(len(selected), nlocal)
    full = np.empty((order.n, nlocal))
    for start, stop in order.segments:
        nodes = (selected >= start) & (selected < stop)
        t = np.concatenate(([0.0], np.cumsum(order.steps[start : stop - 1])))
        for j in range(nlocal):
            full[start:stop, j] = np.interp(t, t[selected[nodes] - start], local[nodes, j])
    return np.concatenate((full.ravel(), parameters[measured:]))
