"""Angular sampling of the shared attenuation image and transfer back to measured poses."""

from __future__ import annotations

from itertools import product
import math
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from tomojax.core.geometry.base import grid_volume_origin

if TYPE_CHECKING:
    from tomojax.core.geometry.base import Detector, Grid

    from ._pose import ViewOrder


def detector_corners(
    grid: Grid, poses: np.ndarray, frames: NDArray[np.float64] | None, roll: float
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


def image_views(
    grid: Grid,
    detector: Detector,
    binning: int,
    poses: np.ndarray,
    frames: NDArray[np.float64] | None,
    roll: float,
    order: ViewOrder,
) -> NDArray[np.intp]:
    """Select actual exposures at one working pixel of projected corner travel.

    Use a common exposure stride on each arc so equal-weight image observations
    represent equal numbers of measured views, up to the final interval. Keep the two
    endpoints of every connected arc, both sides of each unresolved gap, and
    repeated exposures at stationary geometry.
    """
    pixels = detector_corners(grid, poses, frames, roll) / (
        binning * np.array([detector.du, detector.dv])
    )
    with np.errstate(invalid="ignore"):
        steps: NDArray[np.float64] = np.asarray(
            np.linalg.norm(np.diff(pixels, axis=0), axis=-1), dtype=np.float64
        ).max(axis=1)
    breaks = ~order.linked | ~(steps <= 1) | (steps == 0)
    selected: list[int] = []
    for group in np.split(np.arange(len(poses)), np.flatnonzero(breaks) + 1):
        arc = np.r_[0.0, np.cumsum(steps[group[:-1]])]
        # The first exposure beyond each one-pixel window bounds the stride.
        # Windows that reach the end of the arc impose no further restriction.
        beyond = np.searchsorted(arc, arc + 1, side="right")
        starts = np.flatnonzero(beyond < len(arc))
        stride = max(1, int(np.min(beyond[starts] - starts - 1, initial=len(arc) - 1)))
        selected.extend(group[:-1:stride].tolist())
        selected.append(int(group[-1]))
    return np.asarray(selected, dtype=np.intp)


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
