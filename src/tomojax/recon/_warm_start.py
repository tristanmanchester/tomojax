"""FBP/FDK initialization retaining all calibrated per-view arrangements and poses."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp

from tomojax.core import checkpoint
from tomojax.core.validation import validate_projection_stack

from ._fbp_storage import host_fbp, too_large_for_the_device

_SLAB_PLANES = 64  # host FDK slab depth for warm starts

if TYPE_CHECKING:
    import numpy as np

    from tomojax.core.geometry.base import Detector, Geometry, Grid

    from .fbp import FBPConfig


def fbp_start(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    projections: jnp.ndarray | np.ndarray,
    *,
    config: FBPConfig,
    det_grid: tuple[jnp.ndarray, jnp.ndarray] | None,
    out: np.ndarray | None = None,
) -> jnp.ndarray | np.ndarray:
    """An approximate FBP/FDK image; iterative steps use the matched projectors.

    Volumes given host storage ``out``, or too large for the device, are made
    in host slabs as public FBP makes them, into ``out`` or a new host array.
    A checkpoint keeps none of its slabs: the solver's saved state replaces it.
    """
    _ = validate_projection_stack(
        projections, detector, geometry=geometry, context="warm_start projections"
    )
    # Thin host slabs: XLA keeps the device memory FDK used, and host solvers
    # allocate their own through CuPy next.
    from .fbp import fbp

    with checkpoint.suspended():
        if out is not None and det_grid is not None:
            raise ValueError("host output does not support explicit detector grids")
        if out is None and (det_grid is not None or not too_large_for_the_device(grid, config)):
            return fbp(geometry, grid, detector, projections, config=config, det_grid=det_grid)
        volume = host_fbp(
            geometry, grid, detector, projections, config, out=out, slab_planes=_SLAB_PLANES
        )
    from tomojax.core.host_volume import WorkArray

    assert not isinstance(volume, WorkArray)  # out is an array or None
    return volume
