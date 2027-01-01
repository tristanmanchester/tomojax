"""Coarse-to-fine CGLS initialization followed by a full-data solve."""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
import operator
from typing import TYPE_CHECKING

import numpy as np

from tomojax.core.multires import (
    bin_projections,
    bin_volume,
    scale_detector,
    scale_grid,
    upsample_volume,
    validate_scale_factor,
)
from tomojax.core.validation import (
    validate_detector_grid,
    validate_projection_stack,
    validate_volume,
)

from ._host_arrays import validate_host_views
from .cgls import CGLSConfig, cgls

if TYPE_CHECKING:
    from collections.abc import Iterable

    import jax.numpy as jnp

    from tomojax.geometry import Detector, Geometry, Grid

    from .types import MultiresLevel, MultiresReport


def _projection_data(projections: jnp.ndarray | np.ndarray) -> jnp.ndarray | np.ndarray:
    # Preserve host storage (including strided memmaps) so each level can choose
    # its own resident/streamed placement without uploading the full fine stack.
    if isinstance(projections, np.ndarray):
        validate_host_views(projections)
        return projections
    import jax.numpy as jnp

    data = jnp.asarray(projections, dtype=jnp.float32)
    if not bool(jnp.all(jnp.isfinite(data))):
        raise ValueError("cgls_multires: projections must be finite")
    return data


def _initial_volume(initial: jnp.ndarray | None, factor: int) -> jnp.ndarray | None:
    if initial is None:
        return None
    import jax.numpy as jnp

    volume = jnp.asarray(initial, dtype=jnp.float32)
    if not bool(jnp.all(jnp.isfinite(volume))):
        raise ValueError("cgls_multires: initial volume must be finite")
    return bin_volume(volume, factor)


def cgls_multires(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    projections: jnp.ndarray | np.ndarray,
    *,
    factors: Iterable[int] = (2, 1),
    iterations_per_level: Iterable[int] = (32, 16),
    init_x: jnp.ndarray | None = None,
    config: CGLSConfig | None = None,
    det_grid: tuple[jnp.ndarray, jnp.ndarray] | None = None,
) -> tuple[jnp.ndarray | np.ndarray, MultiresReport]:
    """Initialize CGLS on coarser grids, then refine against every measured ray.

    ``factors`` must decrease strictly to 1. Each level gets its explicit
    positive iteration budget from ``iterations_per_level``; ``config.iterations``
    is overridden, so levels use numerical stopping (tolerance or budget) and
    not the held-out stop. Other CGLS settings apply unchanged at
    each level, including damping and streaming. Host arrays remain on the host
    until each level chooses its placement. Supported host-array CUDA solves
    and their interpolation avoid JAX startup. Tolerances may stop levels early.

    Volume faces, world poses and physical density are preserved. Coarse data
    select a uniformly strided subset of measured rays without averaging or
    amplitude scaling. Explicit detector coordinates use the identical subset.
    A supplied initial volume is at full resolution and is resampled onto the
    first level. The final solve uses the original grid, detector and all data.

    Coarsening is an optional initialization strategy, not a quality guarantee;
    fine detail and noisy data may require more fine-level iterations. Diagnostics
    contain every level's actual work and the final level's stopping criterion.
    Numerical breakdown at any level raises ``FloatingPointError``.

    Parameters
    ----------
    geometry : Geometry
        Scan geometry, including view angles and any per-view poses.
    grid : Grid
        Reconstruction grid in ``(x, y, z)`` order, with physical voxel spacing.
    detector : Detector
        Detector dimensions and placement in the same length unit as the grid.
    projections : array-like
        Measured line integrals with shape ``(views, detector.nv, detector.nu)``.
    factors : iterable of int, optional
        Coarsening factors decreasing strictly to 1. Default is ``(2, 1)``.
    iterations_per_level : iterable of int, optional
        Positive iteration budget at each level. Default is ``(32, 16)``;
        overrides config.iterations.
    init_x : array-like or None, optional
        Initial volume of shape ``(nz, ny, nx)``; None starts from zero.
    config : CGLSConfig or None, optional
        Solver settings. None uses CGLSConfig defaults.
    det_grid : tuple of array-like or None, optional
        Explicit detector-coordinate vectors ``(u, v)``, each of shape
        ``(nv * nu,)`` with ``u`` varying fastest (as returned by
        ``detector_grid_from_calibration``). None uses the canonical detector
        grid.

    Returns
    -------
    volume : jax.Array or numpy.ndarray
        Float32 reconstruction of shape ``(nz, ny, nx)``.
    info : dict
        Solver diagnostics and effective work; a small residual or iteration
        count does not establish reconstruction accuracy.

    Raises
    ------
    ValueError
        If shapes, geometry or solver settings are incompatible with this method.
    FloatingPointError
        If a level's CGLS solve breaks down numerically.
    """
    factors = tuple(validate_scale_factor(f) for f in factors)
    budgets = tuple(operator.index(it) for it in iterations_per_level)
    if not factors or len(factors) != len(budgets):
        raise ValueError("cgls_multires: factors, iterations_per_level need equal nonzero lengths")
    if factors[-1] != 1 or any(a <= b for a, b in pairwise(factors)):
        raise ValueError("cgls_multires: factors must decrease strictly and end at 1")
    if any(it < 1 for it in budgets):
        raise ValueError("cgls_multires: every level requires a positive iteration budget")
    cfg = CGLSConfig() if config is None else config
    _ = validate_projection_stack(projections, detector, geometry=geometry, context="cgls_multires")
    validate_detector_grid(det_grid, detector, context="cgls_multires")
    if init_x is not None:
        _ = validate_volume(init_x, grid, context="cgls_multires", name="init_x")
    data = _projection_data(projections)
    volume = _initial_volume(init_x, factors[0])
    if det_grid is not None:
        import jax.numpy as jnp

        det_grid = (
            jnp.asarray(det_grid[0], dtype=jnp.float32),
            jnp.asarray(det_grid[1], dtype=jnp.float32),
        )
        if not all(bool(jnp.all(jnp.isfinite(v))) for v in det_grid):
            raise ValueError("cgls_multires: detector coordinates must be finite")
    levels: list[MultiresLevel] = []
    info = None
    total = 0
    for factor, budget in zip(factors, budgets, strict=True):
        coarse_grid = scale_grid(grid, factor)
        coarse_detector = scale_detector(detector, factor)
        if volume is not None:
            volume = upsample_volume(volume, 1, (coarse_grid.nz, coarse_grid.ny, coarse_grid.nx))
        coordinates = None
        if det_grid is not None:
            u, v = det_grid
            coordinates = (
                bin_projections(u.reshape(1, detector.nv, detector.nu), factor).ravel(),
                bin_projections(v.reshape(1, detector.nv, detector.nu), factor).ravel(),
            )
        volume, info = cgls(
            geometry,
            coarse_grid,
            coarse_detector,
            bin_projections(data, factor),
            init_x=volume,
            config=replace(cfg, iterations=budget),
            det_grid=coordinates,
        )
        levels.append(
            {
                **info,
                "factor": factor,
                "requested_iterations": budget,
                "grid": coarse_grid.to_dict(),
                "detector": coarse_detector.to_dict(),
            }
        )
        if info["termination"] == "numerical_breakdown":
            raise FloatingPointError(f"cgls_multires: numerical breakdown at factor {factor}")
        total += info["effective_iterations"]
    assert volume is not None
    assert info is not None
    return volume, {
        **info,
        "factors": list(factors),
        "requested_iterations": sum(budgets),
        "fine_effective_iterations": info["effective_iterations"],
        "effective_iterations": total,
        "levels": levels,
    }
