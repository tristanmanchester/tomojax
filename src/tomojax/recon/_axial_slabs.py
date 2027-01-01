"""Bounded host storage for exactly independent axial Joseph reconstruction planes."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from tomojax import progress
from tomojax.core import checkpoint
from tomojax.core.host_volume import host_array, store
from tomojax.core.registration import planes
from tomojax.geometry import ParallelGeometry, grid_volume_origin

if TYPE_CHECKING:
    from collections.abc import Callable

    import jax

    from tomojax.geometry import Detector, Geometry, Grid

    from .mlem import MLEMConfig
    from .sirt import SIRTConfig
    from .types import ReconstructionReport, SIRTReport

    type Array = jax.Array | np.ndarray
    type Solve[R] = Callable[
        [ParallelGeometry, Array, Array | None, Array | None, slice],
        tuple[Array, R],
    ]


def independent_planes(geometry: Geometry, grid: Grid, detector: Detector) -> bool:
    """Whether axial Joseph sampling is one identical 2D operator per plane."""
    return (
        type(geometry) is ParallelGeometry
        and not geometry.detector_roll
        and grid.nz == detector.nv
        and grid.vz == detector.dv
        and grid_volume_origin(grid)[2] == detector.center[1] - (detector.nv - 1) * detector.dv / 2
    )


def axial_workspace(
    cfg: SIRTConfig | MLEMConfig, volume: int, projections: int, *, additive: bool = False
) -> float:
    """FP32 workspace in bytes for SIRT or EM over the given volume and projections."""
    from .sirt import SIRTConfig

    if isinstance(cfg, SIRTConfig):
        return (3 + min(cfg.subsets, 16) + 2 * cfg.accelerated) * volume + (
            2 + 2 / cfg.subsets
        ) * projections
    # With an additive mean, EM also transposes the interior-weighted ratio.
    return (4 + int(additive)) * volume + (2 + 2 * int(additive)) * projections


def axial_slab_depth(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    views: int,
    cfg: SIRTConfig | MLEMConfig,
    free: int | None,
    *,
    additive: bool = False,
) -> int | None:
    """Depth of independent z slabs under the half-memory policy, or None for a resident solve."""
    if free is None or grid.nz < 2 or not independent_planes(geometry, grid, detector):
        return None
    per_row = axial_workspace(
        cfg, 4 * grid.nx * grid.ny, 4 * views * detector.nu, additive=additive
    )
    if per_row * grid.nz <= 0.5 * free:
        return None
    fitting = max(1, int(0.5 * free / per_row))
    return 2 ** (fitting.bit_length() - 1)


def axial_slabs[R: (SIRTReport, ReconstructionReport)](
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    data: Array,
    *,
    initial: Array | None,
    support: Array | None,
    config: SIRTConfig | MLEMConfig,
    solve: Solve[R],
    restore: Callable[[checkpoint.Slabs], R],
    additive: bool = False,
    summarize: Callable[[checkpoint.Slabs], R] | None = None,
) -> tuple[np.ndarray, R] | None:
    """Solve in slabs if storage is large and Joseph planes are independent.

    Call only for the Joseph model and canonical detector. Returns ``None``
    without calling ``solve`` when the geometry is not exactly separable or
    storage fits. ``solve(geometry, data, initial, support, section)`` receives one slab;
    it must preserve its method, subsets, bounds and iteration budget. Inputs
    stay caller-owned. The assembled host volume spills to a temporary file
    above half of available host memory.
    """
    from tomojax.backends import device_free_memory_bytes

    depth = axial_slab_depth(
        geometry,
        grid,
        detector,
        data.shape[0],
        config,
        device_free_memory_bytes(),
        additive=additive,
    )
    if summarize is not None and checkpoint.active():
        # Statistical stops depend on the rows solved together. Restore that
        # partition even if free device memory has changed since interruption.
        with checkpoint.loop("partition") as partition_save:
            saved = partition_save.slab_depth(depth or grid.nz)
            depth = None if saved == grid.nz else saved
    if depth is None:
        return None
    assert isinstance(geometry, ParallelGeometry)
    origin = grid_volume_origin(grid)
    output = host_array(grid.shape)
    info: R | None = None
    from ._chunks import partial_sweep

    with checkpoint.slabs(output) as finished:
        for start in range(0, grid.nz, depth):
            progress.check_canceled()
            stop = min(start + depth, grid.nz)
            if finished.finished(start, stop):
                continue
            nz = stop - start
            # Translate detector and volume together: every equal-sized slab has
            # the same compiled geometry, not one executable per z offset.
            local_grid = replace(grid, nz=nz, vol_origin=(*origin[:2], -(nz - 1) * grid.vz / 2))
            local_detector = replace(detector, nv=nz, center=(detector.center[0], 0.0))
            local_geometry = ParallelGeometry(local_grid, local_detector, geometry.angles)
            partition = partial_sweep.set(partial_sweep.get() or stop < grid.nz)
            try:
                with checkpoint.scope(f"z{start}"):
                    volume, info = solve(
                        local_geometry,
                        data[:, start:stop, :],
                        None if initial is None else initial[start:stop, :, :],
                        None if support is None else support[start:stop, :, :],
                        slice(start, stop),
                    )
            finally:
                partial_sweep.reset(partition)
            store(output[start:stop], np.asarray(volume))
            # Do not retain the previous device slab while allocating the next.
            del volume
            # A stop can arrive after the final save. Keep the last fixed-budget
            # report too, so resuming a complete volume needs no new solve.
            keep = summarize is not None or (stop == grid.nz and checkpoint.active())
            finished.add(start, stop, info=info if keep else None)
        if summarize is not None:
            info = summarize(finished)
        elif info is None:
            info = restore(finished)
    if info.get("effective_iterations") and partial_sweep.get() is None:
        progress.preview(lambda: planes(output, grid), final=True)
    info["host_slabs"] = True
    info["slices_per_batch"] = depth
    return output, info
