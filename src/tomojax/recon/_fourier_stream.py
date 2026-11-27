"""A reusable Fourier executor consuming owned, bounded projection-row blocks."""

from __future__ import annotations

from collections.abc import Callable, Generator
from typing import Any

import jax
import numpy as np

from tomojax.core.devices import shared_devices
from tomojax.geometry import Detector, Grid, ParallelGeometry, grid_volume_origin
from tomojax.geometry.coverage import full_parallel_turn

from ._detector_rows import DetectorRows
from ._fourier_backend import (
    FourierPlan,
    PendingSlab,
    fourier_slab_depth,
    resolve_fourier_backend,
)
from ._fourier_grid import (
    check_samples,
    sample_projection_rows,
    sorted_half_turn,
)
from ._slab_dispatch import cuda_device, dispatch_slabs
from .fourier import FourierConfig
from .types import ReconstructionSlab


def _source_rows(positions: np.ndarray, rows: int) -> tuple[int, int]:
    positions = np.clip(positions, -1, rows)
    indices = np.floor(positions).astype(np.int64)
    upper = indices + 1
    used = np.concatenate(
        (
            indices[(indices >= 0) & (indices < rows)],
            upper[(upper >= 0) & (upper < rows) & (positions != indices)],
        )
    )
    if len(used):
        return int(used.min()), int(used.max()) + 1
    first = int(np.clip(indices[0], 0, rows - 1))
    return first, first + 1


def _finish[T](item: tuple[ReconstructionSlab[T], PendingSlab]) -> ReconstructionSlab[T]:
    slab, pending = item
    slab.volume = pending.wait()
    return slab


def fourier_slabs[T](
    geometry: ParallelGeometry,
    grid: Grid,
    detector: Detector,
    read: Callable[[int, int], tuple[np.ndarray | jax.Array, T]],
    *,
    config: FourierConfig,
    info: dict[str, object] | None = None,
) -> Generator[ReconstructionSlab[T], None, None]:
    """Yield independent Fourier slabs; closing drains all outstanding device work.

    ``read`` supplies all views of a measured detector-row interval and an opaque
    producer context, retained until that output is complete. Returned arrays
    are never reused or donated. Input geometry and arrays must remain unchanged.

    Parameters
    ----------
    geometry : ParallelGeometry
        Unposed axial parallel-beam scan geometry.
    grid : Grid
        Reconstruction grid, with physical spacing in ``(x, y, z)`` order.
    detector : Detector
        Detector shape and placement in the same length unit as the grid.
    read : callable
        Reader accepting a half-open measured row interval ``(first, stop)`` and
        returning ``(projections, context)``. Projections contain every view of
        those rows; context is retained until the slab completes.
    config : FourierConfig
        Reconstruction settings.
    info : dict or None, optional
        Destination for the resolved backend.

    Yields
    ------
    ReconstructionSlab
        Owned float32 host volume slab, its output z interval, measured row
        interval, source projections and producer context.

    Raises
    ------
    ValueError
        If geometry is not unposed axial parallel geometry, or shapes, sampling
        or settings are incompatible with this reconstruction.
    """
    if type(geometry) is not ParallelGeometry:
        raise ValueError("reconstruct_slabs requires unposed axial ParallelGeometry")
    asymmetric = detector.center[0] != 0 or geometry.detector_roll % 90 != 0
    full_turn = asymmetric and full_parallel_turn(geometry)
    layout = (
        DetectorRows(detector, geometry.detector_roll, full_turn)
        if geometry.detector_roll
        else None
    )
    if layout is not None:
        detector = layout.filter_detector(config.exterior)
    devices = shared_devices()
    with cuda_device(devices[0] if devices and config.backend != "numpy" else None):
        backend = resolve_fourier_backend(config.backend)
        depth = fourier_slab_depth(grid, detector, config.slices_per_batch, backend)
    if info is not None:
        info["backend"] = backend
    origin = grid_volume_origin(grid)
    order, flipped, angles = sorted_half_turn(np.asarray(geometry.angles))
    positions = (origin[2] + np.arange(grid.nz) * grid.vz - detector.center[1]) / detector.dv + (
        detector.nv - 1
    ) / 2

    def run(depth: int, starts: range) -> Generator[ReconstructionSlab[T], None, None]:
        plan = FourierPlan(
            grid,
            detector,
            len(order),
            flipped,
            angles,
            depth,
            backend,
            filter=config.filter,
            exterior=config.exterior if layout is None or layout.quarter_turn else "zero",
            full_turn=full_turn,
            weighted_chords=layout is not None and not layout.quarter_turn,
            async_transfers=backend == "cupy",
            order=order,
        )
        yield from _run_plan(plan, read, order, positions, starts, layout, config.exterior)

    yield from dispatch_slabs(grid.nz, depth, run, cuda=backend == "cupy")


def _run_plan[T](
    plan: FourierPlan,
    read: Callable[[int, int], tuple[np.ndarray | jax.Array, T]],
    order: np.ndarray,
    positions: np.ndarray,
    starts: range,
    layout: DetectorRows | None,
    exterior: str,
) -> Generator[ReconstructionSlab[T], None, None]:
    pending: list[tuple[ReconstructionSlab[T], PendingSlab]] = []
    device_order: Any = order
    if plan.cuda:
        assert plan.compute is not None
        with plan.compute:
            device_order = plan.xp.asarray(order)
    try:
        for at in starts:
            stop = min(at + plan.depth, plan.grid.nz)
            requested = positions[at:stop]
            det = plan.detector
            if layout is not None:
                low, high = layout.row_range(requested)
                first, last = layout.band(layout.horizontal, low, high)
            else:
                first, last = _source_rows(requested, det.nv)
            data, context = read(first, last)
            slab = ReconstructionSlab(at, stop, slice(first, last), data, np.empty(0), context)
            if plan.cuda and layout is None:
                job = plan.enqueue_rows(data, device_order, requested - first)
                pending.append((slab, job))
                if len(pending) >= 2:
                    yield _finish(pending.pop(0))
            else:
                if layout is not None:
                    low, high = layout.row_range(requested)
                    rows = layout.parallel_band(
                        np.asarray(data), low, high, native=first, exterior=exterior
                    )
                    raw = sample_projection_rows(rows, order, requested - low)
                else:
                    raw = sample_projection_rows(np.asarray(data), order, requested - first)
                check_samples(raw)
                if stop - at < plan.depth:
                    raw = np.pad(raw, ((0, plan.depth - (stop - at)), (0, 0), (0, 0)))
                slab.volume = plan.reconstruct(raw, count=stop - at)
                yield slab
        for item in pending:
            yield _finish(item)
    finally:
        plan.synchronize()
        pending.clear()
