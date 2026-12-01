"""Physical detector windows and device assignment for direct volume bands."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
import math
from typing import TYPE_CHECKING

import jax
import numpy as np

from tomojax import progress
from tomojax.core import checkpoint
from tomojax.core.devices import announce
from tomojax.core.geometry.cone import is_cone_beam
from tomojax.core.geometry.views import stack_view_poses
from tomojax.core.projections import ProjectionSource
from tomojax.geometry import grid_volume_origin
from tomojax.recon._fbp_storage import fbp_volume
from tomojax.recon._host_arrays import validate_host_arrays
from tomojax.recon._truncation import truncation_record
from tomojax.recon.fbp import FBPConfig
from tomojax.recon.fbp_host import axial_depth
from tomojax.recon.fourier import FourierConfig, fourier
from tomojax.recon.planning import cuda_device, direct_devices

if TYPE_CHECKING:
    from tomojax._typed_arrays import Device
    from tomojax.geometry import Detector, Grid, ScanGeometry

type Samples = np.ndarray | jax.Array | ProjectionSource


def axial_window(grid: Grid, detector: Detector, shifts: np.ndarray) -> tuple[int, int]:
    """Measured neighbours of the first and last projected voxel centre over all views."""
    z = grid_volume_origin(grid)[2]
    first = (z - detector.center[1] + float(shifts.min())) / detector.dv + (detector.nv - 1) / 2
    last = (
        z - detector.center[1] + (grid.nz - 1) * grid.vz + float(shifts.max())
    ) / detector.dv + (detector.nv - 1) / 2
    lo = min(detector.nv - 1, max(0, math.floor(first)))
    return lo, min(detector.nv, max(lo + 1, math.ceil(last) + 1))


def detector_band(detector: Detector, first: int, stop: int) -> Detector:
    """Place a row window at the same physical coordinates as on the original panel."""
    u, v = detector.center
    return replace(
        detector, nv=stop - first, center=(u, v + (first + stop - detector.nv) * detector.dv / 2)
    )


def _solve(
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    data: Samples,
    cfg: FBPConfig | FourierConfig,
    out: np.ndarray | None,
) -> tuple[jax.Array | np.ndarray, dict[str, object]]:
    if isinstance(cfg, FBPConfig):
        return fbp_volume(geometry, grid, detector, data, cfg, None, out)
    from tomojax.recon._fourier_backend import resolve_fourier_backend

    backend = resolve_fourier_backend(cfg.backend)
    volume = fourier(
        geometry,
        grid,
        detector,
        data if isinstance(data, ProjectionSource) else np.asarray(data),
        config=replace(cfg, backend=backend),
        out=out,
    )
    return volume, {"config": cfg, "host_slabs": True, "backend": backend}


type Band = tuple[int, int, Grid, int, int]


def _bands(
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    planes: range | None,
    workers: int,
) -> tuple[list[Band], np.ndarray, bool]:
    """Output intervals and the union of measured rows contributing to their interpolation."""
    cone = is_cone_beam(geometry)
    poses = np.asarray(stack_view_poses(geometry, len(geometry.angles)))
    axial = not (cone or getattr(geometry, "detector_roll", 0)) and np.all(
        poses[:, 2, :3] == [0, 0, 1]
    )
    origin = grid_volume_origin(grid)
    depth = 1 if planes and planes.step > 1 else -(-grid.nz // workers)
    if workers > 1:
        # Return to the coordinator to checkpoint, report progress and check for a stop.
        depth = min(depth, axial_depth(grid.nz, None))
    covered = np.zeros(detector.nv, bool)
    bands: list[Band] = []
    for z in range(0, grid.nz, depth):
        stop = min(z + depth, grid.nz)
        slab = replace(
            grid,
            nz=stop - z,
            vz=grid.vz if planes is None else grid.vz / planes.step,
            vol_origin=(*origin[:2], origin[2] + z * grid.vz),
            vol_center=None,
        )
        lo, hi = 0, detector.nv
        if axial:
            lo, hi = axial_window(slab, detector, poses[:, 2, 3])
        elif cone:
            from tomojax.recon.fdk import storage_rows

            lo, hi = storage_rows(geometry, slab, detector, poses, 0, slab.nz)
        covered[lo:hi] = True
        bands.append((z, stop, slab, lo, hi))

    return bands, np.flatnonzero(covered), bool(axial)


def direct_volume(
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    data: Samples,
    cfg: FBPConfig | FourierConfig,
    out: np.ndarray | None,
    *,
    planes: range | None,
    devices: Sequence[Device] | None,
) -> tuple[jax.Array | np.ndarray, dict[str, object]]:
    """Schedule disjoint bands for each worker and sample diagnostics over their native rows."""
    workers = direct_devices(cfg, devices)
    volume, record = _scheduled_volume(geometry, grid, detector, data, cfg, out, planes, workers)
    if (
        isinstance(cfg, FBPConfig)
        and planes is None
        and out is None
        and not isinstance(data, ProjectionSource)
        and len(workers) > 1
    ):
        # Whole FBP results that fit the first device retain their device-array contract.
        from tomojax.backends import device_free_memory_bytes

        free = device_free_memory_bytes(device=workers[0])
        if free is None or volume.nbytes <= 0.4 * free:
            volume = jax.device_put(volume, workers[0])
    return volume, record


def _scheduled_volume(
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    data: Samples,
    cfg: FBPConfig | FourierConfig,
    out: np.ndarray | None,
    planes: range | None,
    workers: tuple[Device, ...],
) -> tuple[jax.Array | np.ndarray, dict[str, object]]:
    """Fill independent slabs in output order and retain the acquisition's row coordinates."""
    (primary, *_) = workers
    cone = is_cone_beam(geometry)
    if planes is None and (len(workers) == 1 or cone):
        if cone and isinstance(cfg, FBPConfig) and len(workers) > 1:
            cfg = replace(cfg, devices=workers)
            out = validate_host_arrays(data, out, grid.shape, device_input=True)
        with (
            jax.default_device(primary),
            cuda_device(primary if isinstance(cfg, FourierConfig) else None),
        ):
            volume, info = _solve(geometry, grid, detector, data, cfg, out)
        info["truncation"] = truncation_record(geometry, detector, data)
        return volume, info

    output = validate_host_arrays(data, out, grid.shape, device_input=True)
    bands, rows, axial = _bands(geometry, grid, detector, planes, len(workers))

    def solve(index: int) -> dict[str, object]:
        z, stop, slab, lo, hi = bands[index]
        device = workers[index % len(workers)]
        panel, pixels = detector, data
        if axial:
            panel = detector_band(detector, lo, hi)
            pixels = (
                data.subset(slice(None), slice(lo, hi), slice(None))
                if isinstance(data, ProjectionSource)
                else data[:, lo:hi]
            )
        config = replace(cfg, devices=(device,)) if isinstance(cfg, FBPConfig) else cfg
        with (
            jax.default_device(device),
            cuda_device(device if isinstance(cfg, FourierConfig) else None),
            checkpoint.suspended(),
        ):
            _, info = _solve(geometry, slab, panel, pixels, config, output[z:stop])
        return info

    info: dict[str, object] = {"host_slabs": True}
    parallel = len(workers) > 1 and len(bands) > 1
    with (
        progress.task("reconstruct", cfg.method, len(bands), "slabs")
        if parallel
        else nullcontext(),
        checkpoint.slabs(output) as finished,
        ThreadPoolExecutor(len(workers)) if parallel else nullcontext() as pool,
    ):
        if parallel:
            announce(workers[: len(bands)])
        for start in range(0, len(bands), len(workers)):
            progress.check_canceled()
            group = range(start, min(start + len(workers), len(bands)))
            pending = [i for i in group if not finished.finished(*bands[i][:2])]
            results = map(solve, pending) if pool is None else pool.map(solve, pending)
            for i, record in zip(pending, results, strict=True):
                info.update(record)
                finished.add(*bands[i][:2])
                if parallel:
                    progress.step("slabs")
                progress.check_canceled()
        if parallel and progress.previewing():
            from tomojax.core.registration import planes as preview_planes

            progress.preview(lambda: preview_planes(output, grid), final=True)

    return output, {
        **info,
        "config": cfg,
        "truncation": truncation_record(
            geometry, detector, data, rows=None if len(rows) == detector.nv else rows
        ),
    }
