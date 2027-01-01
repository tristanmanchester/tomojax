"""Physical detector windows and device assignment for direct volume bands."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import math
from typing import TYPE_CHECKING

import numpy as np

from tomojax import progress
from tomojax.core import checkpoint
from tomojax.core.geometry.cone import is_cone_beam
from tomojax.core.geometry.views import host_view_poses
from tomojax.core.projections import ProjectionSource, device_source
from tomojax.geometry import grid_volume_origin
from tomojax.recon._fbp_storage import host_fbp, needs_fbp_slabs
from tomojax.recon._host_arrays import validate_host_arrays
from tomojax.recon._truncation import truncation_record
from tomojax.recon.fourier import FourierConfig, fourier_into
from tomojax.recon.planning import cuda_device, direct_devices, direct_slabs

if TYPE_CHECKING:
    from collections.abc import Generator

    import jax

    from tomojax._typed_arrays import Device
    from tomojax.core.host_volume import HostStack
    from tomojax.geometry import Detector, Grid, ScanGeometry
    from tomojax.recon.fbp import FBPConfig

    from .types import ReconstructionReport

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
    out: HostStack | None,
) -> tuple[jax.Array | HostStack, ReconstructionReport]:
    if cfg.method == "fbp":
        volume = host_fbp(geometry, grid, detector, data, cfg, out=out)
        return volume, {"config": cfg, "host_slabs": True}
    volume = fourier_into(
        geometry,
        grid,
        detector,
        data if isinstance(data, ProjectionSource) else np.asarray(data),
        config=cfg,
        out=out,
    )
    return volume, {"config": cfg, "host_slabs": True, "backend": cfg.backend}


type Band = tuple[int, int, Grid, int, int]


def _bands(
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    planes: range | None,
    workers: int,
) -> tuple[list[Band], np.ndarray, bool, bool]:
    """Output intervals and the union of measured rows contributing to their interpolation."""
    cone = is_cone_beam(geometry)
    poses = host_view_poses(geometry, len(geometry.angles))
    if poses is None:
        poses = np.asarray(
            [geometry.pose_matrix(i) for i in range(len(geometry.angles))], np.float32
        )
    oblique = not np.all(poses[:, 2, :3] == [0, 0, 1])
    axial = not (cone or getattr(geometry, "detector_roll", 0) or oblique)
    origin = grid_volume_origin(grid)
    depth = 1 if planes and planes.step > 1 else -(-grid.nz // workers)
    if workers > 1:
        from tomojax.recon.fbp_host import axial_depth

        # Return to the coordinator to checkpoint, report progress and check for a stop.
        depth = min(depth, axial_depth(grid.nz, None, maximum=16))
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

    return bands, np.flatnonzero(covered), axial, oblique


def direct_volume(
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    data: Samples,
    cfg: FBPConfig | FourierConfig,
    out: HostStack | None,
    *,
    planes: range | None,
    devices: Sequence[Device] | None,
) -> tuple[jax.Array | HostStack, ReconstructionReport]:
    """Schedule disjoint bands for each worker and sample diagnostics over their native rows."""
    workers = direct_devices(cfg, devices)
    from tomojax.backends import device_free_memory_bytes

    if cfg.method == "fbp":
        from .fbp import fbp

        with _placement(workers[0], cfg):
            if not direct_slabs(
                cfg,
                grid,
                streamed=isinstance(data, ProjectionSource),
                host_output=out is not None,
                planes=planes,
                workers=len(workers),
                free=device_free_memory_bytes,
            ):
                assert not isinstance(data, ProjectionSource)
                volume = fbp(geometry, grid, detector, data, config=cfg)
                return volume, {
                    "config": cfg,
                    "truncation": truncation_record(geometry, detector, data),
                }
    execution = (
        replace(cfg, backend="cupy" if workers else "numpy") if cfg.method == "fourier" else cfg
    )
    if cfg.method == "fourier" and workers and not isinstance(data, np.ndarray | ProjectionSource):
        data = device_source(data)  # rows stay on the device
    if cfg.method == "fourier" and workers and isinstance(data, ProjectionSource):
        from ._fourier_devices import device_volume

        volume = device_volume(geometry, grid, detector, data, cfg, out, workers, planes)
        _, rows, _, _ = _bands(geometry, grid, detector, planes, len(workers))
        record: ReconstructionReport = {
            "host_slabs": True,
            "backend": "cupy",
            "truncation": truncation_record(geometry, detector, data, rows=rows),
        }
    else:
        volume, record = _scheduled_volume(
            geometry, grid, detector, data, execution, out, planes, workers
        )
    record["config"] = cfg
    if (
        cfg.method == "fbp"
        and planes is None
        and out is None
        and not isinstance(data, ProjectionSource)
        and len(workers) > 1
    ):
        # Whole FBP results that fit the first device retain their device-array contract.
        free = device_free_memory_bytes(device=workers[0])
        if not needs_fbp_slabs(grid, free):
            import jax

            volume = jax.device_put(volume, workers[0])
    return volume, record


@contextmanager
def _placement(device: Device | None, cfg: FBPConfig | FourierConfig) -> Generator[None]:
    if device is None:
        yield
        return
    import jax

    with jax.default_device(device), cuda_device(device if cfg.method == "fourier" else None):
        yield


def _scheduled_volume(
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    data: Samples,
    cfg: FBPConfig | FourierConfig,
    out: HostStack | None,
    planes: range | None,
    workers: tuple[Device, ...],
) -> tuple[jax.Array | HostStack, ReconstructionReport]:
    """Fill independent slabs in output order and retain the acquisition's row coordinates."""
    count = max(1, len(workers))
    primary = workers[0] if workers else None
    cone = is_cone_beam(geometry)
    if planes is not None or (count > 1 and not cone):
        bands, rows, axial, oblique = _bands(geometry, grid, detector, planes, count)
        output = validate_host_arrays(data, out, grid.shape, device_input=True)
        if cfg.method == "fbp" and axial and (planes is None or planes.step == 1):
            return _axial_fbp(geometry, grid, detector, data, cfg, output, workers, rows)
        if not (
            cfg.method == "fbp"
            and not cone
            and oblique
            and isinstance(data, ProjectionSource | np.ndarray)
        ):
            return _run_bands(
                geometry,
                detector,
                data,
                cfg,
                output,
                grid,
                planes,
                workers,
                bands,
                rows,
                axial=axial,
            )
        # Oblique parallel FBP filters the full panel. Share its views for one common slab.
        out = output
    if cfg.method == "fbp" and count > 1:
        cfg = replace(cfg, devices=workers)
        if out is None:
            out = validate_host_arrays(data, out, grid.shape, device_input=True)
    with _placement(primary, cfg):
        volume, info = _solve(geometry, grid, detector, data, cfg, out)
    info["truncation"] = truncation_record(geometry, detector, data)
    return volume, info


def _axial_fbp(
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    data: Samples,
    cfg: FBPConfig | FourierConfig,
    output: HostStack,
    workers: tuple[Device, ...],
    rows: np.ndarray,
) -> tuple[HostStack, ReconstructionReport]:
    """Stream contiguous axial FBP planes from the measured rows they read, on every worker."""
    lo, hi = int(rows[0]), int(rows[-1]) + 1
    panel, pixels = detector, data
    if (lo, hi) != (0, detector.nv):
        panel = detector_band(detector, lo, hi)
        pixels = (
            data.subset(slice(None), slice(lo, hi), slice(None))
            if isinstance(data, ProjectionSource)
            else data[:, lo:hi]
        )
    primary = workers[0] if workers else None
    with _placement(primary, cfg):
        volume, info = _solve(
            geometry, grid, panel, pixels, replace(cfg, devices=workers or None), output
        )
    if len(workers) > 1 and progress.previewing():
        from tomojax.core.host_volume import mapped
        from tomojax.core.registration import planes as preview_planes

        progress.preview(lambda: preview_planes(mapped(output), grid), final=True)
    info["truncation"] = truncation_record(
        geometry, detector, data, rows=None if len(rows) == detector.nv else rows
    )
    return output, info


def _run_bands(
    geometry: ScanGeometry,
    detector: Detector,
    data: Samples,
    cfg: FBPConfig | FourierConfig,
    output: HostStack,
    grid: Grid,
    planes: range | None,
    workers: tuple[Device, ...],
    bands: list[Band],
    rows: np.ndarray,
    *,
    axial: bool,
) -> tuple[HostStack, ReconstructionReport]:
    """Schedule disjoint detector or output bands and checkpoint completed groups."""
    count = max(1, len(workers))

    def solve(index: int) -> ReconstructionReport:
        z, stop, slab, lo, hi = bands[index]
        device = workers[index % count] if workers else None
        panel, pixels = detector, data
        if axial:
            panel = detector_band(detector, lo, hi)
            pixels = (
                data.subset(slice(None), slice(lo, hi), slice(None))
                if isinstance(data, ProjectionSource)
                else data[:, lo:hi]
            )
        config = replace(cfg, devices=(device,)) if cfg.method == "fbp" and device else cfg
        with (
            _placement(device, cfg),
            checkpoint.suspended(),
        ):
            _, info = _solve(geometry, slab, panel, pixels, config, output[z:stop])
        return info

    info: ReconstructionReport = {"host_slabs": True}
    parallel = len(workers) > 1 and len(bands) > 1
    with (
        progress.task("reconstruct", cfg.method, len(bands), "slabs")
        if parallel
        else nullcontext(),
        checkpoint.slabs(output) as finished,
        data.prefetch(int(rows[0]), int(rows[-1]) + 1)
        if parallel
        and axial
        and isinstance(data, ProjectionSource)
        and (not planes or planes.step == 1)
        else nullcontext() as binding,
        ThreadPoolExecutor(count) if parallel else nullcontext() as pool,
    ):
        if parallel:
            from tomojax.core.devices import announce

            announce(workers[: len(bands)])
        for start in range(0, len(bands), count):
            progress.check_canceled()
            group = range(start, min(start + count, len(bands)))
            pending = [i for i in group if not finished.finished(*bands[i][:2])]
            results = (
                map(solve, pending)
                if pool is None
                else pool.map(
                    lambda i: binding.copy().run(solve, i) if binding is not None else solve(i),
                    pending,
                )
            )
            for i, record in zip(pending, results, strict=True):
                info.update(record)
                finished.add(*bands[i][:2])
                if parallel:
                    progress.step("slabs")
                progress.check_canceled()
        if parallel and progress.previewing():
            from tomojax.core.host_volume import mapped
            from tomojax.core.registration import planes as preview_planes

            progress.preview(lambda: preview_planes(mapped(output), grid), final=True)

    return output, {
        **info,
        "config": cfg,
        "truncation": truncation_record(
            geometry, detector, data, rows=None if len(rows) == detector.nv else rows
        ),
    }
