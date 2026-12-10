"""Estimate logical working arrays before dispatch and sample the selected allocator."""

from __future__ import annotations

import math
from time import time
from typing import TYPE_CHECKING

from tomojax._typed_arrays import device_id
from tomojax.wire.resources import Placement, Snapshot

if TYPE_CHECKING:
    from tomojax._scan.model import Scan
    from tomojax._typed_arrays import Device
    from tomojax._workflow.planning import ResolvedReconstruction
    from tomojax._workflow.smooth_alignment import CenterSelection, JointSelection


def sample(
    plan: CenterSelection | JointSelection | ResolvedReconstruction | None = None,
    *,
    devices: tuple[Device, ...] | None = None,
) -> tuple[Snapshot, ...]:
    """Sample only on the execution thread. CPU availability is host/cgroup room."""
    from tomojax._workflow.planning import ResolvedReconstruction
    from tomojax.backends import device_free_memory_bytes
    from tomojax.core.devices import as_devices, current_device
    from tomojax.core.host_volume import host_available_memory_bytes

    clock = time()
    if isinstance(plan, ResolvedReconstruction):
        from tomojax.recon import FBPConfig, FourierConfig
        from tomojax.recon.planning import direct_devices

        if isinstance(plan.config, FBPConfig | FourierConfig):
            devices = direct_devices(plan.config, devices or plan.devices)
        elif devices is None:
            devices = as_devices(getattr(plan.config, "devices", None))
        if plan.method == "fourier":
            from tomojax.recon.planning import fourier_snapshot

            return fourier_snapshot(devices, clock)
    elif plan is not None:
        from tomojax._workflow.smooth_alignment import CenterSelection

        if isinstance(plan, CenterSelection):
            return (Snapshot(clock, "cpu:0", "host", None, None, host_available_memory_bytes()),)

    result = []
    for device in devices or (current_device(),):
        stats = getattr(device, "memory_stats", dict)() or {}
        result.append(
            Snapshot(
                clock,
                device_id(device),
                "host" if device.platform == "cpu" else "jax",
                stats.get("bytes_in_use"),
                stats.get("peak_bytes_in_use"),
                device_free_memory_bytes(device=device),
            )
        )
        if (
            isinstance(plan, ResolvedReconstruction)
            and device.platform == "gpu"
            and plan.method in {"cgls", "sirt", "mlem"}
            and plan.config.backend != "jax"
        ):
            result.extend(_cupy_snapshots(device, clock))
    return tuple(result)


def _cupy_snapshots(device: Device, clock: float) -> list[Snapshot]:
    """CuPy's free memory on a GPU whose iterative solvers allocate through CuPy."""
    from importlib.util import find_spec

    from tomojax.core.backend_policy import cuda_backend, cupy_available_bytes

    if not cuda_backend(device.platform) or find_spec("cupy") is None:
        return []
    import cupy

    with cupy.cuda.Device(device.local_hardware_id):
        if not cupy.cuda.is_available():
            return []
        return [Snapshot(clock, device_id(device), "cupy", None, None, cupy_available_bytes())]


def estimate(
    scan: Scan,
    plan: CenterSelection | JointSelection | ResolvedReconstruction,
    snapshot: tuple[Snapshot, ...],
) -> Placement:
    """Project logical storage from the resolved work against a fixed sample.

    Count FP32 image and projection arrays. Batch and slab sizes limit projected
    transfers. Runtime compilation, allocator fragmentation and external allocations
    can change the eventual strategy and peak.
    """
    from tomojax._workflow.planning import ResolvedReconstruction

    if isinstance(plan, ResolvedReconstruction):
        from tomojax.recon.planning import inversion_storage

        geometry = plan.scan.geometry
        if plan.planes is not None and plan.method in {"fbp", "fourier"}:
            from tomojax._scan.model import rebuild

            geometry = rebuild(geometry, grid=plan.output_grid)
        return inversion_storage(
            plan.config,
            geometry,
            scan.projections,
            snapshot,
            planes=plan.planes,
            warm_start=plan.warm_start,
            host_output=plan.output == "array" or plan.direct_to_file,
        )
    from tomojax._workflow.smooth_alignment import CenterSelection

    views, rows, cols = scan.projections.shape
    from tomojax.core.projections import ProjectionSource

    hosts = 0 if isinstance(scan.projections, ProjectionSource) else scan.projections.nbytes
    devices = tuple(item.device for item in snapshot)
    available = min((s.available for s in snapshot if s.available is not None), default=None)
    if isinstance(plan, CenterSelection):
        # Sample up to two interpolation neighbors at either end of every pair, in FP64.
        work = 8 * min(views, len(plan.samples) * 4) * min(rows, 64) * cols
        if plan.focus is not None:
            n = cols // plan.focus.binning
            # Fourier grid and FFT scratch, sampled profiles and native gradient blocks.
            sampled = len(plan.focus.views)
            work += 128 * (2 * n) ** 2 + 8 * cols * (2 * sampled + 48 * min(rows, 64))
            work += 256 * sampled * min(cols, 128)  # Angular spectra and tapered FFT workspace.
            # The opposing profiles, angular interpolation, and filtered columns of one row.
            work = max(work, 8 * 8 * plan.turn_pairs * cols)
        return Placement(devices, "resident", hosts + work, 0, snapshot)
    # Levels execute in sequence and keep their host observations for the solve.
    if plan.kept is not None:
        views = len(plan.kept)
        if not isinstance(scan.projections, ProjectionSource):
            hosts += views * rows * cols * scan.projections.dtype.itemsize
    bins = [level.binning for level in plan.schedule.levels]
    data = [4 * views * (rows // b) * (cols // b) for b in bins]
    host_work = 2 * sum(data)
    # Image state and the observation, precision, prediction and derivative stacks.
    state = max(
        4 * math.prod(level.grid.shape) * 6 + pixels * 8
        for level, pixels in zip(plan.schedule.levels, data, strict=True)
    )
    extra, exterior_device = plan.sampled_workspace(scan, available)
    host_work += extra
    state = max(state, exterior_device)
    if plan.survey:
        from tomojax._workflow.smooth_alignment import survey_memory

        scratch, cells = survey_memory(scan, views, plan.config)
        host_work = max(host_work, scratch)
        state = max(state, 4 * cells * 6 + max(data) * 8)
    slabbed = available is not None and state > available
    return Placement(
        devices,
        "slabbed" if slabbed else "resident",
        hosts + host_work + (max(data) if slabbed else 0),
        state,
        snapshot,
    )
