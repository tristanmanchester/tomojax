"""Estimate logical working arrays before dispatch and sample the selected allocator."""

from __future__ import annotations

import math
from time import time
from typing import TYPE_CHECKING

from tomojax._typed_arrays import device_id
from tomojax.wire.resources import Placement, Snapshot

if TYPE_CHECKING:
    from tomojax._loading.loader import Frames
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
    from tomojax._workflow.smooth_alignment import CenterSelection
    from tomojax.backends import device_free_memory_bytes
    from tomojax.core.devices import as_devices, current_device
    from tomojax.core.host_volume import host_available_memory_bytes

    clock = time()
    if isinstance(plan, CenterSelection):
        return (Snapshot(clock, "cpu:0", "host", None, None, host_available_memory_bytes()),)
    if isinstance(plan, ResolvedReconstruction):
        if devices is None:
            devices = as_devices(getattr(plan.config, "devices", None))
        if plan.method == "fourier":
            from tomojax.recon.planning import fourier_snapshot

            return fourier_snapshot(plan.config.backend, devices, clock)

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
            from importlib.util import find_spec

            from tomojax.core.backend_policy import cuda_backend, cupy_available_bytes

            if cuda_backend(device.platform) and find_spec("cupy") is not None:
                import cupy

                with cupy.cuda.Device(device.local_hardware_id):
                    if cupy.cuda.is_available():
                        result.append(
                            Snapshot(
                                clock, device_id(device), "cupy", None, None, cupy_available_bytes()
                            )
                        )
    return tuple(result)


def raw_placement(
    frames: Frames, plan: ResolvedReconstruction, snapshot: tuple[Snapshot, ...] | None
) -> Placement:
    """Estimate the direct raw-file solve with the same device and row limits it will use."""
    import numpy as np

    from tomojax.core.backend_policy import cuda_backend
    from tomojax.corrections.api import raw_cache_bytes
    from tomojax.geometry import ParallelGeometry
    from tomojax.recon import FBPConfig, FourierConfig
    from tomojax.recon.api import raw_slab_devices
    from tomojax.recon.planning import raw_slab_storage

    geometry, cfg = plan.scan.geometry, plan.config
    assert isinstance(geometry, ParallelGeometry)
    assert isinstance(cfg, FBPConfig | FourierConfig)
    if geometry.detector_roll:
        return estimate(plan.scan, plan, sample(plan) if snapshot is None else snapshot)
    if snapshot is None:
        devices = raw_slab_devices(geometry, cfg)
        if (
            devices
            and isinstance(cfg, FBPConfig)
            and (cfg.backend == "jax" or not cuda_backend(devices[0].platform))
        ):
            devices = devices[:1]
        snapshot = sample(plan, devices=devices)
    counts = frames.counts
    sets = 1 if frames.flat_positions is None else len(np.unique(frames.flat_positions))
    # Float32 flat sets and dark image, plus the usable-pixel mask.
    fields = (4 * (sets + 1) + 1) * geometry.detector.nv * geometry.detector.nu
    return raw_slab_storage(
        cfg, geometry, raw_cache_bytes(counts) + fields, np.dtype(counts.dtype).itemsize, snapshot
    )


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
    from tomojax._workflow.smooth_alignment import CenterSelection, JointSelection

    views, rows, cols = scan.projections.shape
    hosts = views * rows * cols * scan.projections.dtype.itemsize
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
    if isinstance(plan, JointSelection):
        # Levels execute in sequence and keep their host observations for the solve.
        if plan.kept is not None:
            views = len(plan.kept)
            hosts += views * rows * cols * scan.projections.dtype.itemsize
        bins = [level.binning for level in plan.schedule.levels]
        data = [4 * views * (rows // b) * (cols // b) for b in bins]
        hosts += 2 * sum(data)
        # Image state and the observation, precision, prediction and derivative stacks.
        state = max(
            4 * math.prod(level.grid.shape) * 6 + pixels * 8
            for level, pixels in zip(plan.schedule.levels, data, strict=True)
        )
        slabbed = available is not None and state > available
        return Placement(
            devices,
            "slabbed" if slabbed else "resident",
            hosts + (max(data) if slabbed else 0),
            state,
            snapshot,
        )

    from tomojax.recon.planning import inversion_storage

    return inversion_storage(
        plan.config,
        plan.scan.geometry,
        scan.projections,
        snapshot,
        warm_start=plan.warm_start,
    )
