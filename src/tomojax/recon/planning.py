"""Estimate the storage of an inversion from its resolved acquisition and memory sample."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from tomojax.core.projections import ProjectionSource
from tomojax.wire.resources import Placement, Snapshot

if TYPE_CHECKING:
    import jax

    from tomojax._typed_arrays import Device
    from tomojax.geometry import Detector, Grid, ParallelGeometry, ScanGeometry
    from tomojax.recon.api import MethodConfig

    from .cgls import CGLSConfig
    from .fbp import FBPConfig
    from .fourier import FourierConfig
    from .mlem import MLEMConfig
    from .sirt import SIRTConfig


def prediction_block_views(geometry: ScanGeometry, config: MethodConfig) -> int | None:
    """JAX forward block width to preserve when changing the prediction output shape."""
    from tomojax.core.devices import as_devices
    from tomojax.core.geometry.cone import is_cone_beam

    from ._backend import reconstruction_backend
    from ._operators import PROJECTOR_BLOCK_VIEWS
    from .fbp import FBPConfig
    from .fourier import FourierConfig

    # Analytic inverses predict with the ordinary single-device Projector.
    analytic = isinstance(config, FBPConfig | FourierConfig)
    backend = "auto" if analytic else config.backend
    if reconstruction_backend(backend, cone=is_cone_beam(geometry), context="evaluate") == "cuda":
        return None
    devices = None if analytic else as_devices(getattr(config, "devices", None))
    return PROJECTOR_BLOCK_VIEWS * (len(devices) if devices else 1)


def fourier_snapshot(
    backend: str, devices: tuple[Device, ...] | None, clock: float
) -> tuple[Snapshot, ...]:
    """Sample the Fourier allocator on the same CUDA ordinals as the selected solvers."""
    from tomojax._typed_arrays import device_id
    from tomojax.core.host_volume import host_available_memory_bytes

    from ._fourier_backend import fourier_device_memory, resolve_fourier_backend
    from ._slab_dispatch import cuda_device

    with cuda_device(devices[0] if devices and backend != "numpy" else None):
        if resolve_fourier_backend(backend) == "numpy":
            return (Snapshot(clock, "cpu:0", "host", None, None, host_available_memory_bytes()),)
        samples: list[Snapshot] = []
        for device in devices or (None,):
            with cuda_device(device):
                ordinal, free = fourier_device_memory()
            name = device_id(device) if device else f"gpu:{ordinal}"
            samples.append(Snapshot(clock, name, "cuda_driver", None, None, free))
        return tuple(samples)


def _fourier_storage(
    grid: Grid,
    detector: Detector,
    views: int,
    requested: int | None,
    *,
    cpu: bool,
    room: int | None,
) -> tuple[int, int]:
    from ._fourier_backend import fourier_slab_depth
    from ._fourier_grid import transform_grid

    depth = fourier_slab_depth(
        grid, detector, requested, "numpy" if cpu else "cupy", available=room
    )
    shape, _ = transform_grid(grid, detector)
    return depth, depth * (16 * math.prod(shape) + 4 * views * detector.nu)


def raw_slab_storage(
    cfg: FBPConfig | FourierConfig,
    geometry: ParallelGeometry,
    host_inputs: int,
    raw_itemsize: int,
    snapshot: tuple[Snapshot, ...],
) -> Placement:
    """Count raw blocks, queued output slabs and the working arrays of one axial solver."""
    from .fbp_host import axial_depth, slab_layout
    from .fourier import FourierConfig

    grid, detector, views = geometry.grid, geometry.detector, len(geometry.angles)
    cpu = all(s.scope == "host" for s in snapshot)
    if isinstance(cfg, FourierConfig):
        depth, working = _fourier_storage(
            grid,
            detector,
            views,
            cfg.slices_per_batch,
            cpu=cpu,
            room=snapshot[0].available if snapshot else None,
        )
        rows = min(detector.nv, math.ceil((depth - 1) * grid.vz / detector.dv) + 2)
    else:
        depth = axial_depth(grid.nz, None, maximum=8)
        _, local, _, _, _ = slab_layout(grid, detector, depth)
        rows = local.nv
        working = 4 * views * rows * local.nu  # filtered views for the slab
    cards = tuple(dict.fromkeys(s.device for s in snapshot))[: math.ceil(grid.nz / depth)]
    plane_stack = 4 * depth * grid.nx * grid.ny
    # Two corrected inputs and output slabs can be in flight on each worker.
    working += (raw_itemsize + 8) * views * rows * detector.nu + 2 * plane_stack
    writers = len(cards) if len(cards) > 1 else 0
    host = host_inputs + (1 + 2 * max(1, len(cards)) + writers) * plane_stack
    return Placement(
        cards, "slabbed", host + (working if cpu else 0), 0 if cpu else working, snapshot
    )


def inversion_storage(
    cfg: MethodConfig,
    geometry: ScanGeometry,
    data: np.ndarray | jax.Array | ProjectionSource,
    snapshot: tuple[Snapshot, ...],
    *,
    warm_start: bool,
) -> Placement:
    """Estimate host and device bytes from the arrays and the current placement policy."""
    grid, detector = geometry.grid, geometry.detector
    views, rows, cols = map(int, data.shape)
    if isinstance(data, ProjectionSource):
        data = np.broadcast_to(np.float32(0), data.shape)
    hosts = data.nbytes
    projections = 4 * views * rows * cols
    devices = tuple(dict.fromkeys(s.device for s in snapshot))
    room = snapshot[0].available if snapshot else None
    gpu = bool(devices and devices[0].startswith("gpu:"))
    pool = next((s.available for s in snapshot if s.scope == "cupy"), room)
    volume = 4 * math.prod(grid.shape)
    resident = _recon_bytes(cfg, volume, projections, grid, data.shape)
    if cfg.method == "fourier":
        cpu = all(s.scope == "host" for s in snapshot)
        _, buffers = _fourier_storage(
            grid, detector, views, getattr(cfg, "slices_per_batch", None), cpu=cpu, room=room
        )
        return Placement(
            devices,
            "slabbed",
            hosts + volume + (buffers if cpu else 0),
            0 if cpu else buffers,
            snapshot,
        )
    from .cgls import CGLSConfig
    from .fbp import FBPConfig
    from .fista_tv import FISTAConfig, fista_view_batch
    from .mlem import MLEMConfig
    from .sirt import SIRTConfig

    if isinstance(cfg, FBPConfig):
        from ._fbp_storage import needs_fbp_slabs

        slabbed = needs_fbp_slabs(geometry, grid, room)
    elif isinstance(cfg, SIRTConfig | MLEMConfig):
        slabbed = _algebraic_slabs(cfg, geometry, views, room, pool, gpu=gpu, warm_start=warm_start)
    elif isinstance(cfg, CGLSConfig):
        slabbed = _cgls_slabs(cfg, geometry, data, room, pool, gpu=gpu, warm_start=warm_start)
    elif isinstance(cfg, FISTAConfig):
        from ._fista_host import fista_host_required

        slabbed = gpu and fista_host_required(
            geometry, grid, data, cfg, room, warm_start=warm_start
        )
    else:
        # SPDHG can stream its measurements and data duals; the primal volume is resident.
        slabbed = False
    batch = (
        fista_view_batch(cfg, views)
        if isinstance(cfg, FISTAConfig)
        else min(views, getattr(cfg, "views_per_batch", getattr(cfg, "views_per_block", views)))
    )
    working = (
        min(resident, max(volume // grid.nz, 4 * batch * rows * cols) * 4) if slabbed else resident
    )
    if not isinstance(cfg, FBPConfig) and cfg.exterior == "cylinder":
        from ._exterior import storage

        auxiliary_host, auxiliary_device = storage(
            geometry, grid, detector, views, pool if gpu else None
        )
        # The auxiliary solve ends before the fine solve. Device inputs are still
        # owned by the caller while the corrected copy is fitted.
        retained = projections if not isinstance(data, np.ndarray) else 0
        working = max(working + retained, auxiliary_device + 2 * retained)
        hosts += max(auxiliary_host, projections + (volume if slabbed else 0))
    elif slabbed:
        hosts += volume
    return Placement(
        devices,
        "slabbed" if slabbed else "resident",
        hosts,
        working,
        snapshot,
    )


def _algebraic_slabs(
    cfg: SIRTConfig | MLEMConfig,
    geometry: ScanGeometry,
    views: int,
    free: int | None,
    pool: int | None,
    *,
    gpu: bool,
    warm_start: bool,
) -> bool:
    from tomojax.core.cone import cone_model

    from ._axial_slabs import axial_slab_depth
    from ._backend import reconstruction_backend
    from ._cone_slabs import (
        algebraic_sweep,
        cone_windows,
        cuda_slab_depth,
        needs_volume_sweeps,
        resident_sweep_depth,
    )

    grid, detector = geometry.grid, geometry.detector
    model = cone_model(geometry, detector)
    if model is None:
        return (
            axial_slab_depth(
                geometry,
                grid,
                detector,
                views,
                cfg,
                free,
                additive=cfg.method == "mlem" and cfg.exterior == "cylinder",
            )
            is not None
        )
    if (
        not gpu
        or not needs_volume_sweeps(grid, cfg, free)
        or reconstruction_backend(cfg.backend, cone=True, context="reconstruct") != "cuda"
    ):
        return False
    windows = cone_windows(geometry, grid, detector, model, views, common_height=False)
    sweep = algebraic_sweep(
        cfg,
        views,
        host_output=False,
        warm_start=warm_start,
        additive=cfg.method == "mlem" and cfg.exterior == "cylinder",
    )
    if pool is None:
        return True
    return (
        resident_sweep_depth(
            grid, sweep["resident"], lambda: cuda_slab_depth(windows, grid, free=pool, **sweep)
        )
        is None
    )


def _cgls_slabs(
    cfg: CGLSConfig,
    geometry: ScanGeometry,
    data: np.ndarray | jax.Array,
    free: int | None,
    pool: int | None,
    *,
    gpu: bool,
    warm_start: bool,
) -> bool:
    from tomojax.core.geometry.cone import is_cone_beam

    from ._backend import reconstruction_backend
    from ._cgls_cuda import available, native_fits
    from ._cgls_host import host_sweep_supported
    from ._cone_slabs import needs_volume_sweeps
    from ._fbp_storage import needs_fbp_slabs

    grid = geometry.grid
    cone = is_cone_beam(geometry)
    if (
        not gpu
        or not needs_volume_sweeps(grid, cfg, free)
        or reconstruction_backend(cfg.backend, cone=cone, context="cgls") != "cuda"
    ):
        return False
    canonical = not getattr(geometry, "detector_roll", 0.0)
    host_initial = not warm_start or needs_fbp_slabs(geometry, grid, free)
    if available(
        geometry, data, cfg, host_initial=host_initial, canonical=canonical
    ) and native_fits(cfg, grid, data.shape, pool):
        return False
    return host_sweep_supported(cfg, shared=cfg.devices is not None, cone=cone, parallel=canonical)


def _recon_bytes(
    config: MethodConfig, volume: int, projections: int, grid: Grid, shape: tuple[int, ...]
) -> int:
    """Resident working set including the iterate, auxiliary volumes and measured views."""
    match config.method:
        case "cgls":
            from tomojax.recon.cgls import resident_bytes

            return resident_bytes(grid, shape)
        case "sirt" | "mlem":
            from ._axial_slabs import axial_workspace

            return int(
                axial_workspace(
                    config,
                    volume,
                    projections,
                    additive=config.method == "mlem" and config.exterior == "cylinder",
                )
            )
        case "spdhg":
            return (3 + 3 * (config.tv_weight != 0)) * volume + 2 * projections
        case "fista":
            return (4 + 4 * (config.tv_weight != 0)) * volume + 2 * projections
        case "fbp" | "fourier":
            return volume + 2 * projections


def hold_measurements(
    projections: np.ndarray | jax.Array | ProjectionSource,
    cfg: MethodConfig,
    grid: Grid,
    *,
    host_output: bool,
) -> np.ndarray | jax.Array:
    """Hold corrected data once when the repeated-pass solver has requested it."""
    if not isinstance(projections, ProjectionSource):
        return projections
    from ._fbp_storage import first_device
    from ._host_arrays import check_measurements

    size = _recon_bytes(cfg, 4 * math.prod(grid.shape), projections.nbytes, grid, projections.shape)
    with first_device(cfg):
        data = projections.held(
            device_bytes=None if host_output or getattr(cfg, "stream", False) else size
        )
    check_measurements(data, cfg.method)
    return data
