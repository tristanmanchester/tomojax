"""Estimate the storage of an inversion from its resolved acquisition and memory sample."""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import TYPE_CHECKING

import numpy as np

from tomojax.core.projections import ProjectionSource
from tomojax.wire.resources import Placement, Snapshot

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    import jax

    from tomojax._typed_arrays import Device
    from tomojax.geometry import Grid, ScanGeometry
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


@contextmanager
def cuda_device(device: Device | None) -> Generator[None]:
    """Use the same CUDA ordinal for CuPy planning and execution as for JAX rows."""
    if device is None or device.platform != "gpu":
        yield
        return
    from importlib.util import find_spec

    from tomojax.core.backend_policy import cuda_backend

    if not cuda_backend(device.platform) or find_spec("cupy") is None:
        yield
        return
    from cupy.cuda import Device as CudaDevice

    with CudaDevice(device.local_hardware_id):
        yield


def direct_devices(
    config: FBPConfig | FourierConfig, requested: Sequence[Device] | None = None
) -> tuple[Device, ...]:
    """Devices assigned direct output bands, or an empty tuple for a NumPy Fourier solve."""
    if config.method == "fourier" and config.backend == "numpy":
        return ()
    from tomojax.core.devices import as_devices, local_devices, shared_devices

    explicit = as_devices(config.devices) if config.method == "fbp" else None
    named = explicit or as_devices(requested) or shared_devices()
    devices = named or local_devices()
    if config.method == "fourier":
        from ._fourier_backend import resolve_fourier_backend

        # Device discovery may leave CUDA on any of the local GPUs. An automatic
        # run owns bands on all eligible devices, including that current ordinal.
        with cuda_device(named[0] if named else None):
            if resolve_fourier_backend(config.backend, devices=devices) == "numpy":
                return ()
    # Logical JAX CPU devices share the host thread pool.
    return devices if named or devices[0].platform == "gpu" else devices[:1]


def fourier_snapshot(devices: tuple[Device, ...] | None, clock: float) -> tuple[Snapshot, ...]:
    """Sample the Fourier allocator on the same CUDA ordinals as the selected solvers."""
    from tomojax.core.host_volume import host_available_memory_bytes

    from ._fourier_backend import fourier_device_memory

    if not devices:
        return (Snapshot(clock, "cpu:0", "host", None, None, host_available_memory_bytes()),)
    samples: list[Snapshot] = []
    for device in devices:
        with cuda_device(device):
            ordinal, free = fourier_device_memory()
        samples.append(Snapshot(clock, f"gpu:{ordinal}", "cuda_driver", None, None, free))
    return tuple(samples)


def _source_slab_storage(
    cfg: FBPConfig | FourierConfig,
    geometry: ScanGeometry,
    snapshot: tuple[Snapshot, ...],
) -> Placement:
    """Estimate the corrected detector bands and solver buffers in flight on each worker."""
    from tomojax.core.geometry.views import stack_view_poses

    from .fbp_host import FBPHostConfig, axial_depth, slab_layout
    from .fourier import FourierConfig

    grid, detector, views = geometry.grid, geometry.detector, len(geometry.angles)
    from tomojax.core.geometry.cone import is_cone_beam

    poses = np.asarray(stack_view_poses(geometry, views))
    shifts = poses[:, 2, 3]
    axial = np.all(poses[:, 2, :3] == [0, 0, 1])
    cpu = all(s.scope == "host" for s in snapshot)
    if isinstance(cfg, FourierConfig):
        from ._fourier_backend import fourier_slab_depth
        from ._fourier_grid import transform_grid

        depth = fourier_slab_depth(
            grid,
            detector,
            cfg.slices_per_batch,
            "numpy" if cpu else "cupy",
            available=snapshot[0].available if snapshot else None,
        )
        shape, _ = transform_grid(grid, detector)
        working = depth * (16 * math.prod(shape) + 4 * views * detector.nu)
        span = ((depth - 1) * grid.vz + float(np.ptp(shifts))) / detector.dv
        rows = min(detector.nv, math.ceil(span) + 2)
    elif is_cone_beam(geometry):
        from .fdk import FDKConfig, slab_depth, storage_rows

        room = min((s.available for s in snapshot if s.available), default=2 << 30)
        workers = max(1, len({s.device for s in snapshot}))
        depth = slab_depth(grid, workers, room, None)
        rows = max(
            hi - lo
            for lo, hi in (
                storage_rows(geometry, grid, detector, poses, z, min(z + depth, grid.nz))
                for z in range(0, grid.nz, depth)
            )
        )
        views = min(views, FDKConfig().views_per_batch)
        working = 4 * views * rows * detector.nu
    else:
        depth = axial_depth(grid.nz, None)
        _, local, _, _, _ = slab_layout(grid, detector, depth, shifts)
        rows = local.nv if axial else detector.nv
        # An oblique FBP slab filters batches of whole views.
        if not axial:
            views = min(views, FBPHostConfig().views_per_batch)
        working = 4 * views * rows * local.nu
    if getattr(geometry, "detector_roll", 0):
        # A horizontal filtering chord can span the height of the native panel.
        rows = detector.nv
    cards = tuple(dict.fromkeys(s.device for s in snapshot))[: grid.nz]
    plane_stack = 4 * depth * grid.nx * grid.ny
    # Two corrected inputs and output slabs can be in flight on each worker.
    row_buffers = 8 * views * rows * detector.nu
    working += 2 * plane_stack
    writers = len(cards) if len(cards) > 1 else 0
    host = max(1, len(cards)) * row_buffers + (1 + 2 * max(1, len(cards)) + writers) * plane_stack
    return Placement(
        cards, "slabbed", host + (working if cpu else 0), 0 if cpu else working, snapshot
    )


def projection_model(cfg: MethodConfig, geometry: ScanGeometry) -> str:
    """Identify the reconstruction's data model in the checkpoint fingerprint."""
    if cfg.method == "fista":
        from ._lamino_orbit import circular_oblique

        if circular_oblique(geometry, cfg):
            return "oblique_ray_background_v2"
    return "continued_horizontal_chords_v3"


def direct_slabs(
    cfg: FBPConfig | FourierConfig,
    grid: Grid,
    *,
    streamed: bool,
    host_output: bool,
    planes: range | None,
    workers: int,
    free: Callable[[], int | None],
) -> bool:
    """Select the slab route for a direct solve from its output, input and device budget."""
    from ._fbp_storage import needs_fbp_slabs

    return (
        cfg.method == "fourier"
        or streamed
        or host_output
        or planes is not None
        or workers > 1
        or needs_fbp_slabs(grid, free())
    )


def inversion_storage(
    cfg: MethodConfig,
    geometry: ScanGeometry,
    data: np.ndarray | jax.Array | ProjectionSource,
    snapshot: tuple[Snapshot, ...],
    *,
    planes: range | None,
    warm_start: bool,
    host_output: bool = False,
) -> Placement:
    """Estimate host and device bytes from the arrays and the current placement policy."""
    import msgspec

    output_bytes = 0
    if cfg.method == "fista":
        from ._fista_axial import largest_band, supports_window, uses_automatic_bands, window
        from ._lamino_orbit import Orbit, circular_oblique

        grid = geometry.grid
        if circular_oblique(geometry, cfg):
            requested = range(grid.nz) if planes is None else planes
            orbit = Orbit.for_scan(
                geometry, grid, geometry.detector, exterior=cfg.exterior == "cylinder"
            )
            depth = max(len(band.context) for band in orbit.sections(cfg, grid.nz, requested))
            mx, my = orbit.lateral_margin(grid, depth)
            band = 4 * depth * (grid.nx + 2 * mx) * (grid.ny + 2 * my)
            coarse = 4 * math.prod(orbit.wide.shape)
            views = len(geometry.angles)
            sampled = 4 * orbit.samples(views) * orbit.detector.nv * orbit.detector.nu
            projections = 4 * math.prod(data.shape)
            # Initial volume, iterates, gradients, angular anchor and TV duals.
            working = max(10 * coarse + 2 * sampled, 10 * band + 2 * projections)
            # Residual and local target coexist. Caller-owned measurements may also be resident.
            host = 2 * projections + coarse + band + 4 * len(requested) * grid.nx * grid.ny
            if not isinstance(data, ProjectionSource):
                host += data.nbytes
            cards = tuple(dict.fromkeys(s.device for s in snapshot))
            gpu = any(d.startswith("gpu:") for d in cards)
            return Placement(
                cards, "slabbed", host if gpu else host + working, working if gpu else 0, snapshot
            )
        if uses_automatic_bands(geometry, grid, geometry.detector, cfg):
            requested = range(grid.nz) if planes is None else planes
            output_bytes = 4 * len(requested) * grid.nx * grid.ny
            geometry, data = largest_band(geometry, data, cfg, requested)
        elif planes is not None and supports_window(geometry, grid, geometry.detector, cfg):
            geometry, data, _ = window(geometry, data, cfg, planes)
    from .fbp import FBPConfig
    from .fourier import FourierConfig

    streamed = isinstance(data, ProjectionSource)
    devices = tuple(dict.fromkeys(s.device for s in snapshot))
    if isinstance(cfg, FBPConfig | FourierConfig):
        if not direct_slabs(
            cfg,
            geometry.grid,
            streamed=streamed,
            host_output=host_output,
            planes=planes,
            workers=len(devices),
            free=lambda: snapshot[0].available if snapshot else None,
        ):
            volume = 4 * math.prod(geometry.grid.shape)
            return Placement(
                devices, "resident", data.nbytes, volume + 8 * math.prod(data.shape), snapshot
            )
        placement = _source_slab_storage(cfg, geometry, snapshot)
        return (
            placement
            if streamed
            else msgspec.structs.replace(placement, host_bytes=placement.host_bytes + data.nbytes)
        )
    if isinstance(data, ProjectionSource):
        data = np.broadcast_to(np.float32(0), data.shape)
    placement = _held_storage(
        cfg,
        geometry,
        data,
        snapshot,
        devices,
        warm_start=warm_start,
        automatic_band=bool(output_bytes),
        host_output=host_output and planes is None,
    )
    return (
        msgspec.structs.replace(
            placement, strategy="slabbed", host_bytes=placement.host_bytes + output_bytes
        )
        if output_bytes
        else placement
    )


def _held_storage(
    cfg: MethodConfig,
    geometry: ScanGeometry,
    data: np.ndarray | jax.Array,
    snapshot: tuple[Snapshot, ...],
    devices: tuple[str, ...],
    *,
    warm_start: bool,
    automatic_band: bool,
    host_output: bool,
) -> Placement:
    grid, detector = geometry.grid, geometry.detector
    views, rows, cols = map(int, data.shape)
    hosts = data.nbytes
    projections = 4 * views * rows * cols
    room = snapshot[0].available if snapshot else None
    gpu = bool(devices and devices[0].startswith("gpu:"))
    pool = next((s.available for s in snapshot if s.scope == "cupy"), room)
    volume = 4 * math.prod(grid.shape)
    resident = _recon_bytes(
        cfg, volume, projections, grid, data.shape, automatic_band=automatic_band
    )
    from .cgls import CGLSConfig
    from .fista_tv import FISTAConfig, fista_view_batch
    from .mlem import MLEMConfig
    from .sirt import SIRTConfig

    if isinstance(cfg, CGLSConfig):
        slabbed = _cgls_slabs(
            cfg, geometry, data, room, pool, gpu=gpu, warm_start=warm_start, host_output=host_output
        )
    elif host_output:
        slabbed = True
    elif isinstance(cfg, SIRTConfig | MLEMConfig):
        slabbed = _algebraic_slabs(cfg, geometry, views, room, pool, gpu=gpu, warm_start=warm_start)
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
    if cfg.exterior == "cylinder":
        from .exterior import storage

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
        host_volumes,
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
    if not gpu or not host_volumes(
        grid,
        cfg,
        reconstruction_backend(cfg.backend, cone=True, context="reconstruct"),
        available=lambda: free,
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
    return resident_sweep_depth(windows, grid, free=pool, **sweep) is None


def _cgls_slabs(
    cfg: CGLSConfig,
    geometry: ScanGeometry,
    data: np.ndarray | jax.Array,
    free: int | None,
    pool: int | None,
    *,
    gpu: bool,
    warm_start: bool,
    host_output: bool,
) -> bool:
    from tomojax.core.geometry.cone import is_cone_beam

    from ._backend import reconstruction_backend
    from ._cgls_cuda import available, native_fits
    from ._cgls_host import host_sweep_required
    from ._fbp_storage import needs_fbp_slabs

    grid = geometry.grid
    cone = is_cone_beam(geometry)
    canonical = not getattr(geometry, "detector_roll", 0.0)
    backend = reconstruction_backend(cfg.backend, cone=cone, context="cgls") if gpu else "jax"
    if not host_sweep_required(
        cfg,
        grid,
        backend,
        shared=cfg.devices is not None,
        cone=cone,
        parallel=canonical,
        required=host_output,
        available=lambda: free,
    ):
        return False
    if host_output:
        return True
    host_initial = not warm_start or needs_fbp_slabs(grid, free)
    if available(geometry, data, cfg, host_initial=host_initial, canonical=canonical):
        from .cgls import held_partitions

        partitions = held_partitions(cfg, data.shape[0])
        stored = max(
            (len(fit) + len(monitor) for fit, monitor in partitions), default=data.shape[0]
        )
        if native_fits(cfg, grid, (stored, *data.shape[1:]), pool):
            return False
    return True


def _recon_bytes(
    config: MethodConfig,
    volume: int,
    projections: int,
    grid: Grid,
    shape: tuple[int, ...],
    *,
    automatic_band: bool,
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
            from ._fista_curvature import quadrature_groups

            anchors = 2 if automatic_band and quadrature_groups(config, shape[0]) > 1 else 0
            return (4 + anchors + 4 * (config.tv_weight != 0)) * volume + 2 * projections
        case "fbp" | "fourier":
            return volume + 2 * projections


def hold_measurements(
    projections: np.ndarray | jax.Array | ProjectionSource,
    cfg: MethodConfig,
    grid: Grid,
    *,
    host_output: bool,
    automatic_band: bool,
) -> np.ndarray | jax.Array:
    """Hold corrected data once when the repeated-pass solver has requested it."""
    if not isinstance(projections, ProjectionSource):
        return projections
    from ._fbp_storage import first_device
    from ._host_arrays import check_measurements

    size = _recon_bytes(
        cfg,
        4 * math.prod(grid.shape),
        projections.nbytes,
        grid,
        projections.shape,
        automatic_band=automatic_band,
    )
    with first_device(cfg):
        data = projections.held(
            device_bytes=None if host_output or getattr(cfg, "stream", False) else size
        )
    check_measurements(data, cfg.method)
    return data
