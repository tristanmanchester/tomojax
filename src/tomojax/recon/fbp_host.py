"""FBP with host storage and bounded volume slabs on the accelerator."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
import math
import operator
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from tomojax import progress
from tomojax.backends import device_free_memory_bytes
from tomojax.backends.api import is_oom_error
from tomojax.core import checkpoint
from tomojax.core.devices import announce, as_devices, current_device
from tomojax.core.geometry.cone import require_parallel_beam
from tomojax.core.geometry.views import stack_view_poses
from tomojax.core.host_transfer import copy_to_host, upload_host
from tomojax.core.projections import ProjectionSource
from tomojax.core.validation import (
    validate_angles,
    validate_projection_stack,
)
from tomojax.geometry import Detector, Geometry, Grid, grid_volume_origin

from ._backend import reconstruction_backend
from ._device_slabs import stream_slabs
from ._fbp_filter import fft_length, horizontal_projections
from ._host_arrays import ProjectionRows, validate_host_arrays
from .fbp import (
    FBPConfig,
    fbp_from_host,
    filter_detector,
    parallel_filter_batch_size,
    parallel_filter_detector,
    row_filter,
    supports_parallel_fbp_z_integer,
    view_weights,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from tomojax._typed_arrays import Device
    from tomojax.core.host_volume import HostStack

    from ._device_slabs import Landed
    from .types import Backend


@dataclass(frozen=True, slots=True, kw_only=True)
class FBPHostConfig:
    """Control slab storage and filter batches for :func:`fbp_host`.

    The output remains in host storage, and so does the input unless it is a
    device array, which stays resident and is sliced there. For unrolled
    built-in axial parallel geometry, a slab is ``slices_per_batch`` axial (z)
    slices with only the detector rows they need (balanced slabs of at most 8
    when ``None``). Each of the ``fbp.devices`` takes the next slab when it is
    ready, fits that slab's exterior from its rows, and writes its previous
    slab meanwhile. For laminography, rolled detectors, and posed oblique
    geometry, a slab is ``slices_per_batch`` z-slices; every native view batch
    is read once per slab (with multiple GPUs sharing views when
    ``fbp.devices`` selects them). ``None`` sizes slabs to about half of the
    free device memory, so a volume that fits is reconstructed in one pass.
    Filtering uses ``views_per_batch`` views at a time. Axial CUDA slabs with
    raw data read adjacent detector rows together and keep their correction on
    the GPU when the row band fits. Host arrays with many batches can stage
    up to 512 MiB of detector rows when those fit in a
    quarter of free device memory, avoiding per-batch host dispatch. Otherwise
    rows are read and transferred with at most two input batches on the device.
    Runtime/compiler caches add memory beyond these arrays. General slabs shrink
    their depth, then their view batch, after device allocation exhaustion.
    Filter, scale, backend, and exterior model live on ``fbp``
    (:class:`FBPConfig`), matching :class:`FDKHostConfig`.

    Parameters
    ----------
    slices_per_batch : int | None, optional
        Positive slab depth, or None to choose automatically as described above.
    views_per_batch : int, optional
        Number of views processed together to bound temporary storage. Default is
        32.
    fbp : FBPConfig, optional
        Filter, angular scale, backend, and exterior settings. Default is
        ``FBPConfig()``.
    """

    slices_per_batch: int | None = None
    views_per_batch: int = 32
    fbp: FBPConfig = field(default_factory=FBPConfig)


def axial_depth(nz: int, requested: int | None, *, maximum: int = 8) -> int:
    """Balance automatic slabs without exceeding the depth limit or adding a slab."""
    if requested is not None:
        return min(requested, nz)
    batches = -(-nz // maximum)
    return (nz + batches - 1) // batches


def axial_row_starts(
    nz: int, depth: int, nv: int, rows: int, first: float, step: float, *, integer: bool
) -> Generator[tuple[int, int, float]]:
    """Yield the output start, detector-row start and fractional phase of each slab."""
    for z in range(0, nz, depth):
        v = first + z * step
        row = math.floor(v)
        if not integer:
            row = max(0, min(row, nv - rows))
        yield z, row, v - row


def slab_layout(
    grid: Grid, detector: Detector, depth: int, shifts: np.ndarray | None = None
) -> tuple[Grid, Detector, float, float, bool]:
    """Choose a fixed local coordinate system and interpolation support."""
    ox, oy, oz = grid_volume_origin(grid)
    integer = supports_parallel_fbp_z_integer(grid, detector)
    first = (oz - detector.center[1]) / detector.dv + (detector.nv - 1) / 2
    low, span = (0.0, 0.0) if shifts is None else (float(np.min(shifts)), float(np.ptp(shifts)))
    first += low / detector.dv
    step = grid.vz / detector.dv
    integer &= low == 0 and span == 0
    if integer:
        first, step = round(first), round(step)
    integer &= first >= 0 and first + (grid.nz - 1) * step < detector.nv
    integer &= (depth - 1) * step + 1 <= detector.nv
    rows = (
        int((depth - 1) * step + 1)
        if integer
        else min(detector.nv, math.ceil((depth - 1) * step + span / detector.dv) + 2)
    )
    local_grid = replace(grid, nz=depth, vol_origin=(ox, oy, 0.0), vol_center=None)
    local_detector = replace(
        detector, nv=rows, center=(detector.center[0], (rows - 1) * detector.dv / 2)
    )
    local_detector = parallel_filter_detector(local_grid, local_detector)
    return local_grid, local_detector, first, step, integer


def _device_rows(projections: jax.Array, start: int, rows: int) -> jax.Array:
    """Detector rows ``start:start + rows`` of a device stack, zero-extended."""
    lo, hi = max(0, start), min(projections.shape[1], start + rows)
    if hi <= lo:
        return jnp.zeros((projections.shape[0], rows, projections.shape[2]), jnp.float32)
    block = projections[:, lo:hi].astype(jnp.float32)
    return jnp.pad(block, ((0, 0), (lo - start, start + rows - hi), (0, 0)))


def _stage_rows(
    window: ProjectionRows, device: Device, views: int, backend: Backend
) -> ProjectionRows | jax.Array:
    """Stage a bounded axial window on ``device`` when it saves many CUDA host submissions.

    The original stack stays on the host. Only this slab's rows are uploaded;
    filtering and backprojection still use the requested view-batch size.
    Query after each preceding slab, since pending output and caches use memory.
    """
    n, nv, nu = window.shape
    size = 4 * n * nv * nu
    if backend != "cuda":
        return window
    free = device_free_memory_bytes(device=device) or 0
    source = window.projections
    if isinstance(source, ProjectionSource) and source.device_rows and size <= free // 8:
        from tomojax.core.host_volume import host_available_memory_bytes

        room = host_available_memory_bytes()
        if room is not None and size > room // 4:
            return window
        lo, hi = max(0, window.start), min(source.shape[1], window.start + nv)
        if hi > lo:
            try:
                pixels = source.device_rows(lo, hi)
                padding = (lo - window.start, window.start + nv - hi)
                return jnp.pad(pixels, ((0, 0), padding, (0, 0))) if any(padding) else pixels
            except (RuntimeError, MemoryError) as error:
                if not is_oom_error(error):
                    raise
                # Correction can need more native pixels than its binned output.
                return window
    if n > 4 * views and size <= min(512 << 20, free // 4):
        return upload_host(window[:], device)
    return window


class _VolumeWriter:
    """Keep at most one output transfer/write alive beside the current slab.

    ``landed(start, stop, None)`` reports each slab once its write has finished.
    """

    def __init__(self, landed: Landed, *, enabled: bool) -> None:
        self.landed = landed
        self.pool = ThreadPoolExecutor(max_workers=1) if enabled else None
        self.pending: tuple[Future[None], int, int] | None = None

    def __enter__(self) -> _VolumeWriter:
        return self

    def __call__(self, volume: jax.Array, target: HostStack, start: int, count: int) -> None:
        def store() -> None:
            # The closure owns the device slab until its synchronous copy ends;
            # no array-sized JAX host mirror outlives that transfer.
            copy_to_host(volume[:count], target)

        if self.pool is None:
            store()
            self.landed(start, start + count, None)
            return
        self._land()
        progress.check_canceled()
        self.pending = (self.pool.submit(store), start, start + count)

    def _land(self) -> None:
        """Wait for the pending write, and report its slab."""
        if self.pending is not None:
            write, first, stop = self.pending
            self.pending = None
            write.result()
            self.landed(first, stop, None)

    def __exit__(self, *args: object) -> None:
        try:
            if self.pending is not None:
                if args[0]:
                    self.pending[0].result()
                else:
                    self._land()
        finally:
            if self.pool is not None:
                self.pool.shutdown(wait=True, cancel_futures=True)


def fbp_host(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    projections: np.ndarray | jax.Array | ProjectionSource,
    *,
    config: FBPHostConfig | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Reconstruct without storing the full volume or projections on the device.

    Accept NumPy arrays, including memmaps, or device arrays and return a float32
    NumPy array. Automatically allocated output uses C order with contiguous
    axial (z) slabs in owned demand-paged host storage.
    ``out`` may be a writable memmap; use a C-ordered memmap of a named file so
    Linux writes contiguous axial slabs straight to disk. Writes complete before
    returning, but a later failure can leave a partially written output. Input
    storage must remain unchanged until the call finishes; sampled projections
    must be finite in FP32. This host-returning routine is not differentiable.
    Use :func:`fbp` for device-resident output.

    Supports every parallel-beam geometry (axial, laminography, arbitrary axis,
    rolled detectors, and posed scans), with the same angular and offset-detector
    full-turn overlap weights as :func:`fbp`; cone-beam geometries use
    :func:`fdk_host`. Unrolled axial scans read the rows each slab needs,
    including the range of fitted vertical shifts. Laminography, rolled
    detectors, and oblique views read each native view batch once per slab
    (fitting each horizontal line's exterior cylinder once across all views on
    a rolled detector). Anisotropic spacing, detector offsets, and shifted volume
    origins are supported. Row continuation and filtered tails follow
    ``config.fbp.exterior``, matching :func:`fbp`.

    Parameters
    ----------
    geometry : Geometry
        Parallel-beam scan geometry, including view angles and any per-view poses.
    grid : Grid
        Reconstruction grid with named physical dimensions and voxel spacing.
    detector : Detector
        Detector dimensions and placement in the same length unit as the grid.
    projections : array-like or ProjectionSource
        Measured line integrals with shape ``(views, detector.nv, detector.nu)``.
    config : FBPHostConfig or None, optional
        Solver settings. None uses FBPHostConfig defaults.
    out : numpy.ndarray or None, optional
        Writable float32 host storage of shape ``(nz, ny, nx)``, including a memmap.
        Must not overlap input storage. None allocates a new output.

    Returns
    -------
    numpy.ndarray
        Float32 reconstruction of shape ``(nz, ny, nx)``. Returns out itself when supplied.

    Raises
    ------
    ValueError
        If shapes, geometry or solver settings are incompatible with this method.
    """
    from tomojax.core.host_volume import mapped

    return mapped(fbp_into(geometry, grid, detector, projections, config=config, out=out))


@progress.task("reconstruct", "fbp", None, "slabs")
def fbp_into(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    projections: np.ndarray | jax.Array | ProjectionSource,
    *,
    config: FBPHostConfig | None = None,
    out: HostStack | None = None,
) -> HostStack:
    """Filter and backproject directly into the selected host volume."""
    require_parallel_beam(geometry, "fbp_host")
    cfg = FBPHostConfig() if config is None else config
    fbp_cfg = cfg.fbp
    slices = None if cfg.slices_per_batch is None else operator.index(cfg.slices_per_batch)
    views = operator.index(cfg.views_per_batch)
    if (slices is not None and slices < 1) or views < 1:
        raise ValueError("fbp_host: slices_per_batch and views_per_batch must be positive")
    if fbp_cfg.backend not in {"auto", "jax", "cuda"}:
        raise ValueError("fbp_host: backend must be 'auto', 'jax' or 'cuda'")
    validate_angles(geometry, "fbp_host")
    n_views, _, _ = validate_projection_stack(
        projections, detector, geometry=geometry, context="fbp_host projections"
    )

    roll = float(getattr(geometry, "detector_roll", 0.0))
    output = validate_host_arrays(projections, out, grid.shape, device_input=True)
    projections, detector, fbp_cfg, rectangular = horizontal_projections(
        projections, geometry, detector, roll, fbp_cfg
    )
    poses = stack_view_poses(geometry, n_views)
    backend = reconstruction_backend(
        fbp_cfg.backend, cone=False, context="fbp_host", devices=poses.devices()
    )
    if not np.all(np.asarray(poses)[:, 2, :3] == [0, 0, 1]):
        announce()
        return _general_slabs(
            poses,
            grid,
            detector,
            projections,
            fbp_cfg,
            output,
            backend,
            slices,
            views,
            full_turn=rectangular,
            reference=getattr(geometry, "grid", grid),
        )
    return _axial_slabs(
        poses,
        grid,
        detector,
        projections,
        fbp_cfg,
        output,
        backend,
        slices,
        views,
        full_turn=rectangular,
    )


def _axial_slabs(
    poses: jax.Array,
    grid: Grid,
    detector: Detector,
    projections: np.ndarray | jax.Array | ProjectionSource,
    fbp_cfg: FBPConfig,
    output: HostStack,
    backend: Backend,
    slices: int | None,
    views: int,
    *,
    full_turn: bool,
) -> HostStack:
    """Filter contributing rows in a fixed local frame, including fitted shifts.

    Workers take the next unfinished slab in z order, so they read neighbouring
    detector rows. Each CUDA device has two workers, so one stages its slab
    while the other's computes, and each worker's writer stores its previous
    slab. The calling thread records finished slabs and progress.
    """
    n_views = len(projections)
    host_poses = np.asarray(poses, np.float32)
    view_scale = view_weights(poses, fbp_cfg.scale)[0]
    depth = axial_depth(grid.nz, slices)
    shifts = host_poses[:, 2, 3]
    local_grid, local_detector, first, step, integer = slab_layout(grid, detector, depth, shifts)
    if np.any(host_poses[:, 0, 3]):
        padded = filter_detector(grid, detector, host_poses, pad_v=False)
        local_detector = replace(local_detector, nu=padded.nu)
    rows = local_detector.nv
    # Each slab fits its rows' exterior from its own views (all views of those rows).
    filter, exterior = fbp_cfg.filter, fbp_cfg.exterior
    low = float(np.min(shifts))
    z_mode = "integer" if integer else ("general" if np.any(shifts != low) else "fixed")
    params = np.zeros((n_views, 6), np.float32)
    from tomojax.core.host_volume import WorkArray

    layout = output.layout if isinstance(output, WorkArray) else output
    contiguous = layout.flags.f_contiguous or layout.flags.c_contiguous
    # Resident input is reconstructed where it lives, sharded input on the default device.
    devices = as_devices(fbp_cfg.devices) or tuple(poses.devices())
    if isinstance(projections, jax.Array):
        held = tuple(projections.devices())
        devices = held if len(held) == 1 else (current_device(),)
    starts = list(axial_row_starts(grid.nz, depth, detector.nv, rows, first, step, integer=integer))

    def solve(
        device: Device,
        take: Callable[[], tuple[int, int, float] | None],
        landed: Landed,
    ) -> None:
        # Bound the previous result, its packed transfer and the current result;
        # leave the remaining memory for input/filter workspaces and runtime caches.
        free = device_free_memory_bytes(device=device) or 0
        overlap = grid.nz > depth and contiguous and 4 * grid.nx * grid.ny * depth <= free // 4
        with jax.default_device(device), _VolumeWriter(landed, enabled=overlap) as write:
            while (slab := take()) is not None:
                start, v_start, phase = slab
                # Local grid/detector metadata stay identical for every slab. Only the
                # fractional row phase changes, passed as a dynamic pose translation.
                local_poses = host_poses.copy()
                if not integer:
                    local_poses[:, 2, 3] += phase * detector.dv - low
                window = (
                    _device_rows(projections, v_start, rows)
                    if isinstance(projections, jax.Array)
                    else _stage_rows(
                        ProjectionRows(projections, v_start, rows), device, views, backend
                    )
                )
                volume = fbp_from_host(
                    local_poses,
                    window,
                    view_scale,
                    params,
                    row_filter(filter, local_detector, window, exterior, full_turn=full_turn),
                    0.0,
                    grid=local_grid,
                    detector=local_detector,
                    backend=backend,
                    batch_size=min(views, n_views),
                    z_mode=z_mode,
                    separable=True,
                    check_finite=True,
                )
                count = min(depth, grid.nz - start)
                # Only one previous slab can remain pending while this slab computes.
                write(volume, output[start : start + count], start, count)
                del volume

    with checkpoint.slabs(output) as finished:
        pending = [s for s in starts if not finished.finished(s[0], min(s[0] + depth, grid.nz))]
        progress.remaining("slabs", len(pending))
        # Read ahead only the rows the unfinished slabs need.
        with (
            projections.prefetch(max(0, pending[0][1]), min(detector.nv, pending[-1][1] + rows))
            if isinstance(projections, ProjectionSource) and len(pending) > 1
            else nullcontext() as binding
        ):
            announce(devices)
            # Two workers share each GPU: one reads, corrects and uploads its slab while
            # the other's slab computes. CPU devices share the host's cores with the reader.
            workers = devices * 2 if backend == "cuda" else devices
            stream_slabs(workers, iter(pending), solve, finished, binding)
    return output


def _general_slabs(
    poses: jnp.ndarray,
    grid: Grid,
    detector: Detector,
    projections: np.ndarray | jax.Array | ProjectionSource,
    cfg: FBPConfig,
    output: HostStack,
    backend: Backend,
    slices: int | None,
    views: int,
    *,
    full_turn: bool,
    reference: Grid,
) -> HostStack:
    """Reconstruct z-slabs, streaming every view batch once per slab."""
    view_scale, params, arc_length, separable = view_weights(poses, cfg.scale)
    host_poses = np.asarray(poses, np.float32)
    detector_f = filter_detector(reference, detector, host_poses, pad_v=not separable)
    spectrum = row_filter(
        cfg.filter,
        detector_f,
        projections,
        cfg.exterior,
        separable=separable,
        full_turn=full_turn,
    )
    rows = detector_f.nv if separable else fft_length(detector_f.nv)
    transform = 2 * (spectrum.spectrum.shape[0] - 1)
    batch = min(views, parallel_filter_batch_size(len(poses), rows, transform))
    if slices is None:
        workspace = 16 * batch * rows * (transform + detector_f.nu)
        # Resident input is reconstructed where it lives; sharded input has no one budget.
        devices = projections.devices() if isinstance(projections, jax.Array) else poses.devices()
        free = (len(devices) == 1 and device_free_memory_bytes(device=next(iter(devices)))) or 2**30
        slices = max(1, (free // 2 - workspace) // (4 * grid.nx * grid.ny))
    depth = min(slices, grid.nz)
    ox, oy, oz = grid_volume_origin(grid)
    with checkpoint.slabs(output) as finished:
        start = finished.prefix
        while start < grid.nz:
            progress.check_canceled()
            count = min(depth, grid.nz - start)
            # Keep the slab shape fixed at this depth, including the padded tail.
            slab = replace(
                grid, nz=depth, vol_origin=(ox, oy, oz + start * grid.vz), vol_center=None
            )
            volume = None
            try:
                with progress.task("backproject", "backproject filtered views", None, "batches"):
                    volume = fbp_from_host(
                        host_poses,
                        projections,
                        np.asarray(view_scale, np.float32),
                        np.asarray(params, np.float32),
                        spectrum,
                        float(arc_length),
                        grid=slab,
                        detector=detector_f,
                        backend=backend,
                        batch_size=batch,
                        separable=separable,
                        check_finite=True,
                        devices=cfg.devices,
                    )
                target = output[start : start + count]
                copy_to_host(volume[:count], target)
            except Exception as error:
                if not is_oom_error(error):
                    raise
                volume = None
                if depth > 1:
                    progress.retried("slab depth")
                    depth = max(1, depth // 2)
                elif batch > 1:
                    progress.retried("view batch")
                    batch = max(1, batch // 2)
                else:
                    raise
                # Leave the exception scope before retrying: its traceback can own
                # device buffers. Completed slabs stay on the host and are not redone.
                continue
            # Do not keep the preceding device slab alive while constructing the next.
            del volume
            finished.add(start, start + count)
            start += count
            progress.step("slabs", remaining=-(-(grid.nz - start) // depth))
    return output
