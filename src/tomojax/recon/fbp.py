"""Filtered-backprojection reconstruction routines."""

from collections.abc import Generator, Sequence
from dataclasses import dataclass, replace
from functools import partial
import math
from typing import ClassVar, Literal

import jax
import jax.numpy as jnp
import numpy as np

from tomojax import _parameters, progress
from tomojax._parameters import Filter, check_backend, normalize_filter
from tomojax._typed_arrays import Device
from tomojax.backends.api import is_oom_error
from tomojax.core.devices import (
    BatchRanges,
    ViewSplit,
    announce,
    as_devices,
    sum_batches,
    view_split,
)
from tomojax.core.geometry import Detector, Geometry, Grid, grid_volume_origin
from tomojax.core.geometry.cone import is_cone_beam
from tomojax.core.geometry.parallel import ParallelGeometry
from tomojax.core.geometry.views import stack_view_poses
from tomojax.core.projections import ProjectionSource
from tomojax.core.validation import (
    validate_angles,
    validate_detector_grid,
    validate_pose_stack,
    validate_projection_stack,
)
from tomojax.errors import InvalidParameter

from ._backend import reconstruction_backend
from ._detector_rows import lattice_geometry
from ._fbp_chords import HorizontalRows
from ._fbp_filter import (
    RowFilter,
    continued_rows,
    fft_length,
    horizontal_projections,
    oblique_filter,
    ramp_rows,
    row_filter,
)
from ._fbp_weights import fbp_weights
from ._host_arrays import ProjectionRows


@dataclass(frozen=True, slots=True, kw_only=True)
class FBPConfig:
    """Configuration for filtered backprojection.

    ``backend='auto'`` uses the voxel-driven CUDA kernel on CUDA and JAX
    otherwise. ``'jax'`` forces the reference; ``'cuda'`` requires CUDA input
    and never silently changes backend.

    ``scale=None`` weights each view exactly for the scanned arc (see
    :func:`fbp`). A number instead weights every view by that constant and
    filters along u only, the convention before exact weights; ``pi / n`` gives
    the uniform half-turn result. Cone beams take FDK's exact weights and
    refuse a constant ``scale``.

    ``devices`` (one or several JAX devices) shares the views among them: each
    filters and backprojects its own, weighted for the whole scan, and the
    volumes are summed on the first.

    ``exterior="cylinder"`` (default) continues each detector row past both
    edges before filtering as a uniform cylinder about the rotation axis, for
    parallel FBP, laminography FBP, and cone-beam FDK; ``exterior="zero"``
    assumes zero attenuation beyond the detector.

    Parameters
    ----------
    filter : str, optional
        Frequency filter: "ramp", "shepp-logan" or "hann". Default is 'ramp'.
    scale : float | None, optional
        Constant angular weight per view, or None for geometry-derived weights.
    backend : Literal['auto', 'jax', 'cuda'], optional
        Backprojection backend: "auto", "jax" or "cuda". Auto uses CUDA
        acceleration when available. Default is 'auto'.
    devices : jax.Device or sequence of jax.Device or None, optional
        JAX device or sequence of devices. None uses the current default; multiple
        devices divide the views and each hold the full volume.
    exterior : {"cylinder", "zero"}, optional
        Model beyond the detector: "cylinder" fits each row at its edges before
        filtering; "zero" assumes zero attenuation beyond the detector. Default
        is 'cylinder'.
    """

    method: ClassVar[Literal["fbp"]] = "fbp"

    filter: Filter = "ramp"
    scale: float | None = None
    backend: Literal["auto", "jax", "cuda"] = "auto"
    devices: Device | Sequence[Device] | None = None  # kept as a tuple

    exterior: _parameters.Exterior = _parameters.DEFAULT_EXTERIOR

    def __post_init__(self) -> None:
        _parameters.check_exterior(self.exterior)
        check_backend(self.backend, "fbp")
        if self.scale is not None and not math.isfinite(self.scale):
            raise InvalidParameter("scale", "fbp: scale must be finite")
        object.__setattr__(self, "filter", normalize_filter(self.filter))
        object.__setattr__(self, "devices", as_devices(self.devices))


def default_fbp_scale(n_views: int) -> float:
    """Return the uniform half-turn angular weight ``pi / n_views``.

    :func:`fbp` derives exact per-view weights by default; this constant is the
    uniform weight for an untilted half turn and the fallback for scans with too
    few views to define a rotation.

    Parameters
    ----------
    n_views : int
        Positive number of views in a uniform half turn.

    Returns
    -------
    float
        Angular weight ``pi / n_views``.

    Raises
    ------
    ValueError
        If n_views is not positive.
    """
    if int(n_views) <= 0:
        raise ValueError("n_views must be positive")
    return float(np.pi / float(n_views))


def bilinear_detector(image: jnp.ndarray, u: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
    """Sample at centered pixel coordinates, excluding the integer image origin."""
    nv, nu = image.shape
    iu, iv = jnp.floor(u).astype(jnp.int32), jnp.floor(v).astype(jnp.int32)
    wu, wv = u - iu.astype(jnp.float32), v - iv.astype(jnp.float32)
    iu, iv = iu + (nu - 1) // 2, iv + (nv - 1) // 2
    flat = image.reshape(-1)

    def take(row: jnp.ndarray, col: jnp.ndarray) -> jnp.ndarray:
        inside = (col >= 0) & (col < nu) & (row >= 0) & (row < nv)
        index = jnp.clip(row, 0, nv - 1) * nu + jnp.clip(col, 0, nu - 1)
        return jnp.where(inside, jnp.take(flat, index), 0.0)

    row0 = take(iv, iu) * (1.0 - wu) + take(iv, iu + 1) * wu
    row1 = take(iv + 1, iu) * (1.0 - wu) + take(iv + 1, iu + 1) * wu
    return row0 * (1.0 - wv) + row1 * wv


def _backproject_voxels_jax(
    poses: jnp.ndarray, filtered: jnp.ndarray, *, grid: Grid, detector: Detector
) -> jnp.ndarray:
    """Sum views at each voxel center's detector position, for any rigid poses."""
    ox, oy, oz = grid_volume_origin(grid)
    x = (jnp.arange(grid.nx, dtype=jnp.float32) * grid.vx + ox)[None, None, :]
    y = (jnp.arange(grid.ny, dtype=jnp.float32) * grid.vy + oy)[None, :, None]
    z = (jnp.arange(grid.nz, dtype=jnp.float32) * grid.vz + oz)[:, None, None]
    cu, cv = detector.center

    def body(
        accum: jnp.ndarray, inputs: tuple[jnp.ndarray, jnp.ndarray]
    ) -> tuple[jnp.ndarray, None]:
        pose, image = inputs
        world_x = pose[0, 0] * x + pose[0, 1] * y + pose[0, 2] * z + pose[0, 3]
        world_z = pose[2, 0] * x + pose[2, 1] * y + pose[2, 2] * z + pose[2, 3]
        # Symmetric zero-padding changes integer indices, not physical fractions.
        u = (world_x - cu) / detector.du + ((detector.nu - 1) % 2) / 2.0
        v = (world_z - cv) / detector.dv + ((detector.nv - 1) % 2) / 2.0
        return accum + bilinear_detector(image, u, v), None

    init = jnp.zeros((grid.nz, grid.ny, grid.nx), dtype=jnp.float32)
    return jax.lax.scan(body, init, (poses, filtered))[0]


def _filter_views(
    rows: jnp.ndarray,
    view_scale: jnp.ndarray,
    params: jnp.ndarray,
    filter: RowFilter,
    arc_length: jnp.ndarray,
    *,
    detector: Detector,
    separable: bool,
) -> jnp.ndarray:
    """Apply each view's exact FBP filter to measured rows, over the filter ``detector``.

    Rows are continued along u past the detector's edges first. Separable scans
    multiply a 1D ramp along u by a per-view scale. Otherwise the redundancy
    count N depends on both detector frequencies; see ``_fbp_weights``.
    """
    pad_v = (detector.nv - rows.shape[1]) // 2
    if separable:
        filtered = _filter_rows_bounded(rows, view_scale, filter, detector)
        return jnp.pad(filtered, ((0, 0), (pad_v, pad_v), (0, 0))) if pad_v else filtered
    continued = continued_rows(rows, detector, filter.radius2)
    return oblique_filter(continued, params, filter.spectrum, arc_length, detector, pad_v)


_FILTER_WORKSPACE_BYTES = 128 * 1024**2


def _filter_rows_bounded(
    rows: jnp.ndarray, view_scale: jnp.ndarray, filter: RowFilter, detector: Detector
) -> jnp.ndarray:
    """Bound FFT scratch without changing backprojection batches or their sums."""
    n = rows.shape[0]
    n_fft = 2 * (filter.measured.shape[0] - 1)
    capacity = max(1, _FILTER_WORKSPACE_BYTES // (16 * rows.shape[1] * n_fft))
    if capacity >= n:
        return ramp_rows(rows * view_scale[:, None, None], filter, detector)
    size = 1 << (capacity.bit_length() - 1)
    batches = (n + size - 1) // size
    padded = jnp.pad(rows, ((0, batches * size - n), (0, 0), (0, 0)))
    weights = jnp.pad(view_scale, ((0, batches * size - n),))

    def step(_: None, index: jnp.ndarray) -> tuple[None, jnp.ndarray]:
        block = jax.lax.dynamic_slice_in_dim(padded, index * size, size)
        scale = jax.lax.dynamic_slice_in_dim(weights, index * size, size)
        return None, ramp_rows(block * scale[:, None, None], filter, detector)

    _, values = jax.lax.scan(step, None, jnp.arange(batches))
    return values.reshape(batches * size, rows.shape[1], detector.nu)[:n]


def parallel_filter_batch_size(n_views: int, nv: int, n_fft: int) -> int:
    """Use a conservative 512 MiB FFT-workspace estimate, not a VRAM guarantee."""
    capacity = max(1, (512 * 1024**2) // (16 * nv * n_fft))
    return n_views if capacity >= n_views else 1 << (capacity.bit_length() - 1)


@jax.jit(
    static_argnames=(
        "grid",
        "detector",
        "backend",
        "batch_size",
        "z_mode",
        "separable",
        "cache_filtered",
    )
)
def _run_fbp_streamed(
    poses: jnp.ndarray,
    projections: jnp.ndarray,
    view_scale: jnp.ndarray,
    params: jnp.ndarray,
    filter: RowFilter,
    arc_length: jnp.ndarray,
    *,
    grid: Grid,
    detector: Detector,
    backend: str,
    batch_size: int,
    z_mode: str,
    separable: bool,
    cache_filtered: bool = False,
    accum: jax.Array | None = None,
    first: int = 0,
    stop: int | None = None,
) -> jnp.ndarray:
    """Bound filter batches; a bounded axial consumer may retain filtered rows."""
    n, nv, nu = projections.shape
    b = min(batch_size, n)
    if cache_filtered and backend == "cuda" and separable and z_mode == "integer":
        from ._fbp_cuda import backproject_filtered_cuda

        filtered = _filter_axial_stack(projections, view_scale, filter, detector, b)
        # A thread can consume every packed row of a shallow aligned slab at
        # the same detector coordinate before moving to the next view.
        run = min(16, nv) if nv == grid.nz and nv % 4 == 0 else None
        return backproject_filtered_cuda(
            poses, filtered, grid=grid, detector=detector, z_mode=z_mode, run=run
        )

    def step(chunk: jnp.ndarray, accum: jnp.ndarray) -> jnp.ndarray:
        start = jnp.minimum(chunk * b, n - b)
        batch_poses = jax.lax.dynamic_slice(poses, (start, 0, 0), (b, 4, 4))
        rows = jax.lax.dynamic_slice(projections, (start, 0, 0), (b, nv, nu))
        # Shift the final fixed-size batch back into range and exclude overlaps.
        valid = start + jnp.arange(b) >= chunk * b
        rows = jnp.where(valid[:, None, None], rows, 0.0)
        filtered = _filter_views(
            rows,
            jax.lax.dynamic_slice(view_scale, (start,), (b,)),
            jax.lax.dynamic_slice(params, (start, 0), (b, params.shape[1])),
            filter,
            arc_length,
            detector=detector,
            separable=separable,
        )
        return _backproject_into(
            accum,
            batch_poses,
            filtered,
            grid=grid,
            detector=detector,
            backend=backend,
            z_mode=z_mode,
        )

    return jax.lax.fori_loop(
        first,
        (n + b - 1) // b if stop is None else stop,
        step,
        jnp.zeros((grid.nz, grid.ny, grid.nx), dtype=jnp.float32) if accum is None else accum,
    )


def _filter_axial_stack(
    projections: jnp.ndarray,
    view_scale: jnp.ndarray,
    filter: RowFilter,
    detector: Detector,
    batch_size: int,
) -> jnp.ndarray:
    """Retain a corrected row slab's filtered views, without a whole-stack FFT.

    The row-slab consumer bounds this storage and retries smaller row blocks on
    OOM. A single gather then avoids repeatedly reading and writing its volume.
    """
    n, nv, nu = projections.shape
    batches = (n + batch_size - 1) // batch_size
    extra = batches * batch_size - n
    data = jnp.pad(projections, ((0, extra), (0, 0), (0, 0)))
    scale = jnp.pad(view_scale, ((0, extra),))

    def step(_: None, chunk: jnp.ndarray) -> tuple[None, jnp.ndarray]:
        start = chunk * batch_size
        rows = jax.lax.dynamic_slice(data, (start, 0, 0), (batch_size, nv, nu))
        weights = jax.lax.dynamic_slice(scale, (start,), (batch_size,))
        return None, ramp_rows(rows * weights[:, None, None], filter, detector)

    _, filtered = jax.lax.scan(step, None, jnp.arange(batches))
    return filtered.reshape(batches * batch_size, detector.nv, detector.nu)[:n]


def _backproject_into(
    accum: jnp.ndarray,
    poses: jnp.ndarray,
    filtered: jnp.ndarray,
    *,
    grid: Grid,
    detector: Detector,
    backend: str,
    z_mode: str,
) -> jnp.ndarray:
    """Add filtered views to ``accum``; the CUDA kernel adds in place."""
    if backend == "cuda":
        from ._fbp_cuda import backproject_filtered_cuda

        return backproject_filtered_cuda(
            poses, filtered, grid=grid, detector=detector, z_mode=z_mode, accumulate=accum
        )
    return accum + _backproject_voxels_jax(poses, filtered, grid=grid, detector=detector)


@jax.jit(
    static_argnames=("grid", "detector", "backend", "separable", "z_mode"),
    donate_argnums=(0,),
)
def _fbp_accumulate_batch(
    accum: jnp.ndarray,
    poses: jnp.ndarray,
    rows: jnp.ndarray,
    view_scale: jnp.ndarray,
    params: jnp.ndarray,
    filter: RowFilter,
    arc_length: jnp.ndarray,
    *,
    grid: Grid,
    detector: Detector,
    backend: str,
    separable: bool,
    z_mode: str,
) -> jnp.ndarray:
    """Filter one batch of views and add its backprojection to ``accum`` in place."""
    filtered = _filter_views(
        rows,
        view_scale,
        params,
        filter,
        arc_length,
        detector=detector,
        separable=separable,
    )
    return _backproject_into(
        accum, poses, filtered, grid=grid, detector=detector, backend=backend, z_mode=z_mode
    )


@jax.jit
def finite_projections(projections: jax.Array) -> jax.Array:
    """Device validity flag for the measured FBP rows."""
    return jnp.all(jnp.isfinite(projections))


def _fbp_from_resident(
    poses: np.ndarray,
    projections: jax.Array,
    view_scale: np.ndarray,
    params: np.ndarray,
    filter: RowFilter,
    arc_length: float,
    *,
    grid: Grid,
    detector: Detector,
    backend: str,
    batch_size: int,
    separable: bool,
    z_mode: str,
    check_finite: bool,
    cache_filtered: bool,
) -> jnp.ndarray:
    """Run projections already on the device without a host round trip."""
    projections = projections.astype(jnp.float32)
    if check_finite and not bool(finite_projections(projections)):
        raise InvalidParameter("source", "fbp_host: projections must be finite in FP32")
    device = next(iter(projections.devices()))
    poses, view_scale, params = (
        jax.device_put(np.asarray(a, np.float32), device) for a in (poses, view_scale, params)
    )
    return _run_fbp_streamed(
        poses,
        projections,
        view_scale,
        params,
        jax.device_put(filter, device),
        jnp.float32(arc_length),
        grid=grid,
        detector=detector,
        backend=backend,
        batch_size=min(batch_size, projections.shape[0]),
        z_mode=z_mode,
        separable=separable,
        cache_filtered=cache_filtered,
    )


def fbp_from_host(
    poses: np.ndarray,
    projections: np.ndarray | jax.Array | ProjectionRows | ProjectionSource,
    view_scale: np.ndarray,
    params: np.ndarray,
    filter: RowFilter,
    arc_length: float,
    *,
    grid: Grid,
    detector: Detector,
    backend: str,
    batch_size: int,
    separable: bool,
    z_mode: str = "general",
    check_finite: bool = False,
    cache_filtered: bool = False,
    devices: Device | Sequence[Device] | None = None,
) -> jnp.ndarray:
    """Stream host projections through the device in fixed-size view batches.

    Only the output volume, two batches and one filtering workspace occupy the
    device. The final batch is padded with zero-weight views so every batch
    reuses one compiled step, and the next batch is read and transferred while
    the current one runs. Device arrays are filtered in place instead.
    """
    if isinstance(projections, jax.Array):
        return _fbp_from_resident(
            poses,
            projections,
            view_scale,
            params,
            filter,
            arc_length,
            grid=grid,
            detector=detector,
            backend=backend,
            batch_size=batch_size,
            separable=separable,
            z_mode=z_mode,
            check_finite=check_finite,
            cache_filtered=cache_filtered,
        )
    split = view_split(devices, len(poses))
    if split is not None or progress.for_unit("batches") is not None:
        plan = _Plan(
            poses=jnp.asarray(poses),
            projections=projections,
            view_scale=view_scale,
            params=params,
            arc_length=arc_length,
            separable=separable,
            filter=filter,
            grid=grid,
            detector=detector,
            backend=backend,
            batch=batch_size,
            z_mode=z_mode,
            check_finite=check_finite,
        )
        return plan.sum(split)
    return next(
        _host_batches(
            poses,
            projections,
            view_scale,
            params,
            filter,
            arc_length,
            grid=grid,
            detector=detector,
            backend=backend,
            batch_size=batch_size,
            separable=separable,
            z_mode=z_mode,
            check_finite=check_finite,
            groups=lambda size: iter((range(math.ceil(projections.shape[0] / size)),)),
        )
    )


def _host_batches(
    poses: np.ndarray,
    projections: np.ndarray | ProjectionRows | ProjectionSource,
    view_scale: np.ndarray,
    params: np.ndarray,
    filter: RowFilter,
    arc_length: float,
    *,
    grid: Grid,
    detector: Detector,
    backend: str,
    batch_size: int,
    separable: bool,
    z_mode: str,
    check_finite: bool,
    groups: BatchRanges,
    offset: int = 0,
) -> Generator[jax.Array]:
    n = len(poses)
    b = min(batch_size, n)
    rectified = (
        projections.batches_for(range(offset, offset + n), b)
        if isinstance(projections, HorizontalRows)
        else None
    )

    def batch(start: int) -> tuple[jnp.ndarray, ...]:
        stop = min(start + b, n)
        if rectified is None:
            rows = np.asarray(projections[offset + start : offset + stop], np.float32)
            if check_finite and not np.isfinite(rows).all():
                raise InvalidParameter("source", "fbp_host: projections must be finite in FP32")
            pixels = jax.device_put(rows)
        else:
            pixels = next(rectified)
            if check_finite and not bool(finite_projections(pixels)):
                raise InvalidParameter("source", "fbp_host: projections must be finite in FP32")
        arrays = (
            jax.device_put(poses[start:stop]),
            pixels,
            jax.device_put(view_scale[start:stop]),
            jax.device_put(params[start:stop]),
        )
        pad = b - (stop - start)
        if not pad:
            return arrays
        # A padded view has zero data and weight but retains a valid pose.
        return tuple(
            jnp.pad(
                a, ((0, pad), *((0, 0),) * (a.ndim - 1)), mode="edge" if i in (0, 3) else "constant"
            )
            for i, a in enumerate(arrays)
        )

    accum = jnp.zeros((grid.nz, grid.ny, grid.nx), jnp.float32)
    pending = batch(0)
    for group in groups(b):
        for index in group:
            start = index * b
            current = pending
            # Dispatch is asynchronous: read and transfer the next batch while this one runs.
            with progress.preparing("dispatch_filtered_backprojection", start):
                accum = _fbp_accumulate_batch(
                    accum,
                    *current,
                    filter,
                    jnp.float32(arc_length),
                    grid=grid,
                    detector=detector,
                    backend=backend,
                    separable=separable,
                    z_mode=z_mode,
                )
            if start + b < n:
                pending = batch(start + b)
                # Prefetch overlaps this step, but do not enqueue another compute
                # step until it finishes: asynchronous submissions can otherwise
                # retain an unbounded number of input batches on the device.
                accum.block_until_ready()
        yield accum


def supports_parallel_fbp_z_integer(grid: Grid, detector: Detector) -> bool:
    """Return whether the detector rows align with z-slices for direct CUDA FBP."""
    tol = 1e-5
    origin_z = float(grid_volume_origin(grid)[2])
    first = (origin_z - float(detector.center[1])) / float(detector.dv)
    first += float(detector.nv) / 2.0 - 0.5
    step = float(grid.vz) / float(detector.dv)
    # A small per-slice mismatch can accumulate over a large volume.
    return abs(first - round(first)) + (grid.nz - 1) * abs(step - round(step)) <= tol


def _can_use_direct_parallel_fbp(
    geometry: Geometry,
    det_grid: tuple[jnp.ndarray, jnp.ndarray] | None,
) -> bool:
    """Return true only for the built-in z-axis ``ParallelGeometry`` convention."""
    return type(geometry) is ParallelGeometry and det_grid is None


def parallel_filter_detector(grid: Grid, detector: Detector) -> Detector:
    """Keep the zero-extended ramp convolution at every reconstructed voxel.

    Filtered samples are nonzero beyond the measured row. Cropping the filter
    output to the measured detector discards tails needed by voxels outside its
    inscribed field of view. Bound all z rotations of voxel centers, with
    symmetric padding preserving the acquired coordinates.
    """
    ox, oy, _ = grid_volume_origin(grid)
    rx = max(abs(ox), abs(ox + (grid.nx - 1) * grid.vx))
    ry = max(abs(oy), abs(oy + (grid.ny - 1) * grid.vy))
    required_half_width = (math.hypot(rx, ry) + abs(detector.center[0])) / detector.du
    padding = max(0, math.ceil(required_half_width - (detector.nu - 1) / 2))
    return replace(detector, nu=detector.nu + 2 * padding) if padding else detector


def filter_detector(grid: Grid, detector: Detector, poses: np.ndarray, *, pad_v: bool) -> Detector:
    """Extend the detector to every view's projected voxel centers.

    Filtered values are nonzero beyond the measured detector. Padding keeps
    those tails for voxels projecting outside it, as ``parallel_filter_detector``
    does for z-axis scans. Rows need padding only for two-dimensional filters.
    """
    origin = np.asarray(grid_volume_origin(grid), dtype=np.float64)
    far = origin + (np.asarray([grid.nx, grid.ny, grid.nz]) - 1) * [grid.vx, grid.vy, grid.vz]
    corners = np.array(np.meshgrid(*zip(origin, far, strict=True), indexing="ij")).reshape(3, -1)
    rows = np.asarray(poses, dtype=np.float64)
    u = np.einsum("ni,ic->nc", rows[:, 0, :3], corners) + rows[:, 0, 3, None]
    v = np.einsum("ni,ic->nc", rows[:, 2, :3], corners) + rows[:, 2, 3, None]
    reach_u = np.max(np.abs(u - detector.center[0])) / detector.du
    reach_v = np.max(np.abs(v - detector.center[1])) / detector.dv
    extra_u = max(0, math.ceil(reach_u - (detector.nu - 1) / 2))
    extra_v = max(0, math.ceil(reach_v - (detector.nv - 1) / 2)) if pad_v else 0
    return replace(detector, nu=detector.nu + 2 * extra_u, nv=detector.nv + 2 * extra_v)


def view_weights(
    poses: jnp.ndarray, scale: float | None
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Return per-view scales, filter parameters, arc length and separability.

    An explicit ``scale`` keeps the uniform weighting: one constant per view
    times a ramp along u. Otherwise weights are exact for the fitted circular
    scan; scans with too few views to define one fall back to ``pi / n``.
    """
    n = int(poses.shape[0])
    if scale is None:
        try:
            weights = fbp_weights(np.asarray(poses))
        except ValueError:
            scale = default_fbp_scale(n)
        else:
            return weights.view_scale, weights.params, weights.arc_length, weights.separable
    return np.full(n, scale, np.float32), np.zeros((n, 6), np.float32), 0.0, True


@dataclass(frozen=True)
class _Plan:
    """One scan's FBP: its exact view weights, filter and backprojector (see :func:`_plan`)."""

    poses: jnp.ndarray
    projections: (
        jnp.ndarray | np.ndarray | ProjectionSource | ProjectionRows
    )  # host arrays stream batch by batch
    view_scale: np.ndarray
    params: np.ndarray
    arc_length: float
    separable: bool
    filter: RowFilter
    grid: Grid
    detector: Detector  # the filter's, padded
    backend: str
    batch: int
    z_mode: str
    check_finite: bool = False

    def sum(self, split: ViewSplit | None) -> jax.Array:
        """Prepare shared detector chords before the device workers take their views."""
        if isinstance(self.projections, HorizontalRows):
            self.projections.prepare()
        return sum_batches(split, len(self.poses), self.batch, self.backprojected)

    def backprojected(
        self,
        device: Device | None,
        views: range,
        groups: BatchRanges,
    ) -> Generator[jax.Array]:
        """The device's partial volume at the coordinator's completed view boundaries."""
        part, size = slice(views.start, views.stop), self.batch
        put = partial(jax.device_put, device=device)
        options = {
            "grid": self.grid,
            "detector": self.detector,
            "backend": self.backend,
            "separable": self.separable,
            "z_mode": self.z_mode,
        }
        while True:
            try:
                if isinstance(self.projections, jax.Array):
                    arrays = (
                        put(self.poses[part]),
                        put(self.projections[part]),
                        put(jnp.asarray(self.view_scale[part])),
                        put(jnp.asarray(self.params[part])),
                        put(self.filter),
                        jnp.float32(self.arc_length),
                    )
                    acc = None
                    for group in groups(size):
                        acc = _run_fbp_streamed(
                            *arrays,
                            batch_size=size,
                            accum=acc,
                            first=group.start,
                            stop=None if group.stop * size >= len(views) else group.stop,
                            **options,
                        )
                        yield acc.block_until_ready()
                else:
                    for acc in _host_batches(
                        np.asarray(self.poses, np.float32)[part],
                        self.projections,
                        self.view_scale[part],
                        self.params[part],
                        put(self.filter),
                        self.arc_length,
                        batch_size=size,
                        groups=groups,
                        check_finite=self.check_finite,
                        offset=views.start,
                        **options,
                    ):
                        yield acc.block_until_ready()
                return
            except Exception as exc:
                if size == 1 or not is_oom_error(exc):
                    raise
                progress.retried("view batch")
                size //= 2


def _plan(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    poses: jnp.ndarray,
    projections: jnp.ndarray | np.ndarray | ProjectionSource,
    cfg: FBPConfig,
    *,
    backend: str,
    rectangular_full_turn: bool,
) -> _Plan:
    """The weights, filter and backprojector for :func:`fbp` of a parallel-beam scan."""
    n_views = int(poses.shape[0])
    view_scale, params, arc_length, separable = view_weights(poses, cfg.scale)
    parallel = _can_use_direct_parallel_fbp(geometry, None)
    if parallel:
        filtered_detector = parallel_filter_detector(grid, detector)
    else:
        filtered_detector = filter_detector(grid, detector, np.asarray(poses), pad_v=not separable)
    filter = row_filter(
        cfg.filter,
        filtered_detector,
        projections,
        cfg.exterior,
        separable=separable,
        full_turn=rectangular_full_turn,
    )
    n_fft_v = 1 if separable else fft_length(filtered_detector.nv)
    return _Plan(
        poses=poses,
        projections=projections,
        view_scale=np.asarray(view_scale, np.float32),
        params=np.asarray(params, np.float32),
        arc_length=float(arc_length),
        separable=bool(separable),
        filter=filter,
        grid=grid,
        detector=filtered_detector,
        backend=backend,
        batch=parallel_filter_batch_size(
            n_views, filtered_detector.nv * n_fft_v, 2 * (filter.spectrum.shape[0] - 1)
        ),
        z_mode=("integer" if supports_parallel_fbp_z_integer(grid, detector) else "fixed")
        if parallel
        else "general",
    )


def fbp(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    projections: jnp.ndarray | np.ndarray,
    *,
    config: FBPConfig | None = None,
    det_grid: tuple[jnp.ndarray, jnp.ndarray] | None = None,
) -> jnp.ndarray:
    """Filtered backprojection for parallel rays rotating about a fixed axis.

    Cone-beam geometries are reconstructed with :func:`tomojax.recon.fdk.fdk`
    using the same filter; ``backend="cuda"`` selects its CUDA kernel.

    Projections: (n_views, nv, nu) -> attenuation volume (nz, ny, nx).
    The rotation axis, arc, and angular spacing are fitted from the view poses,
    so tilted (laminography) axes, partial or full turns, and irregular angles
    are weighted accurately on every measured frequency. Repeated directions
    share their angular weight equally. On a rolled detector, quarter turns
    exchange rows and columns without interpolation and other roll angles
    resample cubically onto physical horizontal detector lines before weighting
    and filtering. On a stationary axial full turn with an offset detector,
    conjugate rays are weighted smoothly across the overlap (per horizontal line
    when rolled). Frequencies no view measures, such as laminography's missing
    cone, reconstruct as zero.

    With the default ``exterior="cylinder"``, FBP extends each side of a
    measured row before filtering. The extension projects a uniform cylinder
    about the rotation axis, with one radius for the detector row fitted to its
    views' fall toward both edges (fitted once across all views for each
    horizontal line on a rolled detector and reused across view batches), and
    each view's amplitudes taken from its own edge values. A row that ends at
    zero continues as zero. For an object wider
    than the detector this removes the bright rim and bowl of a zero exterior
    and leaves the interior's absolute level as accurate as the cylinder model
    (non-cylindrical exteriors such as a square bar retain partial cupping and
    rim error). Set ``FBPConfig(exterior="zero")`` to assume zero beyond the
    detector.

    Backprojection is voxel-driven with bilinear detector interpolation and
    retains filtered tails through the full output volume: outside the
    detector's field of view the volume is the reconstruction of the continued
    scan. An explicit ``det_grid`` must be the detector lattice
    rotated and shifted in its plane (a detector roll); its rays are the
    canonical lattice's under a detector-plane motion of the poses.

    Parameters
    ----------
    geometry : Geometry
        Scan geometry, including view angles and any per-view poses.
    grid : Grid
        Reconstruction grid with named physical dimensions and voxel spacing.
    detector : Detector
        Detector dimensions and placement in the same length unit as the grid.
    projections : array-like
        Measured line integrals with shape ``(views, detector.nv, detector.nu)``.
    config : FBPConfig or None, optional
        Solver settings. None uses FBPConfig defaults.
    det_grid : tuple of array-like or None, optional
        Explicit detector-coordinate arrays ``(u, v)``, each of shape ``(nv, nu)``.
        None uses the canonical detector grid.

    Returns
    -------
    jax.Array
        Float32 reconstruction of shape ``(nz, ny, nx)``.

    Raises
    ------
    ValueError
        If shapes, geometry or solver settings are incompatible with this method.

    Examples
    --------
    >>> import numpy as np
    >>> import tomojax as tj
    >>> from tomojax.recon import FBPConfig, fbp
    >>> grid = tj.Grid(4, 4, 1, 1.0, 1.0, 1.0)
    >>> detector = tj.Detector(4, 1, 1.0, 1.0)
    >>> geometry = tj.ParallelGeometry(grid, detector, np.linspace(0, 180, 8, endpoint=False))
    >>> data = tj.project(geometry, np.ones((1, 4, 4), np.float32))
    >>> volume = fbp(geometry, geometry.grid, geometry.detector, np.asarray(data))
    >>> volume.shape
    (1, 4, 4)
    """
    cfg = FBPConfig() if config is None else config
    if cfg.backend not in ("auto", "jax", "cuda"):
        raise ValueError("FBP backend must be 'auto', 'jax', or 'cuda'")
    if is_cone_beam(geometry):
        # Cone beams: FDK, with the same filter and the CUDA kernel for "cuda".
        if det_grid is not None:
            raise ValueError("fbp: cone-beam geometry needs the canonical detector grid")
        from tomojax.recon._fbp_storage import fdk_config
        from tomojax.recon.fdk import fdk

        return fdk(geometry, grid, detector, projections, config=fdk_config(cfg))

    return parallel_fbp(geometry, grid, detector, projections, cfg, det_grid)


def parallel_fbp(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    projections: jnp.ndarray | np.ndarray | ProjectionSource,
    cfg: FBPConfig,
    det_grid: tuple[jnp.ndarray, jnp.ndarray] | None,
    *,
    row: int | None = None,
) -> jnp.ndarray:
    """Filter and backproject original view batches on the grid or one aligned axial row."""
    with progress.task("reconstruct", "fbp", None, "batches"):
        validate_angles(geometry, "fbp")
        n_views, _, _ = validate_projection_stack(
            projections,
            detector,
            geometry=geometry,
            context="fbp projections",
        )
        validate_detector_grid(det_grid, detector, context="fbp det_grid")
        # Host arrays (including memmaps) stream through the device batch by batch.
        on_host = not isinstance(projections, jax.Array)
        proj = projections if on_host else jnp.asarray(projections, dtype=jnp.float32)
        # Precompute poses once
        T_all = stack_view_poses(geometry, n_views)
        _ = validate_pose_stack(T_all, n_views, context="fbp geometry")
        if det_grid is None:
            roll = float(getattr(geometry, "detector_roll", 0.0))
        else:
            detector, roll = lattice_geometry(detector, det_grid)
        proj, detector, cfg, rectangular = horizontal_projections(
            proj, geometry, detector, roll, cfg
        )
        backend = reconstruction_backend(
            cfg.backend,
            cone=False,
            context="fbp",
            devices=proj.devices() if isinstance(proj, jax.Array) else T_all.devices(),
        )
        plan = _plan(
            geometry,
            grid,
            detector,
            T_all,
            proj,
            cfg,
            backend=backend,
            rectangular_full_turn=rectangular,
        )
        if row is not None:
            # Original filter, weights, view partition and numerical batch size. The
            # selected voxel plane and its measured row occupy local height zero.
            ox, oy, _ = grid_volume_origin(grid)
            plan = replace(
                plan,
                grid=replace(grid, nz=1, vol_origin=(ox, oy, 0.0), vol_center=None),
                detector=replace(plan.detector, nv=1, center=(plan.detector.center[0], 0.0)),
                projections=proj[:, row : row + 1, :],
                filter=plan.filter.rows(row, row + 1),
            )
        split = view_split(cfg.devices, n_views)
        if split is None:
            announce(array=proj)
        acc = plan.sum(split)
        return acc.block_until_ready() if progress.for_unit("batches") is not None else acc
