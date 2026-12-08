"""Fourier-slice reconstruction for axial parallel scans (half turn or full turn)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import cache
import math
import operator
from typing import TYPE_CHECKING, ClassVar, Literal

import numpy as np

from tomojax import _parameters, progress
from tomojax._typed_arrays import max_float, min_float
from tomojax.backends.api import is_oom_error
from tomojax.core import checkpoint
from tomojax.core.geometry.cone import require_parallel_beam
from tomojax.core.host_volume import gather_views, host_available_memory_bytes, store, usable_cores
from tomojax.core.projections import ProjectionSource
from tomojax.core.validation import validate_projection_stack
from tomojax.errors import InvalidParameter
from tomojax.geometry import grid_volume_origin
from tomojax.geometry.coverage import axial_trajectory, stationary_full_turn

from ._detector_rows import DetectorRows
from ._fourier_backend import FourierPlan, fourier_slab_depth, resolve_fourier_backend
from ._fourier_grid import (
    check_samples,
    sample_projection_rows,
    sorted_half_turn,
)
from ._fourier_rows import ProjectionRows, prepare_projection_rows
from ._host_arrays import validate_host_arrays

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from concurrent.futures import Future

    import jax

    from tomojax.core.host_volume import HostStack
    from tomojax.geometry import Detector, Grid, ScanGeometry

    from ._fourier_backend import PendingSlab

_HOST_PIPELINE_MIN_BYTES = 64 * 1024**2


@dataclass(frozen=True, slots=True, kw_only=True)
class FourierConfig:
    """Choose a portable NumPy reference or CUDA execution with fixed axial slabs.

    ``auto`` uses CuPy when its current CUDA device matches the selected JAX
    device (any selected GPU for :func:`tomojax.reconstruct`). Otherwise it
    uses NumPy, including when CuPy is unavailable. Explicit
    ``numpy`` and ``cupy`` never switch backends or change the current device.
    ``cupy`` uses single-precision FFTs and an original CUDA interpolation
    kernel. It requires the optional ``fourier-cuda12`` extra. ``numpy`` uses
    double-precision FFTs and a vectorized interpolation reference. Both return
    float32 host arrays. ``slices_per_batch=None`` chooses up to 16 slices,
    bounding its padded CUDA FP32 plane stack to 1/32 of free memory and
    512 MiB (at least one slice).
    NumPy defaults to 16; an explicit integer fixes the requested depth.
    CUDA allocation exhaustion still halves it down to one slice. FFT plans and
    allocator caches consume additional memory. Large CUDA calls overlap host
    row preparation, device transfers, FFT execution and output writes, retaining
    at most two pending device slabs, and check finiteness on the GPU before
    download. A bounded cache retains immutable geometry arrays, and CUDA keeps
    forward and inverse cuFFT plans per device queue across reconstructions;
    each call owns its working buffers.
    Host transfer buffers use exact-sized pinned allocations. Upload staging is
    reused after its copy completes; returned output slabs keep independent storage.
    Fractional detector rows are interpolated on CUDA from at most two measured
    source rows per requested slice; entire projection stacks are not uploaded.
    Through :func:`tomojax.reconstruct` on CUDA with a raw scan or a
    device-resident JAX array on an unrolled detector, each selected GPU has a
    worker that keeps its FFT plans across slabs and reconstructions, compiles
    kernels on zeros while the first rows are read on first use, and reads its
    next slab's rows directly on the GPU while the previous slab computes and is
    written. As in FBP, workers deliver no progress; the calling thread reports
    each finished slab, and an exception from the observer (an out-of-memory one
    included) ends the run without a slab-depth retry.

    Parameters
    ----------
    slices_per_batch : int | None, optional
        Positive slab depth, or None to choose automatically as described above.
    filter : Filter or None, optional
        FBP detector response ("ramp", "hann" or "shepp-logan"), or None
        (default) for the native Fourier response with a detector-Nyquist
        disk cutoff. Without a filter, edges are sharper and high-frequency
        noise is higher. Passing "ramp" reproduces default FBP's detector
        resolution and noise at Fourier speed; "hann" and "shepp-logan" add
        the corresponding FBP windows.
    backend : Literal['auto', 'numpy', 'cupy'], optional
        Execution backend: "auto", "numpy" or "cupy". Explicit choices never change
        backends. Default is 'auto'.
    exterior : {"cylinder", "zero"}, optional
        Model beyond the detector: "cylinder" fits each row at its edges before
        transforming; "zero" assumes zero attenuation beyond the detector.
        Default is 'cylinder'.
    """

    method: ClassVar[Literal["fourier"]] = "fourier"

    slices_per_batch: int | None = None
    filter: _parameters.Filter | None = None
    backend: Literal["auto", "numpy", "cupy"] = "auto"

    exterior: _parameters.Exterior = _parameters.DEFAULT_EXTERIOR

    def __post_init__(self) -> None:
        _parameters.check_exterior(self.exterior)
        if self.filter is not None:
            object.__setattr__(self, "filter", _parameters.normalize_filter(self.filter))
        if self.backend not in ("auto", "numpy", "cupy"):
            raise InvalidParameter(
                "backend", "fourier_reconstruct: backend must be 'auto', 'numpy' or 'cupy'"
            )
        if self.slices_per_batch is not None and operator.index(self.slices_per_batch) < 1:
            raise InvalidParameter(
                "slices_per_batch", "fourier_reconstruct: slices_per_batch must be positive"
            )


def fourier(
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    projections: np.ndarray | ProjectionSource,
    *,
    config: FourierConfig | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Reconstruct an axial parallel scan (half turn or full turn) using the Fourier slice theorem.

    Projections have shape ``(views, nv, nu)`` in physical line-integral units.
    Angles may be reordered, reversed, offset, or replaced by opposing views,
    with uniform or nonuniform spacing. On a stationary full turn with an offset
    detector, conjugate rays are weighted smoothly across the overlap before
    transforming. Redundant directions are averaged in physical Fourier
    coordinates after detector phase and orientation. Per-view translations are
    honored in either detector or object coordinates. On a rolled detector
    (``detector_roll``), quarter turns permute rows and columns directly and
    other roll angles resample cubically onto horizontal detector lines (weighting
    each line over its own overlap on an offset full turn). Axial pose rotations
    about z enter the view angles; out-of-plane rotations mix axial slices and
    are rejected. Detector offsets, anisotropic voxels, shifted/cropped grids,
    and fractional detector-v rows retain their physical coordinates.

    This approximate inverse uses six-point Kaiser--Bessel radial interpolation,
    linear interpolation in measured angle and a padded Cartesian inverse FFT.
    With ``filter=None`` (default), the native response cuts off at detector
    Nyquist, preserving sharper edges while transmitting more high-frequency
    noise than FBP. Setting ``filter`` to ``"ramp"``, ``"hann"`` or
    ``"shepp-logan"`` applies FBP's linear detector-interpolation response,
    any chosen window and radial replicas inside the Cartesian frequency grid.
    DC uses periodic angular trapezoid weights. The default
    ``exterior="cylinder"`` continues each row as in :func:`tomojax.recon.fbp`,
    with each edge's amplitudes averaged over a sixteenth of the half turn; the
    Cartesian transform keeps the measured detector's field, where nothing
    within three field radii wraps into it. Set ``FourierConfig(exterior="zero")``
    to assume zero attenuation beyond the detector. Angular undersampling can
    cause artifacts.

    Input may be a NumPy array, a memmap, or a raw scan's on-demand
    ``ProjectionSource``; output stays in a NumPy array or memmap, with float32
    output in ``(nz, ny, nx)`` order. New outputs are C-contiguous for downstream
    volume operations, backed by owned demand-paged host storage; supplied output
    storage is preserved. Use a C-ordered memmap of a named file for ``out`` so
    Linux writes contiguous axial slabs straight to disk.
    Their storage must not overlap. Completed slabs are
    written immediately, so a later failure may leave partial output. Input
    storage must remain unchanged during the call. This routine is not
    differentiable; use the matched projector pair for iterative solves.

    Parameters
    ----------
    geometry : Geometry
        Scan geometry, including view angles and any per-view poses.
    grid : Grid
        Reconstruction grid with named physical dimensions and voxel spacing.
    detector : Detector
        Detector dimensions and placement in the same length unit as the grid.
    projections : array-like or ProjectionSource
        Measured line integrals with shape ``(views, detector.nv, detector.nu)``.
    config : FourierConfig or None, optional
        Solver settings. None uses FourierConfig defaults.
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
    InvalidParameter
        If CuPy is unavailable or sampled measurements are nonfinite in FP32.

    Examples
    --------
    >>> import numpy as np
    >>> import tomojax as tj
    >>> from tomojax.recon import FourierConfig, fourier
    >>> grid = tj.Grid(4, 4, 1, 1.0, 1.0, 1.0)
    >>> detector = tj.Detector(4, 1, 1.0, 1.0)
    >>> geometry = tj.ParallelGeometry(grid, detector, np.linspace(0, 180, 8, endpoint=False))
    >>> data = tj.project(geometry, np.ones((1, 4, 4), np.float32))
    >>> volume = fourier(geometry, geometry.grid, geometry.detector, np.asarray(data))
    >>> volume.shape
    (1, 4, 4)
    """
    from tomojax.core.host_volume import mapped

    return mapped(fourier_into(geometry, grid, detector, projections, config=config, out=out))


@progress.task("reconstruct", "fourier", None, "slabs")
def fourier_into(
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    projections: np.ndarray | ProjectionSource,
    *,
    config: FourierConfig | None = None,
    out: HostStack | None = None,
) -> HostStack:
    """Reconstruct each Fourier slab in the supplied host storage."""
    cfg = FourierConfig() if config is None else config
    backend = resolve_fourier_backend(cfg.backend)
    shape = grid.shape
    nviews, _, _ = validate_projection_stack(
        projections, detector, geometry=geometry, context="fourier_reconstruct projections"
    )
    sampling = sampling_coordinates(geometry, grid, detector, cfg.exterior)
    depth = fourier_slab_depth(grid, sampling.detector, cfg.slices_per_batch, backend)
    output = validate_host_arrays(projections, out, shape, "fourier_reconstruct")
    host_bytes = 4 * (grid.nx * grid.ny * grid.nz + nviews * detector.nu * grid.nz)

    # Bands of a sixteenth of the free host memory, up to 4 GiB.
    budget = min(4 << 30, (host_available_memory_bytes() or 0) // 16)
    bands = (
        _RowBands(projections, sampling.order, sampling.detector, budget)
        if isinstance(projections, np.ndarray | ProjectionSource) and sampling.layout is None
        else None
    )

    def prepare(start: int) -> np.ndarray | ProjectionRows:
        return sampling.sample(
            projections, slice(start, start + depth), slice(None), depth, backend, bands
        )

    with checkpoint.slabs(output) as finished:

        def write(start: int, volume: np.ndarray) -> None:
            stop = min(start + depth, grid.nz)
            store(output[start:stop], volume)
            finished.add(start, stop)

        while True:
            progress.check_canceled()
            starts = [
                start
                for start in range(0, grid.nz, depth)
                if not finished.finished(start, min(start + depth, grid.nz))
            ]
            progress.remaining("slabs", len(starts))
            try:
                overlap = (
                    backend == "cupy" and grid.nz > depth and host_bytes >= _HOST_PIPELINE_MIN_BYTES
                )
                plan = sampling.plan(grid, cfg, depth, backend, overlap=overlap)
                if overlap:
                    _run_host_pipeline(plan, grid.nz, depth, starts, prepare, write)
                else:
                    for start in starts:
                        progress.check_canceled()
                        count = min(depth, grid.nz - start)
                        with progress.preparing("dispatch_fourier_transform", start):
                            write(start, plan.reconstruct(prepare(start), count=count))
                        progress.step("slabs")
                return output
            except Exception as error:
                if backend != "cupy" or depth == 1 or not is_oom_error(error):
                    raise
                # The pipeline has drained its transfer events. Drop this attempt's
                # buffers and the exception traceback before allocating a smaller
                # slab, rewriting every slab not yet finished.
                plan = None
            progress.retried("slab depth")
            depth = max(1, depth // 2)


class _RowBands:
    """Detector rows of every view, read in bands that serve many slabs.

    A slab samples a few rows of each view, so reading only those costs one small
    read per view and slab: millions for a large scan in a file. A band of about
    ``budget`` bytes is read instead, extending up or down the detector the way
    the slabs move.
    """

    def __init__(
        self,
        projections: np.ndarray | ProjectionSource,
        order: np.ndarray,
        detector: Detector,
        budget: int,
    ) -> None:
        self.projections, self.order, self.nv = projections, order, detector.nv
        self.rows = max(1, budget // (len(order) * detector.nu * projections.itemsize))
        self.first = 0
        self.band = np.empty((len(order), 0, detector.nu), projections.dtype)

    def __call__(self, lo: int, hi: int) -> np.ndarray:
        """Rows ``lo:hi`` of every view, in sampling order."""
        first = self.first
        if not first <= lo <= hi <= first + self.band.shape[1]:
            size = max(hi - lo, self.rows)
            first = lo if lo >= first else max(0, hi - size)
            stop = min(self.nv, first + size)
            self.band = np.empty((0, 0, 0), self.band.dtype)  # free before the next read
            self.band = gather_views(self.projections, self.order, slice(first, stop))
            self.first = first
        return self.band[:, lo - first : hi - first]


@dataclass(frozen=True)
class FourierSampling:
    """Detector coordinates, view order and pose corrections shared by Fourier slabs."""

    detector: Detector
    order: np.ndarray
    flipped: np.ndarray
    angles: tuple[float, ...]
    shifts: np.ndarray | None
    rows: np.ndarray
    vertical: np.ndarray | None
    layout: DetectorRows | None
    full_turn: bool
    exterior: _parameters.Exterior

    def plan(
        self,
        grid: Grid,
        cfg: FourierConfig,
        depth: int,
        backend: Literal["cupy", "numpy"],
        *,
        overlap: bool,
    ) -> FourierPlan:
        """Allocate one reusable transform plan for this grid and slab depth."""
        return FourierPlan(
            grid,
            self.detector,
            len(self.order),
            self.flipped,
            self.angles,
            depth,
            backend,
            full_turn=self.full_turn,
            weighted_chords=self.layout is not None and not self.layout.quarter_turn,
            async_transfers=overlap,
            shifts=self.shifts,
            filter=cfg.filter,
            exterior=self.exterior if self.layout is None or self.layout.quarter_turn else "zero",
            order=self.order,
        )

    def coordinates(self, section: slice) -> np.ndarray:
        """Detector height of each output plane, including per-view vertical shifts."""
        positions = self.rows[section]
        return positions if self.vertical is None else positions[:, None] + self.vertical

    def view_rows(self) -> tuple[np.ndarray, np.ndarray]:
        """Each view's half-open native row window over all planes, as :meth:`bounds`."""
        shift = np.zeros(len(self.order)) if self.vertical is None else self.vertical
        nv = self.detector.nv
        first = np.clip(np.floor(min_float(self.rows) + shift), 0, nv - 1).astype(np.int64)
        stop = np.ceil(max_float(self.rows) + shift).astype(np.int64) + 1
        return first, np.minimum(np.maximum(stop, first + 1), nv)

    def measured_rows(self) -> tuple[int, int]:
        """Half-open native row window that any plane of any view samples."""
        first, stop = self.view_rows()
        return int(first.min()), int(stop.max())

    def bounds(self, low: float, high: float) -> tuple[int, int]:
        """Half-open native row window containing both interpolation neighbours."""
        nv = self.detector.nv
        lo = min(max(math.floor(low), 0), nv - 1)
        return lo, min(max(math.ceil(high) + 1, lo + 1), nv)

    def sample(
        self,
        projections: np.ndarray | ProjectionSource | jax.Array,
        slabs: slice,
        views: slice,
        depth: int,
        backend: Literal["numpy", "cupy"],
        bands: _RowBands | None = None,
    ) -> np.ndarray | ProjectionRows:
        """Rows of ``views`` for planes ``slabs``; ``bands`` reads rows for every view."""
        positions = self.rows[slabs]
        if self.vertical is not None:
            positions = positions[:, None] + self.vertical[None, views]
        order = self.order[views]
        if self.layout is not None:
            first, stop = self.layout.row_range(positions)
            lo, hi = self.layout.band(self.layout.horizontal, first, stop)
            band = (
                gather_views(projections, order, slice(lo, hi))
                if isinstance(projections, np.ndarray | ProjectionSource)
                else np.asarray(projections[order, lo:hi])
            )
            projections = self.layout.parallel_band(
                band, first, stop, native=lo, exterior=self.exterior
            )
            positions = positions - first
            order = np.arange(len(order))
        elif isinstance(projections, np.ndarray | ProjectionSource):
            # The detector rows this slab samples, for every view in one parallel read:
            # gathered a few rows at a time, a stack mapped from a file stalls.
            lo, hi = self.bounds(min_float(positions), max_float(positions))
            projections = (
                bands(lo, hi)
                if bands is not None
                else gather_views(projections, order, slice(lo, hi))
            )
            positions = positions - lo
            order = np.arange(len(order))
        return _prepare_slab(projections, order, positions, depth, backend)


def _check_device_samples(sampling: FourierSampling, projections: jax.Array) -> None:
    """Check a device stack where it is, in one pass over each view's own rows."""
    first, stop = (np.zeros(len(projections), np.int64) for _ in range(2))
    lower, upper = sampling.view_rows()
    first[sampling.order], stop[sampling.order] = lower, upper
    if not _finite_windows()(projections, first, stop):
        raise InvalidParameter(
            "source", "fourier_reconstruct: sampled projection rows must be finite in FP32"
        )


@cache
def _finite_windows() -> Callable[[jax.Array, np.ndarray, np.ndarray], jax.Array]:
    """Whether every view's rows ``first[v]:stop[v]`` are finite, computed where they are."""
    import jax
    import jax.numpy as jnp

    def finite(x: jax.Array, first: jax.Array, stop: jax.Array) -> jax.Array:
        rows = jnp.arange(x.shape[1])
        inside = (rows >= first[:, None]) & (rows < stop[:, None])
        return (jnp.isfinite(x) | ~inside[:, :, None]).all()

    return jax.jit(finite)


def check_fourier_inputs(
    geometry: ScanGeometry,
    grid: Grid,
    projections: np.ndarray | ProjectionSource | jax.Array | None,
    *,
    check_samples: bool,
) -> None:
    """Validate exactly the contributing FP32 samples, in bounded groups of views and planes."""
    try:
        sampling = sampling_coordinates(geometry, grid, geometry.detector)
    except ValueError as err:
        raise InvalidParameter("method", str(err)) from err
    if projections is not None and projections.dtype.kind not in "buif":
        raise InvalidParameter(
            "source", "fourier_reconstruct: projections must be a real NumPy array"
        )
    if projections is None or isinstance(projections, ProjectionSource) or not check_samples:
        return
    if sampling.layout is None and not isinstance(projections, np.ndarray):
        _check_device_samples(sampling, projections)
        return
    # Blocks of 256 planes and groups of views of about 256 MiB of samples: a stack in
    # a file is then read in pieces of hundreds of rows a view, not one or two.
    # Groups are sampled on up to eight threads, each holding about 1 GiB, within half
    # of the free host memory.
    planes = 256
    group = max(1, (256 << 20) // (4 * planes * sampling.detector.nu))
    room = (host_available_memory_bytes() or 0) // (2 << 30)
    workers = max(1, min(8, usable_cores(), room))

    def check(z: int, views: slice) -> None:
        depth = min(planes, grid.nz - z)
        _ = sampling.sample(projections, slice(z, z + depth), views, depth, "numpy")

    tasks = [slice(first, first + group) for first in range(0, len(sampling.order), group)]
    workers = min(workers, len(tasks))
    with ThreadPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        for z in range(0, grid.nz, planes):
            progress.check_canceled()
            if pool is None:
                for views in tasks:
                    check(z, views)
            else:
                for done in [pool.submit(check, z, views) for views in tasks]:
                    done.result()


def sampling_coordinates(
    geometry: ScanGeometry, grid: Grid, detector: Detector, exterior: _parameters.Exterior = "zero"
) -> FourierSampling:
    """Resolve the physical detector rows, view order and translations shared by plan and run."""
    require_parallel_beam(geometry, "fourier_reconstruct")
    directions, translations = axial_trajectory(geometry, np.asarray(geometry.angles))
    order, flipped, angles = sorted_half_turn(directions)
    roll = float(getattr(geometry, "detector_roll", 0.0) or 0.0)
    asymmetric = detector.center[0] != 0 or roll % 90 != 0
    full_turn = asymmetric and stationary_full_turn(directions, translations)
    layout = DetectorRows(detector, roll, full_turn) if roll else None
    if layout is not None:
        detector = layout.filter_detector(exterior)
    plan_detector, shifts, vertical = detector, None, None
    origin = grid_volume_origin(grid)
    positions = (origin[2] + np.arange(grid.nz) * grid.vz - detector.center[1]) / detector.dv + (
        detector.nv - 1
    ) / 2
    if translations is not None:
        translations = translations[order]
        # Cover every translated detector field while retaining the physical
        # detector phase through a compensating per-view shift.
        extent = float(np.max(np.abs(detector.center[0] - translations[:, 0])))
        if extent > abs(detector.center[0]):
            plan_detector = replace(detector, center=(extent, detector.center[1]))
        if np.any(translations[:, 0]):
            shifts = (
                translations[:, 0] + plan_detector.center[0] - detector.center[0]
            ) / detector.du
        vertical = translations[:, 1] / detector.dv
    if not np.isfinite(positions).all() or (
        vertical is not None and not np.isfinite(vertical).all()
    ):
        raise ValueError("fourier_reconstruct: detector-row coordinates must be finite")
    return FourierSampling(
        plan_detector,
        order,
        flipped,
        angles,
        shifts,
        positions,
        vertical,
        layout,
        full_turn,
        exterior,
    )


def _prepare_slab(
    projections: np.ndarray | ProjectionSource | jax.Array,
    order: np.ndarray,
    positions: np.ndarray,
    depth: int,
    backend: Literal["numpy", "cupy"],
) -> np.ndarray | ProjectionRows:
    """Finite measured rows for a fixed-depth FFT, padded only after row sampling."""
    data = (prepare_projection_rows if backend == "cupy" else sample_projection_rows)(
        projections, order, positions
    )
    if isinstance(data, ProjectionRows):
        return data
    check_samples(data)
    if len(positions) < depth:
        data = np.pad(data, ((0, depth - len(positions)), (0, 0), (0, 0)))
    return data


def _run_host_pipeline(
    plan: FourierPlan,
    nz: int,
    depth: int,
    starts: Sequence[int],
    prepare: Callable[[int], np.ndarray | ProjectionRows],
    write: Callable[[int, np.ndarray], None],
) -> None:
    """Overlap staging and transfers of the slabs at ``starts``; CUDA stays on this thread."""
    pending: list[tuple[int, PendingSlab]] = []
    with (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="tomojax-fourier-read") as reader,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="tomojax-fourier-write") as writer,
    ):
        written: Future[None] | None = None

        def finish(start: int, job: PendingSlab) -> None:
            nonlocal written
            volume = job.wait()[: min(depth, nz - start)]
            if written is not None:
                written.result()
                progress.step("slabs")
                progress.check_canceled()
            written = writer.submit(write, start, volume)

        prepared = reader.submit(prepare, starts[0]) if starts else None
        try:
            for index, start in enumerate(starts):
                progress.check_canceled()
                try:
                    assert prepared is not None
                    data = prepared.result()
                    prepared = None
                except BaseException:
                    # A later invalid input must still commit completed slabs.
                    for first, job in pending:
                        finish(first, job)
                    pending.clear()
                    raise
                stop = min(start + depth, nz)
                if index + 1 < len(starts):
                    prepared = reader.submit(prepare, starts[index + 1])
                with progress.preparing("dispatch_fourier_transform", start):
                    pending.append((start, plan.enqueue(data, count=stop - start)))
                del data
                if len(pending) >= 2:
                    finish(*pending.pop(0))
            for first, job in pending:
                finish(first, job)
            pending.clear()
            if written is not None:
                written.result()
                progress.step("slabs")
        finally:
            # Drain GPU work even if an output write fails. Buffer owners stay
            # alive through their completion event; executors join host workers.
            for _, job in pending:
                job.synchronize()
