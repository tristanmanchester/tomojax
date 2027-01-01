"""Slab FFT execution and runtime selection of available CUDA support."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
import operator
from threading import Lock
from typing import TYPE_CHECKING, Literal

import numpy as np

from tomojax import progress
from tomojax._parameters import DEFAULT_EXTERIOR, Exterior, Filter
from tomojax.errors import HardwareUnavailable
from tomojax.geometry import Detector, Grid, grid_volume_origin
from tomojax.geometry.coverage import conjugate_weights, outer_edge

from ._continuation import continued_width
from ._fourier_exterior import FourierExterior
from ._fourier_grid import interpolate_numpy, next_fast_len, radial_coefficients, transform_grid
from ._fourier_opposites import OpposedDirections
from ._fourier_rows import ProjectionRows, interpolate_projection_rows
from ._pinned import PinnedPool

if TYPE_CHECKING:
    from collections.abc import Sequence

    import cupy as cp
    import jax

    from tomojax._typed_arrays import Device, Float64Array
    from tomojax.core.cuda_types import CuPyValue


def _cupy_device() -> int:
    """Return the current usable CuPy device without changing the caller's CUDA context."""
    try:
        import cupy
    except ImportError as err:
        raise HardwareUnavailable(
            "config.backend", "fourier_reconstruct: backend='cupy' requires tomojax[fourier-cuda12]"
        ) from err
    if not cupy.cuda.is_available():
        raise HardwareUnavailable("config.backend", "fourier_reconstruct: CuPy needs a CUDA device")
    return cupy.cuda.runtime.getDevice()


def resolve_fourier_backend(
    backend: Literal["auto", "numpy", "cupy"], *, devices: Sequence[Device] | None = None
) -> Literal["numpy", "cupy"]:
    """Resolve auto once, without falling back after reconstruction has started."""
    if backend == "cupy":
        _ = _cupy_device()
        return "cupy"
    if backend == "numpy":
        return "numpy"
    if backend != "auto":
        raise ValueError("fourier_reconstruct: backend must be 'auto', 'numpy' or 'cupy'")
    from tomojax.core.backend_policy import cuda_backend
    from tomojax.core.devices import current_device

    candidates = devices or (current_device(),)
    if cuda_backend(candidates[0].platform):
        try:
            ordinal = _cupy_device()
            if any(device.local_hardware_id == ordinal for device in candidates):
                return "cupy"
        except HardwareUnavailable:
            pass
    return "numpy"


def _free_device_memory() -> int:
    import cupy

    return int(cupy.cuda.runtime.memGetInfo()[0])


def fourier_device_memory() -> tuple[int, int]:
    """Current CUDA ordinal and free driver bytes used for Fourier slab planning."""
    return _cupy_device(), _free_device_memory()


def fourier_slab_depth(
    grid: Grid,
    detector: Detector,
    requested: int | None,
    backend: Literal["numpy", "cupy"],
    *,
    available: int | None = None,
) -> int:
    """Bound automatic CUDA FFT planes before allocation; explicit budgets stay fixed."""
    if requested is not None:
        depth = operator.index(requested)
    elif backend == "cupy":
        shape, _ = transform_grid(grid, detector)
        # Several transform buffers, workspaces and pending transfers coexist.
        # Bounding one padded FP32 plane stack avoids expensive retry cascades.
        free = _free_device_memory() if available is None else available
        budget = min(512 * 1024**2, free // 32)
        planes = max(1, budget // (4 * shape[0] * shape[1]))
        depth = min(16, 1 << (planes.bit_length() - 1))
    else:
        depth = 16
    if depth < 1:
        raise ValueError("fourier_reconstruct: slices_per_batch must be positive")
    return min(depth, grid.nz)


class _Geometry:
    def __init__(
        self,
        grid: Grid,
        detector: Detector,
        nviews: int,
        flipped: np.ndarray | tuple[int, ...],
        angles: tuple[float, ...] | np.ndarray,
        backend: Literal["numpy", "cupy"],
        filter: Filter | None = None,
        exterior: Exterior = DEFAULT_EXTERIOR,
    ) -> None:
        self.cuda = backend == "cupy"
        if self.cuda:
            import cupy as xp

            from ._fourier_cuda import mass_deapod_kernel

            self.mass_kernel = mass_deapod_kernel()
        else:
            xp = np
        self.xp = xp
        self.filter = filter
        self.grid, self.detector = grid, detector
        angles, starts, counts = np.unique(angles, return_index=True, return_counts=True)
        self.nviews = len(angles)
        self.groups = None if self.nviews == nviews else np.append(starts, nviews).astype(np.int32)
        # The ungrouped kernel never reads this pointer. Uploading an empty
        # CuPy array here can precede a cuFFT illegal address in a later JAX FFT.
        self.device_groups = np.uintp(0) if self.groups is None else xp.asarray(self.groups)
        gaps = np.diff(np.append(angles, angles[0] + np.pi)).astype(np.float64)
        self.view_weights = xp.asarray(
            np.repeat((gaps + np.roll(gaps, 1)) / (2 * np.pi * counts), counts)
        )
        self.uniform = np.allclose(gaps, np.pi / self.nviews, rtol=1e-5, atol=np.deg2rad(2e-5))
        # Rows are continued past the detector's edges before their transform (see
        # _continuation). The Cartesian grid keeps the measured detector's field: at
        # twice its width, nothing within three field radii wraps into the field.
        width = (
            continued_width(detector.nu)
            if exterior == "cylinder" and not self.cuda
            else detector.nu
        )
        self.nfft = max(64, next_fast_len(2 * width))
        self.shape, self.crop = transform_grid(grid, detector)
        self.flipped = xp.asarray(flipped, dtype=np.int8)
        self.period_phase = complex(np.exp(2j * np.pi * (width - 1) / 2))
        real = np.float32 if self.cuda else np.float64
        complex_dtype = np.complex64 if self.cuda else np.complex128
        phase, deapod, table = radial_coefficients(width, self.nfft, detector.du)
        self.projection_phase = xp.asarray(phase, dtype=complex_dtype)
        self.deapod = xp.asarray(deapod, dtype=real)
        self.table = xp.asarray(table, dtype=real)
        py, px = self.shape
        qx = px // 2 + 1
        self.coordinates = self._coordinates(angles)
        self.y_boundary = None
        stop = qx - 1 if px % 2 == 0 else qx
        if py % 2 == 0 and (filter is not None or grid.vy > detector.du) and stop > 1:
            # At y Nyquist, -ky maps to the same stored bin. If its line is
            # inside the detector's disk, conjugate symmetry needs the missing
            # opposite-x sample, not just conjugation of the current sample.
            coordinates = self._coordinates(angles, mirror=True)
            self.y_boundary = (coordinates, stop)
        if self.cuda:
            from ._fourier_cuda import interpolation_kernel

            self.kernel = interpolation_kernel(
                y_boundary=self.y_boundary is not None,
                repeats=self.groups is not None,
                exterior=exterior == "cylinder",
            )

    def _coordinates(
        self, angles: Float64Array, *, mirror: bool = False
    ) -> tuple[
        np.ndarray | CuPyValue,
        np.ndarray | CuPyValue,
        np.ndarray | CuPyValue,
        np.ndarray | CuPyValue,
    ]:
        if self.cuda:
            return self._cuda_coordinates(angles, mirror=mirror)
        grid, detector = self.grid, self.detector
        py, px = self.shape
        fy = np.fft.fftfreq(py, d=grid.vy)[:, None]
        # Retain the full transform's negative x Nyquist frequency, including
        # the opposite-x samples needed at the y boundary of an anisotropic grid.
        fx = np.fft.fftfreq(px, d=grid.vx)[None, : px // 2 + 1]
        if mirror:
            stop = px // 2 if px % 2 == 0 else px // 2 + 1
            fy, fx = fy[py // 2 : py // 2 + 1], -fx[:, 1:stop]
        radial = np.sqrt(fx * fx + fy * fy) * (self.nfft * detector.du)
        first_angle = float(angles[0])
        direction = np.mod(np.arctan2(-fy, fx) - first_angle, 2 * np.pi)
        if self.uniform:
            angle = direction * (self.nviews / np.pi)
        else:
            # Interpolate in measured angle, not view index. Include the opposing
            # half turn and periodic endpoint, retaining FP64 angular fractions.
            knots = angles - first_angle
            knots = np.concatenate((knots, knots + np.pi, [2 * np.pi]))
            angle = np.interp(direction, knots, np.arange(2 * self.nviews + 1))
        detector_phase = np.exp(
            -2j * np.pi * radial * detector.center[0] / (self.nfft * detector.du)
        )
        ox, oy, _ = grid_volume_origin(grid)
        phase = np.exp(
            2j * np.pi * (fx * (ox - self.crop[1] * grid.vx) + fy * (oy - self.crop[0] * grid.vy))
        )
        if self.filter is not None:
            # The ramp acts at the folded detector frequency, the tent and
            # the polar Jacobian at the physical Cartesian radius.
            f = radial / self.nfft
            folded = np.abs(f - np.rint(f))
            gain = np.sinc(f) ** 2 * np.divide(folded, f, out=np.ones_like(f), where=f != 0)
            if self.filter == "hann":
                gain *= np.cos(np.pi * folded) ** 2
            elif self.filter == "shepp-logan":
                gain *= np.sinc(folded)
            phase *= gain
        return angle, radial, phase, detector_phase

    def _cuda_coordinates(
        self, angles: Float64Array, *, mirror: bool
    ) -> tuple[CuPyValue, CuPyValue, CuPyValue, CuPyValue]:
        from ._fourier_cuda import coordinates_kernel

        xp, grid, detector = self.xp, self.grid, self.detector
        py, px = self.shape
        stop = px // 2 if px % 2 == 0 else px // 2 + 1
        shape = (1, stop - 1) if mirror else (py, px // 2 + 1)
        arrays = (
            xp.empty(shape, np.float64),
            xp.empty(shape, np.float32),
            xp.empty(shape, np.complex64),
            xp.empty(shape, np.complex64),
        )
        # Repeated source angles were combined before these coordinates were built.
        knots = np.asarray(angles) - angles[0]
        knots = xp.asarray(np.concatenate((knots, knots + np.pi, [2 * np.pi])))
        ox, oy, _ = grid_volume_origin(grid)
        coordinates_kernel()(
            (-(-arrays[0].size // 256),),
            (256,),
            (
                *arrays,
                knots,
                np.int32(self.nviews),
                np.int32(self.uniform),
                np.int32(px),
                np.int32(py),
                np.int32(mirror),
                np.float64(grid.vx),
                np.float64(grid.vy),
                np.float64(ox - self.crop[1] * grid.vx),
                np.float64(oy - self.crop[0] * grid.vy),
                np.float64(detector.du),
                np.float64(detector.center[0]),
                np.int32(self.nfft),
                np.int32((None, "ramp", "hann", "shepp-logan").index(self.filter)),
                np.float64(angles[0]),
                np.int64(arrays[0].size),
            ),
        )
        return arrays


@lru_cache(maxsize=8)
def _cached_geometry(
    grid: Grid,
    detector: Detector,
    nviews: int,
    flipped: tuple[int, ...],
    angles: tuple[float, ...],
    device: int,
    filter: Filter | None,
    exterior: Exterior,
) -> tuple[_Geometry, cp.cuda.Event]:
    """Retain small immutable geometry arrays; no mutable slab buffers."""
    import cupy

    with cupy.cuda.Device(device):
        geometry = _Geometry(grid, detector, nviews, flipped, angles, "cupy", filter, exterior)
        ready = cupy.cuda.Event()
        ready.record()
    return geometry, ready


def _plan_geometry(
    grid: Grid,
    detector: Detector,
    nviews: int,
    flipped: np.ndarray | tuple[int, ...],
    angles: tuple[float, ...],
    backend: Literal["numpy", "cupy"],
    filter: Filter | None,
    exterior: Exterior,
) -> _Geometry:
    """Acquire immutable geometry and make its initialization visible to this stream."""
    shape, _ = transform_grid(grid, detector)
    if backend == "cupy" and shape[0] * shape[1] <= 131072:
        import cupy

        geometry, ready = _cached_geometry(
            grid,
            detector,
            nviews,
            tuple(map(int, flipped)),
            angles,
            cupy.cuda.runtime.getDevice(),
            filter,
            exterior,
        )
        cupy.cuda.get_current_stream().wait_event(ready)
        return geometry
    return _Geometry(grid, detector, nviews, flipped, angles, backend, filter, exterior)


_STREAMS_LOCK = Lock()


@lru_cache(maxsize=8)
def _cached_transfer_streams(device: int) -> tuple[cp.cuda.Stream, ...]:
    """Reuse device queues so repeated calls reuse CuPy's stream-local arenas."""
    import cupy

    with cupy.cuda.Device(device):
        return tuple(cupy.cuda.Stream(non_blocking=True) for _ in range(3))


def _transfer_streams(device: int) -> tuple[cp.cuda.Stream, ...]:
    # lru_cache alone can create duplicate queues on simultaneous first calls.
    with _STREAMS_LOCK:
        return _cached_transfer_streams(device)


def _fft_plan(
    queue: cp.cuda.Stream | None, shape: tuple[int, ...], batch: int
) -> cp.cuda.cufft.Plan1d | cp.cuda.cufft.PlanNd:
    """A batched R2C plan over rows (``shape`` of one length) or C2R plan over planes.

    Plans are kept per device queue for later reconstructions: making and
    destroying them costs more than a small slab's transforms.
    """
    import cupy

    with _STREAMS_LOCK:
        return _cached_fft_plan(
            cupy.cuda.runtime.getDevice(), 0 if queue is None else queue.ptr, shape, batch
        )


@lru_cache(maxsize=4)
def _cached_fft_plan(
    _device: int, _queue: int, shape: tuple[int, ...], batch: int
) -> cp.cuda.cufft.Plan1d | cp.cuda.cufft.PlanNd:
    from cupy.cuda import cufft

    cuda_fft = cufft
    if len(shape) == 1:
        return cuda_fft.Plan1d(shape[0], cuda_fft.CUFFT_R2C, batch)
    py, px = shape
    qx = px // 2 + 1
    return cuda_fft.PlanNd(
        shape,
        (py, qx),
        1,
        py * qx,
        shape,
        1,
        px * py,
        cuda_fft.CUFFT_C2R,
        batch,
        "C",
        2,
        px,
    )


_NONFINITE = "fourier reconstruction must be finite in FP32"


@dataclass
class PendingSlab:
    output: np.ndarray
    finite: np.ndarray  # whether every value of output is finite, downloaded with it
    event: cp.cuda.Event
    owners: tuple[object, ...]

    def synchronize(self) -> None:
        """Wait until the slab and its finite flag are on the host."""
        self.event.synchronize()

    def wait(self) -> np.ndarray:
        """The downloaded slab, once its copy is complete.

        Raises
        ------
        ValueError
            If any value of the slab is not finite.
        """
        self.synchronize()
        if not self.finite.all():
            raise ValueError(_NONFINITE)
        return self.output


class FourierPlan:
    def __init__(
        self,
        grid: Grid,
        detector: Detector,
        nviews: int,
        flipped: np.ndarray | tuple[int, ...],
        angles: tuple[float, ...],
        depth: int,
        backend: Literal["numpy", "cupy"],
        *,
        filter: Filter | None = None,
        exterior: Exterior = DEFAULT_EXTERIOR,
        full_turn: bool = False,
        weighted_chords: bool = False,
        async_transfers: bool = False,
        shifts: np.ndarray | None = None,
        order: np.ndarray | None = None,
    ) -> None:
        self.cuda = backend == "cupy"
        cuda = None
        if self.cuda:
            import cupy as xp

            cuda = xp.cuda
            if progress.tracking_placement():
                progress.placed((f"gpu:{cuda.runtime.getDevice()}",))
        else:
            xp = np
            progress.placed(("cpu:0",))
        self.xp = xp
        self.filter = filter
        self.grid, self.detector = grid, detector
        self.depth = depth
        self.upload = self.compute = self.download = None
        self._pinned = None
        self._upload_slot = None
        self._last_uploaded = None
        if cuda is not None and async_transfers:
            self.upload, self.compute, self.download = _transfer_streams(cuda.runtime.getDevice())
            self._pinned = PinnedPool(
                lambda size: cuda.PinnedMemoryPointer(cuda.PinnedMemory(size), 0)
            )
        # Construct geometry on the compute stream too, so its temporary
        # allocations can be reused by the FFT rather than held in another arena.
        with (
            progress.preparing("plan_fourier_transform"),
            self.compute if self.compute is not None else nullcontext(),
        ):
            edge = outer_edge(detector.center[0], full_turn=full_turn)
            self.opposites = (
                OpposedDirections(angles, flipped, xp.asarray)
                if edge is not None or (full_turn and weighted_chords)
                else None
            )
            self.redundancy = None
            if self.opposites is not None:
                angles, flipped, order = self.opposites.sampling
                nviews = len(angles)
                if not weighted_chords:
                    self.redundancy = xp.asarray(
                        conjugate_weights(detector.nu, detector.center[0] / detector.du)
                    )
            geometry = _plan_geometry(
                grid, detector, nviews, flipped, angles, backend, filter, exterior
            )
            self.shifts = None if shifts is None else xp.asarray(shifts, dtype=np.float32)
            self.source_views, self.geometry = nviews, geometry
            self.exterior = (
                FourierExterior(
                    xp,
                    detector,
                    nviews,
                    order,
                    flipped,
                    geometry.nfft,
                    edge=edge,
                )
                if exterior == "cylinder"
                else None
            )
            if self.cuda:
                self.kernel = geometry.kernel
                if self.shifts is not None:
                    from ._fourier_cuda import interpolation_kernel

                    self.kernel = interpolation_kernel(
                        y_boundary=geometry.y_boundary is not None,
                        repeats=self.geometry.groups is not None,
                        translated=True,
                        exterior=self.exterior is not None,
                    )
                self.row_mass = xp.empty((depth, nviews), dtype=np.float64)
            py, px = self.geometry.shape
            dtype = np.complex64 if self.cuda else np.complex128
            self.frequencies = xp.empty((depth, py, px // 2 + 1), dtype=dtype)
            if self.cuda:
                self.inverse_plan = _fft_plan(self.compute, self.geometry.shape, depth)

    def _interpolate_cuda(self, spectrum: CuPyValue, tails: tuple[CuPyValue, ...]) -> None:
        output = self.frequencies
        angle, radial, phase, detector_phase = self.geometry.coordinates
        layers = min(self.depth, 65535)
        args = (
            spectrum,
            angle,
            radial,
            phase,
            output,
            np.int64(output.shape[1] * output.shape[2]),
            np.int32(self.depth),
            np.int32(self.geometry.nviews),
            np.int32(self.source_views),
            self.geometry.device_groups,
            np.int32(spectrum.shape[-1]),
            np.int32(self.geometry.nfft),
            np.float32(self.geometry.period_phase.real),
            np.float32(self.geometry.period_phase.imag),
            self.geometry.table,
            detector_phase,
            self.geometry.flipped,
            self.row_mass,
            self.geometry.view_weights,
            np.float64(self.detector.du),
            np.int32(1),
            np.int32(self.filter is not None),
        )
        args += tails
        if self.shifts is not None:
            args += (self.shifts,)
        if self.geometry.y_boundary is not None:
            coordinates, stop = self.geometry.y_boundary
            args += (
                *coordinates,
                np.int64(self.geometry.shape[0] // 2 * output.shape[2]),
                np.int32(stop),
            )
        self.kernel(
            (
                (output.shape[1] * output.shape[2] + 255) // 256,
                layers,
                (self.depth + layers - 1) // layers,
            ),
            (256,),
            args,
        )

    def _compute_volume(
        self, raw: np.ndarray | CuPyValue, count: int, *, jax_owners: list[object] | None = None
    ) -> np.ndarray | CuPyValue:
        xp = self.xp
        tails = (np.uint64(0), np.uint64(0))
        exterior_mass = None
        mass = None
        if self.opposites is not None:
            raw = self.opposites.sample(raw)
        if self.exterior is not None:
            raw, tails, exterior_mass = self.exterior.transform(
                raw, self.redundancy, jax_rows=jax_owners is not None
            )
            if jax_owners is not None:
                # XLA can reuse a DLPack allocation as soon as its CuPy view dies.
                # The gridding and mass kernels still read these on the compute stream.
                jax_owners.extend((*tails, exterior_mass))
        elif self.redundancy is not None:
            raw = raw * self.redundancy
        if self.cuda:
            rows = self.depth * self.source_views
            fft_rows = xp.empty((*raw.shape[:-1], self.geometry.nfft), dtype=np.float32)
            self.geometry.mass_kernel(
                ((rows + 7) // 8,),
                (256,),
                (
                    raw,
                    self.geometry.deapod,
                    self.row_mass,
                    fft_rows,
                    np.int32(raw.shape[-1]),
                    np.int32(self.geometry.nfft),
                    np.int64(rows),
                ),
            )
        else:
            mass = (
                xp.sum(raw, axis=-1, dtype=np.float64) @ self.geometry.view_weights
            ) * self.detector.du
            raw *= self.geometry.deapod
            fft_rows = raw
        with (
            _fft_plan(self.compute, (self.geometry.nfft,), fft_rows.size // self.geometry.nfft)
            if self.cuda
            else nullcontext()
        ):
            spectrum = xp.fft.rfft(fft_rows, n=self.geometry.nfft, axis=-1)
        del fft_rows  # cuFFT can reuse this stream's row storage for the Cartesian inverse.
        _ = xp.multiply(spectrum, self.geometry.projection_phase, out=spectrum)
        if self.cuda:
            if exterior_mass is not None:
                self.row_mass += exterior_mass
            self._interpolate_cuda(spectrum, tails)
        else:
            self.frequencies = interpolate_numpy(
                spectrum,
                *self.geometry.coordinates,
                self.geometry.flipped,
                self.geometry.table,
                self.geometry.nfft,
                self.geometry.period_phase,
                self.geometry.groups,
                self.shifts,
                replicas=self.filter is not None,
            )
            self.frequencies[:, 0, 0] = mass
            if self.geometry.y_boundary is not None:
                coordinates, stop = self.geometry.y_boundary
                mirror = interpolate_numpy(
                    spectrum,
                    *coordinates,
                    self.geometry.flipped,
                    self.geometry.table,
                    self.geometry.nfft,
                    self.geometry.period_phase,
                    self.geometry.groups,
                    self.shifts,
                    replicas=self.filter is not None,
                )
                row = self.frequencies[:, self.geometry.shape[0] // 2, 1:stop]
                row[:] = 0.5 * (row + mirror[:, 0, :].conj())
        # Interpolation has consumed the projection FFT. Its storage can now
        # serve the Cartesian FFT on this same compute stream.
        del spectrum
        cy, cx = self.geometry.crop
        normalization = 1
        if self.cuda:
            from cupy.cuda import cufft

            # cuFFT may destroy the input; the next slab overwrites every
            # frequency. Its inverse is unnormalized: normalize only the crop.
            volume = xp.empty((self.depth, *self.geometry.shape), dtype=np.float32)
            self.inverse_plan.fft(self.frequencies, volume, cufft.CUFFT_INVERSE)
            normalization = self.geometry.shape[0] * self.geometry.shape[1]
        else:
            volume = xp.fft.irfft2(self.frequencies, s=self.geometry.shape, axes=(-2, -1))
        # Keep fixed FFT batches, but do not materialize or transfer padded output.
        # Dense scalar arithmetic needs no sparse-operand dispatch or its imports.
        scale = 1.0 / (self.grid.vx * self.grid.vy * normalization)
        return xp.multiply(volume[:count, cy : cy + self.grid.ny, cx : cx + self.grid.nx], scale)

    def reconstruct(self, host: np.ndarray | ProjectionRows, *, count: int) -> np.ndarray:
        """The first ``count`` slices of the slab, on the host; ValueError unless finite."""
        xp = self.xp
        with self.compute if self.compute is not None else nullcontext():
            # NumPy must also copy: deapodization must not mutate caller storage.
            if isinstance(host, ProjectionRows):
                source = xp.asarray(host.samples)
                raw, _owners = interpolate_projection_rows(host, source, self.depth, xp)
                raw = raw.astype(self.geometry.deapod.dtype, copy=False)
            else:
                raw = xp.array(host, dtype=self.geometry.deapod.dtype, copy=True)
            volume = self._compute_volume(raw, count)
            if self.cuda:
                device: CuPyValue = volume
                output: np.ndarray = device.get()
            else:
                output = volume.astype(np.float32)
            if not np.isfinite(output).all():
                raise ValueError(_NONFINITE)
            return output

    def enqueue(self, host: np.ndarray | ProjectionRows, *, count: int) -> PendingSlab:
        import cupy as xp

        assert self.upload is not None
        assert self.compute is not None
        assert self.download is not None
        samples = host.samples if isinstance(host, ProjectionRows) else host
        assert self._pinned is not None
        # Reuse one upload slot after its H2D event, without waiting for compute
        # or download. PendingSlab retains retired slots if a larger slab grows it.
        if self._last_uploaded is not None:
            self._last_uploaded.synchronize()
        if self._upload_slot is None or self._upload_slot.size < samples.size:
            memory = xp.cuda.PinnedMemoryPointer(xp.cuda.PinnedMemory(samples.size * 4), 0)
            self._upload_slot = np.ndarray((samples.size,), dtype=np.float32, buffer=memory)
        staged = self._upload_slot[: samples.size].reshape(samples.shape)
        np.copyto(staged, samples)
        try:
            with self.upload:
                source = xp.empty(staged.shape, dtype=np.float32)
                # We own staged through the copy event. CuPy's asarray watch
                # list would retain the last pinned upload after the plan dies.
                # Fully zero-extended slabs have no measured rows to transfer.
                if staged.nbytes:
                    source.data.copy_from_host_async(staged.ctypes.data, staged.nbytes, self.upload)
                uploaded = xp.cuda.Event()
                uploaded.record()
                self._last_uploaded = uploaded
            self.compute.wait_event(uploaded)
            with self.compute:
                owners = ()
                raw = source
                if isinstance(host, ProjectionRows):
                    raw, owners = interpolate_projection_rows(host, source, self.depth, xp)
                volume: CuPyValue = self._compute_volume(raw, count)
                interpolation = (
                    (host.lower, host.upper, host.fraction)
                    if isinstance(host, ProjectionRows)
                    else ()
                )
                return self._download_slab(
                    volume, (staged, source, raw, uploaded, *interpolation, *owners)
                )
        except BaseException:
            self.synchronize()
            raise

    def enqueue_rows(
        self, data: jax.Array | np.ndarray, order: np.ndarray, positions: np.ndarray
    ) -> PendingSlab:
        """Borrow device source rows, making an owned FFT slab and output download."""
        import cupy as xp
        import jax

        assert self.compute is not None
        assert self.download is not None
        try:
            with self.compute:
                jax_rows = isinstance(data, jax.Array) and all(
                    device.platform == "gpu" for device in data.devices()
                )
                source = xp.from_dlpack(data) if jax_rows else xp.asarray(np.asarray(data))
                positions = np.clip(positions, -1, data.shape[1])
                indices = np.floor(positions).astype(np.int64)
                fraction = (positions - indices).astype(np.float32)
                lower = np.where((indices >= 0) & (indices < data.shape[1]), indices, -1)
                upper = np.where(
                    (indices + 1 >= 0) & (indices + 1 < data.shape[1]) & (fraction != 0),
                    indices + 1,
                    -1,
                )
                rows = ProjectionRows(source, lower, upper, fraction)
                raw, metadata = interpolate_projection_rows(
                    rows, source, self.depth, xp, order=order
                )
                del rows
                owners: list[object] = [data, source, raw, *metadata]
                volume: CuPyValue = self._compute_volume(
                    raw, len(positions), jax_owners=owners if jax_rows else None
                )
                return self._download_slab(volume, tuple(owners))
        except BaseException:
            self.synchronize()
            raise

    def _download_slab(self, volume: CuPyValue, owners: tuple[object, ...]) -> PendingSlab:
        """Queue copies from the active compute stream and retain cross-stream inputs."""
        import cupy as xp

        from ._fourier_cuda import finite_kernel

        assert self._pinned is not None
        assert self.download is not None
        count = min(1024, (volume.size + 255) // 256)
        flags = xp.empty(count, dtype=np.bool_)
        finite_kernel()((count,), (256,), (volume, np.int64(volume.size), flags))
        computed = xp.cuda.Event()
        computed.record()
        output = self._pinned.empty(volume.shape)
        host_flags = self._pinned.empty((count,), np.bool_)
        self.download.wait_event(computed)
        with self.download:
            volume.get(out=output, stream=self.download, blocking=False)
            flags.get(out=host_flags, stream=self.download, blocking=False)
            copied = xp.cuda.Event()
            copied.record()
        return PendingSlab(output, host_flags, copied, (*owners, volume, flags, computed))

    def synchronize(self) -> None:
        """Drain every queue before releasing borrowed producers or retrying a slab."""
        for stream in (self.upload, self.compute, self.download):
            if stream is not None:
                stream.synchronize()
