"""Estimate the part of a measured line integral made outside the requested voxel grid."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from tomojax import progress
from tomojax._typed_arrays import (
    Float32Array,
    Float64Array,
    max_float,
    numpy_float32_array,
    numpy_float64_array,
)
from tomojax.core import checkpoint
from tomojax.core.geometry.cone import cone_parts
from tomojax.core.host_volume import host_array, usable_cores
from tomojax.core.multires import LinearAxis
from tomojax.geometry import Detector, Geometry, Grid, ParallelGeometry, grid_volume_origin
from tomojax.geometry.coverage import group_repeats, scan_outer_edge

from ._continuation import Continuation
from ._exterior_fit import CompletedRows, fitted_columns, view_poses, view_stride
from ._exterior_rows import ObliqueExterior, detector_means
from ._truncation import axis_distance
from .cgls import CGLSConfig, resident_bytes

if TYPE_CHECKING:
    from collections.abc import Iterator

    import jax

    from tomojax._parameters import ReconMethod
    from tomojax.core.cuda_types import CuPyValue

    from .fista_tv import FISTAConfig
    from .mlem import MLEMConfig
    from .sirt import SIRTConfig
    from .spdhg_tv import SPDHGConfig


def _unseen(
    geometry: Geometry, detector: Detector, grid: Grid, poses: Float32Array
) -> np.typing.NDArray[np.bool_]:
    """Extended detector columns whose entire pixel misses the grid in each view."""
    spacing = np.array([grid.vx, grid.vy, grid.vz])
    lower = np.asarray(grid_volume_origin(grid)) - spacing / 2
    box = np.stack([lower, lower + np.array([grid.nx, grid.ny, grid.nz]) * spacing])
    corners = box[np.indices((2, 2, 2)).reshape(3, 8).T, np.arange(3)]
    world: Float64Array = corners @ poses[:, :3, :3].swapaxes(1, 2) + poses[:, None, :3, 3]
    parts = cone_parts(geometry, detector)
    if parts is None:
        roll = math.radians(float(getattr(geometry, "detector_roll", 0)))
        u = numpy_float64_array(
            (world[..., 0] * math.cos(roll) + world[..., 2] * math.sin(roll) - detector.center[0])
            / detector.du
        )
    else:
        u = np.empty(world.shape[:2])
        first = 0
        for count, beam, own in parts:
            last = first + (count or len(poses))
            source = beam.source()
            center, horizontal, vertical = beam.detector_frame(own)
            normal = np.cross(horizontal, vertical)
            rays: Float64Array = world[first:last] - source
            depth: Float64Array = rays @ normal
            with np.errstate(divide="ignore", invalid="ignore"):
                hit: Float64Array = (
                    source + rays * (((center - source) @ normal) / depth)[..., None]
                )
                columns: Float64Array = (hit - center) @ horizontal / own.du
            # A box crossing the source plane has no bounded detector silhouette.
            ordered = np.sort(depth, axis=1)
            crossing = (ordered[:, 0] <= 0) & (ordered[:, -1] >= 0)
            columns[crossing, :2] = [-np.inf, np.inf]
            u[first:last] = columns
            first = last
    column = np.arange(detector.nu, dtype=np.float64) - (detector.nu - 1) / 2
    bounds = np.sort(u, axis=1)
    return (column[None, :] + 0.5 < bounds[:, :1]) | (column[None, :] - 0.5 > bounds[:, -1:])


def exterior_fraction(wide: Grid, grid: Grid) -> Float32Array:
    """Fraction of each coarse lateral cell lying outside the requested box."""
    fractions: list[Float64Array] = []
    for axis, (n, step, count, pitch) in enumerate(
        zip(
            (wide.nx, wide.ny),
            (wide.vx, wide.vy),
            (grid.nx, grid.ny),
            (grid.vx, grid.vy),
            strict=True,
        )
    ):
        lower = grid_volume_origin(grid)[axis] - pitch / 2
        cells = grid_volume_origin(wide)[axis] + np.arange(n) * step
        overlap = np.minimum(cells + step / 2, lower + count * pitch) - np.maximum(
            cells - step / 2, lower
        )
        fractions.append(np.clip(overlap / step, 0, 1))
    fraction = np.multiply.outer(fractions[1], fractions[0], dtype=np.float32)
    np.subtract(1, fraction, out=fraction)
    return fraction


class _Binning(NamedTuple):
    factor: int


def sampling_columns(columns: int) -> int:
    """Number of detector columns used to resolve the smooth exterior field."""
    return min(columns, max(64, min(128, math.ceil(columns / 4))))


@dataclass(frozen=True)
class _Sampling:
    detector: Detector
    grid: Grid
    binning: int

    @classmethod
    def for_scan(
        cls,
        grid: Grid,
        detector: Detector,
        reach: float,
        binning: int = 1,
        *,
        chord_planes: bool = False,
    ) -> _Sampling:
        # The exterior determines a smooth background. Resolve at least 64 columns
        # on small scans; bound the auxiliary lattice independently of the fine grid.
        cols = sampling_columns(detector.nu)
        cols = max(1, cols // binning)
        ratio = detector.nu / cols
        rows = min(detector.nv, max(8, min(128, math.ceil(detector.nv / ratio))))
        rows = max(1, rows // binning)
        coarse = replace(
            detector, nu=cols, nv=rows, du=detector.du * ratio, dv=detector.dv * detector.nv / rows
        )
        vx, vy = max(grid.vx * ratio, reach / 192), max(grid.vy * ratio, reach / 192)
        nz = min(grid.nz, max(8, min(128, math.ceil(grid.nz / ratio))))
        nz = max(1, nz // binning)
        oz = grid_volume_origin(grid)[2]
        wide = Grid(
            2 * math.ceil(reach / vx),
            2 * math.ceil(reach / vy),
            nz,
            vx,
            vy,
            grid.vz * grid.nz / nz,
            vol_center=(0.0, 0.0, oz + (grid.nz - 1) * grid.vz / 2),
        )
        if chord_planes:
            # Rotation about z preserves each physical horizontal detector line.
            wide = replace(wide, nz=rows, vz=coarse.dv, vol_center=(0.0, 0.0, coarse.center[1]))
        return cls(coarse, wide, binning)

    @classmethod
    def fitting(
        cls,
        geometry: Geometry,
        grid: Grid,
        detector: Detector,
        views: int,
        room: int | None,
        *,
        chord_planes: bool = False,
    ) -> _Sampling:
        """Use the finest auxiliary lattice that fits beside the solver's counting buffers."""
        reach = max_float(np.abs(axis_distance(geometry, detector, detector.nu)))
        binning = 1
        while True:
            sample = cls.for_scan(grid, detector, reach, binning, chord_planes=chord_planes)
            d, wide = sample.detector, sample.grid
            fitted = len(range(0, views, view_stride(geometry, wide)))
            if (
                room is None
                or resident_bytes(wide, (fitted, d.nv, 3 * d.nu)) <= room
                or (d.nu, d.nv, wide.nz) == (1, 1, 1)
            ):
                return sample
            binning *= 2

    def planes(self, rows: int, pitch: float) -> _Sampling:
        """Use this in-plane lattice independently on each physical detector row."""
        return replace(
            self,
            grid=replace(self.grid, nz=rows, vz=pitch, vol_center=(0.0, 0.0, 0.0)),
            detector=replace(
                self.detector, nv=rows, dv=pitch, center=(self.detector.center[0], 0.0)
            ),
        )

    def depth(self, geometry: Geometry, views: int, rows: int, room: int | None) -> int:
        shape = (len(range(0, views, view_stride(geometry, self.grid))), 1, 3 * self.detector.nu)
        # Batch right-hand sides within 128 MiB of completed host rows and the
        # available resident device budget. A full scan reuses the same workspace.
        fitting = min(rows, max(1, (128 << 20) // (4 * views * 3 * self.detector.nu)))
        if room is not None:
            fitting = min(fitting, max(1, room // resident_bytes(self.grid, shape)))
        return 1 << (fitting.bit_length() - 1)

    def has_edge_signal(self, data: np.ndarray | jax.Array | CuPyValue, edge: int | None) -> bool:
        nu = data.shape[-1]
        cols = self.detector.nu
        window = math.ceil(min(cols, max(2, cols // 16)) * nu / cols)
        return bool(
            (edge != 1 and data[..., :window].any()) or (edge != 0 and data[..., -window:].any())
        )

    def completed(
        self,
        geometry: Geometry,
        data: np.ndarray | jax.Array | CuPyValue,
        unseen: np.typing.NDArray[np.bool_],
        edge: int | None,
    ) -> CompletedRows | None:
        d = self.detector
        views, nv, nu = data.shape
        support = None
        unseen[:, d.nu : 2 * d.nu] = False
        if edge is not None:
            support = np.zeros(3 * d.nu, bool)
            support[fitted_columns(d.nu, 2 * d.nu, 3 * d.nu, edge)] = True
            unseen &= support
        if not unseen.any():
            return None
        full: Float32Array = host_array((views, d.nv, 3 * d.nu), copies=4)
        middle = full[..., d.nu : 2 * d.nu]
        batch = max(1, (16 << 20) // (4 * nv * nu))

        def average(first: int) -> None:
            block = data[first : first + batch]
            if not isinstance(block, np.ndarray) and not hasattr(block, "devices"):
                from ._exterior_cuda import host_detector_block

                with block.device:  # a worker thread starts on CuPy's default device
                    block = host_detector_block(block, d.nu)
            host = np.asarray(block, dtype=np.float32)
            middle[first : first + batch] = detector_means(host, d)

        # NumPy releases the GIL in its reductions: independent view blocks bin in parallel.
        # Eight blocks in flight saturate host memory bandwidth and bound their scratch.
        starts = range(0, views, batch)
        with ThreadPoolExecutor(min(usable_cores(), len(starts), 8)) as pool:
            for _ in pool.map(average, starts):
                progress.check_canceled()
        fit = Continuation(axis_distance(geometry, d, d.nu), d.nu, d.nu, edge=edge)
        radius = fit.stack_radius(middle)[None]
        batch = max(1, (16 << 20) // (8 * d.nv * d.nu))
        for i in range(0, views, batch):
            lhs, rhs = fit.continued(np.asarray, middle[i : i + batch], radius, quadrature=False)
            full[i : i + batch, :, : d.nu] = lhs
            full[i : i + batch, :, 2 * d.nu :] = rhs
        return CompletedRows(full, unseen[:, None, :], support)

    def exterior(
        self, volume: Float32Array, grid: Grid, poses: Float32Array, *, opposite_rays: bool
    ) -> Float32Array:
        """Exterior attenuation at the in-plane resolution of the fitted orbit."""
        from scipy.ndimage import gaussian_filter

        wide = self.grid
        fraction = exterior_fraction(wide, grid)
        outside = volume * fraction

        # At spatial frequency f, adjacent Fourier slices are f Δθ apart.
        # Across a field of diameter D, their Nyquist limit is f = 1/(D Δθ).
        # The corresponding sample pitch is D Δθ / 2. Linear interpolation
        # at that pitch has variance pitch^2/6 in each in-plane direction.
        # Opposing axial parallel views cover one direction when both sides of
        # the panel contribute. A one-sided continuation needs a full turn.
        ray = poses[:, 1, :3]
        periods = 2 if opposite_rays and np.all(np.abs(ray[:, 2]) < 1e-6) else 1
        angles, _, _ = group_repeats(periods * np.arctan2(ray[:, 0], ray[:, 1]))
        angles.sort()
        angle_step = float(np.median(np.diff(angles, append=angles[0] + 2 * np.pi))) / periods
        diameter = max(wide.nx * wide.vx, wide.ny * wide.vy)
        pitch = diameter * angle_step / 2
        # The auxiliary voxels already have linear interpolation footprints.
        # Add only the variance missing at the scan's angular resolution.
        sigma = tuple(
            math.sqrt(max(0.0, (pitch / step) ** 2 - 1) / 6) for step in (wide.vy, wide.vx)
        )
        # Exchange attenuation only between exterior cell fractions. Weight
        # falling inside the box stays at its original cell. The symmetric
        # average preserves both constant attenuation and total exterior mass.
        retained = gaussian_filter(fraction, sigma, mode="constant")
        np.subtract(1, retained, out=retained)
        work = np.empty_like(fraction)
        for estimate, density in zip(outside, volume, strict=True):
            gaussian_filter(estimate, sigma, output=estimate, mode="constant")
            np.multiply(retained, density, out=work)
            np.add(estimate, work, out=estimate)
            np.multiply(estimate, fraction, out=estimate)
        return outside


def storage(
    geometry: Geometry, grid: Grid, detector: Detector, views: int, room: int | None = None
) -> tuple[int, int]:
    """Peak auxiliary host and device bytes, including the private projection stack."""
    from ._axial_slabs import independent_planes

    full_data = 4 * views * detector.nv * detector.nu
    geometry, detector, turns, oblique = ObliqueExterior.for_scan(geometry, detector, views)
    independent = oblique is None and independent_planes(geometry, grid, detector)
    rows = detector.nv
    if independent:
        grid = replace(grid, nz=1)
        detector = replace(detector, nv=1)
    sample = _Sampling.fitting(
        geometry,
        grid,
        detector,
        views,
        room,
        chord_planes=oblique is not None and oblique.full_turn,
    )
    if independent:
        depth = sample.depth(geometry, views, rows, room) if room is not None else 1
        sample = sample.planes(depth, detector.dv)
        detector = replace(detector, nv=depth)
    d, wide = sample.detector, sample.grid
    shape = (views, d.nv, 3 * d.nu)
    completed = 4 * math.prod(shape)
    volume = 4 * math.prod(wide.shape)
    # Completed rows, and for a pose fit their measured-column residual, survive through
    # reprojection. A streamed host result and the extended exterior lattice can coexist.
    block = min(views, max(1, (16 << 20) // (4 * detector.nv * detector.nu)))
    images = 4 * block * detector.nv * detector.nu
    project = 4 * (wide.nz + 2) * wide.ny * wide.nx + images
    # Rolled chords have a distinct measured interval on each horizontal row.
    mask = math.prod(shape) if oblique is not None else 0
    if oblique is None:
        support = 3 * d.nu if scan_outer_edge(geometry, d) is not None else 0
    else:
        support = d.nv * 3 * d.nu if oblique.full_turn else 0
    # In-plane smoothing uses two float32 weight planes and one work plane
    # beside the fitted and exterior volumes.
    fit = max(3 * volume, 2 * volume + 12 * wide.nx * wide.ny)
    host = full_data + completed + completed // 3 + fit + 4 * images + mask + support
    fitted_shape = (len(range(0, views, view_stride(geometry, wide))), *shape[1:])
    device = max(resident_bytes(wide, fitted_shape), project)
    return host, device + (full_data if turns else 0)


def _project(
    geometry: Geometry,
    detector: Detector,
    grid: Grid,
    poses: Float32Array,
    volume: Float32Array,
    config: CGLSConfig,
    *,
    native: bool,
) -> Iterator[tuple[slice[int, int, None], Float32Array | CuPyValue]]:
    """Use the solver's physical forward projector with a bounded block of output rays."""
    batch = max(1, (16 << 20) // (4 * detector.nu * detector.nv))
    if native:
        from tomojax.core.joseph_cuda import JosephCUDA

        from ._cgls_cuda import array_module, native_device

        cp = array_module()
        with native_device(cp):
            device_volume = cp.asarray(volume, order="C")
            if cone_parts(geometry, detector) is not None:
                from ._exterior_cuda import project_cone

                yield from project_cone(geometry, grid, detector, poses, device_volume, batch)
                return
            z_fast = grid.nz > 1
            if z_fast:
                device_volume = cp.ascontiguousarray(device_volume.transpose(2, 1, 0))
            for first in range(0, len(poses), batch):
                part = slice(first, min(first + batch, len(poses)))
                operator = JosephCUDA(
                    poses[part], grid, detector, views_per_batch=batch, z_fast=z_fast
                )
                yield part, operator.forward(device_volume)
        return
    batch = min(64, batch)
    from tomojax.core.cone import ConeModel, cone_project
    from tomojax.core.joseph import forward_project_planes, plane_coefficients
    from tomojax.geometry.detector_grid import detector_grid_from_geometry_inputs

    from ._projection import resolve_geometry_projector

    lattice = detector_grid_from_geometry_inputs(detector, geometry)
    model, backend = resolve_geometry_projector(
        geometry, config.backend, detector=detector, det_grid=lattice, context="reconstruct"
    )
    from jax.lax import convert_element_type

    pose = convert_element_type(poses, np.float32)
    coeff = (
        model.coefficients(pose, grid)
        if isinstance(model, ConeModel)
        else plane_coefficients(pose, grid, detector, lattice)
    )
    device = convert_element_type(volume, np.float32)
    for first in range(0, len(poses), batch):
        part = slice(first, min(first + batch, len(poses)))
        if isinstance(model, ConeModel):
            block = cone_project(device, coeff[part], grid, detector, backend=backend)
        else:
            block = forward_project_planes(
                coeff[part], device, grid, detector, backend=backend, interpolation="linear"
            )
        yield part, numpy_float32_array(block)


class Treatment(NamedTuple):
    """The data model recorded with the fine solve and in its checkpoint."""

    outside_grid: float
    data_model: str
    background_treatment: str

    @staticmethod
    def slab_totals(
        data: np.ndarray | jax.Array, info: dict[str, object]
    ) -> dict[str, float | bool]:
        """Weight a slab's fitted share by its original measured attenuation."""
        import jax

        record = info["truncation"]
        assert isinstance(record, dict)
        with jax.enable_x64(True):
            mass = float(data.sum(dtype=np.float64))
        return {
            "measured_sum": mass,
            "exterior_sum": mass * record["outside_grid"],
            "exterior_applied": record["background_treatment"] != "none",
        }

    @classmethod
    def from_slabs(cls, method: ReconMethod, finished: checkpoint.Slabs) -> Treatment:
        """Combine additive attenuation totals and remove them from the per-slab reports."""
        measured, removed, applied = 0.0, 0.0, False
        for report in finished.reports.values():
            mass, outside = report.pop("measured_sum", 0.0), report.pop("exterior_sum", 0.0)
            assert isinstance(mass, float)
            assert isinstance(outside, float)
            measured += mass
            removed += outside
            applied |= bool(report.pop("exterior_applied", False))
        return cls.for_fit(method, removed / measured if measured else 0.0, applied=applied)

    @classmethod
    def record(cls, method: ReconMethod, share: float, *, applied: bool) -> Treatment:
        """Save the exterior treatment alongside the fitted background."""
        treatment = cls.for_fit(method, share, applied=applied)
        with checkpoint.loop("projection-model") as model:
            if model.saved is None:
                model.save((), treatment)
        return treatment

    @classmethod
    def for_fit(cls, method: ReconMethod, share: float, *, applied: bool) -> Treatment:
        """Describe how the solver used the estimated exterior signal."""
        return (
            cls(
                share,
                "continued_exterior",
                "additive_poisson" if method == "mlem" else "subtracted",
            )
            if applied
            else cls(0.0, "measured", "none")
        )


def outside_data(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    data: np.ndarray | jax.Array,
    config: CGLSConfig | FISTAConfig | SIRTConfig | MLEMConfig | SPDHGConfig,
    *,
    coarse_iterations: int = 20,
    unexplained: bool = False,
) -> tuple[np.ndarray | jax.Array | None, float]:
    """Estimate an additive ray background and its share of measured attenuation.

    The background is the calibrated exterior's projection. ``unexplained`` adds,
    on the measured rays and before calibration, the coarse data that the fitted
    volume does not explain: a pose fit removes every smooth pedestal it cannot
    model, while a reconstruction keeps the material inside its grid.
    """
    from ._fbp_storage import first_device

    # Every fine device fits the same fixed exterior. Consult the first selected
    # allocator before fitting independent rows or the coupled volume.
    with first_device(config) if getattr(config, "devices", None) is not None else nullcontext():
        room, native = _resources()
        result, share = _background(
            geometry,
            grid,
            detector,
            data,
            CGLSConfig(iterations=coarse_iterations),
            positive=config.method == "mlem",
            room=room,
            native=native,
            unexplained=unexplained,
        )
        if native and result is not None:
            # The fine JAX solve cannot reuse cached CuPy blocks from the fit.
            from ._cgls_cuda import array_module, native_device

            cp = array_module()
            with native_device(cp):
                cp.get_default_memory_pool().free_all_blocks()
        return result, share


class _HostRows:
    """Collect bounded model blocks in a zeroed host stack, allocating only on the first hit."""

    def __init__(self, data: np.ndarray | jax.Array, turns: int) -> None:
        self.shape = data.shape
        self.turns = turns
        self.input = data
        if turns:
            if isinstance(data, np.ndarray):
                self.input = np.rot90(data, -turns, axes=(1, 2))
            else:
                import jax.numpy as jnp

                self.input = jnp.rot90(data, -turns, axes=(1, 2))
        self.output: Float32Array | None = None
        self.removed = 0.0

    def write(self, part: slice, rows: slice, block: Float32Array | CuPyValue) -> None:
        if self.output is None:
            self.output = host_array(self.shape, copies=2)
        horizontal = np.rot90(self.output, -self.turns, axes=(1, 2)) if self.turns else self.output
        target = horizontal[part, rows]
        if isinstance(block, np.ndarray):
            target[:] = block
        elif target.flags.c_contiguous:
            block.get(out=target)
        else:
            target[:] = block.get()
        self.removed += float(target.sum(dtype=np.float64))

    def result(self) -> tuple[Float32Array | None, float]:
        if self.output is None:
            return None, 0.0
        if isinstance(self.input, np.ndarray):
            measured = float(self.input.sum(dtype=np.float64))
        else:
            import jax

            with jax.enable_x64(True):
                measured = float(self.input.sum(dtype=np.float64))
        return self.output, self.removed / measured if measured else 0.0


def _background(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    data: np.ndarray | jax.Array,
    coarse: CGLSConfig,
    *,
    positive: bool,
    room: int | None,
    native: bool,
    unexplained: bool,
) -> tuple[np.ndarray | jax.Array | None, float]:
    from ._axial_slabs import independent_planes

    views = data.shape[0]
    geometry, detector, turns, oblique = ObliqueExterior.for_scan(geometry, detector, views)
    rows = detector.nv if oblique is None else data.shape[1]
    independent = oblique is None and independent_planes(geometry, grid, detector)
    if independent:
        assert isinstance(geometry, ParallelGeometry)
        origin = grid_volume_origin(grid)
        grid = replace(grid, nz=1, vol_center=None, vol_origin=(*origin[:2], 0.0))
        detector = replace(detector, nv=1, center=(detector.center[0], 0.0))
        geometry = replace(geometry, grid=grid, detector=detector)

    with checkpoint.loop("exterior-sampling") as sampling:
        if sampling.saved is None:
            sample = _Sampling.fitting(
                geometry,
                grid,
                detector,
                views,
                room,
                chord_planes=oblique is not None and oblique.full_turn,
            )
            sampling.save((), _Binning(sample.binning))
        else:
            reach = max_float(np.abs(axis_distance(geometry, detector, detector.nu)))
            sample = _Sampling.for_scan(
                grid,
                detector,
                reach,
                sampling.saved.scalars(_Binning).factor,
                chord_planes=oblique is not None and oblique.full_turn,
            )
    depth = rows
    if independent:
        depth = sample.depth(geometry, views, rows, room) if native else 1
    result = None
    if not isinstance(data, np.ndarray) and native and len(data.devices()) == 1:
        from ._exterior_cuda import DeviceRows

        result = DeviceRows.on_selected_device(data, turns=turns)
    result = result or _HostRows(data, turns)
    for z in range(0, rows, depth):
        section = slice(z, min(z + depth, rows))
        count = section.stop - z
        local = sample.planes(count, detector.dv) if independent else sample
        measured_detector = replace(detector, nv=count) if independent else detector
        target = (
            replace(
                grid,
                nz=count,
                vol_center=None,
                vol_origin=(*grid_volume_origin(grid)[:2], -(count - 1) * grid.vz / 2),
            )
            if independent
            else grid
        )
        with checkpoint.scope(f"exterior-rows{z}-{section.stop}") if independent else nullcontext():
            blocks = _model(
                geometry,
                target,
                measured_detector,
                result.input[:, section],
                coarse,
                local,
                positive=positive,
                native=native,
                axial=independent and native,
                oblique=oblique,
                planes=independent,
                unexplained=unexplained,
            )
            if oblique is not None:
                blocks = oblique.measured_rays(blocks, positive=positive)
            for part, block in blocks:
                result.write(part, section, block)
    return result.result()


def _resources() -> tuple[int | None, bool]:
    """Room for the coarse fit and availability of native kernels on its device."""
    from tomojax.core import backend_policy

    from ._cgls_cuda import array_module, native_device, native_platform

    if native_platform():
        cp = array_module()
        if cp.cuda.is_available():
            with native_device(cp):
                return backend_policy.cupy_available_bytes(), True
    if backend_policy.cuda_backend():
        from tomojax.backends import device_free_memory_bytes

        return device_free_memory_bytes(), False
    return None, False


def _model(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    data: np.ndarray | jax.Array,
    coarse: CGLSConfig,
    sample: _Sampling,
    *,
    positive: bool,
    native: bool,
    axial: bool,
    oblique: ObliqueExterior | None,
    planes: bool,
    unexplained: bool,
) -> Iterator[tuple[slice[int, int, None], Float32Array | CuPyValue]]:
    views, nv, _ = data.shape
    d, wide = sample.detector, sample.grid
    edge = scan_outer_edge(geometry, d) if oblique is None else None
    if oblique is None and not sample.has_edge_signal(data, edge):
        return
    complete = replace(d, nu=3 * d.nu)
    poses = view_poses(geometry, views)
    # With a single ray family, virtual and measured rays never intersect
    # inside the object. The extension adds no observations of the measured paths.
    if (
        np.array_equal(poses, np.broadcast_to(poses[:1], poses.shape))
        and cone_parts(geometry, detector) is None
    ):
        return
    unseen = _unseen(geometry, complete, grid, poses)
    if not unseen.any():
        return
    completed = (
        sample.completed(geometry, data, unseen, edge)
        if oblique is None
        else oblique.completed(data, d, unseen)
    )
    if completed is None:
        return
    mass = completed.mass()
    if not mass.any():
        return
    # The completed stack includes correlated, synthetic rays. Its residual
    # does not have the measured scan's noise law.
    volume, native = completed.fit(geometry, wide, complete, coarse, native=native, axial=axial)
    predicted: Float64Array = np.zeros(d.nv)
    residual: Float32Array = host_array((views, d.nv, d.nu))
    for part, projected in _project(geometry, complete, wide, poses, volume, coarse, native=native):
        block = numpy_float32_array(
            projected if isinstance(projected, np.ndarray) else projected.get()
        )
        predicted += (
            np.sum(block, axis=(0, 2), where=completed.unseen[part], dtype=np.float64) / views
        )
        residual[part] = completed.data[part, :, d.nu : 2 * d.nu] - block[..., d.nu : 2 * d.nu]
    if completed.support is not None:
        residual *= completed.support[..., d.nu : 2 * d.nu]
    # One gain matches each fitted volume's exterior to the attenuation measured on
    # its unseen rays: one for a coupled fit, one per plane for independent planes.
    # A gain per row of a coupled fit divides by the small predictions of rows the
    # exterior barely reaches and multiplies their background many times over.
    fits = np.arange(d.nv) if planes or completed.planes else np.zeros(d.nv, np.intp)
    agreement = np.bincount(fits, mass * predicted)
    power = np.bincount(fits, predicted * predicted)
    scale = np.divide(agreement, power, out=np.zeros_like(power), where=power > 0)[fits]
    if not scale.any():
        return
    fitted = poses[:: view_stride(geometry, wide)]
    opposite = completed.support is None and cone_parts(geometry, detector) is None
    outside = sample.exterior(volume, grid, fitted, opposite_rays=opposite)
    # A coarsened z lattice interpolates the edge row through a half-cell
    # beyond its end centers. At native z sampling the known grid extent
    # already defines the footprint, including diverging cone rays.
    if wide.nz < grid.nz:
        outside = np.concatenate([outside[:1], outside, outside[-1:]])
        wide = replace(wide, nz=wide.nz + 2)
    # A reconstruction keeps the grid's material: the residual is mostly what 20 coarse
    # updates did not fit inside it. A pose fit removes what it cannot model.
    projected = _project(geometry, detector, wide, poses, outside, coarse, native=native)
    yield from _interpolate(
        projected,
        residual if unexplained else None,
        scale,
        detector,
        native=native,
        positive=positive,
    )


def _interpolate(
    projected: Iterator[tuple[slice[int, int, None], Float32Array | CuPyValue]],
    residual: Float32Array | None,
    scale: Float64Array,
    detector: Detector,
    *,
    native: bool,
    positive: bool,
) -> Iterator[tuple[slice[int, int, None], Float32Array | CuPyValue]]:
    """Calibrate each measured row by its coarse row's gain, after lifting any residual."""
    nv, nu = detector.nv, detector.nu
    rows = len(scale)
    row = (np.arange(nv) + 0.5) * rows / nv - 0.5
    amplitude = np.interp(row, np.arange(rows), scale).astype(np.float32)[:, None]
    vertical = LinearAxis.cells(rows, nv)
    if native and residual is not None:
        from ._exterior_cuda import interpolate

        horizontal = LinearAxis.cells(residual.shape[2], nu)
        yield from interpolate(
            projected, residual, amplitude, horizontal, vertical, positive=positive
        )
        return
    gain = None
    for part, block in projected:
        progress.check_canceled()
        corrected = block
        if residual is not None:
            mismatch = LinearAxis.cells(residual.shape[2], nu).interpolate(residual[part])
            mismatch = vertical.interpolate(mismatch.swapaxes(1, 2)).swapaxes(1, 2)
            corrected = block + mismatch
        if gain is None:  # on the device of the projected rays
            from ._cgls_cuda import array_module

            gain = amplitude if isinstance(block, np.ndarray) else array_module().asarray(amplitude)
        corrected = corrected * gain
        if positive:
            corrected[corrected < 0] = 0
        yield part, corrected


def subtract_background(
    data: np.ndarray | jax.Array, background: np.ndarray | jax.Array
) -> np.ndarray | jax.Array:
    """Replace private host scratch with corrected measurements, retaining device placement."""
    if isinstance(data, np.ndarray) and isinstance(background, np.ndarray):
        _ = np.subtract(data, background, out=background)
        return background
    import jax

    assert isinstance(data, jax.Array)
    private = jax.device_put(background, data.sharding)
    # The fitted background is private and can become the corrected stack.
    corrected: jax.Array = jax.jit(_subtract, donate_argnums=(1,))(data, private)
    return corrected


def _subtract(data: jax.Array, private: jax.Array) -> jax.Array:
    return (data - private).astype(np.float32)
