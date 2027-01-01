"""One acquisition-wide calibration for independent axial rays and their TV-coupled planes."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .types import BandReport, ReconstructionReport

from bisect import bisect_right
from dataclasses import dataclass, replace
from functools import partial
from typing import Protocol, TypeGuard

import jax
from jax.lax import convert_element_type
import jax.numpy as jnp
import numpy as np

from tomojax import progress
from tomojax.core import checkpoint
from tomojax.core.geometry.views import stack_view_poses
from tomojax.core.operator_norm import normal_upper_bound
from tomojax.core.projections import ProjectionSource
from tomojax.core.registration import selected_grid
from tomojax.geometry import Detector, Grid, ParallelGeometry, ScanGeometry, grid_volume_origin

from ._axial_slabs import independent_planes
from ._fbp_storage import first_device
from ._fista_initialization import power_start
from ._projection import normal_equation_operators, projection_operators
from ._solver_validation import validate_fista_config
from ._tv_metric import TVMetric, resolve_tv_metric
from .exterior import outside_data, subtract_background
from .fista_tv import FISTAConfig, batched_projector


def _panel(geometry: ParallelGeometry, rows: int) -> ParallelGeometry:
    """Pack independent planes onto the same horizontal lattice at consecutive heights."""
    g, d = geometry.grid, geometry.detector
    origin = grid_volume_origin(g)
    grid = replace(g, nz=rows, vol_center=None, vol_origin=(*origin[:2], -(rows - 1) * g.vz / 2))
    return replace(geometry, grid=grid, detector=replace(d, nv=rows, center=(d.center[0], 0.0)))


def _noise_metric(
    geometry: ParallelGeometry, sample: np.ndarray, metric: TVMetric, cfg: FISTAConfig
) -> TVMetric:
    """Propagate the sampled detector noise through the common axial transpose."""
    from ._noise import detector_error_scale
    from ._noise_probe import gaussian_probe
    from ._tv_metric import voxel_noise_weight

    # Keep both the Haar cells and the curvature stencils on the native detector.
    patches = sample.reshape(-1, 4, geometry.detector.nu) if geometry.detector.nv > 16 else sample
    noise = float(detector_error_scale(patches))
    packed = _panel(geometry, min(8, geometry.detector.nv))
    n = len(geometry.angles)
    model, backend, batch = batched_projector(cfg, n, None, packed, packed.detector)
    _, adjoint = projection_operators(
        stack_view_poses(packed, n), packed.grid, packed.detector, None, backend, batch, model
    )
    gradients = adjoint(
        jnp.arange(n, dtype=np.int32),
        partial(gaussian_probe, detector_shape=(packed.detector.nv, packed.detector.nu)),
    )
    energy = jnp.square(gradients)
    if cfg.support is not None:
        mask = jnp.broadcast_to(cfg.support, geometry.grid.shape).astype(bool)
        energy = energy * mask.mean(axis=0)
    return voxel_noise_weight(
        metric, noise * float(jnp.sqrt(energy.mean())), geometry.grid.shape, cfg.support
    )


def _step_bound(
    geometry: ParallelGeometry, small: ParallelGeometry, sample: np.ndarray, cfg: FISTAConfig
) -> float:
    """Bound the axial normal operator over all angles from a positive data start."""
    n = len(geometry.angles)
    if cfg.tv_weight is None:
        sample = np.asarray(np.mean(sample, axis=1, keepdims=True), dtype=np.float32)
        small = _panel(small, 1)
    packed = _panel(geometry, small.detector.nv)
    model, backend, batch = batched_projector(cfg, n, None, packed, packed.detector)
    _, adjoint = projection_operators(
        stack_view_poses(small, len(small.angles)),
        packed.grid,
        packed.detector,
        None,
        backend,
        min(batch, len(small.angles)),
        model,
    )
    start = power_start(adjoint(convert_element_type(sample, np.float32)))
    # The same positive in-plane normal operator repeats on every row;
    # a Collatz bound on the represented blocks bounds the whole stack.
    normal = normal_equation_operators(
        stack_view_poses(packed, n), packed.grid, packed.detector, backend, batch, model
    ).normal
    limit = float(
        normal_upper_bound(lambda x: normal(x)[1], start, iterations=cfg.power_iterations)
    )
    # A zero data operator places no restriction on the update.
    return limit or 1e-6


@dataclass(frozen=True)
class Calibration:
    """Common TV metric and normal-operator bound for this acquisition and grid."""

    metric: TVMetric | None
    lipschitz: float
    resolved_weight: float | None

    @classmethod
    def measure(
        cls,
        geometry: ParallelGeometry,
        pixels: np.ndarray | jax.Array | ProjectionSource,
        cfg: FISTAConfig,
    ) -> Calibration:
        """Estimate contrast across the acquisition and bound the repeated in-plane operator."""
        n, nv, _ = pixels.shape
        nrow, nview = min(nv, 16), min(n, 256)
        rows = (2 * np.arange(nrow) + 1) * nv // (2 * nrow)
        views = (2 * np.arange(nview) + 1) * n // (2 * nview)
        weight = cfg.tv_weight
        if weight is None and nv > 16:
            # Cycle through interleaved heights as the sample moves around the scan.
            # Each sampled view has four native four-row patches, with no row gaps inside a stencil.
            cohorts = min(4, nv // 16)
            groups = np.arange(4) * cohorts + np.arange(nview)[:, None] % cohorts
            centers = (2 * groups + 1) * nv // (8 * cohorts)
            rows = (centers[:, :, None] + np.arange(-2, 2)).reshape(nview, nrow)
        metric = None
        with (
            progress.preparing("calibrate_axial_fista", label="calibrate axial FISTA"),
            checkpoint.scope("axial-calibration"),
        ):
            limit = cfg.lipschitz
            if weight == 0 and limit is not None:
                return cls(None, limit, weight)
            sample = np.asarray(pixels[views[:, None], rows, :], np.float32)
            small = replace(_panel(geometry, nrow), angles=np.asarray(geometry.angles)[views])
            # Estimate automatic noise on the observed detector. Fitting an exterior
            # on sparse angles adds interpolation errors to its curvature statistic.
            if cfg.exterior == "cylinder" and weight is not None:
                background, _ = outside_data(small, small.grid, small.detector, sample, cfg)
                if background is not None:
                    sample = np.asarray(subtract_background(sample, background))
            if weight != 0:
                metric = resolve_tv_metric(
                    geometry,
                    geometry.grid,
                    geometry.detector,
                    sample,
                    tv_weight=1.0 if weight is None else weight,
                    huber_delta=cfg.huber_delta if cfg.regularizer == "huber_tv" else 1.0,
                )
                proportion = n * nv / (nview * nrow)
                metric = replace(
                    metric,
                    weight=metric.weight * proportion,
                    weight_over_contrast=metric.weight_over_contrast * proportion,
                    weight_sum=metric.weight_sum * proportion,
                    observed_count=metric.observed_count * proportion,
                )
                if weight is None:
                    calibrated = (
                        _noise_metric(geometry, sample, metric, cfg)
                        if nv * pixels.shape[2] > 1
                        else replace(metric, weight=0.0, noise_score_rms=0.0)
                    )
                    weight = float(calibrated.weight) / (float(metric.weight) or 1)
                    metric = calibrated
            if limit is None:
                limit = _step_bound(geometry, small, sample, cfg)
        return cls(metric, limit, weight)


type Data = np.ndarray | jax.Array | ProjectionSource


def window(
    geometry: ParallelGeometry, pixels: Data, config: FISTAConfig, planes: range | None
) -> tuple[ParallelGeometry, Data, slice]:
    """The detector rows that can influence the requested finite sequence of TV updates."""
    if planes is None:
        return geometry, pixels, slice(0, geometry.grid.nz)
    halo = config.iterations * config.tv_prox_iterations if config.tv_weight else 0
    first = max(0, planes[0] - halo)
    stop = min(geometry.grid.nz, planes[-1] + 1 + halo)
    section = slice(first, stop)
    local, band = detector_section(geometry, pixels, range(first, stop))
    return local, band, section


def detector_section(
    geometry: ParallelGeometry, pixels: Data, rows: range
) -> tuple[ParallelGeometry, Data]:
    """Restrict the detector data and put its rows on a matching axial grid."""
    section = slice(rows.start, rows.stop)
    band = (
        pixels.subset(slice(None), section, slice(None))
        if isinstance(pixels, ProjectionSource)
        else pixels[:, section]
    )
    return _panel(geometry, len(rows)), band


def supports_bands(
    geometry: ScanGeometry, grid: Grid, detector: Detector, config: FISTAConfig
) -> TypeGuard[ParallelGeometry]:
    """Whether measured detector rows form independent axial data terms."""
    return (
        isinstance(geometry, ParallelGeometry)
        and independent_planes(geometry, grid, detector)
        and config.data_term == "absolute"
    )


def uses_automatic_bands(
    geometry: ScanGeometry, grid: Grid, detector: Detector, config: FISTAConfig
) -> TypeGuard[ParallelGeometry]:
    """Calibrate and solve each axial band independently for automatic TV weights."""
    return config.tv_weight is None and supports_bands(geometry, grid, detector, config)


def supports_window(
    geometry: ScanGeometry, grid: Grid, detector: Detector, config: FISTAConfig
) -> TypeGuard[ParallelGeometry]:
    """Whether this solve calibrates once and holds only the requested axial window."""
    return (
        supports_bands(geometry, grid, detector, config)
        and config.tv_weight is not None
        and not ((config.tolerance or 0) > 0 and config.patience > 0)
    )


type PreparedFista = range | Calibration


class BandSolver(Protocol):
    """Solve a calibrated band and measure only its reported interior."""

    def __call__(
        self,
        geometry: ParallelGeometry,
        grid: Grid,
        detector: Detector,
        pixels: Data,
        cfg: FISTAConfig,
        /,
        *,
        warm_start: bool,
        out: None,
        prepared: Calibration,
        reported: slice,
    ) -> tuple[jax.Array | np.ndarray, ReconstructionReport]: ...


def prepare(
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    pixels: Data,
    config: FISTAConfig,
    planes: range | None,
) -> tuple[
    ScanGeometry,
    Grid,
    Detector,
    Data,
    FISTAConfig,
    PreparedFista | None,
    slice,
]:
    """Resolve the calibration and detector-row dependency before holding the measurements."""
    section = slice(0, grid.nz)
    if not supports_window(geometry, grid, detector, config):
        return geometry, grid, detector, pixels, config, planes, section
    geometry = replace(geometry, grid=grid, detector=detector)
    _ = validate_fista_config(config)
    with first_device(config):
        calibration = Calibration.measure(geometry, pixels, config)
    local, pixels, section = window(geometry, pixels, config, planes)
    cfg = _local_config(config, section, calibration.lipschitz)
    return (
        local,
        local.grid,
        local.detector,
        pixels,
        cfg,
        calibration,
        section,
    )


def _local_config(config: FISTAConfig, section: slice, lipschitz: float) -> FISTAConfig:
    """Restrict the optional 3D support to the same planes as the local data term."""
    support = config.support
    if support is not None and np.ndim(support) == 3 and np.shape(support)[0] > 1:
        support = support[section]
    return replace(config, support=support, lipschitz=lipschitz)


def band_sections(depth: int, config: FISTAConfig, planes: range) -> list[tuple[range, range]]:
    """Core and overlapping TV context of each acquisition band containing a requested plane."""
    width = 32
    offset = depth // 2 - width // 2
    halo = config.tv_prox_iterations if config.iterations else 0
    # Extend the two outer bands to cover short end fragments. A fragment
    # with only one or two planes cannot give a representative stopping score.
    first = width // 2 + (offset - width // 2) % width
    edges = [0, *range(first, depth - width // 2 + 1, width), depth]
    bands = sorted({bisect_right(edges, z) - 1 for z in planes})
    sections: list[tuple[range, range]] = []
    for i in bands:
        core = range(edges[i], edges[i + 1])
        context = range(max(0, core.start - halo), min(depth, core.stop + halo))
        sections.append((core, context))
    return sections


def largest_band(
    geometry: ParallelGeometry, data: Data, cfg: FISTAConfig, planes: range
) -> tuple[ParallelGeometry, Data]:
    """The largest repeated-pass domain needed for these output planes."""
    bands = band_sections(geometry.grid.nz, cfg, planes)
    _, context = max(bands, key=lambda band: len(band[1]))
    return detector_section(geometry, data, context)


def automatic_bands(
    geometry: ParallelGeometry,
    pixels: Data,
    config: FISTAConfig,
    planes: range | None,
    *,
    warm_start: bool,
    out: np.ndarray | None,
    solve: BandSolver,
) -> tuple[np.ndarray, ReconstructionReport]:
    """Fit overlapping axial bands with one noise metric and return their disjoint interiors."""
    from tomojax.core.host_volume import fill, host_array
    from tomojax.core.registration import planes as preview_planes

    _ = validate_fista_config(config)
    grid = geometry.grid
    planes = range(grid.nz) if planes is None else planes
    indices = np.asarray(planes)
    bands = band_sections(grid.nz, config, planes)
    result = out if out is not None else host_array((len(planes), grid.ny, grid.nx))
    with first_device(config):
        calibrated = Calibration.measure(geometry, pixels, config)
    records: list[BandReport] = []
    info: ReconstructionReport = {}
    loss_interval = None
    count = 0
    loss = np.zeros(config.iterations)
    mass = 0.0
    removed: float | None = None
    with progress.task("reconstruct_axial_bands", "axial FISTA bands", len(bands), "bands"):
        for core, context in bands:
            local, data = detector_section(geometry, pixels, context)
            cfg = _local_config(config, slice(context.start, context.stop), calibrated.lipschitz)
            a = max(0, -((planes.start - core.start) // planes.step))
            b = min(len(planes), -((planes.start - core.stop) // planes.step))
            picked = planes[a:b]
            reported = slice(picked[0] - context.start, picked[-1] + 1 - context.start, picked.step)
            with checkpoint.scope(f"band-{core.start}"), progress.previews(enabled=False):
                volume, info = solve(
                    local,
                    local.grid,
                    local.detector,
                    data,
                    cfg,
                    warm_start=warm_start,
                    prepared=calibrated,
                    out=None,
                    reported=reported,
                )
            fill(result[a:b], volume[reported])
            measured, outside = info.pop("measured_sum"), info.pop("outside_sum")
            mass += measured
            if outside is not None:
                removed = (removed or 0.0) + outside
            steps = info["effective_iterations"]
            count = max(count, steps)
            loss += np.asarray(info["loss"])
            # A large end band can spill to host storage and measure every loss.
            # The sum still contains estimates if any earlier band sampled angles.
            if "loss_full_view_interval" in info:
                loss_interval = info["loss_full_view_interval"]
            records.append(
                {
                    "start": core.start,
                    "stop": core.stop,
                    "context": [context.start, context.stop],
                    "effective_iterations": info["effective_iterations"],
                    "termination": info["termination"],
                }
            )
            del volume
            progress.step("bands")
        progress.preview(lambda: preview_planes(result, selected_grid(grid, planes)), final=True)
    from ._truncation import truncation_record
    from .exterior import Treatment

    treatment = Treatment.for_fit(
        "fista", (removed or 0.0) / mass if mass else 0.0, applied=removed is not None
    )
    truncation = truncation_record(geometry, geometry.detector, pixels, rows=indices)
    stopped = all(r["termination"] != "iteration_limit" for r in records)
    assert calibrated.resolved_weight is not None
    info.update(
        config=config,
        host_slabs=True,
        resolved_tv_weight=calibrated.resolved_weight,
        slab_stopping=records,
        loss=loss.tolist(),
        effective_iterations=count,
        early_stop=stopped,
        termination=records[-1]["termination"] if stopped else "iteration_limit",
        truncation={**truncation, **treatment._asdict()},
        solved_planes=[bands[0][1].start, bands[-1][1].stop],
    )
    if loss_interval is not None:
        info["loss_full_view_interval"] = loss_interval
    return result, info
