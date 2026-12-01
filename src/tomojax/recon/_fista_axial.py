"""One acquisition-wide calibration for independent axial rays and their TV-coupled planes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import TypeGuard

import jax
from jax.lax import convert_element_type
import numpy as np

from tomojax import progress
from tomojax.core import checkpoint
from tomojax.core.geometry.views import stack_view_poses
from tomojax.core.operator_norm import normal_upper_bound
from tomojax.core.projections import ProjectionSource
from tomojax.geometry import Detector, Grid, ParallelGeometry, ScanGeometry, grid_volume_origin

from ._axial_slabs import independent_planes
from ._exterior import outside_data, subtract_background
from ._fbp_storage import first_device
from ._fista_initialization import power_start
from ._projection import normal_equation_operators, projection_operators
from ._solver_validation import validate_fista_config
from ._tv_metric import TVMetric, resolve_tv_metric
from .fista_tv import FISTAConfig, batched_projector, calibrated_fista, fista_planes


def _panel(geometry: ParallelGeometry, rows: int) -> ParallelGeometry:
    """Pack independent planes onto the same horizontal lattice at consecutive heights."""
    g, d = geometry.grid, geometry.detector
    origin = grid_volume_origin(g)
    grid = replace(g, nz=rows, vol_center=None, vol_origin=(*origin[:2], -(rows - 1) * g.vz / 2))
    return replace(geometry, grid=grid, detector=replace(d, nv=rows, center=(d.center[0], 0.0)))


@dataclass(frozen=True)
class Calibration:
    """Common TV metric and normal-operator bound for this acquisition and grid."""

    metric: TVMetric | None
    lipschitz: float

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
        metric = None
        with progress.preparing("calibrate axial FISTA"), checkpoint.scope("axial-calibration"):
            limit = cfg.lipschitz
            if cfg.tv_weight or limit is None:
                sample = np.asarray(pixels[views[:, None], rows, :], np.float32)
                small = replace(
                    _panel(geometry, len(rows)), angles=np.asarray(geometry.angles)[views]
                )
                if cfg.exterior == "cylinder":
                    background, _ = outside_data(small, small.grid, small.detector, sample, cfg)
                    if background is not None:
                        sample = np.asarray(subtract_background(sample, background))
            if cfg.tv_weight:
                metric = resolve_tv_metric(
                    geometry,
                    geometry.grid,
                    geometry.detector,
                    sample,
                    tv_weight=cfg.tv_weight,
                    huber_delta=cfg.huber_delta if cfg.regularizer == "huber_tv" else 1.0,
                )
                proportion = n * nv / (len(views) * len(rows))
                metric = replace(
                    metric,
                    weight=metric.weight * proportion,
                    weight_over_contrast=metric.weight_over_contrast * proportion,
                    weight_sum=metric.weight_sum * proportion,
                    observed_count=metric.observed_count * proportion,
                )
            if limit is None:
                packed = _panel(geometry, len(rows))
                model, backend, batch = batched_projector(cfg, n, None, packed, packed.detector)
                _, adjoint = projection_operators(
                    stack_view_poses(small, len(views)),
                    packed.grid,
                    packed.detector,
                    None,
                    backend,
                    min(batch, len(views)),
                    model,
                )
                start = power_start(adjoint(convert_element_type(sample, np.float32)))
                # The same positive in-plane normal operator repeats on every row;
                # a Collatz bound on the represented blocks bounds the whole stack.
                normal, _ = normal_equation_operators(
                    stack_view_poses(packed, n), packed.grid, packed.detector, backend, batch, model
                )
                limit = float(
                    normal_upper_bound(
                        lambda x: normal(x)[1], start, iterations=cfg.power_iterations
                    )
                )
                # A zero data operator places no restriction on the update.
                limit = limit or 1e-6
        return cls(metric, limit)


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
    band = (
        pixels.subset(slice(None), section, slice(None))
        if isinstance(pixels, ProjectionSource)
        else pixels[:, section]
    )
    return _panel(geometry, stop - first), band, section


def supports_window(
    geometry: ScanGeometry, grid: Grid, detector: Detector, config: FISTAConfig
) -> TypeGuard[ParallelGeometry]:
    """Whether this solve calibrates once and holds only the requested axial window."""
    return (
        isinstance(geometry, ParallelGeometry)
        and independent_planes(geometry, grid, detector)
        and config.tv_weight is not None
        and config.data_term == "absolute"
        and not ((config.tolerance or 0) > 0 and config.patience > 0)
    )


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
    Callable[..., tuple[jax.Array | np.ndarray, dict[str, object]]] | None,
    slice,
]:
    """Resolve the calibration and detector-row dependency before holding the measurements."""
    section = slice(0, grid.nz)
    if not supports_window(geometry, grid, detector, config):
        solve = partial(fista_planes, planes=planes) if planes is not None else None
        return geometry, grid, detector, pixels, config, solve, section
    geometry = replace(geometry, grid=grid, detector=detector)
    _ = validate_fista_config(config)
    with first_device(config):
        calibration = Calibration.measure(geometry, pixels, config)
    local, pixels, section = window(geometry, pixels, config, planes)
    mask = config.support
    if planes is not None and mask is not None and mask.ndim == 3 and mask.shape[0] != 1:
        mask = mask[section]
    cfg = replace(config, support=mask, lipschitz=calibration.lipschitz)
    return (
        local,
        local.grid,
        local.detector,
        pixels,
        cfg,
        partial(calibrated_fista, metric=calibration.metric),
        section,
    )
