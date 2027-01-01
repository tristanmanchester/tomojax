"""Fit all oblique ray paths coarsely, then refine the requested depth bands."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .types import BandReport, ReconstructionReport

from dataclasses import dataclass, replace
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import affine_transform

from tomojax import progress
from tomojax.core import checkpoint
from tomojax.core.geometry.base import PoseMatrix, RayPair, parallel_detector_rays
from tomojax.core.host_volume import host_array
from tomojax.core.projections import ProjectionSource
from tomojax.core.registration import planes as preview_planes, selected_grid
from tomojax.geometry import Detector, Grid, ScanGeometry, grid_volume_origin

from ._exterior_rows import detector_means
from ._fbp_storage import first_device
from ._lamino_orbit import Orbit, probe_points, quadrature_residual, sample_scores
from ._noise import detector_error_scale
from ._noise_probe import gaussian_probe
from ._projection import curvature_operator
from ._projection_batches import ViewBatches
from ._solver_validation import validate_fista_config
from ._truncation import truncation_record
from ._tv_metric import metric_from_contrast, voxel_noise_weight
from .exterior import Treatment, exterior_fraction
from .fista_tv import FISTAConfig, batched_projector, calibrated_fista, fista


@dataclass(frozen=True)
class _Views:
    grid: Grid
    detector: Detector
    angles: np.ndarray
    poses: np.ndarray

    def pose_matrix(self, i: int) -> PoseMatrix:
        return tuple(map(tuple, self.poses[i]))

    def stack_poses(self, n_views: int, dtype: jnp.dtype) -> jax.Array:
        return jnp.asarray(self.poses[:n_views], dtype=dtype)

    def rays_for_view(self, i: int) -> RayPair:
        del i
        return parallel_detector_rays(self.grid, self.detector, 0.0)


class _Reference(NamedTuple):
    image: np.ndarray
    grid: Grid
    treatment: Treatment

    def seed(self, grid: Grid) -> np.ndarray:
        """Interpolate the same physical background on each native band."""
        source = self.grid
        steps = np.array([source.vz, source.vy, source.vx])
        ratio = np.array([grid.vz, grid.vy, grid.vx]) / steps
        offset = (np.array(grid_volume_origin(grid)) - grid_volume_origin(source))[::-1] / steps
        return affine_transform(
            self.image,
            np.diag(ratio),
            offset=offset,
            output_shape=grid.shape,
            order=1,
            mode="nearest",
        )


def _reference(
    orbit: Orbit,
    angles: np.ndarray,
    data: np.ndarray | jax.Array | ProjectionSource,
    config: FISTAConfig,
    grid: Grid,
) -> _Reference:
    """Fit the measured field on a depth-resolved grid covering traversed material."""
    wide = orbit.wide
    with checkpoint.scope("oblique-reference"), checkpoint.loop("reference") as saved:
        if saved.saved is not None:
            return _Reference(saved.saved.arrays[0], wide, saved.saved.scalars(Treatment))
        samples = orbit.samples(len(data))
        order = np.argsort(angles % 360, kind="stable")
        views = np.sort(order[(2 * np.arange(samples) + 1) * len(data) // (2 * samples)])
        coarse = orbit.detector
        y = host_array((samples, coarse.nv, coarse.nu))
        batch = max(1, (32 << 20) // (4 * data.shape[1] * data.shape[2]))
        for i in range(0, samples, batch):
            progress.check_canceled()
            y[i : i + batch] = detector_means(
                np.asarray(data[views[i : i + batch]], np.float32), coarse
            )
        geom = _Views(wide, coarse, angles[views], orbit.pixels[views])
        # Calibrate the nuisance volume to its own noise floor. A short native
        # iteration budget would leave low-frequency error in every band's data.
        cfg = replace(
            config,
            exterior="zero",
            lipschitz=None,
            iterations=FISTAConfig().iterations,
            patience=0,
            tolerance=None,
        )
        with progress.previews(enabled=False):
            volume, _ = fista(geom, wide, coarse, y, config=cfg)
        image = np.asarray(volume, dtype=np.float32)
        treatment = Treatment.for_fit("fista", 0.0, applied=False)
        if config.exterior == "cylinder":
            outside = jnp.asarray(image * exterior_fraction(wide, grid))
            ops = _operators(geom, cfg, min(64, samples))
            total = 0.0
            for i in range(0, samples, ops.size):
                part = geom.poses[i : i + ops.size]
                total += float(ops.project(outside, jnp.int32(i), jnp.asarray(part)).sum())
            measured = float(y.sum(dtype=np.float64))
            treatment = Treatment(
                total / measured if measured else 0.0, "oblique_ray_background", "subtracted"
            )
        saved.save((image,), treatment)
        return _Reference(image, wide, treatment)


def _operators(views: _Views, cfg: FISTAConfig, batch: int) -> ViewBatches:
    model, backend, _ = batched_projector(cfg, len(views.angles), None, views, views.detector)
    return ViewBatches(
        jnp.asarray(views.poses),
        views.grid,
        views.detector,
        None,
        backend,
        batch,
        model,
        "linear",
        absolute_weights=False,
    )


class _Calibration(NamedTuple):
    residual: np.ndarray
    scores: np.ndarray
    heights: np.ndarray
    sigma: float
    contrast: float

    def noise(self, section: range) -> tuple[float, float]:
        """Read the fixed scan-wide score samples nearest this band."""
        in_band = (self.heights >= section.start) & (self.heights < section.stop)
        if not in_band.any():
            in_band[np.argmin(abs(self.heights - (section.start + section.stop - 1) / 2))] = True
        branch, probe = self.scores[:, in_band]

        def rms(x: np.ndarray) -> float:
            return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))

        def local(a: np.ndarray) -> float:
            return rms(a[..., 0] - a[..., 1:].mean(-1))

        probe_rms = rms(probe[..., 0])
        iid = self.sigma * probe_rms
        variation = local(probe)
        fine = local(branch) * probe_rms / variation if variation else 0.0
        return max(fine, iid), max(rms(branch[..., 0]), iid)


def _calibrate(
    orbit: Orbit,
    angles: np.ndarray,
    cfg: FISTAConfig,
    reference: _Reference,
    grid: Grid,
    data: np.ndarray | jax.Array | ProjectionSource,
) -> _Calibration:
    n, nv, nu = data.shape
    d = orbit.panel
    points, heights = probe_points(grid)
    batch = min(n, max(1, (32 << 20) // (4 * max(nv * nu, points.size // 3))))
    views = _Views(reference.grid, d, angles, orbit.pixels)
    ops = _operators(views, cfg, batch)
    coordinates = jnp.asarray(points)
    tangents = orbit.tangents()
    horizontal = bool(np.all(abs(tangents[:, 1]) <= 1.0e-6 * abs(tangents[:, 0])))
    residual = host_array(data.shape, copies=3)
    scores = jnp.zeros((2, *points.shape[:-1]), dtype=jnp.float32)
    source = jnp.asarray(reference.image)

    @jax.jit
    def read(
        source: jax.Array,
        images: jax.Array,
        first: jax.Array,
        poses: jax.Array,
        directions: jax.Array,
        indices: jax.Array,
        score: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        error = images - ops.project(source, first, poses)
        branch = quadrature_residual(error, directions, d, horizontal=horizontal)
        probe = gaussian_probe(indices, (nv, nu))
        return error, score + jnp.stack(
            [sample_scores(a, poses, coordinates, d) for a in (branch, probe)]
        )

    total = 0.0
    for i in range(0, n, batch):
        progress.check_canceled()
        end = min(n, i + batch)
        block = np.asarray(data[i:end], dtype=np.float32)
        if not np.isfinite(block).all():
            raise ValueError("fista projections must be finite in FP32")
        centered = block - block.mean(axis=(1, 2), keepdims=True)
        total += float(np.sum(centered**2, dtype=np.float64))
        r, scores = read(
            source,
            jnp.asarray(block),
            jnp.int32(i),
            jnp.asarray(views.poses[i:end]),
            jnp.asarray(tangents[i:end]),
            jnp.arange(i, end),
            scores,
        )
        residual[i:end] = np.asarray(r)
    scale = grid.vx * grid.vy * grid.vz / (d.du * d.dv)
    return _Calibration(
        residual,
        np.asarray(scores) * scale,
        heights,
        float(detector_error_scale(residual)) if nv * nu > 1 else 0.0,
        math.sqrt(total / residual.size),
    )


def _target(
    geometry: _Views, cal: _Calibration, seed: np.ndarray, config: FISTAConfig
) -> tuple[np.ndarray, float]:
    """Put the coarse contribution outside the local unknown on the data side."""
    n, nv, nu = cal.residual.shape
    batch = min(n, max(1, (32 << 20) // (4 * nv * nu)))
    ops = _operators(geometry, config, batch)
    x = jnp.asarray(seed)

    @jax.jit
    def add(x: jax.Array, block: jax.Array, i: jax.Array, poses: jax.Array) -> jax.Array:
        return block + ops.project(x, i, poses)

    result = host_array(cal.residual.shape, copies=3)
    for i in range(0, n, batch):
        progress.check_canceled()
        part = slice(i, min(i + batch, n))
        result[part] = np.asarray(
            add(x, jnp.asarray(cal.residual[part]), jnp.int32(i), jnp.asarray(geometry.poses[part]))
        )
    # For this nonnegative projector max(A' A 1) bounds its largest eigenvalue.
    # This includes the actual slab faces, detector clipping and subpixel poses.
    if config.lipschitz is not None:
        return result, config.lipschitz
    normal = curvature_operator(ops, split=None)
    limit = float(
        jax.jit(lambda x: jnp.max(normal(x)[1]))(jnp.ones(geometry.grid.shape, np.float32))
    )
    return result, limit * (1 + 8 * float(np.finfo(np.float32).eps)) or 1.0


_BAND_SCORES = ("effective_tv_weight", "resolved_tv_weight", "noise_score_rms", "lipschitz")


class _Finished(NamedTuple):
    diagnostics: ReconstructionReport


def _fit_band(
    orbit: Orbit,
    reference: _Reference,
    cal: _Calibration,
    local: Grid,
    shape: tuple[int, int, int],
    angles: np.ndarray,
    section: range,
    selected: slice,
    cfg: FISTAConfig,
    *,
    warm_start: bool,
) -> tuple[np.ndarray, ReconstructionReport]:
    """Refine the local contrast using the coarse prediction along the rest of each ray."""
    nx, ny = local.nx, local.ny
    mx, my = orbit.lateral_margin(local, local.nz)
    ox, oy, oz = grid_volume_origin(local)
    local = replace(
        local,
        nx=nx + 2 * mx,
        ny=ny + 2 * my,
        vol_origin=(ox - mx * local.vx, oy - my * local.vy, oz),
        vol_center=None,
    )
    seed = reference.seed(local)
    # Equal-depth bands use one compiled grid. Translate the poses by the
    # band's physical origin so the represented detector rays stay fixed.
    origin = np.asarray(grid_volume_origin(local), dtype=np.float64)
    poses = orbit.pixels.copy()
    poses[:, :3, 3] += poses[:, :3, :3] @ origin
    views = _Views(
        replace(local, vol_origin=(0.0, 0.0, 0.0), vol_center=None), orbit.panel, angles, poses
    )
    target, limit = _target(views, cal, seed, cfg)
    nominal = metric_from_contrast(
        views,
        views.grid,
        views.detector,
        len(views.angles),
        cal.contrast,
        target.size,
        target.size,
        1.0,
        cfg.huber_delta,
    )
    if warm_start:
        from ._warm_start import fbp_start
        from .fbp import FBPConfig

        seed = np.asarray(
            fbp_start(
                views,
                views.grid,
                views.detector,
                target,
                config=FBPConfig(devices=cfg.devices, exterior="zero"),
                det_grid=None,
            )
        )
    fine, stop = cal.noise(section)
    metric = replace(voxel_noise_weight(nominal, fine, shape), noise_score_rms=stop)
    volume, info = calibrated_fista(
        views,
        views.grid,
        views.detector,
        target,
        init_x=jnp.asarray(seed),
        config=replace(cfg, exterior="zero", lipschitz=limit),
        det_grid=None,
        metric=metric,
    )
    info["resolved_tv_weight"] = float(metric.weight_over_contrast) / (
        float(nominal.weight_over_contrast) or 1
    )
    return np.asarray(volume[selected, my : my + ny, mx : mx + nx]), {**info}


def oblique_bands(
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    data: np.ndarray | jax.Array | ProjectionSource,
    cfg: FISTAConfig,
    planes: range | None,
    out: np.ndarray | None,
    *,
    warm_start: bool,
) -> tuple[np.ndarray, ReconstructionReport]:
    """Refine the same overlapping native domains for a trial and a whole volume."""
    _ = validate_fista_config(cfg)
    requested = range(grid.nz) if planes is None else planes
    result = out if out is not None else host_array((len(requested), grid.ny, grid.nx))
    angles = np.asarray(geometry.angles)
    with (
        first_device(cfg),
        progress.preparing("estimate_exterior_projection", label="fit oblique ray background"),
    ):
        orbit = Orbit.for_scan(geometry, grid, detector, exterior=cfg.exterior == "cylinder")
        reference = _reference(orbit, angles, data, cfg, grid)
        cal = _calibrate(orbit, angles, cfg, reference, grid, data)
    records: list[BandReport] = []
    count = 0
    sections = orbit.sections(cfg, grid.nz, requested)
    loss = np.zeros(cfg.iterations)
    info: ReconstructionReport = {}
    with (
        progress.task(
            "reconstruct_axial_bands", "laminography FISTA bands", len(sections), "bands"
        ),
        first_device(cfg),
    ):
        previous = 0
        for band in sections:
            core, section, picked = band.core, band.context, band.selected
            selected = slice(picked[0] - section.start, picked[-1] + 1 - section.start, picked.step)
            with (
                checkpoint.scope(f"oblique-band-{core.start}"),
                checkpoint.loop("finished") as saved,
            ):
                if saved.saved is None:
                    with (
                        progress.task("reconstruct", "fista", cfg.iterations, "iterations"),
                        progress.previews(enabled=False),
                    ):
                        pixels, info = _fit_band(
                            orbit,
                            reference,
                            cal,
                            selected_grid(grid, section),
                            grid.shape,
                            angles,
                            section,
                            selected,
                            cfg,
                            warm_start=warm_start,
                        )
                    history = np.asarray(info.pop("loss"))
                    saved.save((pixels, history), _Finished(info))
                else:
                    pixels, history = saved.saved.arrays
                    info = saved.saved.scalars(_Finished).diagnostics
                previous = band.write(result, pixels, previous)
                loss += history
                steps = info["effective_iterations"]
                count = max(count, steps)
                records.append(
                    {
                        "effective_tv_weight": info["effective_tv_weight"],
                        "resolved_tv_weight": info["resolved_tv_weight"],
                        "noise_score_rms": info["noise_score_rms"],
                        "lipschitz": info["lipschitz"],
                        "effective_iterations": steps,
                        "termination": info["termination"],
                        "start": core.start,
                        "stop": core.stop,
                        "context": [section.start, section.stop],
                    }
                )
                del pixels
            progress.step("bands")
        progress.preview(lambda: preview_planes(result, selected_grid(grid, requested)), final=True)
    truncation = {**truncation_record(geometry, detector, data), **reference.treatment._asdict()}
    info.update(
        config=cfg,
        warm_start=warm_start,
        host_slabs=True,
        slab_stopping=records,
        effective_iterations=count,
        loss=loss.tolist(),
        truncation=truncation,
        solved_planes=[sections[0].context.start, sections[-1].context.stop],
        background_grid=reference.grid.to_dict(),
    )
    return result, _summarize(info, records)


def _summarize(info: ReconstructionReport, records: list[BandReport]) -> ReconstructionReport:
    """Report each fitted weight alongside a median across the returned bands."""
    stopped = all(r["termination"] != "iteration_limit" for r in records)
    for key in _BAND_SCORES:
        info[key] = float(np.median(np.asarray([r[key] for r in records], dtype=np.float64)))
    info["early_stop"] = stopped
    info["termination"] = records[-1]["termination"] if stopped else "iteration_limit"
    return info
