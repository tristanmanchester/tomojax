"""Public FISTA/TV reconstruction adapter."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields, replace
import functools
from typing import ClassVar, Literal

import jax
from jax.lax import convert_element_type
import jax.numpy as jnp
import numpy as np

from tomojax import _parameters, progress
from tomojax._parameters import ProjectorBackend, check_backend
from tomojax._typed_arrays import Device
from tomojax.backends.host_stream import host_source, stream_view_bytes
from tomojax.core.devices import ViewSplit, announce, as_devices, view_split
from tomojax.core.geometry.base import Detector, Geometry, Grid, ScanGeometry
from tomojax.core.geometry.views import stack_view_poses
from tomojax.core.validation import (
    validate_optional_broadcastable_shape,
    validate_pose_stack,
    validate_projection_stack,
    validate_volume,
)
from tomojax.recon._volume_storage import preview_planes
from tomojax.wire.metrics import Metric

from ._chunks import Chunked
from ._fista_curvature import Anchor, angular_strata, angular_update, quadrature_groups
from ._fista_initialization import first_gradient as estimate_first_gradient
from ._fista_owned import FistaResult, FistaScanState, run_owned_fista, store_residuals
from ._noise import detector_error_scale
from ._noise_probe import gaussian_probe
from ._projection import (
    ConeModel,
    least_squares_operators,
    projection_operators,
    resolve_geometry_projector,
)
from ._shared_tv import tv_slabs
from ._solver_validation import validate_fista_config
from ._tv_metric import TVMetric, resolve_tv_metric, voxel_noise_weight
from ._tv_ops import (
    huber_tv_value,
    isotropic_tv_value,
    project_box,
    tv_proximal,
    validate_regularizer,
)
from ._volume_storage import Model, pack_volume, resident_model, volume_shape
from .types import DataTerm, Regularizer


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=[],
    meta_fields=["lower_bound", "upper_bound"],
)
@dataclass(frozen=True)
class _FistaConstraints:
    lower_bound: float | None
    upper_bound: float | None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class FistaRuntime:
    """Resolved solver state shared with the initialization module."""

    config: "FISTAConfig"
    regularizer: Regularizer = field(metadata={"static": True})
    metric: TVMetric | None
    noise_scale: jax.Array | float | None
    huber_delta: jax.Array | float
    constraints: _FistaConstraints
    # None starts from zeros created inside the compiled solve, so the start
    # is not a separate argument buffer alongside the iterates.
    x0: jnp.ndarray | np.ndarray | None
    poses: jnp.ndarray
    # None: estimated inside the compiled solve (batched operators), see _run_fista_scan.
    lipschitz: jax.Array | float | None
    volume_mask: jnp.ndarray | None
    detector_grid: tuple[jnp.ndarray, jnp.ndarray] | None
    # (model, backend, views per batch) for the batched operators.
    projector: tuple[Model, str, int] = field(metadata={"static": True})
    # The data argument is then a host_source key, read one batch at a time.
    stream: bool = field(default=False, metadata={"static": True})
    # The views shared among devices, the data placed accordingly; None for one.
    split: ViewSplit | None = field(default=None, metadata={"static": True})

    # Sorted acquisition views for the calibrated axial curvature quadrature.
    angular_strata: jax.Array | None = None

    def penalty(self, x: jax.Array) -> jax.Array | float:
        """The regularization term in the physical voxel metric."""
        if self.metric is None:
            return 0.0
        scale = self.metric.gradient_scale_xyz
        if self.regularizer == "huber_tv":
            return self.metric.weight * huber_tv_value(
                x, self.huber_delta, gradient_scale_xyz=scale
            )
        return self.metric.weight * isotropic_tv_value(x, gradient_scale_xyz=scale)

    def automatic_metric(self, grid: Grid, detector: Detector) -> TVMetric:
        """Resolve automatic strength through the same configured data transpose."""
        assert self.metric is not None
        assert self.noise_scale is not None
        if detector.nv * detector.nu == 1:
            return voxel_noise_weight(self.metric, 0, grid.shape)
        model, backend, batch = self.projector
        _, adjoint = projection_operators(
            self.poses, grid, detector, self.detector_grid, backend, batch, model, split=self.split
        )
        # Generate each noise view on its owner, with the same global seed in every layout.
        gradient = adjoint(
            jax.lax.iota(np.int32, self.poses.shape[0]),
            functools.partial(gaussian_probe, detector_shape=(detector.nv, detector.nu)),
        )
        if self.volume_mask is not None:
            gradient = gradient * self.volume_mask
        rms = jnp.sqrt(jnp.mean(gradient * gradient))
        return voxel_noise_weight(
            self.metric, self.noise_scale * rms, volume_shape(model, grid), self.volume_mask
        )

    def initial_state(self, grid: Grid) -> FistaScanState:
        """Build the feasible start and empty diagnostics inside the compiled solve."""
        x0 = self.x0
        if x0 is None:
            x0 = jnp.zeros(volume_shape(self.projector[0], grid), dtype=jnp.float32)
        else:
            x0 = pack_volume(jnp.asarray(x0), self.projector[0])
        x0 = _feasible_volume(jnp.asarray(x0, jnp.float32), self)
        return FistaScanState(
            x=x0,
            z=x0,
            t=jnp.float32(1.0),
            loss=jnp.zeros((self.config.iterations,), dtype=jnp.float32),
            prev_obj=jnp.float32(0.0),
            streak=jnp.int32(0),
            done=jnp.bool_(False),
            iters_done=jnp.int32(0),
            anchor=Anchor(x0, x0, convert_element_type(0, np.float32))
            if self.angular_strata is not None
            else None,
        )


@dataclass(kw_only=True)
class FISTAConfig:
    """Configuration for public FISTA/TV reconstruction.

    ``backend`` follows :class:`CGLSConfig`: ``"auto"`` projects with CUDA on
    CUDA. ``views_per_batch=None`` batches 64 views.

    ``stream`` reads NumPy or memmap projections from host memory
    one view batch at a time, so they never occupy the device whole. ``None``
    streams when they would take more than 40% of free device memory; ``True``
    always streams host arrays. Streaming needs the batched operators and can
    reduce device memory at the cost of slower execution than host-volume slabs.

    ``lipschitz`` is the data term's Lipschitz constant; ``None`` estimates it
    with ``power_iterations`` power iterations, started from the backprojected data.
    TV and Huber-TV use the proximal step without changing this data-only bound.

    TV uses physical voxel differences and a global data-contrast scale. Thus
    ``tv_weight`` does not change when switching length units or multiplying all
    line integrals by a constant. It weights an integral, not a mean over the ROI;
    padding the volume does not dilute an explicit weight. Automatic noise
    scaling uses RMS over the support and can change with volume padding.
    ``info`` reports ``resolved_tv_weight`` (dimensionless),
    ``effective_tv_weight`` (dimensional), ``noise_score_rms`` (estimated voxel
    noise-score SD in data-gradient units, or ``None`` for an explicit weight),
    ``effective_iterations``, ``early_stop`` and ``termination``. For the expert array solver, pass
    ``resolved_tv_weight`` and ``effective_iterations`` to replay an automatic run.

    Through :func:`tomojax.reconstruct` on an unposed, unrolled axial parallel
    scan whose grid matches the detector rows one-to-one, an explicit
    ``tv_weight`` (positive or ``0``) with ``data_term="absolute"`` and no
    objective-tolerance stopping (``tolerance`` is ``None`` or ``0``, or
    ``patience == 0``) calibrates TV contrast and starts the step-size bound
    from one fixed acquisition-wide sample (midpoints of up to 16 equal row
    intervals and up to 256 equal view intervals across all detector columns).
    Whole volumes and ``slices=`` trials share that calibration, and a trial
    holds only the selected span plus ``iterations * tv_prox_iterations``
    neighboring rows on each side (``0`` when ``tv_weight == 0``). With automatic
    weight, native detector neighborhoods calibrate the noise. Each requested
    plane comes from a 32-plane band with extra TV neighbors and a common
    stopping test. The acquisition fixes the bands for trial and whole runs.
    On a full-turn laminography scan, default automatic FISTA fits a coarse
    background through the full depth and refines only the native-resolution
    bands containing requested slices, extending each band sideways by the
    distance a ray travels across it (up to the edge of the coarse model) and
    writing only the requested field.

    Against synthetic truth FISTA-TV is more accurate than FBP. On phase-contrast
    data it renders propagation fringes as smooth bands where FBP keeps them.
    Apply alignment poses before comparing methods on a real scan.

    Unmasked resident nonnegative Joseph volumes larger than the data reuse two
    owned buffers; this changes FP32 summation order.

    ``devices`` (two or more JAX devices) splits views across them, each
    holding the whole volume, shares automatic TV noise-probe calibration
    across devices, and reduces view gradients across devices; one device, or
    ``None``, runs on the default device. For resident float32 CUDA volumes of
    at least 64 MiB whose longest axis gives each device an interior of at
    least ``2 * tv_prox_iterations`` voxels and a haloed slab smaller than the
    axis, the gradient reduction (``psum_scatter``) and CUDA TV proximal run in
    overlapping slabs with a ``tv_prox_iterations`` halo per side and gather
    disjoint interiors (``all_gather``). It needs the batched operators and
    projections held in device memory (no streaming).

    Parameters
    ----------
    exterior : {"cylinder", "zero"}, optional
        Model for material beyond the detector in tj.reconstruct: "cylinder"
        estimates the exterior contribution from a coarse fit to
        cylinder-continued detector rows (reused by later solves of the same
        pixels and geometry in the session) and subtracts only that calibrated
        exterior before the solve; "zero" fits the measured data directly. An
        analytic warm start uses the same setting. Direct fista() calls fit
        supplied data as given. Default is 'cylinder'.
    iterations : int, optional
        Maximum number of FISTA updates. Default is 200.
    data_term : DataTerm, optional
        Absolute least squares fits line integrals. "per_view_contrast" removes
        one constant per detector view and leaves the absolute level undetermined.
    tv_weight : float | None, optional
        Dimensionless physical-TV weight. None (default) estimates detector
        noise from Haar differences and RMS linear interpolation error from
        detector second differences (including both the cell mean and
        within-cell variation). A centered Gaussian backprojection propagates
        that scale into the data gradient, and the TV cost of an isolated
        voxel on a flat interior balances the upper bound on the expected
        largest absolute noise score. This calibration assumes approximately
        uniform coverage and independent errors; rings and other coherent
        errors can survive. Huber-TV uses the same strength on its linear
        branch. Pass a positive number to fix the weight, or 0 to disable TV.
    regularizer : Regularizer, optional
        Regularization model: "tv" or "huber_tv". Both use a constrained proximal
        solve after each data-gradient step. Default is 'tv'.
    huber_delta : float, optional
        Positive dimensionless Huber transition scale when regularizer is
        "huber_tv". Default is 0.01.
    lipschitz : float | None, optional
        Positive data-gradient Lipschitz constant, or None to estimate it by power
        iteration.
    views_per_batch : int | None, optional
        View batch size. None uses 64.
    tv_prox_iterations : int, optional
        Iterations of the TV or Huber-TV proximal solve per FISTA update. Default is 10.
    tolerance : float | None, optional
        With automatic weight (``tv_weight=None``), None (default) stops when
        the largest absolute component of the proximal gradient mapping falls
        below one estimated noise-score SD (``noise_score_rms``), up to
        ``iterations`` updates. With an explicit weight, None runs to
        ``iterations``. A positive tolerance with positive ``patience`` selects
        relative objective-change stopping. Zero runs to ``iterations``.
    patience : int, optional
        Number of successive small objective changes required with positive tolerance.
        Default is 0.
    power_iterations : int, optional
        Number of power iterations used to estimate the data-gradient Lipschitz
        constant. Default is 3.
    support : array-like | None, optional
        Boolean volume support mask, broadcastable to the grid. False (zero)
        entries fix the reconstructed voxel to zero, including at initialization
        and in every proximal update; True (nonzero) entries are included.
        Bounds apply only at included entries; exclusion wins over a positive
        lower bound. TV differences across the support boundary remain active.
        None uses the entire grid.
    lower_bound : float | None, optional
        Lower voxel-value bound (set ``0.0`` for nonnegativity), or None for no
        lower bound.
    upper_bound : float | None, optional
        Upper voxel-value bound, or None for no upper bound.
    backend : ProjectorBackend, optional
        Execution backend: "auto", "jax" or "cuda". An explicit accelerator
        request never silently falls back. Default is 'auto'.
    stream : bool | None, optional
        Read host projections one view batch at a time. None selects streaming from
        available device memory; False keeps them resident.
    devices : jax.Device or sequence of jax.Device or None, optional
        JAX device or sequence of devices. None uses the current default; multiple
        devices divide the views and each hold the full volume.
    """

    method: ClassVar[Literal["fista"]] = "fista"

    exterior: _parameters.Exterior = _parameters.DEFAULT_EXTERIOR
    iterations: int = 200
    data_term: DataTerm = "absolute"
    tv_weight: float | None = None
    regularizer: Regularizer = "tv"
    huber_delta: float = 1e-2
    lipschitz: float | None = None
    views_per_batch: int | None = None
    tv_prox_iterations: int = 10
    tolerance: float | None = None
    patience: int = 0
    power_iterations: int = 3
    support: jnp.ndarray | np.ndarray | None = None
    lower_bound: float | None = None
    upper_bound: float | None = None
    backend: ProjectorBackend = "auto"
    stream: bool | None = None
    devices: Device | Sequence[Device] | None = None  # kept as a tuple

    def __post_init__(self) -> None:
        _parameters.check_exterior(self.exterior)
        check_backend(self.backend, "fista")
        _ = validate_fista_config(self)
        _ = validate_regularizer(self.regularizer, self.huber_delta, context="fista config")
        self.devices = as_devices(self.devices)


_ = jax.tree_util.register_dataclass(
    FISTAConfig,
    data_fields=["support"],
    meta_fields=[field.name for field in fields(FISTAConfig) if field.name != "support"],
)


def _prepare_fista_runtime(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    projections: jnp.ndarray | np.ndarray,
    *,
    init_x: jnp.ndarray | np.ndarray | None,
    config: FISTAConfig | None,
    det_grid: tuple[jnp.ndarray, jnp.ndarray] | None,
    metric: TVMetric | None = None,
) -> FistaRuntime:
    cfg = FISTAConfig() if config is None else config
    lower_bound, upper_bound = validate_fista_config(cfg)
    volume_mask = (
        None if cfg.support is None else jnp.asarray(cfg.support, bool).astype(jnp.float32)
    )
    regularizer = validate_regularizer(
        cfg.regularizer,
        cfg.huber_delta,
        context="fista config",
    )
    constraints = _FistaConstraints(lower_bound, upper_bound)
    n_views, _, _ = validate_projection_stack(
        projections,
        detector,
        geometry=geometry,
        context="fista_tv projections",
    )
    _ = validate_optional_broadcastable_shape(
        volume_mask,
        (grid.nz, grid.ny, grid.nx),
        context="fista_tv support",
        name="support",
        fix="use a support mask broadcastable to shape (grid.nz, grid.ny, grid.nx).",
    )
    if init_x is not None:
        _ = validate_volume(init_x, grid, context="fista_tv init_x", name="init_x")

    x0 = (
        None
        if init_x is None
        else (np if isinstance(init_x, np.ndarray) else jnp).asarray(init_x, dtype=np.float32)
    )
    poses = stack_view_poses(geometry, n_views)
    _ = validate_pose_stack(poses, n_views, context="fista_tv geometry")
    projector = batched_projector(cfg, n_views, det_grid, geometry, detector)
    split = view_split(cfg.devices, n_views)
    announce(None if split is None else split.mesh.devices.flat, array=projections)
    from tomojax.backends import device_free_memory_bytes

    stream = stream_fista_views(
        grid, projections, cfg, device_free_memory_bytes, gpu=jax.default_backend() == "gpu"
    )

    if metric is None and cfg.tv_weight != 0:
        metric = resolve_tv_metric(
            geometry,
            grid,
            detector,
            projections,
            tv_weight=1.0 if cfg.tv_weight is None else cfg.tv_weight,
            huber_delta=cfg.huber_delta if regularizer == "huber_tv" else 1.0,
        )
    return FistaRuntime(
        config=cfg,
        regularizer=regularizer,
        metric=metric,
        noise_scale=(detector_error_scale(projections) if detector.nv * detector.nu > 1 else 0.0)
        if cfg.tv_weight is None and (metric is None or metric.noise_score_rms is None)
        else None,
        huber_delta=1.0 if metric is None else jnp.where(metric.delta > 0, metric.delta, 1),
        constraints=constraints,
        x0=x0,
        poses=poses,
        lipschitz=cfg.lipschitz,
        volume_mask=volume_mask,
        detector_grid=det_grid,
        projector=projector,
        stream=stream,
        split=split,
    )


def stream_fista_views(
    grid: Grid,
    projections: np.ndarray | jax.Array,
    cfg: FISTAConfig,
    available: Callable[[], int | None],
    *,
    gpu: bool,
) -> bool:
    """Reserve room for the iterate and TV workspace before placing a host measurement stack."""
    return (
        cfg.devices is None
        and not isinstance(projections, jax.Array)
        and (
            cfg.stream
            if cfg.stream is not None
            else gpu
            and stream_view_bytes(
                4 * projections.size, available(), reserve_bytes=32 * grid.nx * grid.ny * grid.nz
            )
        )
    )


def use_owned_fista(grid: Grid, projections: np.ndarray | jax.Array, runtime: FistaRuntime) -> bool:
    """Apply the residual-storage policy with the solve's actual starting volume and projector."""
    return store_residuals(
        grid,
        projections,
        runtime.config,
        zero_start=runtime.x0 is None,
        stream=runtime.stream,
        joseph=runtime.projector[0] == "joseph",
    )


def fista_view_batch(config: FISTAConfig, views: int) -> int:
    """Resolve the batch used by the FISTA operators and their memory estimate."""
    requested = 64 if config.views_per_batch is None else int(config.views_per_batch)
    return min(requested, views)


def batched_projector(
    cfg: FISTAConfig,
    n_views: int,
    det_grid: tuple[jnp.ndarray, jnp.ndarray] | None,
    geometry: object,
    detector: Detector,
) -> tuple[str | ConeModel, str, int]:
    """The batched operators' model, backend and views per batch."""
    model, backend = resolve_geometry_projector(
        geometry, cfg.backend, detector=detector, det_grid=det_grid, context="fista_tv"
    )
    return model, backend, fista_view_batch(cfg, n_views)


def _fista_update(
    grid: Grid,
    detector: Detector,
    projections: jnp.ndarray,
    runtime: FistaRuntime,
    lipschitz: jax.Array,
    proximal: Callable[[jax.Array], jax.Array],
) -> Callable[[jax.Array], tuple[jax.Array, jax.Array]]:
    """Return the data loss and the next proximal-gradient iterate."""
    slabs = tv_slabs(runtime, grid.shape)
    mask = runtime.volume_mask
    model, backend, batch = runtime.projector
    shared_update = (
        None
        if slabs is None
        else functools.partial(slabs.update, runtime=runtime, lipschitz=lipschitz)
    )
    least_squares = least_squares_operators(
        runtime.poses, grid, detector, backend, batch, model, stream=runtime.stream,
        shared_update=shared_update,
        split=runtime.split, data_term=runtime.config.data_term, det_grid=runtime.detector_grid,
    )  # fmt: skip

    @jax.jit
    def evaluate(z: jax.Array) -> tuple[jax.Array, jax.Array]:
        value, result = least_squares(z if mask is None else z * mask, projections)
        return value, result if mask is None or slabs is not None else result * mask

    if slabs is not None:
        return evaluate

    def update(z: jax.Array) -> tuple[jax.Array, jax.Array]:
        value, gradient = evaluate(z)
        return value, proximal(z - (1.0 / lipschitz) * gradient)

    return update


def _feasible_volume(x: jax.Array, runtime: FistaRuntime) -> jax.Array:
    """Project starts and momentum onto the same constraints as the primal prox.

    Support is a zero constraint, not an amplitude taper on the iterate.
    Excluded voxels stay zero even when the interior has a positive lower bound.
    """
    constraints = runtime.constraints
    return project_box(
        x,
        nonnegative=False,
        lower_bound=constraints.lower_bound,
        upper_bound=constraints.upper_bound,
        support=runtime.volume_mask,
    )


def _fista_proximal(
    runtime: FistaRuntime, lipschitz: jax.Array | float
) -> Callable[[jax.Array], jax.Array]:
    """The joint regularizer/feasibility prox for the selected FISTA objective."""
    cfg, constraints = runtime.config, runtime.constraints
    if cfg.tv_weight == 0.0:
        return functools.partial(_feasible_volume, runtime=runtime)
    assert runtime.metric is not None
    return functools.partial(
        tv_proximal,
        lam_over_L=runtime.metric.weight / lipschitz,
        huber_delta=runtime.huber_delta if runtime.regularizer == "huber_tv" else None,
        # Support must constrain every inner primal update, not only the output:
        # projecting an unconstrained TV minimizer does not solve the joint prox.
        support=runtime.volume_mask,
        gradient_scale_xyz=runtime.metric.gradient_scale_xyz,
        iterations=int(cfg.tv_prox_iterations),
        tau=runtime.metric.proximal_step,
        nonnegative=False,
        lower_bound=constraints.lower_bound,
        upper_bound=constraints.upper_bound,
    )


def _resident_runtime(runtime: FistaRuntime) -> FistaRuntime:
    if runtime.volume_mask is not None or runtime.split is not None:
        return runtime
    model, backend, batch = runtime.projector
    storage = resident_model(model, backend)
    metric = runtime.metric
    if storage != model and metric is not None:
        metric = replace(metric, gradient_scale_xyz=metric.gradient_scale_xyz[::-1])
    return replace(runtime, projector=(storage, backend, batch), metric=metric)


def _fista_step(
    grid: Grid, detector: Detector, projections: jax.Array, runtime: FistaRuntime, L: jax.Array
) -> Callable[..., FistaScanState]:
    cfg = runtime.config
    proximal = _fista_proximal(runtime, L)
    update = _fista_update(grid, detector, projections, runtime, L, proximal)

    angular = (
        angular_update(grid, detector, projections, runtime, L, proximal)
        if runtime.angular_strata is not None
        else None
    )
    tolerance = cfg.tolerance or 0.0

    def step(
        state: FistaScanState,
        initial_data: tuple[jax.Array, jax.Array] | None = None,
    ) -> FistaScanState:
        k = state.iters_done
        # The objective is tracked at z, where the gradient's residual already
        # gives the data term: evaluating it at x would cost a projection.
        z = state.z
        anchor = state.anchor
        if angular is not None and anchor is not None:
            data_loss_val, x_new, anchor = angular(z, k, anchor)
        elif initial_data is None:
            data_loss_val, x_new = update(z)
        else:
            data_loss_val, gradient = initial_data
            x_new = proximal(z - (1.0 / L) * gradient)
        t_new = 0.5 * (1.0 + jnp.sqrt(1.0 + 4.0 * state.t * state.t))
        z_new = x_new + ((state.t - 1.0) / t_new) * (x_new - state.x)
        z_new = _feasible_volume(z_new, runtime)
        obj = data_loss_val + runtime.penalty(z)
        streak, done = state.streak, state.done
        if tolerance > 0 and cfg.patience > 0:
            previous = state.prev_obj
            relative = jnp.abs(obj - previous) / jnp.maximum(jnp.abs(previous), 1e-6)
            streak = jnp.where((k > 0) & (relative <= tolerance), streak + 1, 0)
            done = streak >= cfg.patience
        if (
            cfg.tolerance is None
            and runtime.metric is not None
            and runtime.metric.noise_score_rms is not None
        ):
            done = L * jnp.max(jnp.abs(z - x_new)) <= runtime.metric.noise_score_rms
        return state._replace(
            x=x_new,
            z=z_new,
            t=t_new,
            loss=state.loss.at[k].set(obj.astype(jnp.float32)),
            prev_obj=obj,
            streak=streak,
            done=done,
            iters_done=state.iters_done + jnp.int32(1),
            anchor=anchor,
        )

    return step


@functools.partial(jax.jit, static_argnames=("grid", "detector"))
def _initialize_fista(
    grid: Grid,
    detector: Detector,
    projections: jnp.ndarray,
    runtime: FistaRuntime,
) -> tuple[FistaScanState, jax.Array, TVMetric | None]:
    cfg = runtime.config
    runtime = replace(
        runtime,
        metric=runtime.automatic_metric(grid, detector)
        if runtime.noise_scale is not None
        else runtime.metric,
    )
    L, first_value, first_gradient = runtime.lipschitz, None, None
    if L is None:
        L, first_value, first_gradient = estimate_first_gradient(
            grid, detector, projections, runtime
        )
    # A zero data operator imposes no step-size restriction.
    L = jnp.where(L == 0, 1e-6, L)

    initial = runtime.initial_state(grid)
    if cfg.iterations and first_gradient is not None:
        assert first_value is not None
        # Consume the cached gradient before the loop so its buffer can be reused.
        initial = _fista_step(grid, detector, projections, runtime, L)(
            initial, (first_value, first_gradient)
        )

    return initial, L, runtime.metric


@functools.partial(jax.jit, static_argnames=("grid", "detector"), donate_argnames=("state",))
def _advance_fista(
    grid: Grid,
    detector: Detector,
    projections: jax.Array,
    runtime: FistaRuntime,
    L: jax.Array,
    state: FistaScanState,
    end: int,
) -> FistaScanState:
    step = _fista_step(grid, detector, projections, runtime, L)
    cfg = runtime.config
    tolerance = cfg.tolerance or 0.0

    def advance(_: int, state: FistaScanState) -> FistaScanState:
        if cfg.tv_weight is None or (tolerance > 0 and cfg.patience > 0):
            return jax.lax.cond(state.done, lambda s: s, step, state)
        return step(state)

    return jax.lax.fori_loop(state.iters_done, end, advance, state)


def _fista_program(
    grid: Grid,
    detector: Detector,
    projections: jnp.ndarray,
    runtime: FistaRuntime,
    *,
    drive: Callable[..., FistaScanState],
) -> tuple[FistaResult, jax.Array, TVMetric | None]:
    """Return the final state, Lipschitz constant and resolved regularization metric."""
    public_model = runtime.projector[0]
    runtime = _resident_runtime(runtime)
    # Warm starts have always checkpointed volumes in public (z, y, x) order.
    # The other state leaves are scalars and the one-dimensional loss history.
    packed_start = runtime.x0 is not None and runtime.projector[0] != public_model
    initial, L, metric = _initialize_fista(grid, detector, projections, runtime)
    runtime = replace(runtime, metric=metric)

    def advance(state: FistaScanState, end: int) -> FistaScanState:
        return _advance_fista(grid, detector, projections, runtime, L, state, end)

    def completed(state: FistaScanState) -> tuple[int, bool, dict[str, float]]:
        count, stopped, loss = jax.device_get((state.iters_done, state.done, state.prev_obj))
        return int(count), bool(stopped), {Metric.loss.name: float(loss)}

    iterations = runtime.config.iterations
    final = (
        drive(
            initial,
            iterations,
            advance,
            completed,
            lambda s: preview_planes(s.x, runtime.projector[0], grid),
            checkpoint_array=np.transpose if packed_start else None,
        )
        if iterations
        else initial
    )
    loss = final.padded_loss()
    return (
        FistaResult(
            pack_volume(final.x, runtime.projector[0]), final.z, loss, final.iters_done, final.done
        ),
        L,
        metric,
    )


_run_fista_scan = Chunked(_fista_program, static_argnames=("grid", "detector"))


@progress.reports_iterations(FISTAConfig.iterations)
def fista(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    projections: jnp.ndarray | np.ndarray,
    *,
    init_x: jnp.ndarray | np.ndarray | None = None,
    config: FISTAConfig | None = None,
    det_grid: tuple[jnp.ndarray, jnp.ndarray] | None = None,
    out: np.ndarray | None = None,
) -> tuple[jnp.ndarray | np.ndarray, dict[str, object]]:
    """Run FISTA with TV regularization using an explicit solver configuration.

    This solver fits the supplied data. For a truncated scan, ``tj.reconstruct``
    estimates the exterior projection before calling the solver.

    CUDA Joseph solves (resident and host-slab) use the separable axial
    projector pair on axial parallel scans and the matched 3-D pair on tilted
    or nonseparable geometries.

    Parameters
    ----------
    geometry : Geometry
        Scan geometry, including view angles and any per-view poses.
    grid : Grid
        Reconstruction grid in ``(x, y, z)`` order, with physical voxel spacing.
    detector : Detector
        Detector dimensions and placement in the same length unit as the grid.
    projections : array-like
        Measured line integrals with shape ``(views, detector.nv, detector.nu)``.
    init_x : array-like or None, optional
        Initial volume of shape ``(nz, ny, nx)``; None starts from zero.
    config : FISTAConfig or None, optional
        Solver settings. None uses FISTAConfig defaults.
    det_grid : tuple of array-like or None, optional
        Explicit detector-coordinate arrays ``(u, v)``, each of shape ``(nv, nu)``.
        None uses the canonical detector grid.

    out : numpy.ndarray or None, optional
        Writable float32 host output. CUDA Joseph solves use host slabs when
        supplied, or automatically when their resident state exceeds device memory.
        The host route supports ordinary TV without support masks. Large host
        state uses temporary files in TMPDIR.

    Returns
    -------
    volume : jax.Array or numpy.ndarray
        Float32 reconstruction of shape ``(nz, ny, nx)``.
    info : dict
        Solver diagnostics and effective work, including ``resolved_tv_weight``,
        ``effective_tv_weight``, ``noise_score_rms``, ``effective_iterations``,
        ``early_stop`` and ``termination`` (``"noise_score"``,
        ``"objective_tolerance"`` or ``"iteration_limit"``). Reaching the
        iteration cap or a small residual does not establish reconstruction accuracy.

    Raises
    ------
    ValueError
        If shapes, geometry or solver settings are incompatible with this method.

    Examples
    --------
    >>> import numpy as np
    >>> import tomojax as tj
    >>> from tomojax.recon import FISTAConfig, fista
    >>> grid = tj.Grid(4, 4, 1, 1.0, 1.0, 1.0)
    >>> detector = tj.Detector(4, 1, 1.0, 1.0)
    >>> geometry = tj.ParallelGeometry(grid, detector, np.linspace(0, 180, 8, endpoint=False))
    >>> data = tj.project(geometry, np.ones((1, 4, 4), np.float32))
    >>> volume, info = fista(
    ...     geometry,
    ...     geometry.grid,
    ...     geometry.detector,
    ...     data,
    ...     config=FISTAConfig(iterations=1),
    ... )
    >>> volume.shape
    (1, 4, 4)
    """
    runtime = _prepare_fista_runtime(
        geometry,
        grid,
        detector,
        projections,
        init_x=init_x,
        config=config,
        det_grid=det_grid,
    )
    return solve_runtime(geometry, grid, detector, projections, runtime, out=out)


def calibrated_fista(
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    projections: np.ndarray | jax.Array,
    *,
    init_x: jax.Array | None,
    config: FISTAConfig,
    det_grid: None,
    metric: TVMetric | None,
    out: np.ndarray | None = None,
) -> tuple[jax.Array | np.ndarray, dict[str, object]]:
    """Use the acquisition's common TV calibration for a full or restricted axial solve."""
    runtime = _prepare_fista_runtime(
        geometry,
        grid,
        detector,
        projections,
        init_x=init_x,
        config=config,
        det_grid=det_grid,
        metric=metric,
    )
    groups = quadrature_groups(config, len(runtime.poses))
    if groups > 1:
        runtime = replace(
            runtime, angular_strata=angular_strata(np.asarray(geometry.angles), groups)
        )
    return solve_runtime(geometry, grid, detector, projections, runtime, out=out)


def fista_planes(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    projections: jnp.ndarray | np.ndarray,
    *,
    planes: range,
    init_x: jnp.ndarray | None,
    config: FISTAConfig,
    det_grid: tuple[jnp.ndarray, jnp.ndarray] | None,
) -> tuple[jnp.ndarray | np.ndarray, dict[str, object]]:
    """Restrict fixed-budget axial updates to the dependency cone of the requested planes.

    The finite TV proximal propagates one plane per inner update. An axial Joseph
    ray interpolates between neighbouring planes; allow two neighbours for each
    forward/transpose pair. Per-view contrast and automatic stopping reduce over
    the entire image, so their dependency domain is the whole grid.
    """
    from tomojax.core import checkpoint
    from tomojax.core.geometry.base import grid_volume_origin
    from tomojax.core.geometry.cone import is_cone_beam

    runtime = _prepare_fista_runtime(
        geometry, grid, detector, projections, init_x=init_x, config=config, det_grid=det_grid
    )
    first, stop = 0, grid.nz
    local = (
        config.tv_weight is not None
        and config.data_term == "absolute"
        and not ((config.tolerance or 0) > 0 and config.patience > 0)
        and not is_cone_beam(geometry)
        and det_grid is None
        and not getattr(geometry, "detector_roll", 0)
        and np.all(np.asarray(runtime.poses)[:, 2, :3] == [0, 0, 1])
    )
    if local:
        reach = 2 + (config.tv_prox_iterations if config.tv_weight else 0)
        halo = reach * config.iterations
        first, stop = max(0, planes[0] - halo), min(grid.nz, planes[-1] + 1 + halo)
    if first or stop < grid.nz:
        limit = runtime.lipschitz
        if limit is None:
            # The power iteration starts from the measured full-volume backprojection.
            # Use the same memory policy and estimator before releasing that workspace.
            with checkpoint.suspended():
                initial, calibration = solve_runtime(
                    geometry,
                    grid,
                    detector,
                    projections,
                    replace(runtime, config=replace(config, iterations=0)),
                )
                del initial
            limit = calibration["lipschitz"]
            assert isinstance(limit, float)
        mask = runtime.volume_mask
        if mask is not None and mask.ndim == 3 and mask.shape[0] != 1:
            mask = mask[first:stop]
        origin = grid_volume_origin(grid)
        grid = replace(
            grid,
            nz=stop - first,
            vol_origin=(*origin[:2], origin[2] + first * grid.vz),
            vol_center=None,
        )
        # Every axial ray samples trilinearly between neighbouring voxel centres.
        # Only rows within one voxel pitch of the block can contribute to its adjoint.
        from tomojax.recon._direct_bands import axial_window, detector_band

        shifts = np.asarray(runtime.poses)[:, 2, 3]
        bounds = np.array([shifts.min() - grid.vz, shifts.max() + grid.vz])
        lo, hi = axial_window(grid, detector, bounds)
        projections = projections[:, lo:hi]
        detector = detector_band(detector, lo, hi)
        runtime = replace(
            runtime,
            lipschitz=limit,
            volume_mask=mask,
            config=replace(config, support=mask, lipschitz=float(limit)),
            x0=None if init_x is None else init_x[first:stop],
        )
    volume, record = solve_runtime(geometry, grid, detector, projections, runtime)
    record["solved_planes"] = [first, stop]
    return volume[planes.start - first : planes.stop - first : planes.step], record


def solve_runtime(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    projections: jnp.ndarray | np.ndarray,
    runtime: FistaRuntime,
    *,
    out: np.ndarray | None = None,
) -> tuple[jnp.ndarray | np.ndarray, dict[str, object]]:
    """Run on the selected domain using the acquisition's calibrated data and TV steps."""
    from ._fista_host import solve_on_host

    hosted = solve_on_host(geometry, grid, detector, projections, runtime, out=out)
    if hosted is None:
        if runtime.stream:
            with host_source(np.asarray(projections)) as key:
                final, lipschitz, metric = _run_fista_scan(grid, detector, key, runtime)
                _ = final.x.block_until_ready()
        elif runtime.split is not None:
            data = runtime.split.place(projections)
            final, lipschitz, metric = _run_fista_scan(
                grid, detector, data, runtime.split.everywhere(runtime)
            )
            final = final._replace(x=runtime.split.gather(final.x))
        else:
            # Store residuals rather than another volume when that is the smaller object.
            run = (
                run_owned_fista if use_owned_fista(grid, projections, runtime) else _run_fista_scan
            )
            # Keep the one resident measurement buffer across watched updates.
            # Passing a host array to each dispatch transfers all views each time.
            data = jnp.asarray(projections, dtype=jnp.float32)
            final, lipschitz, metric = run(grid, detector, data, runtime)
        volume = final.x
        losses, count = np.asarray(final.loss).tolist(), int(final.iters_done)
        info = {
            "loss": losses,
            "lipschitz": float(lipschitz),
            "effective_iterations": count,
            "early_stop": bool(final.done),
            "regularizer": runtime.regularizer,
            "huber_delta": runtime.huber_delta,
        }
        if runtime.angular_strata is not None:
            info["loss_full_view_interval"] = quadrature_groups(runtime.config, len(runtime.poses))
    else:
        volume, info, metric = hosted
    resolved_weight = runtime.config.tv_weight
    if resolved_weight is None:
        assert metric is not None
        assert runtime.metric is not None
        resolved_weight = float(metric.weight_over_contrast) / (
            float(runtime.metric.weight_over_contrast) or 1
        )
    stopped = info["early_stop"] is True
    info.update(
        {
            # The relative-objective test replaces the noise-score stop when tolerance is set.
            "termination": "iteration_limit"
            if not stopped
            else "noise_score"
            if runtime.config.tolerance is None
            else "objective_tolerance",
            "data_term": runtime.config.data_term,
            "background_profiled": runtime.config.data_term == "per_view_contrast",
            "tv_weight": runtime.config.tv_weight,
            "effective_tv_weight": 0.0 if metric is None else float(metric.weight),
            "resolved_tv_weight": resolved_weight,
            "noise_score_rms": (
                float(metric.noise_score_rms)
                if metric is not None and metric.noise_score_rms is not None
                else None
            ),
            "huber_delta": (
                float(runtime.metric.delta)
                if runtime.metric is not None and runtime.regularizer == "huber_tv"
                else None
            ),
            "contrast_scale": None
            if runtime.metric is None
            else float(runtime.metric.contrast_scale),
            "length_scale": None if runtime.metric is None else runtime.metric.length_scale,
        }
    )
    return volume, info
