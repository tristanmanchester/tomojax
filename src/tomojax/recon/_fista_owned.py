"""Memory-bounded execution of resident nonnegative FISTA.

Residuals occupy detector storage; their scaled transpose updates an owned
extrapolate in place. Only owned work arrays are donated, never caller arrays.
The projector and optimizer are unchanged; scaling before the transpose changes
FP32 summation order. Small-volume problems retain the fused-gradient scan.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tomojax import progress
from tomojax.core import checkpoint
from tomojax.core.operator_norm import bounds_settled, collatz_ratio, unit
from tomojax.recon._volume_storage import preview_planes
from tomojax.wire.metrics import Metric

from ._data_term import project_residual
from ._fista_curvature import Anchor
from ._fista_initialization import power_start
from ._projection import least_squares_operators, projection_operators

if TYPE_CHECKING:
    from tomojax.geometry import Detector, Grid

    from ._tv_metric import TVMetric
    from .fista_tv import FISTAConfig, FistaRuntime


class FistaResult(NamedTuple):
    """The final iterates and diagnostics that leave the compiled recurrence."""

    x: jax.Array
    # The extrapolated iterate leaves as its own buffer. Kept inside, it joins
    # the solve's one temporary block, and a larger block can take a larger
    # region of device memory although the bytes in use are the same.
    z: jax.Array
    loss: jax.Array
    iters_done: jax.Array
    done: jax.Array


class _Scalars(NamedTuple):
    """What a checkpoint keeps of the loop besides its iterates."""

    losses: list[float]
    streak: int
    previous: float | None
    limit: float


class FistaScanState(NamedTuple):
    """State carried through the FISTA scan loop."""

    x: jnp.ndarray
    z: jnp.ndarray
    t: jnp.ndarray
    loss: jnp.ndarray
    prev_obj: jnp.ndarray
    streak: jnp.ndarray
    done: jnp.ndarray
    iters_done: jnp.ndarray
    anchor: Anchor | None = None

    @jax.jit
    def padded_loss(self) -> jax.Array:
        """Repeat the last observed loss through the unused iteration budget."""
        return jnp.where(jnp.arange(self.loss.size) < self.iters_done, self.loss, self.prev_obj)


@partial(jax.jit, static_argnames=("grid", "detector"))
def _residual(
    grid: Grid, detector: Detector, data: jax.Array, z: jax.Array, runtime: FistaRuntime
) -> jax.Array:
    return project_residual(
        _norm_forward(grid, detector, z, runtime) - data, runtime.config.data_term
    )


@partial(jax.jit, static_argnames=("grid", "detector"), donate_argnums=(2,))
def _apply(
    grid: Grid,
    detector: Detector,
    z: jax.Array,
    residual: jax.Array,
    limit: jax.Array | float,
    runtime: FistaRuntime,
) -> jax.Array:
    model, backend, batch = runtime.projector
    adjoint = projection_operators(
        runtime.poses, grid, detector, runtime.detector_grid, backend, batch, model
    )[1]
    return jnp.maximum(adjoint(-(1 / limit) * residual, accumulate=z), 0)


@partial(jax.jit, static_argnames=("clipped",), donate_argnums=(0,))
def _momentum(
    old: jax.Array, new: jax.Array, t: jax.Array, *, clipped: bool
) -> tuple[jax.Array, jax.Array]:
    tn = (1 + jnp.sqrt(1 + 4 * t * t)) / 2
    z = new + (t - 1) / tn * (new - old)
    return jnp.maximum(z, 0) if clipped else z, tn


def store_residuals(
    grid: Grid,
    projections: jax.Array | np.ndarray,
    cfg: FISTAConfig,
    *,
    zero_start: bool,
    stream: bool,
    joseph: bool,
) -> bool:
    """Whether this objective and projection layout can keep residuals in place of two volumes."""
    return (
        grid.nx * grid.ny * grid.nz > projections.size
        and cfg.iterations > 0
        and zero_start
        and cfg.tv_weight == 0
        and cfg.support is None
        and cfg.lower_bound == 0.0
        and cfg.upper_bound is None
        and not stream
        and cfg.devices is None
        and joseph
    )


@partial(jax.jit, static_argnames=("grid", "detector"))
def _zero_gradient(
    grid: Grid, detector: Detector, data: jax.Array, runtime: FistaRuntime
) -> tuple[jax.Array, jax.Array]:
    model, backend, batch = runtime.projector
    return least_squares_operators(
        runtime.poses,
        grid,
        detector,
        backend,
        batch,
        model,
        data_term=runtime.config.data_term,
        det_grid=runtime.detector_grid,
    )(None, data)


@partial(jax.jit, static_argnames=("grid", "detector"))
def _norm_forward(
    grid: Grid, detector: Detector, vector: jax.Array, runtime: FistaRuntime
) -> jax.Array:
    model, backend, batch = runtime.projector
    return projection_operators(
        runtime.poses, grid, detector, runtime.detector_grid, backend, batch, model
    )[0](vector)


@partial(jax.jit, static_argnames=("grid", "detector"))
def _norm_adjoint(
    grid: Grid, detector: Detector, data: jax.Array, runtime: FistaRuntime
) -> jax.Array:
    model, backend, batch = runtime.projector
    return projection_operators(
        runtime.poses, grid, detector, runtime.detector_grid, backend, batch, model
    )[1](data)


@jax.jit
def _norm_start(gradient: jax.Array) -> jax.Array:
    return unit(power_start(gradient))[0]


_normalize = jax.jit(unit, donate_argnums=(0,))
_collatz = jax.jit(collatz_ratio)


@partial(jax.jit, donate_argnums=(0,))
def _first_step(gradient: jax.Array, limit: jax.Array | float) -> jax.Array:
    return jnp.maximum(-(1 / limit) * gradient, 0)


def _zero_start(
    grid: Grid, detector: Detector, data: jax.Array, runtime: FistaRuntime
) -> tuple[jax.Array, jax.Array, float | jax.Array]:
    """Release each owned norm vector before allocating its transpose."""
    value, gradient = _zero_gradient(grid, detector, data, runtime)
    jax.block_until_ready((value, gradient))
    limit = runtime.lipschitz
    if limit is None:
        vector = _norm_start(gradient)
        vector.block_until_ready()
        iterations, k, power, upper = max(1, runtime.config.power_iterations), 0, 0.0, np.inf
        # The step-safe Collatz bound, once it meets the power estimate (see
        # tomojax.core.operator_norm.normal_upper_bound).
        while not bounds_settled(k, iterations, power, upper):
            progress.check_canceled()
            projected = _norm_forward(grid, detector, vector, runtime)
            projected.block_until_ready()
            # Hold the iterate on the host while the transpose needs the device.
            held = np.asarray(vector)
            vector.delete()
            back = _norm_adjoint(grid, detector, projected, runtime)
            back.block_until_ready()
            projected.delete()
            upper = float(_collatz(back, jnp.asarray(held)))
            vector, norm = _normalize(back)
            power, k = float(norm), k + 1
        vector.delete()
        limit = jnp.float32(upper * (1 + 8 * np.finfo(np.float32).eps) or 1e-6)
    progress.check_canceled()
    x = _first_step(gradient, limit)
    x.block_until_ready()
    return x, value, limit


def _refine(
    grid: Grid,
    detector: Detector,
    data: jax.Array,
    runtime: FistaRuntime,
    x: jax.Array,
    limit: float | jax.Array,
    first_value: jax.Array | None = None,
    saves: checkpoint.Loop = checkpoint.IDLE,
) -> tuple[FistaResult, jax.Array]:
    cfg = runtime.config
    z = jnp.array(x, copy=True)
    t = jnp.float32(1) if first_value is None else 0.5 * (1 + jnp.sqrt(jnp.float32(5)))
    losses = [] if first_value is None else [first_value]
    tolerance = float(cfg.tolerance) if cfg.tolerance is not None else 0.0
    early = tolerance > 0 and cfg.patience > 0
    streak, done = 0, False
    previous = float(first_value) if early and first_value is not None else None
    task = progress.for_unit("iterations")
    if saves.saved is not None:
        x, z, t = (jax.device_put(np.asarray(a), x.sharding) for a in saves.saved.arrays)
        saved, streak, previous, _ = saves.saved.scalars(_Scalars)
        losses = [jnp.float32(value) for value in saved]
    elif task is not None and first_value is not None:
        task.advance(1, {Metric.loss.name: float(first_value)})
        progress.preview(lambda x=x: preview_planes(x, runtime.projector[0], grid))
    value = losses[-1] if losses else jnp.float32(0)
    for _step in range(len(losses), cfg.iterations):
        progress.check_canceled()
        with progress.preparing("first_fista_update", _step - (first_value is not None)):
            residual = _residual(grid, detector, data, z, runtime)
            value = 0.5 * jnp.vdot(residual, residual).real
            residual.block_until_ready()
            new = _apply(grid, detector, z, residual, limit, runtime)
            new.block_until_ready()
            z, t = _momentum(x, new, t, clipped=True)
        x = new
        losses.append(value)
        if task is not None:
            jax.block_until_ready((z, t))
            task.advance(len(losses), {Metric.loss.name: float(value)})
            progress.preview(lambda x=x: preview_planes(x, runtime.projector[0], grid))
        if early:
            objective = float(value)
            small = (
                previous is not None
                and abs(objective - previous) / max(abs(previous), 1e-6) <= tolerance
            )
            streak = streak + 1 if small else 0
            previous = objective
            done = streak >= cfg.patience
            if done:
                break
        if saves.due():
            scalars = _Scalars([float(v) for v in losses], streak, previous, float(limit))
            saves.save((x, z, t), scalars)
    jax.block_until_ready((x, z, t))
    count = len(losses)
    if count:
        progress.preview(lambda x=x: preview_planes(x, runtime.projector[0], grid), final=True)
    losses.extend([value] * (cfg.iterations - count))
    state = FistaResult(x, z, jnp.stack(losses), jnp.int32(count), jnp.bool_(done))
    return state, jnp.asarray(limit, jnp.float32)


def run_owned_fista(
    grid: Grid, detector: Detector, projections: jax.Array | np.ndarray, runtime: FistaRuntime
) -> tuple[FistaResult, jax.Array, TVMetric | None]:
    """Run nonnegative least squares with owned, reusable volume buffers."""
    data = jnp.asarray(projections)
    with checkpoint.loop() as saves:
        if saves.saved is None:
            with progress.preparing("initialize_fista"):
                x, first_value, limit = _zero_start(grid, detector, data, runtime)
        else:  # the saved iterates replace these
            x, first_value = jnp.zeros((), jnp.float32), None
            limit = jnp.float32(saves.saved.scalars(_Scalars).limit)
        state, limit = _refine(grid, detector, data, runtime, x, limit, first_value, saves)
    return state, limit, runtime.metric
