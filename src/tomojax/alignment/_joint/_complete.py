"""Fit every measured pose against the shared image on its finest working grid."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
import math
import time
from typing import TYPE_CHECKING, NamedTuple, NotRequired, TypedDict

import jax
from jax import jit
import jax.numpy as jnp
from jax.numpy import asarray
import numpy as np

from tomojax import progress
from tomojax.core import checkpoint
from tomojax.core.devices import announce, current_device, place_arrays

from . import _common
from ._operators import Operators
from ._parameters import Parameters
from ._refine import Profile, ViewObjective
from ._robust import BIWEIGHT
from ._schur import batch_split
from ._stacks import Stack, level_stacks, temporaries, transient_reserve

if TYPE_CHECKING:
    from tomojax._typed_arrays import Device
    from tomojax.alignment._config import AlignConfig

    from ._neighbor import NeighborMotion
    from ._pose import MotionPrior
    from ._stacks import Place, StorageRecord


class PoseRecord(TypedDict):
    """Fixed-image optimization on the full acquisition."""

    status: str
    steps: list[dict[str, float]]
    seconds: float
    stacks: list[StorageRecord]
    neighbor_step_rms: NotRequired[float]


class _Saved(NamedTuple):
    steps: list[dict[str, float]]


class _Panels:
    """One device's contiguous measured views and its copy of the shared image."""

    def __init__(
        self,
        cleanup: ExitStack,
        device: Device,
        start: int,
        stop: int,
        full: Operators,
        x: jax.Array,
        y: np.ndarray | jax.Array,
        precision: np.ndarray | jax.Array | None,
        placement: Mapping[str, Place] | None,
        solve_bytes: int,
    ) -> None:
        self.selection = selection = slice(start, stop)
        self.device = device
        params = Parameters(
            stop - start, full.parameters.fit, cone=full.projection.cone, lever=full.lever
        )
        with jax.default_device(device):
            self.ops = o = Operators(
                full.grid,
                full.detector,
                place_arrays(full.nominal[selection], device),
                lever=full.lever,
                native=full.native,
                batch_size=full.batch,
                frames=None
                if full.frames is None
                else place_arrays(full.frames[selection], device),
                scales=place_arrays(full.scales[selection], device),
                interpolation=full.projection.interpolation,
                parameters=params,
                detector_roll=full.detector_roll,
                detector_pivot=full.detector_pivot,
                column_attenuation=full.projection.column_attenuation,
                masked=precision is not None,
            )
            self.x = place_arrays(x, device)
            self.loss = ViewObjective(o, Profile(), BIWEIGHT)
            self.metrics = jit(o.view_metrics)
            specs = o.stack_specs(precision)
            q = jax.ShapeDtypeStruct((o.padded_n, o.dofs), np.float32)
            weights = None if precision is None else Stack.shaped(specs["precision"], o.batch)
            args = (q, self.x, Stack.shaped(specs["y"], o.batch), weights)
            reserve = {
                "pose_solve": solve_bytes,
                "stats": temporaries(self.loss.stats, *args, 1.0),
                "value": temporaries(self.loss.value, *args, 1.0),
                "scale": temporaries(self.loss.scales, *args),
                "summary": temporaries(self.metrics, *args),
            }
            stacks = level_stacks(
                o,
                y[selection],
                None if precision is None else precision[selection],
                reserve=transient_reserve(reserve),
                names=("y", "precision"),
                placement=placement,
            )
            _ = cleanup.callback(stacks.close)
            self.data = (self.x, stacks["y"], stacks.get("precision"))
            self.record: StorageRecord = {**stacks.record(), "transients": reserve}

    def rows(self, c: jax.Array, parameters: Parameters) -> jax.Array:
        """Expand only this device's subvector of the compact shared state."""
        local = c[: parameters.local_size].reshape(parameters.n, parameters.nlocal)
        sub = jnp.concatenate((local[self.selection].ravel(), c[parameters.local_size :]))
        return self.ops.pad_poses(place_arrays(sub, self.device))


def _direction(
    c: jax.Array,
    panels: list[_Panels],
    prior: MotionPrior,
    ops: Operators,
    sigma: float,
    delta: float,
) -> tuple[jax.Array, float, float, float]:
    """Collect per-panel normal equations and solve the coupled motion and calibration border."""
    rows = [part.rows(c, ops.parameters) for part in panels]
    stats: list[tuple[jax.Array, jax.Array, jax.Array]] = [
        part.loss.stats(q, *part.data, delta) for part, q in zip(panels, rows, strict=True)
    ]
    gradients = [np.asarray(s[0]) for s in stats]
    local_counts = [part.ops.parameters.local_size for part in panels]
    shared = np.asarray(
        np.add.reduce([g[n:] for g, n in zip(gradients, local_counts, strict=True)]),
        dtype=np.float64,
    )
    g = asarray(
        np.concatenate([*(g[:n] for g, n in zip(gradients, local_counts, strict=True)), shared])
    )
    gram = asarray(np.concatenate([np.asarray(s[1]) for s in stats]))
    fisher = float(jnp.median(jnp.trace(gram, axis1=1, axis2=2)))
    weight = sigma * math.sqrt(fisher * 2 * math.log(ops.n))
    w = prior.weights(c, weight)
    gradient = g + prior.apply(c, w)
    diagonal = jnp.maximum(jnp.diagonal(gram, axis1=1, axis2=2), jnp.max(gram) * 0.001)
    factor = prior.factor(gram + jax.vmap(jnp.diag)(0.01 * diagonal + 1e-10), w)
    move: jax.Array = -prior.solve(factor, gradient)
    slope = float(jnp.vdot(move, gradient))
    initial = sum(float(s[2]) for s in stats) + float(prior.value(c, weight))
    return move, slope, weight, initial


def _iterate(
    c: jax.Array,
    panels: list[_Panels],
    prior: MotionPrior,
    ops: Operators,
    x: jax.Array,
    sigma: float,
    delta: float,
    config: AlignConfig,
    saves: checkpoint.Loop,
) -> tuple[jax.Array, list[dict[str, float]], str]:
    """Damped Gauss-Newton on the poses, accepting steps on their measured robust loss."""
    steps: list[dict[str, float]] = []
    if saves.saved is not None:
        c = asarray(saves.saved.arrays[0])
        steps = saves.saved.scalars(_Saved).steps
    status = "step_budget_reached"
    for _ in range(len(steps), config.iterations):
        progress.check_canceled()
        move, slope, weight, initial = _direction(c, panels, prior, ops, sigma, delta)
        if not np.isfinite(slope):
            raise FloatingPointError("non-finite slope fitting the measured poses")
        if slope >= 0:
            status = "stationary"
            break
        for line in range(8):
            alpha = 0.5**line
            trial = c + alpha * move
            values: list[jax.Array] = [
                part.loss.value(part.rows(trial, ops.parameters), *part.data, delta)
                for part in panels
            ]
            value = sum(map(float, values)) + float(prior.value(trial, weight))
            if value <= initial + 1e-4 * alpha * slope:
                break
        else:
            status = "line_search_stalled"
            break
        c = trial
        rms = float(jnp.sqrt(jnp.mean(jnp.sum(prior.expand(alpha * move) ** 2, axis=1))))
        steps.append({"objective": value, "line_step": alpha, "pose_step_rms": rms})
        if (task := progress.for_unit("updates")) is not None:
            task.advance(len(steps), {})
            progress.preview(lambda c=c: ops.preview(x, c))
        if saves.due():
            saves.save((c,), _Saved(steps))
        limit = config.tolerance / max(ops.ratios)
        if (
            len(steps) >= max(2, config.min_iterations)
            and max(s["pose_step_rms"] / s["line_step"] for s in steps[-2:]) < limit
        ):
            status = "pose_steps_below_tolerance"
            break
    return c, steps, status


def complete(
    x: jax.Array,
    p: np.ndarray,
    y: np.ndarray | jax.Array,
    precision: np.ndarray | jax.Array | None,
    prior: MotionPrior,
    *,
    ops: Operators,
    sigma: float,
    capture_width: float,
    config: AlignConfig,
    relative: NeighborMotion | None = None,
    placement: Mapping[str, Place] | None,
) -> tuple[jax.Array, PoseRecord, tuple[np.ndarray, np.ndarray]]:
    """Minimize every panel's robust residual, including all selected shared terms.

    Each view is compared with the image as the joint fit compared its nodes: less
    the view's weighted offset and row ramp. The image was fitted to that
    comparison, so a narrower one, such as the refinement's edge filter, would
    weigh the fine detail the image resolves least. Residuals are weighed by
    Tukey's biweight, which gives none to what the image cannot explain at all,
    such as a rig crossing views the image was not fitted on.

    Only the small scores and information matrices cross devices. The motion
    prior and gauge act on the original acquisition, across device boundaries.
    """
    start = time.perf_counter()
    split = batch_split(ops)
    devices = [current_device()] if split is None else list(split.mesh.devices.flat)
    announce(devices)
    with ExitStack() as cleanup, checkpoint.loop("measured_poses") as saves:
        panels: list[_Panels] = []
        bounds = [(i * ops.nb // len(devices)) * ops.batch for i in range(len(devices) + 1)]
        solve_bytes = prior.step_workspace()
        for device, lo, hi in zip(devices, bounds[:-1], bounds[1:], strict=True):
            panels.append(
                _Panels(
                    cleanup,
                    device,
                    lo,
                    min(hi, ops.n),
                    ops,
                    x,
                    y,
                    precision,
                    placement,
                    solve_bytes if lo == 0 else 0,
                )
            )
        c = prior.project_gauge(asarray(p, np.float64))
        rows = [part.rows(c, ops.parameters) for part in panels]
        scales: list[jax.Array] = [
            part.loss.scales(q, *part.data) for part, q in zip(panels, rows, strict=True)
        ]
        model_sigma = float(np.nanmedian(np.concatenate([np.asarray(s) for s in scales])))
        if not np.isfinite(model_sigma):
            raise ValueError("no finite residual scale for the measured poses")
        delta = max(capture_width, model_sigma * config.loss_width)
        c, steps, status = _iterate(c, panels, prior, ops, x, sigma, delta, config, saves)
        correction = None
        if relative is not None:
            updated = relative.combine(c, ops, prior)
            correction = float(jnp.sqrt(jnp.mean(jnp.sum(prior.expand(updated - c) ** 2, axis=1))))
            c = updated
        metrics: list[jax.Array] = [
            part.metrics(part.rows(c, ops.parameters), *part.data) for part in panels
        ]
        values = _common.summarize(asarray(np.concatenate([np.asarray(m) for m in metrics])))
        summary = np.asarray(values[0]), np.asarray(values[1])
    record: PoseRecord = {
        "status": status,
        "steps": steps,
        "seconds": time.perf_counter() - start,
        "stacks": [part.record for part in panels],
    }
    if correction is not None:
        record["neighbor_step_rms"] = correction
    return c, record, summary
