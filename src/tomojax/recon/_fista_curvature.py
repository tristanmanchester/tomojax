"""Refresh a dense scan's exact gradient between stratified angular quadratures."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import TYPE_CHECKING, NamedTuple

import jax
from jax.lax import convert_element_type
import jax.numpy as jnp
import numpy as np

from tomojax.core.devices import ViewSplit

from ._projection import curvature_operator, least_squares_operators
from ._projection_batches import ViewBatches

if TYPE_CHECKING:
    from tomojax.geometry import Detector, Grid

    from .fista_tv import FISTAConfig, FistaRuntime


class Anchor(NamedTuple):
    """The measured quadratic and its gradient at a previous extrapolated iterate."""

    image: jax.Array
    gradient: jax.Array
    loss: jax.Array


type Update = tuple[jax.Array, jax.Array, Anchor]
_select_update: Callable[[jax.Array, Callable[[], Update], Callable[[], Update]], Update] = (
    jax.lax.cond
)


def quadrature_groups(config: FISTAConfig, views: int) -> int:
    """Number of interleaved angles per stratum for an automatically stopped axial fit."""
    if config.tv_weight is not None or config.tolerance is not None:
        return 1
    # Keep at least 64 sampled angles per intervening update in each quadrature.
    # Limit the distance from a measured gradient to eight proximal steps.
    groups = min(8, math.isqrt(views // 64))
    return groups if 1 < groups <= config.iterations else 1


def angular_strata(angles: np.ndarray, groups: int) -> jax.Array:
    """Rotate through equal-mass strata of the measured angles, including repeated views."""
    n = len(angles)
    samples = -(-n // groups)
    rank = np.arange(samples, dtype=np.int64) * groups + np.arange(groups)[:, None]
    order = np.argsort(angles, kind="stable")
    return convert_element_type(order[(rank * n) // (samples * groups)], np.int32)


def angular_update(
    grid: Grid,
    detector: Detector,
    data: jax.Array,
    rt: FistaRuntime,
    limit: jax.Array,
    prox: Callable[[jax.Array], jax.Array],
) -> Callable[[jax.Array, jax.Array, Anchor], Update]:
    """Estimate only the curvature of a displacement and certify stopping on all views."""
    strata = rt.angular_strata
    assert strata is not None
    assert rt.metric is not None
    n = len(rt.poses)
    groups, samples = strata.shape
    model, backend, batch = rt.projector
    full = least_squares_operators(
        rt.poses, grid, detector, backend, batch, model, split=rt.split, stream=rt.stream
    )
    split = None if rt.split is None else ViewSplit(rt.split.mesh, samples)
    noise = rt.metric.noise_score_rms
    assert noise is not None

    def masked(x: jax.Array) -> jax.Array:
        return x if rt.volume_mask is None else x * rt.volume_mask

    def update(z: jax.Array, index: jax.Array, anchor: Anchor) -> Update:
        def measured() -> Update:
            loss, g = full(masked(z), data)
            g = masked(g)
            return loss, prox(z - g / limit), Anchor(z, g, loss)

        def estimated() -> Update:
            # One angle from each equal-mass stratum. Shifting the phase also
            # visits the intervening angles when n is not divisible by groups.
            phase = (index + index // groups) % groups
            batches = ViewBatches(
                rt.poses[strata[phase]],
                grid,
                detector,
                None,
                backend,
                min(batch, samples),
                model,
                "linear",
                absolute_weights=False,
            )
            normal = curvature_operator(batches, split=split)
            delta = z - anchor.image
            energy, hd = normal(masked(delta))
            scale = n / samples
            loss = anchor.loss + jnp.vdot(anchor.gradient, delta) + (0.5 * scale) * energy
            new = prox(z - (anchor.gradient + scale * masked(hd)) / limit)
            # A small sampled score is a reason to measure the true stopping score.
            return _select_update(
                limit * jnp.max(jnp.abs(z - new)) <= noise,
                measured,
                lambda: (loss, new, anchor),
            )

        exact = (index % groups == 0) | (index == rt.config.iterations - 1)
        return _select_update(exact, measured, estimated)

    return update
