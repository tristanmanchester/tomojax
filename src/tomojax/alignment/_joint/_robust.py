"""Robust data losses of the joint fit and their IRLS weights.

The joint fit uses a quadratic core with a log tail. The measured-pose stage
uses Tukey's biweight, which gives no weight to residuals the image cannot
explain at all.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

# Tukey's biweight cutoff in robust widths: 95% efficiency on Gaussian residuals.
BIWEIGHT_CUTOFF = 4.685

# reduce_precision rounds even where XLA would keep excess precision.
_half = partial(jax.lax.reduce_precision, exponent_bits=5, mantissa_bits=10)


def _weighted(
    sw: jax.Array, r: jax.Array, columns: jax.Array, *, half: bool
) -> tuple[jax.Array, jax.Array, jax.Array]:
    sw = _half(sw.astype(jnp.float32)) if half else sw.astype(jnp.float32)
    j = (columns * sw[:, None]).astype(jnp.float32)
    return (sw * r).astype(jnp.float32), sw, _half(j) if half else j


def robust_value(residual: jax.Array, precision: jax.Array, delta: float | jax.Array) -> jax.Array:
    """Masked quadratic-core, log-tail loss; FP64 sum."""
    r = jnp.where(precision > 0, residual, 0).astype(jnp.float64)
    d = jnp.asarray(delta, jnp.float64)
    a = jnp.abs(r)
    loss = jnp.where(a <= d, 0.5 * r * r, d * d * (0.5 + jnp.log(jnp.maximum(a, d) / d)))
    return jnp.sum(precision.astype(jnp.float64) * loss, dtype=jnp.float64)


def robust_batch(
    residual: jax.Array,
    columns: jax.Array,
    precision: jax.Array,
    delta: float | jax.Array,
    *,
    half: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """IRLS square-root weights, and weighted residuals and columns (view, k, v, u).

    ``half`` rounds the weights and weighted columns to FP16 values (5e-4
    relative) for storage; the weighted residual uses the rounded weights.
    """
    r = jnp.where(precision > 0, residual, 0)
    a = jnp.abs(r.astype(jnp.float64))
    d = jnp.asarray(delta, jnp.float64)
    sw = jnp.sqrt(precision.astype(jnp.float64) * jnp.minimum(1.0, d / jnp.maximum(a, d)) ** 2)
    return _weighted(sw, r, columns, half=half)


def biweight_value(
    residual: jax.Array, precision: jax.Array, delta: float | jax.Array
) -> jax.Array:
    """Masked Tukey biweight loss, constant beyond ``BIWEIGHT_CUTOFF * delta``; FP64 sum."""
    r = jnp.where(precision > 0, residual, 0).astype(jnp.float64)
    c = BIWEIGHT_CUTOFF * jnp.asarray(delta, jnp.float64)
    t = jnp.minimum(jnp.abs(r) / c, 1.0)
    loss = c * c / 6 * (1 - (1 - t * t) ** 3)
    return jnp.sum(precision.astype(jnp.float64) * loss, dtype=jnp.float64)


def biweight_batch(
    residual: jax.Array,
    columns: jax.Array,
    precision: jax.Array,
    delta: float | jax.Array,
    *,
    half: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Biweight IRLS square-root weights, and weighted residuals and columns (view, k, v, u).

    Residuals beyond ``BIWEIGHT_CUTOFF * delta`` get no weight. ``half`` rounds as
    in :func:`robust_batch`.
    """
    r = jnp.where(precision > 0, residual, 0)
    c = BIWEIGHT_CUTOFF * jnp.asarray(delta, jnp.float64)
    t = jnp.minimum(jnp.abs(r.astype(jnp.float64)) / c, 1.0)
    sw = jnp.sqrt(precision.astype(jnp.float64)) * (1 - t * t)
    return _weighted(sw, r, columns, half=half)


class RobustLoss(NamedTuple):
    """A robust loss's value and its IRLS weighting, as a pair."""

    value: Callable[[jax.Array, jax.Array, float | jax.Array], jax.Array]
    batch: Callable[..., tuple[jax.Array, jax.Array, jax.Array]]


LOG_TAIL = RobustLoss(robust_value, robust_batch)
BIWEIGHT = RobustLoss(biweight_value, biweight_batch)
