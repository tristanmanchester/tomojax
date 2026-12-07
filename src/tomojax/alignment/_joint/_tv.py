"""Anisotropic physical Huber TV on a scalar field, for lagged-diffusivity steps.

``scales`` are (h/hz, h/hy, h/hx) with h = (hx hy hz)**(1/3), so equal pitches
give the ordinary isotropic TV. Boundary faces are zero-Neumann: a forward
difference off the grid is zero, never wrapped. Differences are FP32 and local
norms and sums FP64.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ._projection import RESIDUAL_NOISE_GAIN

F32 = jnp.float32
F64 = jnp.float64


def _behind(x: jax.Array, axis: int) -> jax.Array:
    pads = [(0, 0)] * 3
    pads[axis] = (1, 0)
    return jnp.pad(jax.lax.slice_in_dim(x, 0, x.shape[axis] - 1, axis=axis), pads)


def _forward_diff(x: jax.Array, axis: int) -> jax.Array:
    pads = [(0, 0)] * 3
    pads[axis] = (0, 1)
    return jnp.pad(jnp.diff(x, axis=axis), pads)


def _magnitude(x: jax.Array, scales: tuple[float, float, float]) -> jax.Array:
    q = jnp.zeros_like(x, dtype=F64)
    for a in range(3):
        diff = _forward_diff(x, a).astype(F64) * jnp.asarray(scales[a], F64)
        q = q + diff * diff
    return jnp.sqrt(q)


def conductance(
    x: jax.Array, eps: float | jax.Array, scales: tuple[float, float, float]
) -> jax.Array:
    """Lagged diffusivity 1 / max(eps, |grad x|)."""
    return (1 / jnp.maximum(jnp.asarray(eps, F64), _magnitude(x, scales))).astype(F32)


def energy(
    x: jax.Array,
    eps: float | jax.Array,
    scales: tuple[float, float, float],
    weight: float | jax.Array = 1.0,
) -> jax.Array:
    """Huber TV with width ``eps``."""
    t = _magnitude(x, scales)
    eps = jnp.asarray(eps, F64)
    return jnp.sum(weight * jnp.where(t <= eps, t * t / (2 * eps), t - eps / 2), dtype=F64)


def diffusion(x: jax.Array, d: jax.Array, scales: tuple[float, float, float]) -> jax.Array:
    """The lagged TV operator applied to ``x`` with conductance ``d``."""
    out = jnp.zeros_like(x, dtype=F64)
    for a in range(3):
        positive = (d * _forward_diff(x, a)) * jnp.asarray(scales[a] ** 2, F32)
        out = out - positive.astype(F64) + _behind(positive, a).astype(F64)
    return out.astype(F32)


def diagonal(d: jax.Array, scales: tuple[float, float, float]) -> jax.Array:
    """The FP32 diagonal of lagged TV diffusion, accumulated over incident faces in FP64."""
    tv = jnp.zeros_like(d, dtype=F64)
    for a in range(3):
        last = jnp.arange(d.shape[a]).reshape([-1 if i == a else 1 for i in range(3)])
        positive = jnp.where(last < d.shape[a] - 1, d, 0) * jnp.asarray(scales[a] ** 2, F32)
        tv = tv + positive.astype(F64) + _behind(positive, a).astype(F64)
    return tv.astype(F32)


def inverse(
    _out: jax.Array,
    d: jax.Array | None,
    dd: jax.Array,
    floor: jax.Array,
    wiener: jax.Array | float,
    lm: float,
    *,
    lam: float,
    scales: tuple[float, float, float],
) -> jax.Array:
    """Inverse diagonal of the damped data and TV normal matrix."""
    value = dd + jnp.asarray(lm, dtype=np.float32) * jnp.maximum(dd, floor) + wiener
    if d is not None:
        value = value + np.float32(lam) * diagonal(d, scales)
    return 1 / jnp.maximum(value, np.float32(1e-8))


@jax.jit
def wiener(x: jax.Array, noise: float) -> jax.Array:
    """Step damping: the residual's noise variance over the mean square of the positive voxels.

    A Gauss-Newton step damped by it treats each voxel as a Wiener prior of the
    object's signal power: a voxel the data barely see moves no further than that
    signal could reach. The objective has no such term, so its minimum is unchanged.
    The objective compares K-filtered residuals, so the noise variance is the one
    K leaves, not the detector pixel's.
    """
    positive = x > 0
    power = jnp.sum(jnp.where(positive, x * x, 0), dtype=F64) / jnp.maximum(jnp.sum(positive), 1)
    return (noise**2 * RESIDUAL_NOISE_GAIN / power).astype(np.float32)


def dot(a: jax.Array, b: jax.Array) -> jax.Array:
    """FP32 product with FP64 accumulation."""
    return jnp.sum((a * b).astype(F64), dtype=F64)
