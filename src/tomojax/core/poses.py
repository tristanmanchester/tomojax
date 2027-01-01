"""Differentiable rigid corrections shared by alignment and projection."""

import jax
import jax.numpy as jnp


def posed(nominal: jax.Array, q: jax.Array, scales: jax.Array) -> jax.Array:
    """Apply scaled 5/6-DOF corrections to world-from-object nominal poses.

    ``q`` has columns alpha, beta, phi, x, z, and optionally y. Rotations are
    ``nominal.R @ Ry(beta) @ Rx(alpha) @ Rz(phi)``. Translations add in lab
    coordinates, preserving nominal beam-direction translation in 5 DOF.
    """
    p = q * jnp.asarray(scales, q.dtype)
    a, b, f = (p[:, k] for k in range(3))
    ca, sa, cb, sb, cf, sf = jnp.cos(a), jnp.sin(a), jnp.cos(b), jnp.sin(b), jnp.cos(f), jnp.sin(f)
    one, zero = jnp.ones_like(a), jnp.zeros_like(a)
    ry = jnp.stack([cb, zero, sb, zero, one, zero, -sb, zero, cb], -1).reshape(-1, 3, 3)
    rx = jnp.stack([one, zero, zero, zero, ca, -sa, zero, sa, ca], -1).reshape(-1, 3, 3)
    rz = jnp.stack([cf, -sf, zero, sf, cf, zero, zero, zero, one], -1).reshape(-1, 3, 3)
    # These small products define rigid geometry. Reduced-mantissa matrix
    # products can turn even nominal @ identity into a non-rigid transform.
    local = jnp.matmul(ry, rx, precision=jax.lax.Precision.HIGHEST)
    local = jnp.matmul(local, rz, precision=jax.lax.Precision.HIGHEST)
    rotation = jnp.matmul(nominal[:, :3, :3], local, precision=jax.lax.Precision.HIGHEST)
    shift = jnp.stack([p[:, 3], p[:, 5] if p.shape[1] == 6 else zero, p[:, 4]], -1)
    out = nominal.at[:, :3, :3].set(rotation.astype(nominal.dtype))
    return out.at[:, :3, 3].add(shift.astype(nominal.dtype))
