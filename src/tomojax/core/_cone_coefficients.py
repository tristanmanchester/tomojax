"""Index-space cone rays and inverse detector coordinates for JAX and CUDA."""

from functools import partial

import jax
import jax.numpy as jnp

from .geometry.base import Detector, Grid


@partial(jax.jit, static_argnames=("grid", "detector"))
def coefficients(
    poses: jax.Array, frames: jax.Array, origin: jax.Array, *, grid: Grid, detector: Detector
) -> jax.Array:
    """Pack the center, two detector axes and source of each view."""
    rot, trans = poses[:, :3, :3], poses[:, :3, 3]
    spacing = jnp.asarray([grid.vx, grid.vy, grid.vz], jnp.float32)
    center, u_dir, v_dir, source = frames[:, 0], frames[:, 1], frames[:, 2], frames[:, 3]
    corner = (
        center
        - (detector.nu - 1) / 2 * float(detector.du) * u_dir
        - (detector.nv - 1) / 2 * float(detector.dv) * v_dir
    )

    def to_object(point: jax.Array) -> jax.Array:  # lab points -> object index coordinates
        local = jnp.einsum("nji,nj->ni", rot, point - trans, precision=jax.lax.Precision.HIGHEST)
        return (local - origin) / spacing

    def direction(vector: jax.Array) -> jax.Array:
        return jnp.einsum("nji,nj->ni", rot, vector, precision=jax.lax.Precision.HIGHEST) / spacing

    S = to_object(source)
    D0 = to_object(corner)
    DU = direction(float(detector.du) * u_dir)
    DV = direction(float(detector.dv) * v_dir)
    # Views of an unperturbed turntable (detector v parallel to z, no ray steeper
    # than 45 degrees in z) let the CUDA kernels separate columns from z.
    u = jnp.arange(detector.nu, dtype=jnp.float32)
    row0 = D0[:, None, :] + u[None, :, None] * DU[:, None, :] - S[:, None, :]
    rows = jnp.stack([row0, row0 + (detector.nv - 1) * DV[:, None, :]], axis=1)
    lateral = jnp.min(jnp.maximum(jnp.abs(rows[..., 0]), jnp.abs(rows[..., 1])), axis=(1, 2))
    steep = jnp.max(jnp.abs(rows[..., 2]), axis=(1, 2))
    # ray_of adds the last row with an FMA before subtracting S. Near a tie
    # either evaluation order can change the dominant axis. Use the same
    # conservative roundoff allowance as axis_uniform for both endpoints.
    size = jnp.sum(
        jnp.abs(S)
        + jnp.abs(D0)
        + (detector.nu - 1) * jnp.abs(DU)
        + (detector.nv - 1) * jnp.abs(DV),
        axis=1,
    )
    flag = (DV[:, 0] == 0) & (DV[:, 1] == 0) & (DV[:, 2] > 0) & (lateral - steep > 2**-15 * size)
    axis = jax.lax.stop_gradient(flag.astype(jnp.float32))
    n = jnp.cross(DU, DV)
    h = jnp.sum(n * (D0 - S), axis=1)
    dual_u = jnp.cross(DV, n)
    Au = dual_u / jnp.sum(DU * dual_u, axis=1, keepdims=True)
    dual_v = jnp.cross(n, DU)
    Av = dual_v / jnp.sum(DV * dual_v, axis=1, keepdims=True)
    cu = jnp.sum((S - D0) * Au, axis=1)
    cv = jnp.sum((S - D0) * Av, axis=1)
    return jnp.concatenate(
        [S, D0, DU, DV, axis[:, None], n, h[:, None], Au, Av, cu[:, None], cv[:, None]], axis=1
    )
