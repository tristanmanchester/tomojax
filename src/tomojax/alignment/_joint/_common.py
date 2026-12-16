"""The scan's common offset and row ramp, which the per-view profile must not remove.

Each view's offset and row ramp are profiled out of the residual (``profile``),
but an image can produce exactly two of those directions: in parallel beam
every view of an image has the same mass, so the image can make a per-view
constant only if it is the same in every view, and likewise one shared row
ramp. Profiling them away left the image a free pedestal (the disc
c/sqrt(R^2 - r^2) along z), which a fit under mismatch filled and whose rim at
the detector's edge pulled every view's shift toward nominal. The level the
views share therefore belongs to the data, as before 45f9932d removed the
per-view gains.

The objective is the robust loss of each view's profiled residual plus
0.5 b^T G^-1 b, with b = [sum w r, sum w v r] over every measured pixel of every
view and G the Gram matrix of the whitened offset and ramp, [s, s v]. That term
is the squared norm of the whitened residual's part along the shared offset and
ramp, which the profile removes, so together they are |Pi' s r|^2 / 2 with
Pi' = Pi + P_C wherever no residual is in the log tail. b is linear in the image
and the poses, b = B x + D p - b_y, so Gauss-Newton carries it as two more
residual rows [B D]. They couple every view, which is why the pose block is
solved by Woodbury rather than by the prior's own factor alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from collections.abc import Callable


inverse = jax.jit(jnp.linalg.pinv)


@jax.jit
def woodbury_inverse(gram: jax.Array, poses: jax.Array, solved: jax.Array) -> jax.Array:
    """Inverse of the shared Gram matrix after eliminating the pose step."""
    return inverse(gram + poses @ solved.T)


@jax.jit
def shared_value(inverse: jax.Array, moments: jax.Array) -> jax.Array:
    """The contribution of the two shared rows to the objective."""
    return 0.5 * jnp.vdot(moments, inverse @ moments)


pose_dot = jax.jit(jnp.vdot)


@jax.jit
def pose_rms(steps: jax.Array) -> jax.Array:
    """Root mean square length of a view's pose step."""
    return jnp.sqrt(jnp.mean(jnp.sum(steps**2, axis=1)))


@jax.jit
def median_fisher(gram: jax.Array) -> jax.Array:
    """Median trace of the views' information matrices."""
    return jnp.median(jnp.trace(gram, axis1=1, axis2=2))


@jax.jit
def pose_curvature(dp: jax.Array, gram: jax.Array) -> jax.Array:
    """Sum the per-view quadratic forms at a pose step."""
    return jnp.einsum("vi,vij,vj->", dp, gram, dp)


@jax.jit
def moments_of_poses(rows: jax.Array, step: jax.Array) -> jax.Array:
    return rows @ step


@jax.jit
def pose_adjoint(rows: jax.Array, moments: jax.Array) -> jax.Array:
    return rows.T @ moments


@jax.jit
def image_curvature(inverse: jax.Array, images: jax.Array) -> jax.Array:
    """Largest eigenvalue of the rank-two image Hessian, from its two shared rows."""
    rows = images.astype(jnp.float64)
    outer = jnp.einsum("i...,j...->ij", rows, rows)
    return jnp.max(jnp.real(jnp.linalg.eigvals(inverse @ outer)))


def rows(nv: int) -> jax.Array:
    """The row coordinate the profile's ramp uses: -1 at the top row, +1 at the bottom."""
    return jnp.linspace(-1, 1, nv, dtype=jnp.float64)[:, None]


def view_grams(precision: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Each view's (g00, g01, g11), the Gram matrix of its whitened offset and ramp."""
    w, v = precision.astype(jnp.float64), rows(precision.shape[-2])
    g00, g01, g11 = (jnp.sum(w * v**k, axis=(-2, -1)) for k in (0, 1, 2))
    return g00, g01, g11


def profiled_views(precision: jax.Array) -> jax.Array:
    """Whether the profile removes each view's offset and ramp.

    A view whose ramp is not distinct from its offset (one measured row, or none) is left
    whole.
    """
    g00, g01, g11 = view_grams(precision)
    return g00 * g11 - g01 * g01 > 1e-12 * jnp.maximum(g00 * g11, 1e-300)


def shared_weights(precision: jax.Array) -> jax.Array:
    """The precision of the views the profile removes a level from.

    The others carry their shared part already, unprofiled.
    """
    keep = profiled_views(precision)
    return precision * keep.reshape((*keep.shape, 1, 1)).astype(precision.dtype)


def moments(residual: jax.Array, precision: jax.Array) -> jax.Array:
    """The moments [sum w r, sum w v r] over the profiled views of residuals (view, v, u)."""
    w, r = shared_weights(precision).astype(jnp.float64), residual.astype(jnp.float64)
    v = rows(r.shape[-2])
    return jnp.stack([jnp.sum(w * r), jnp.sum(w * v * r)])


def metric(precision: jax.Array) -> jax.Array:
    """G, the Gram matrix of the whitened shared offset and ramp over the profiled views."""
    g00, g01, g11 = (jnp.sum(g) for g in view_grams(shared_weights(precision)))
    return jnp.array([[g00, g01], [g01, g11]])


class Common(NamedTuple):
    """The linearized common term at one image and pose state.

    ``images`` are B = [A^T w, A^T (w v)] summed over views (2, *volume),
    ``poses`` D, the moments' derivatives along the compact pose parameters
    (2, P), and ``moments`` b at the state.
    """

    gram: jax.Array
    inverse: jax.Array
    images: jax.Array
    poses: jax.Array
    moments: jax.Array

    def value(self, b: jax.Array | None = None) -> jax.Array:
        """0.5 b^T G^-1 b, at the state or at moments ``b``."""
        b = self.moments if b is None else b
        return shared_value(self.inverse, b)

    def image(self, m: jax.Array) -> jax.Array:
        """sum_i m_i B_i, a volume."""
        return (m[0] * self.images[0] + m[1] * self.images[1]).astype(jnp.float32)

    def of_image(self, v: jax.Array) -> jax.Array:
        """B v, the moments a volume step changes."""
        return jnp.stack([jnp.vdot(self.images[0], v), jnp.vdot(self.images[1], v)]).astype(
            jnp.float64
        )

    def pose_score(self, b: jax.Array | None = None) -> jax.Array:
        return pose_adjoint(self.poses, self.inverse @ (self.moments if b is None else b))


class PoseSolve(NamedTuple):
    """(H + D^T G^-1 D)^-1 by Woodbury, given the prior's solve with H's factor.

    ``z`` holds H^-1 D^T as rows and ``m`` (G + D H^-1 D^T)^-1.
    """

    z: jax.Array
    m: jax.Array

    @classmethod
    def build[FactorT](
        cls, solve: Callable[[FactorT, jax.Array], jax.Array], factor: FactorT, common: Common
    ) -> PoseSolve:
        z = jnp.stack([solve(factor, common.poses[0]), solve(factor, common.poses[1])])
        return cls(z, woodbury_inverse(common.gram, common.poses, z))

    def __call__[FactorT](
        self,
        solve: Callable[[FactorT, jax.Array], jax.Array],
        factor: FactorT,
        common: Common,
        g: jax.Array,
    ) -> jax.Array:
        h = solve(factor, g)
        return h - pose_adjoint(self.z, self.m @ moments_of_poses(common.poses, h))


def summarize(out: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Remove the shared offset and ramp after collecting every view's moments."""
    gram = out[:, 3:].reshape(-1, 2, 2)
    offsets = out[:, :2]
    shared: jax.Array = jnp.asarray(
        jnp.linalg.solve(jnp.sum(gram, 0), jnp.einsum("nij,nj->i", gram, offsets))
    )
    return offsets - shared, out[:, 2]
