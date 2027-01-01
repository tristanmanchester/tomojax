"""Physical first-difference quadratic penalty with free volume boundaries."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from tomojax.core.cuda_types import CuPyValue
from types import ModuleType

import jax
import jax.numpy as jnp


def regularization_normal(
    volume: jax.Array,
    spacing: tuple[float, float, float],
    damping: jax.Array,
    gradient_damping: jax.Array | None = None,
) -> jax.Array:
    """Gradient of half the combined squared-volume and squared-gradient penalties."""
    result = damping**2 * volume
    if gradient_damping is not None:
        result = result + gradient_damping**2 * gradient_normal(volume, spacing)
    return result


def gradient_energy(volume: jax.Array, spacing: tuple[float, float, float]) -> jax.Array:
    """Return ||D x||²; D contains adjacent differences divided by voxel spacing."""
    return sum(
        (
            jnp.sum((jnp.diff(volume, axis=axis) / step) ** 2)
            for axis, step in zip((2, 1, 0), spacing, strict=True)
        ),
        start=jnp.zeros((), volume.dtype),
    )


def gradient_normal(
    volume: jax.Array | np.ndarray | CuPyValue,
    spacing: tuple[float, float, float],
    *,
    absolute_weights: bool = False,
    xp: ModuleType = jnp,
) -> jax.Array | np.ndarray | CuPyValue:
    """Apply D.T D, or abs(D.T D) for a componentwise roundoff estimate.

    Only edges within the volume contribute. Constant volumes therefore have
    zero energy even at the boundary, and singleton axes contribute nothing.
    ``xp`` is the array module of ``volume`` (JAX by default, or NumPy or CuPy).
    """
    result = xp.zeros_like(volume)
    for axis, step in zip((2, 1, 0), spacing, strict=True):
        if volume.shape[axis] == 1:
            continue
        if absolute_weights:
            left = [slice(None)] * 3
            right = [slice(None)] * 3
            left[axis], right[axis] = slice(None, -1), slice(1, None)
            edge = (volume[tuple(left)] + volume[tuple(right)]) / step**2
        else:
            edge = xp.diff(volume, axis=axis) / step**2
        lower, upper = [(0, 0)] * 3, [(0, 0)] * 3
        lower[axis], upper[axis] = (1, 0), (0, 1)
        from_left, from_right = xp.pad(edge, lower), xp.pad(edge, upper)
        result = result + (from_left + from_right if absolute_weights else from_left - from_right)
    return result
