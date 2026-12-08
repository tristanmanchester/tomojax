"""Helpers for materializing per-view pose stacks."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    import jax.numpy as jnp
    from numpy.typing import DTypeLike

    from .base import Geometry


def stack_view_poses(
    geometry: Geometry,
    n_views: int,
    *,
    dtype: DTypeLike = np.float32,
) -> jnp.ndarray:
    """Stack world-from-object poses for the first ``n_views`` views.

    A geometry class may define ``stack_poses(n_views, dtype)`` to build the
    stack in one vectorized step (looked up on the class, so wrappers that
    forward attributes to a base geometry do not inherit it).

    Parameters
    ----------
    geometry : Geometry
        Geometry implementing world-from-object poses.
    n_views : int
        Number of leading views to stack.
    dtype : dtype, optional
        Output dtype; defaults to float32.

    Returns
    -------
    jax.Array
        Pose stack with shape (n_views, 4, 4).
    """
    stack = getattr(type(geometry), "stack_poses", None)
    if callable(stack):
        return cast("jnp.ndarray", stack(geometry, int(n_views), dtype))

    import jax
    import jax.numpy as jnp

    host = host_view_poses(geometry, n_views, dtype=dtype)
    if host is not None:
        return jnp.asarray(host)

    views = [geometry.pose_matrix(i) for i in range(int(n_views))]
    if any(isinstance(pose, jax.Array) for pose in views):  # traced or device poses
        return jnp.stack([jnp.asarray(pose, dtype=np.dtype(dtype)) for pose in views])
    # Host poses: stack on the host and transfer once, not one array per view.
    return jnp.asarray(np.asarray(views, dtype=np.float64).astype(dtype))


def host_view_poses(
    geometry: Geometry, n_views: int, *, dtype: DTypeLike = np.float32
) -> np.ndarray | None:
    """Materialize built-in physical poses without starting a device runtime.

    Return None for custom geometries, whose per-view or stack implementation
    may be traced or use device state.
    """
    from .cone import ConeGeometry, ConeSegments
    from .lamino import LaminographyGeometry
    from .parallel import ParallelGeometry

    if type(geometry) is ConeGeometry:
        thetas = np.asarray(geometry.angles[: int(n_views)], dtype=np.float64)
        return geometry.pose_matrices(angles=thetas).astype(dtype)

    if type(geometry) is ConeSegments:
        stacks = []
        for segment in geometry.segments:
            stack = host_view_poses(segment, len(segment.angles), dtype=np.float64)
            if stack is None:
                return None
            stacks.append(stack)
        return np.concatenate(stacks)[: int(n_views)].astype(dtype)

    # Subclasses may override pose_matrix (for example to add calibrated
    # shifts). Only specialize the exact built-in implementation.
    if type(geometry) is ParallelGeometry:
        # Round the pose once, not the encoder angles and radians along the way.
        thetas = np.asarray(geometry.angles[: int(n_views)], dtype=np.float64)
        phi = np.deg2rad(thetas)
        c, s = np.cos(phi), np.sin(phi)
        poses = np.zeros((int(n_views), 4, 4), dtype=np.float64)
        poses[:, 0, 0] = c
        poses[:, 0, 1] = -s
        poses[:, 1, 0] = s
        poses[:, 1, 1] = c
        poses[:, 2, 2] = 1.0
        poses[:, 3, 3] = 1.0
        # Convert on the host: a device-side cast would compile a separate program.
        return poses.astype(dtype)

    if type(geometry) is LaminographyGeometry:
        from .transforms import align_u_to_v

        angles = np.deg2rad(np.asarray(geometry.angles[: int(n_views)], dtype=np.float64))
        rotation = np.zeros((int(n_views), 3, 3), dtype=np.float64)
        rotation[:, 0, 0] = rotation[:, 1, 1] = np.cos(angles)
        rotation[:, 1, 0] = np.sin(angles)
        rotation[:, 0, 1] = -np.sin(angles)
        rotation[:, 2, 2] = 1.0
        alignment = align_u_to_v(np.array([0.0, 0.0, 1.0]), geometry.rotation_axis())
        poses = np.zeros((int(n_views), 4, 4), dtype=np.float64)
        poses[:, :3, :3] = alignment @ rotation
        poses[:, 3, 3] = 1.0
        return poses.astype(dtype)

    return None
