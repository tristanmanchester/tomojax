"""Rotation-axis geometry helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .base import Angles, Detector, Grid, PoseMatrix, RayPair, parallel_detector_rays
from .transforms import align_u_to_v, rot_axis_angle

if TYPE_CHECKING:
    from collections.abc import Sequence


def normalize_axis_unit(axis_unit: Sequence[float]) -> tuple[float, float, float]:
    """Return a validated unit axis vector in lab/world coordinates.

    Parameters
    ----------
    axis_unit : sequence of float
        Finite nonzero three-component lab-frame vector.

    Returns
    -------
    tuple of float
        Normalized rotation-axis direction.

    Raises
    ------
    ValueError
        If the vector has invalid shape, nonfinite values or negligible norm.
    """
    axis = np.asarray(axis_unit, dtype=np.float64)
    if axis.shape != (3,):
        raise ValueError(f"axis_unit must have shape (3,), got {axis.shape}")
    if not np.isfinite(axis).all():
        raise ValueError("axis_unit must contain finite values")
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        raise ValueError("axis_unit must be non-zero")
    x, y, z = (float(v) for v in axis / norm)
    return x, y, z


def axis_pose(axis: np.ndarray, angle_degrees: float) -> PoseMatrix:
    """World-from-object pose for a view around a fixed lab-frame axis."""
    ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = (
        align_u_to_v(ez, axis) @ rot_axis_angle(ez, float(np.deg2rad(angle_degrees)))[:3, :3]
    )
    return tuple(map(tuple, pose))


@dataclass
class RotationAxisGeometry:
    """Parallel-ray geometry with an arbitrary lab-frame rotation axis direction.

    The detector and beam model are unchanged from the standard parallel-ray model:
    rays remain fixed in the world frame along +y and detector coordinates live in
    the world x/z detector plane. Only the per-view object pose changes: view
    ``i`` rotates the object about the axis by ``angles[i]``, in degrees.

    Parameters
    ----------
    grid : Grid
        Reconstruction voxel grid.
    detector : Detector
        Detector dimensions, pitches and physical center.
    angles : sequence of float
        View rotation angles in degrees, in acquisition order.
    axis_unit : sequence of float
        Nonzero finite lab-frame rotation-axis vector, normalized on construction.
    detector_roll : float, optional
        Roll about the detector normal, in degrees; positive turns u towards v.

    Raises
    ------
    ValueError
        If the rotation-axis vector is not finite, nonzero and three-dimensional.
    """

    grid: Grid
    detector: Detector
    angles: Angles
    axis_unit: Sequence[float]
    detector_roll: float = 0.0

    def __post_init__(self) -> None:
        self.axis_unit = normalize_axis_unit(self.axis_unit)

    def rotation_axis(self) -> np.ndarray:
        """Return the lab-frame unit rotation axis.

        Returns
        -------
        numpy.ndarray
            Three-component unit rotation axis in lab coordinates.
        """
        return np.asarray(normalize_axis_unit(self.axis_unit), dtype=np.float64)

    def pose_matrix(self, i: int) -> PoseMatrix:
        """Return the world-from-object pose for one view.

        Degree conversion uses host precision for lists and saved FP32 arrays alike.

        Parameters
        ----------
        i : int
            Zero-based view index.

        Returns
        -------
        tuple of tuple of float
            Row-major 4 x 4 homogeneous world-from-object transform.

        Raises
        ------
        IndexError
            If the view index is outside the angle sequence.
        """
        return axis_pose(self.rotation_axis(), float(self.angles[i]))

    def rays_for_view(self, i: int) -> RayPair:
        """Return detector rays for one view.

        Parameters
        ----------
        i : int
            Zero-based view index.

        Returns
        -------
        tuple of callable
            Origin and unit-direction callbacks taking detector pixel indices (u, v).
        """
        del i
        return parallel_detector_rays(self.grid, self.detector, self.detector_roll)
