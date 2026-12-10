"""Expert geometry helpers: calibration state, axis poses, and detector grids.

The geometry classes, ``beam_of``, ``grid_volume_origin``, and
``stack_view_poses`` are exported by :mod:`tomojax.geometry`; this module holds
what alignment, IO and the solvers build on.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tomojax.core.geometry.cone import is_cone_beam, view_frames
from tomojax.geometry._calibration import (
    CalibrationState,
    CalibrationVariable,
    build_calibrated_geometry_metadata_patch,
    validate_calibration_gauges,
)
from tomojax.geometry._serialization import nominal_axis_unit_from_inputs
from tomojax.geometry._state import GeometryState
from tomojax.geometry.detector_grid import (
    detector_grid_from_calibration,
    detector_grid_from_geometry_inputs,
)

if TYPE_CHECKING:
    from tomojax.geometry._axis_geometry import axis_pose_stack, axis_unit_from_rotations


def __getattr__(name: str) -> object:
    if name not in {"axis_pose_stack", "axis_unit_from_rotations"}:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from tomojax.geometry._axis_geometry import axis_pose_stack, axis_unit_from_rotations

    value = axis_pose_stack if name == "axis_pose_stack" else axis_unit_from_rotations
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "CalibrationState",
    "CalibrationVariable",
    "GeometryState",
    "axis_pose_stack",
    "axis_unit_from_rotations",
    "build_calibrated_geometry_metadata_patch",
    "detector_grid_from_calibration",
    "detector_grid_from_geometry_inputs",
    "is_cone_beam",
    "nominal_axis_unit_from_inputs",
    "validate_calibration_gauges",
    "view_frames",
]
