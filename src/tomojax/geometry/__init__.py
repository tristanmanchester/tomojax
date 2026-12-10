"""Scan geometry: grids, detectors, beams, and pose-stacking helpers.

The geometry classes, ``beam_of``, and ``grid_volume_origin`` import without
JAX; ``stack_view_poses`` loads JAX on first use. Expert helpers for
calibration state, axis poses, and detector grids live in
``tomojax.geometry.api``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tomojax.core.geometry import (
    ConeBeam,
    ConeGeometry,
    ConeSegments,
    Detector,
    Geometry,
    Grid,
    LaminographyGeometry,
    ParallelGeometry,
    RotationAxisGeometry,
    ScanGeometry,
    beam_of,
    grid_volume_origin,
)

if TYPE_CHECKING:
    from tomojax.core.geometry.views import stack_view_poses


def __getattr__(name: str) -> object:
    if name != "stack_view_poses":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from tomojax.core.geometry.views import stack_view_poses

    globals()[name] = stack_view_poses
    return stack_view_poses


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "ConeBeam",
    "ConeGeometry",
    "ConeSegments",
    "Detector",
    "Geometry",
    "Grid",
    "LaminographyGeometry",
    "ParallelGeometry",
    "RotationAxisGeometry",
    "ScanGeometry",
    "beam_of",
    "grid_volume_origin",
    "stack_view_poses",
]
