"""Convert scans to and from ASTRA Toolbox geometries.

ASTRA keeps the object fixed and moves a source and detector around it, view
by view (``cone_vec``: source, detector center and the detector's pixel
vectors ``u`` and ``v``). TomoJAX fixes the source and detector (a
:class:`~tomojax.geometry.ConeBeam`) and moves the object. The two describe
the same scans whenever the source and detector move together, as on a
turntable or a gantry: each ASTRA view becomes a rigid object pose.

Conversion fits a circular orbit to those poses (a ``ConeGeometry``) and
keeps what remains, the scan's departure from a perfect circle, as per-view
pose corrections. The ASTRA world frame is TomoJAX's object frame, and both libraries
store volumes as ``(z, y, x)`` arrays. The supplied
grid is preserved; mean source height is calibrated beam geometry and only
per-view departures from the fitted orbit are editable pose corrections.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal, TypedDict

import numpy as np

from tomojax._data.cone_vectors import geometry_from_vectors
from tomojax._typed_arrays import scalar_number
from tomojax.geometry import (
    Detector,
    Grid,
    grid_volume_origin,
)
from tomojax.geometry.api import view_frames

if TYPE_CHECKING:
    from tomojax.geometry import ScanGeometry


def cone_vectors(proj_geom: Mapping[str, object]) -> np.ndarray:
    """ASTRA ``cone`` or ``cone_vec`` geometry as ``(views, 12)`` vectors."""
    kind = str(proj_geom["type"])
    if kind == "cone_vec":
        return np.asarray(proj_geom["Vectors"], np.float64).reshape(-1, 12)
    if kind != "cone":
        raise ValueError(f"from_astra reads cone and cone_vec geometries, not {kind!r}")
    angles = np.asarray(proj_geom["ProjectionAngles"], np.float64)
    source, detector = (
        float(scalar_number(proj_geom["DistanceOriginSource"])),
        float(scalar_number(proj_geom["DistanceOriginDetector"])),
    )
    du, dv = (
        float(scalar_number(proj_geom["DetectorSpacingX"])),
        float(scalar_number(proj_geom["DetectorSpacingY"])),
    )
    s, c, zero = np.sin(angles), np.cos(angles), np.zeros_like(angles)
    return np.stack(
        [
            s * source, -c * source, zero,
            -s * detector, c * detector, zero,
            c * du, s * du, zero,
            zero, zero, np.full_like(angles, dv),
        ],
        axis=1,
    )  # fmt: skip


def grid_from_astra(vol_geom: Mapping[str, object]) -> Grid:
    """Read ASTRA window edges, which default to half the axis count either side of zero."""
    nx, ny, nz = (
        int(scalar_number(vol_geom[k])) for k in ("GridColCount", "GridRowCount", "GridSliceCount")
    )
    window = vol_geom.get("option", vol_geom)
    if not isinstance(window, Mapping):
        raise TypeError("ASTRA option must be a mapping")
    half = np.array([nx, ny, nz]) / 2
    low = np.array(
        [float(window.get(f"WindowMin{a}", -h)) for a, h in zip("XYZ", half, strict=True)]
    )
    high = np.array(
        [float(window.get(f"WindowMax{a}", h)) for a, h in zip("XYZ", half, strict=True)]
    )
    vx, vy, vz = ((high - low) / np.array([nx, ny, nz])).tolist()
    cx, cy, cz = ((high + low) / 2).tolist()
    return Grid(nx, ny, nz, vx, vy, vz, vol_center=(cx, cy, cz))


def from_astra(
    projections: np.ndarray, proj_geom: Mapping[str, object], vol_geom: Mapping[str, object]
) -> tuple[np.ndarray, ScanGeometry]:
    """Projections ``(view, v, u)`` and each segment's circle and per-view poses.

    ``projections`` are in ASTRA's ``(rows, views, columns)`` layout. Views keep
    their order; a new segment starts wherever the source-detector arrangement
    changes.
    """
    vectors = cone_vectors(proj_geom)
    rows, cols = (
        int(scalar_number(proj_geom["DetectorRowCount"])),
        int(scalar_number(proj_geom["DetectorColCount"])),
    )
    data = np.asarray(projections, np.float32)
    if data.shape != (rows, len(vectors), cols):
        raise ValueError(
            f"projections have shape {data.shape}; the geometry needs (rows, views, columns) "
            f"= {(rows, len(vectors), cols)}"
        )
    geometry, reverse = geometry_from_vectors(vectors, (rows, cols), grid_from_astra(vol_geom))
    data = data.transpose(1, 0, 2)
    return (data[:, :, ::-1] if reverse else data), geometry


class AstraProjection(TypedDict):
    """ASTRA cone vectors in detector storage order."""

    type: Literal["cone_vec"]
    DetectorRowCount: int
    DetectorColCount: int
    Vectors: np.ndarray


class AstraVolume(TypedDict):
    """ASTRA voxel counts and physical window edges."""

    GridColCount: int
    GridRowCount: int
    GridSliceCount: int
    option: dict[str, float]


def to_astra(
    projections: np.ndarray, geometry: ScanGeometry, grid: Grid, detector: Detector
) -> tuple[np.ndarray, AstraProjection, AstraVolume]:
    """ASTRA ``(rows, views, columns)`` projections, ``cone_vec`` geometry and volume."""
    proj_geom: AstraProjection = {
        "type": "cone_vec",
        "DetectorRowCount": int(detector.nv),
        "DetectorColCount": int(detector.nu),
        "Vectors": view_frames(geometry),
    }
    origin = np.asarray(grid_volume_origin(grid), np.float64)
    spacing = np.array([grid.vx, grid.vy, grid.vz])
    low = origin - spacing / 2
    high = low + spacing * np.array([grid.nx, grid.ny, grid.nz])
    window = {f"WindowMin{a}": float(lo) for a, lo in zip("XYZ", low, strict=True)}
    window |= {f"WindowMax{a}": float(hi) for a, hi in zip("XYZ", high, strict=True)}
    vol_geom: AstraVolume = {
        "GridColCount": int(grid.nx),
        "GridRowCount": int(grid.ny),
        "GridSliceCount": int(grid.nz),
        "option": window,
    }
    data = np.ascontiguousarray(np.transpose(np.asarray(projections, np.float32), (1, 0, 2)))
    return data, proj_geom, vol_geom


__all__ = ["cone_vectors", "from_astra", "grid_from_astra", "to_astra"]
