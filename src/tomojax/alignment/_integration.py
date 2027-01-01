"""Joint solver and ray geometry used by the public scan workflow."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from tomojax.alignment._geometry.center_focus import angular_focus
from tomojax.alignment._geometry.center_registration import paired_center
from tomojax.alignment._geometry.detector_center import CenterSelection, opposite_samples
from tomojax.alignment._geometry.fit_support import FitSupport, measure_support, survey_orbit
from tomojax.alignment._joint._background import sample_workspace
from tomojax.alignment._joint._disturbance import disturbed_report
from tomojax.alignment._joint._fit import FitSchedule, fit_poses, fit_schedule
from tomojax.alignment._joint._parameters import parse_fit
from tomojax.alignment._joint._report import AlignmentReport
from tomojax.core.geometry.cone import cone_parts, segments_of
from tomojax.core.projections import ProjectionSource
from tomojax.geometry import ParallelGeometry

if TYPE_CHECKING:
    import jax

    from tomojax.alignment._joint import _fit
    from tomojax.geometry import ScanGeometry

    FitRecord = _fit.FitRecord


def acquisition_segments(
    geometry: ScanGeometry, positions: np.ndarray | None, *, separate_orbits: bool = True
) -> np.ndarray:
    """Label acquisition clock resets, optionally including explicit cone orbit breaks."""
    starts = np.zeros(len(geometry.angles), bool)
    if positions is not None:
        starts[1:] = np.diff(positions) <= 0
    if separate_orbits and (parts := segments_of(geometry)):
        starts[np.cumsum(parts.trajectory_lengths)[:-1]] = True
    return np.cumsum(starts)


def trajectory_positions(positions: np.ndarray | None, segments: np.ndarray) -> np.ndarray | None:
    """Keep acquisition-time gaps and restart the clock at each trajectory boundary."""
    if segments[0] == segments[-1]:
        return positions
    at = np.arange(len(segments)) if positions is None else positions
    _, starts, groups = np.unique(segments, return_index=True, return_inverse=True)
    return at - at[starts][groups]


def initial_center_change(
    geometry: ScanGeometry,
    projections: np.ndarray | jax.Array | ProjectionSource,
    positions: np.ndarray | None,
) -> float:
    """Measure the starting correction in native pixels using opposing ray constraints."""
    if type(geometry) is not ParallelGeometry or geometry.detector_roll:
        return 0.0
    focus = angular_focus(geometry)
    selection = opposite_samples(geometry, focus=focus)
    if focus is not None:
        center, _ = selection.focused(projections, positions)
    else:
        center = paired_center(selection, projections, positions)
    return center - geometry.detector.center[0] / geometry.detector.du


def cone_frames(geometry: ScanGeometry) -> np.ndarray | None:
    """Lab detector center, u, v and source for each view; None for parallel rays."""
    parts = cone_parts(geometry)
    if parts is None:
        return None
    views = len(geometry.angles)
    return np.concatenate(
        [
            np.broadcast_to(
                np.stack((*beam.detector_frame(detector), beam.source())),
                (views if count is None else count, 4, 3),
            )
            for count, beam, detector in parts
        ]
    )


__all__ = [
    "AlignmentReport",
    "CenterSelection",
    "FitSchedule",
    "FitSupport",
    "acquisition_segments",
    "angular_focus",
    "cone_frames",
    "disturbed_report",
    "fit_poses",
    "fit_schedule",
    "initial_center_change",
    "measure_support",
    "opposite_samples",
    "parse_fit",
    "sample_workspace",
    "survey_orbit",
    "trajectory_positions",
]
