"""What a fit did, stated as facts, and the views a user should look at.

There is no reliable cheap signal that an alignment helped, so the report makes
no verdict: it records how each level ended, the size of the corrections split
into smooth and view-to-view parts, the fitted offsets, and two kinds of view
that stand out. A pose flag marks a view whose correction leaves both
neighbors' in the same direction (an isolated jump, not a slip, which is a
step); a photometric flag marks a view the fitted image explains unusually
badly (a broken frame, diffraction), which need not move its pose at all.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import numpy as np
from scipy.spatial.transform import Rotation

from tomojax.core.robust import MAD_TO_SD

from ._pose import ViewOrder

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike

    from ._parameters import CalibrationCorrections
    from ._refine import RefinementRecord
    from ._solver import LevelSummary

    class _RefinementStatus(TypedDict, total=False):
        status: str


class AlignmentReport(TypedDict):
    """Measured calibration, pose errors and per-view advisories."""

    levels: list[dict[str, str | int]]
    refinement: str | None
    calibration: CalibrationCorrections
    poses: dict[str, dict[str, str | float]]
    offsets: dict[str, list[float]]
    isolated_views: list[int]
    unusual_views: list[int]
    advisories: list[str]


# An isolated view leaves both neighbors by this many robust standard deviations
# of the scan's view-to-view change.
_OUTLIER_SIGMAS = 5.0
# An unusual view's residual RMS is at least this multiple of its neighbors'.
_UNUSUAL_RMS_FACTOR = 3.0


# An isolated view must also stand out by this much, in working pixels.
_ISOLATED_MIN_WORKING_PX = 0.1
# A rotation axis within this angle of perpendicular to the beam is axial.
_AXIAL_TILT_DEG = 5.0
_NAMES = ("alpha", "beta", "phi", "x", "z", "y")
# Measured in docs/measurements.md ("Per-view pose recovery"); stated where it applies.
_AXIAL_ROTATIONS = (
    "per-view rotations were fitted with the rotation axis perpendicular to the beam, where "
    "they are weakly determined and can end worse than fit='translations'. Compare with "
    "fit='translations' before relying on them."
)


def axial(nominal: ArrayLike, beam: ArrayLike) -> bool:
    """Whether the scan's rotation axis is perpendicular to the beam, within ``_AXIAL_TILT_DEG``."""
    rotations = np.asarray(nominal, np.float64)[:, :3, :3]
    turns = Rotation.from_matrix(rotations @ rotations[0].T).as_rotvec()
    sizes = np.linalg.norm(turns, axis=1)
    if sizes.max() <= 0:
        return False
    axis = turns[np.argmax(sizes)] / sizes.max()
    beam = np.asarray(beam, np.float64) / np.linalg.norm(beam)
    return bool(abs(axis @ beam) < np.sin(np.deg2rad(_AXIAL_TILT_DEG)))


def isolated_views(steps: ArrayLike, order: ViewOrder | None = None) -> list[int]:
    """Views whose (views, k) value leaves both neighbors' in the same direction.

    The departure from each neighbor must exceed both ``_OUTLIER_SIGMAS``
    robust standard deviations of the view-to-view change and
    ``_ISOLATED_MIN_WORKING_PX``, in any one column. Neighbors are the
    adjacent views in acquisition order (``order``); a view at the edge of a
    gap is compared over it, with the limit widened as for that many steps,
    and a view next to a break between acquisitions is not judged.
    """
    steps = np.asarray(steps, np.float64)
    order = ViewOrder(len(steps)) if order is None else order
    if len(steps) < 3:
        return []
    scale = order.jump_scale[:, None]
    change = np.diff(steps, axis=0) * scale
    sd = np.zeros(steps.shape[1])
    if order.linked.any():
        linked = change[order.linked]
        sd = MAD_TO_SD * np.median(np.abs(linked - np.median(linked, axis=0)), axis=0)
    limit = np.maximum(_OUTLIER_SIGMAS * sd, _ISOLATED_MIN_WORKING_PX)
    before, after = steps[1:-1] - steps[:-2], steps[1:-1] - steps[2:]
    widen = np.sqrt(np.maximum(order.steps, 1.0))[:, None]
    same = np.sign(before) == np.sign(after)
    apart = (np.abs(before) > limit * widen[:-1]) & (np.abs(after) > limit * widen[1:])
    judged = (order.linked[:-1] & order.linked[1:])[:, None]
    return (np.flatnonzero(np.any(same & apart & judged, axis=1)) + 1).tolist()


def unusual_views(energy: ArrayLike, order: ViewOrder | None = None) -> list[int]:
    """Views whose residual RMS is ``_UNUSUAL_RMS_FACTOR`` times their neighbors'.

    A view's residual varies smoothly with angle, as the object presents more or
    less structure, so each view is compared with the median energy of the two
    views on either side within its acquisition (``order``; none across a break).
    On clean data the ratio stays below about two in RMS; broken frames and
    diffraction exceed it several times over.
    """
    energy = np.maximum(np.asarray(energy, np.float64), 1e-300)
    n = len(energy)
    order = ViewOrder(n) if order is None else order
    if n < 3:
        return []
    segment = np.zeros(n, int)
    for label, (start, stop) in enumerate(order.segments):
        segment[start:stop] = label
    padded = np.pad(energy, 2, constant_values=np.nan)
    labels = np.pad(segment, 2, constant_values=-1)
    around = np.stack([
        np.where(labels[k : k + n] == segment, padded[k : k + n], np.nan) for k in (0, 1, 3, 4)
    ])  # fmt: skip
    ratio = energy / np.nanmedian(around, axis=0)
    return np.flatnonzero(ratio >= _UNUSUAL_RMS_FACTOR**2).tolist()


def _split(
    columns: np.ndarray, spacing: int, order: ViewOrder | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The part of each column the prior's drift spline explains, and the rest."""
    order = ViewOrder(len(columns)) if order is None else order
    basis, tree = order.drift((spacing,), (True,))
    if tree is None:
        smooth = basis @ (basis.T @ columns)
        return smooth, columns - smooth
    rough = tree.residual(columns[:, None, :], np)[:, 0]
    return columns - rough, rough


def build(
    *,
    table: np.ndarray,
    local: tuple[int, ...],
    fit: Sequence[str],
    axial: bool,
    calibration: CalibrationCorrections,
    native: tuple[float, float],
    binning: int,
    levels: Sequence[LevelSummary],
    refinement: RefinementRecord | _RefinementStatus,
    offsets: np.ndarray,
    energy: np.ndarray,
    spacing: int,
    order: ViewOrder | None = None,
) -> AlignmentReport:
    """The report: per-level endings, correction sizes, offsets and flagged views.

    ``table`` is the (views, 6) correction table in physical units, ``local``
    its fitted per-view columns, ``native`` the detector pitch (du, dv) and
    ``binning`` the fine level's detector binning.
    """
    units = np.array([1.0, 1.0, 1.0, native[0], native[1], native[0]])
    scale = np.where(np.arange(6) < 3, 180 / np.pi, 1 / units)
    per_view = {}
    isolated = []
    if local:
        values = np.asarray(table, np.float64)[:, list(local)] * scale[list(local)]
        smooth, rough = _split(values, spacing, order)
        for k, column in enumerate(local):
            per_view[_NAMES[column]] = {
                "unit": "deg" if column < 3 else "native px",
                "rms": float(np.sqrt(np.mean(values[:, k] ** 2))),
                "max": float(np.max(np.abs(values[:, k]))),
                "smooth_rms": float(np.sqrt(np.mean(smooth[:, k] ** 2))),
                "view_to_view_rms": float(np.sqrt(np.mean(rough[:, k] ** 2))),
            }
        detector = [k for k, column in enumerate(local) if column in (3, 4)]
        if detector:
            isolated = isolated_views(values[:, detector] / binning, order)
    offsets = np.asarray(offsets, np.float64)
    return {
        "levels": [{"iterations": len(lv["steps"]), "ended": lv["status"]} for lv in levels],
        "refinement": refinement.get("status"),
        "calibration": calibration,
        "poses": per_view,
        "offsets": {
            "offset_range": [float(offsets[:, 0].min()), float(offsets[:, 0].max())],
            "ramp_range": [float(offsets[:, 1].min()), float(offsets[:, 1].max())],
        },
        "isolated_views": isolated,
        "unusual_views": unusual_views(energy, order),
        "advisories": [_AXIAL_ROTATIONS] if axial and "rotations" in fit else [],
    }
