"""Projection-domain detector-center estimates."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import chi2

from tomojax import errors, progress
from tomojax.core.validation import validate_projection_stack, view_indices
from tomojax.geometry import ParallelGeometry

from .center_statistics import PairStatistics, filter_columns, refine_pair

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import jax
    from numpy.typing import NDArray

    from tomojax._typed_arrays import ProjectionSamples
    from tomojax.geometry import Geometry

    from .center_focus import AngularFocus


def _opposite_pairs(angles: np.ndarray, width: int, max_gap: float) -> list[tuple[int, int, float]]:
    """At most sixteen uniformly distributed near-opposite view pairs."""
    angles = np.mod(np.asarray(angles, np.float64), 360)
    if len(angles) < 2:
        return []
    order = np.argsort(angles, kind="stable")
    targets = (angles + 180) % 360
    right = np.searchsorted(angles[order], targets)
    candidates = np.column_stack((order[(right - 1) % len(order)], order[right % len(order)]))
    distances = np.abs((angles[candidates] - targets[:, None] + 180) % 360 - 180)
    which = np.argmin(distances, axis=1)
    pairs: dict[tuple[int, int], float] = {}
    for i, (j, error) in enumerate(
        zip(
            candidates[np.arange(len(angles)), which],
            distances[np.arange(len(angles)), which],
            strict=True,
        )
    ):
        if i != j and error <= max_gap:
            pair = (i, int(j)) if angles[i] <= angles[j] else (int(j), i)
            pairs[pair] = float(error)
    if not pairs:
        return []
    # Small encoder variations must not concentrate all evidence in one sector.
    # Admit pairs within half a detector-edge pixel of the best angular match:
    # radius (width / 2) times the extra angle is at most half a pixel.
    # Local angular resampling below removes the remaining mismatch.
    best = min(pairs.values())
    tolerance = np.rad2deg(1.0 / width)
    ordered = sorted(
        (p for p, error in pairs.items() if error <= best + tolerance),
        key=lambda p: (angles[p[0]], angles[p[1]]),
    )
    # Spread the evidence in angle, not in acquisition density.
    directions = np.asarray([angles[p[0]] for p in ordered])
    targets = np.linspace(directions[0], directions[-1], min(16, len(ordered)))
    right = np.clip(np.searchsorted(directions, targets), 0, len(ordered) - 1)
    left = np.maximum(right - 1, 0)
    picks = np.unique(
        np.where(targets - directions[left] <= directions[right] - targets, left, right)
    )
    return [(*ordered[i], pairs[ordered[i]]) for i in picks]


def _angular_sample(
    angles: np.ndarray, index: int, shift: float, max_gap: float
) -> list[tuple[int, float]]:
    """Locally interpolate/extrapolate one view to an exactly opposing direction."""
    if abs(shift) < 1e-4:
        return [(index, 1.0)]
    delta = (angles - angles[index] + 180) % 360 - 180
    local = np.flatnonzero((np.abs(delta) > 1e-4) & (np.abs(delta) <= max_gap))
    if not len(local):
        return []
    directed = local[delta[local] * shift > 0]
    candidates = directed if len(directed) else local
    neighbor = int(candidates[np.argmin(np.abs(delta[candidates]))])
    weight = float(shift / delta[neighbor])
    return [(index, 1 - weight), (neighbor, weight)]


def _sample_pairs(
    angles: np.ndarray,
    width: int,
    max_gap: float,
) -> list[tuple[list[tuple[int, float]], list[tuple[int, float]], float]]:
    pairs: list[tuple[list[tuple[int, float]], list[tuple[int, float]], float]] = []
    for i, j, error in _opposite_pairs(angles, width, max_gap):
        # Share the interpolation distance between both ends instead of treating
        # a nearly opposite pair as exact (which confounds angle and center).
        delta = float((angles[j] - angles[i]) % 360 - 180)
        first = _angular_sample(angles, i, delta / 2, max_gap)
        second = _angular_sample(angles, j, -delta / 2, max_gap)
        if first and second:
            pairs.append((first, second, error))
    return pairs


def _correlation_modes(spectrum: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Find the global subpixel peak, not just the largest integer-lag sample."""
    # Narrow competing peaks can exchange their sampled heights as the detector
    # moves by a fraction of a pixel. Interpolate the *whole* correlation before
    # choosing its mode. Refining only the winning integer sample cannot fix it.
    upsample = 8
    size = 2 * (len(spectrum) - 1)
    spectrum = spectrum.copy()
    # The original Nyquist coefficient splits into positive/negative frequencies
    # when zero-padding a real spectrum; irfft supplies the negative half.
    spectrum[-1] *= 0.5
    correlation = np.fft.irfft(spectrum, n=size * upsample)
    extent = (width - 1) * upsample
    correlation = np.r_[correlation[-extent:], correlation[: extent + 1]]
    peaks, _ = find_peaks(correlation)
    if not len(peaks):
        return np.empty(0), np.empty(0)
    peaks = peaks[np.argsort(correlation[peaks])[::-1]]
    left, middle, right = correlation[peaks - 1], correlation[peaks], correlation[peaks + 1]
    curvature = left - 2 * middle + right
    valid = np.flatnonzero(curvature < 0)[:4]
    peaks, left, middle, right, curvature = (
        value[valid] for value in (peaks, left, middle, right, curvature)
    )
    if not len(peaks):
        return np.empty(0), np.empty(0)
    lags = (peaks - extent + 0.5 * (left - right) / curvature) / upsample
    return lags, middle / middle[0]


def _paired_measurement(
    first: np.ndarray, second: np.ndarray, angle_error: float
) -> tuple[PairStatistics, np.ndarray, np.ndarray] | None:
    """Correlate corresponding rows, not their averages (phase contrast can cancel)."""
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        return None
    if np.ptp(first, axis=-1).max() == 0 or np.ptp(second, axis=-1).max() == 0:
        return None
    nu = first.shape[-1]
    # Angular mismatch moves features by up to radius * delta-angle. Marginalize
    # that unresolved bandwidth rather than trying to correlate fine texture.
    # A one-pixel derivative bandwidth suppresses near-Nyquist noise before
    # interpolation. A half-pixel derivative gives that noise nearly the same
    # weight as resolved edges, making the subpixel mode unstable.
    sigma = max(1.0, nu * np.deg2rad(angle_error) / 4)
    # Derivatives remove row backgrounds without introducing the padded-edge
    # bias of subtracting a finite detector mean before linear correlation.
    a = filter_columns(first, sigma, order=1)
    b = filter_columns(second[:, ::-1], sigma, order=1)
    size = 1 << (2 * nu - 2).bit_length()
    spectrum = (np.fft.rfft(a, n=size) * np.conj(np.fft.rfft(b, n=size))).sum(axis=0)
    lags, heights = _correlation_modes(spectrum, nu)
    if not len(lags):
        return None
    return refine_pair(a, b, lag=float(lags[0]), bandwidth=sigma), -0.5 * lags[1:], heights[1:]


def _paired_offset(first: np.ndarray, second: np.ndarray, angle_error: float) -> float | None:
    result = _paired_measurement(first, second, angle_error)
    return None if result is None else result[0].offset_px


@dataclass(frozen=True)
class CenterPair:
    """Opposing-view constraint, in native detector pixels.

    ``first`` and ``second`` are ``(view index, angular interpolation weight)``
    tuples. A small-motion linearization constrains the sum of opposing
    shifts, not separate poses. Angular resampling blends images: with large
    or discontinuous motion its correlation location is not an exact weighted
    average of the contributing shifts. ``local_sigma_px`` and
    ``local_interval90_px`` describe only the selected matching mode.
    Alternatives and their correlation heights expose competing modes;
    global coverage is uncalibrated, not included in the local interval.

    Parameters
    ----------
    first, second : tuple of (int, float)
        View indices and angular interpolation weights at each end.
    angular_mismatch_deg : float
        Angular departure of the nearest acquired pair from exact opposition.
    offset_px : float
        Detector-center placement inferred from this pair, in detector pixels.
    local_sigma_px : float
        Local matching scale; infinity denotes no local information.
        Global coverage is uncalibrated.
    local_interval90_px : tuple of float
        Nominal local 90% interval, not a calibrated global center interval.
    alternatives_px : tuple of float
        Other correlation-peak locations, in detector-center pixels.
    relative_peak_heights : tuple of float
        Correlation heights of alternatives relative to the selected peak.
    """

    first: tuple[tuple[int, float], ...]
    second: tuple[tuple[int, float], ...]
    angular_mismatch_deg: float
    offset_px: float
    local_sigma_px: float
    local_interval90_px: tuple[float, float]
    alternatives_px: tuple[float, ...]
    relative_peak_heights: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        """Return JSON-native constraints, with null for unbounded uncertainty.

        Returns
        -------
        dict
            Pair constraints, conditional uncertainty and alternative modes.
        """
        return {
            "first": [list(item) for item in self.first],
            "second": [list(item) for item in self.second],
            "angular_mismatch_deg": self.angular_mismatch_deg,
            "offset_px": self.offset_px,
            "local_matching_sigma_px": (
                self.local_sigma_px if np.isfinite(self.local_sigma_px) else None
            ),
            "local_matching_interval90_px": (
                list(self.local_interval90_px)
                if np.isfinite(self.local_interval90_px).all()
                else None
            ),
            "alternatives_px": list(self.alternatives_px),
            "relative_peak_heights": list(self.relative_peak_heights),
        }


@dataclass(frozen=True)
class CenterEstimate:
    """Center geometry and the opposing-view evidence behind it.

    The reported center is the median pair location, fixing the median
    opposing-pair mean shift to zero, not the mean motion over all views.
    Changing the sampled pairs can change that gauge when the sample moves.
    ``pair_scatter_px`` describes
    disagreement, not the standard error of that median. ``consistency_pvalue``
    is a conditional inverse-variance heterogeneity diagnostic; correlated
    pairs and ambiguous matches invalidate its chi-square reference. Apparent
    row slope is in horizontal pixels per detector row, not a calibrated 3D
    rotation-axis tilt. Arbitrary sample motion aliases the physical center:
    no absolute-center confidence interval is identifiable without a motion
    assumption. Pair intervals are local matching diagnostics; global coverage
    is explicitly uncalibrated even when the pairs do not disagree.

    Parameters
    ----------
    geometry : ParallelGeometry
        Geometry with the effective median pair center in physical detector units.
    pairs : tuple of CenterPair
        Opposing-view constraints and their conditional uncertainties.
    row_positions_px : tuple of float
        Mean original detector-row index of each sampled row band.
    row_offsets_px : tuple of tuple
        Pair-by-row-band center locations, or None for unusable bands.
    row_slope_px_per_row : float or None
        Median pair slope, or None when fewer than two row bands are usable.
    pair_scatter_px : float
        Sample standard deviation of pair center locations, not their mean error.
    consistency_pvalue : float or None
        Conditional chi-square diagnostic, or None without two informative pairs.
    calibration_views : tuple of int or None, optional
        Eligible original view indices; None means all acquisition views. Pair
        contributors are a subset, and retain original acquisition indices.
    """

    geometry: ParallelGeometry
    pairs: tuple[CenterPair, ...]
    row_positions_px: tuple[float, ...]
    row_offsets_px: tuple[tuple[float | None, ...], ...]
    row_slope_px_per_row: float | None
    pair_scatter_px: float
    consistency_pvalue: float | None
    calibration_views: tuple[int, ...] | None = None

    def to_dict(self) -> dict[str, object]:
        """Return the estimate and diagnostics without serializing the geometry.

        Returns
        -------
        dict
            JSON-native pair constraints, row trend and consistency diagnostics.
            ``pair_mean_shift_constraints_px`` gives the reported center minus
            each pair offset, in the same order as ``pairs``. In the linearized
            rigid-match model, a pair offset is the physical center minus half
            the sum of its two weighted detector-u sample shifts. The weights
            and view indices are stored in each pair's ``first`` and ``second``.
            These constraints share the same fitted center and are correlated;
            they are not per-view poses or independently calibrated intervals.
            Common center/shift changes and the null space of the weighted
            pair averages remain unresolved. Large or discontinuous motion,
            wrong matching modes and model mismatch invalidate the linearization.
        """
        center_px = self.geometry.detector.center[0] / self.geometry.detector.du
        return {
            "offset_px": center_px,
            "calibration_views": (
                None if self.calibration_views is None else list(self.calibration_views)
            ),
            "physical_center_status": "unresolved_without_motion_assumption",
            "center_motion_gauge": "median_pair_mean_shift_zero",
            "pair_mean_shift_constraints_px": [center_px - p.offset_px for p in self.pairs],
            "pairs": [pair.to_dict() for pair in self.pairs],
            "row_positions_px": list(self.row_positions_px),
            "row_offsets_px": [list(row) for row in self.row_offsets_px],
            "row_slope_px_per_row": self.row_slope_px_per_row,
            "pair_scatter_px": self.pair_scatter_px,
            "consistency_pvalue": self.consistency_pvalue,
            "uncertainty_scope": "conditional rigid pair match; physical center aliases motion",
            "global_coverage_calibrated": False,
            "uncertainty_status": "local_matching_only",
            "uncertainty_reason": (
                "Local matching uncertainty is not a calibrated center interval; "
                "wrong matching modes and sample motion are excluded."
            ),
        }


def _center_summary(
    geometry: ParallelGeometry,
    pairs: list[CenterPair],
    row_positions: np.ndarray,
    row_offsets: list[tuple[float | None, ...]],
) -> CenterEstimate:
    offsets = np.asarray([p.offset_px for p in pairs])
    sigma = np.asarray([p.local_sigma_px for p in pairs])
    good = np.isfinite(sigma) & (sigma > 0)
    pvalue = None
    if np.count_nonzero(good) > 1:
        weights = 1 / sigma[good] ** 2
        mean = np.sum(weights * offsets[good]) / weights.sum()
        statistic = float(np.sum(weights * (offsets[good] - mean) ** 2))
        pvalue = float(chi2.sf(statistic, np.count_nonzero(good) - 1))
    slopes = []
    for values in row_offsets:
        y = np.asarray(values, dtype=float)
        valid = np.isfinite(y)
        if np.count_nonzero(valid) > 1:
            x = row_positions[valid] - np.mean(row_positions[valid])
            slopes.append(float(np.sum(x * y[valid]) / np.sum(x**2)))
    detector = replace(
        geometry.detector,
        center=(float(np.median(offsets)) * geometry.detector.du, geometry.detector.center[1]),
    )
    return CenterEstimate(
        replace(geometry, detector=detector),
        tuple(pairs),
        tuple(float(r) for r in row_positions),
        tuple(row_offsets),
        float(np.median(slopes)) if slopes else None,
        float(np.std(offsets, ddof=1)) if len(offsets) > 1 else 0.0,
        pvalue,
    )


type AngularSample = tuple[list[tuple[int, float]], list[tuple[int, float]], float]


@dataclass(frozen=True)
class CenterSelection:
    """Eligible opposing view pairs with their interpolation weights in source order."""

    geometry: ParallelGeometry
    views: tuple[int, ...] | None
    samples: tuple[AngularSample, ...]
    focus: AngularFocus | None = None

    @property
    def method(self) -> str:
        return "direct" if self.focus is not None else "opposite-views"

    @cached_property
    def registration_rows(self) -> NDArray[np.intp]:
        """Native detector rows shared by opposing-ray registration and its diagnostics."""
        height = self.geometry.detector.nv
        return np.linspace(0, height - 1, min(64, height)).round().astype(np.intp)

    @cached_property
    def turn_pairs(self) -> int:
        """Number of angular pairs sampled on a complete turn for the direct fit."""
        from tomojax.geometry.coverage import full_rotation

        angles = np.asarray(self.geometry.angles, np.float64)
        if self.focus is None or not full_rotation(angles):
            return 0
        return min(self.geometry.detector.nu, np.unique(angles % 360).size // 2)

    @property
    def focus_description(self) -> str:
        """Describe the direct measurement for a dry run."""
        assert self.focus is not None
        if self.turn_pairs:
            return f"Match {self.turn_pairs} opposing angular pairs on their shared detector strip."
        return (
            f"Estimate Fourier slice focus from {len(self.focus.views)} views "
            f"at binning {self.focus.binning}."
        )

    def focused(
        self, projections: np.ndarray | jax.Array | ProjectionSamples, positions: np.ndarray | None
    ) -> tuple[float, dict[str, object]]:
        """Score angular focus and native opposing rays over the full detector width."""
        from .center_registration import paired_center
        from .center_turn import turn_center

        assert self.focus is not None
        if self.turn_pairs:
            matched = turn_center(projections, np.asarray(self.geometry.angles), self.turn_pairs)
            if matched is not None:
                return matched
        focus = self.focus.scores(projections, positions)
        value = paired_center(self, projections, positions, focus=focus)
        return value, {
            "estimator": "sinogram-focus",
            "focus_px": focus[0].item(int(np.argmax(focus[1]))),
            "binning": self.focus.binning,
            "views": len(self.focus.views),
            "pairs": len(self.samples),
        }

    def images(
        self, projections: np.ndarray | jax.Array | ProjectionSamples, rows: np.ndarray
    ) -> Iterator[tuple[AngularSample, np.ndarray, np.ndarray]]:
        if not self.samples:
            return
        views = np.unique([i for first, second, _ in self.samples for i, _ in first + second])
        data = np.asarray(projections[views[:, None], rows[None, :], :], np.float64)
        for sample in self.samples:
            progress.check_canceled()
            first, second, _ = sample
            a = np.asarray(sum(w * data[np.searchsorted(views, i)] for i, w in first))
            b = np.asarray(sum(w * data[np.searchsorted(views, i)] for i, w in second))
            yield sample, a, b

    def measure(self, projections: np.ndarray | jax.Array | ProjectionSamples) -> CenterEstimate:
        """Measure the sampled opposing pairs of the resolved selection."""
        geometry, samples = self.geometry, self.samples
        detector = geometry.detector
        _ = validate_projection_stack(
            projections, detector, geometry=geometry, context="opposite-views"
        )
        with progress.task("opposite-views", "opposite view pairs", len(samples), "pairs"):
            progress.placed(("cpu:0",))
            rows = self.registration_rows
            groups = np.array_split(np.arange(len(rows)), min(8, len(rows)))
            row_positions = np.asarray([np.mean(rows[group]) for group in groups])
            pairs, row_offsets = [], []
            for (first, second, error), a, b in self.images(projections, rows):
                result = _paired_measurement(a, b, error)
                if result is None:
                    progress.step("pairs")
                    continue
                stat, alternatives, heights = result
                pairs.append(
                    CenterPair(
                        tuple(first),
                        tuple(second),
                        error,
                        stat.offset_px,
                        stat.sigma_px,
                        stat.interval90_px,
                        tuple(float(x) for x in alternatives),
                        tuple(float(x) for x in heights),
                    )
                )
                row_offsets.append(
                    tuple(_paired_offset(a[group], b[group], error) for group in groups)
                )
                progress.step("pairs")
            if not pairs:
                raise ValueError(
                    'method="opposite-views" needs finite, nonconstant opposite projections. '
                    "Near-opposite pairs need angular neighbors within 2 degrees; "
                    "use finer angular sampling when subsampling views."
                )
            return replace(
                _center_summary(geometry, pairs, row_positions, row_offsets),
                calibration_views=self.views,
            )


def opposite_samples(
    geometry: object,
    views: slice | Sequence[int] | np.ndarray | None = None,
    *,
    focus: AngularFocus | None = None,
) -> CenterSelection:
    """Original view indices and interpolation weights for the estimator's work."""
    if type(geometry) is not ParallelGeometry:
        message = 'method="opposite-views" needs an unposed axial ParallelGeometry'
        raise errors.InvalidParameter("method", message)
    detector = geometry.detector
    angles = np.asarray(geometry.angles, np.float64)
    eligible = np.arange(len(angles)) if views is None else view_indices(views, len(angles))
    calibration_views = None if views is None else tuple(int(i) for i in eligible)
    # An endpoint-exclusive half turn leaves one angular interval at its seam.
    # Its measured spacing sets the extrapolation distance for native matching.
    max_gap = (
        2.0
        if focus is None
        else max(2.0, math.degrees(np.max(np.diff(focus.angles)).item()) + 1e-6)
    )
    samples = [
        (
            [(int(eligible[i]), w) for i, w in first],
            [(int(eligible[i]), w) for i, w in second],
            error,
        )
        for first, second, error in _sample_pairs(angles[eligible], detector.nu, max_gap)
    ]
    return CenterSelection(geometry, calibration_views, tuple(samples), focus)


def estimate_center_report(
    geometry: Geometry,
    projections: np.ndarray | jax.Array | ProjectionSamples,
    *,
    views: slice | Sequence[int] | np.ndarray | None = None,
) -> CenterEstimate:
    """Estimate an axial parallel center from opposing pairs and retain diagnostics.

    At most sixteen near-opposite pairs and 64 rows are sampled. Gradient
    correlations select matching modes; a symmetric fit on overlapping
    support estimates each location. Eight detector bands give conditional
    sandwich standard errors with leverage correction. Up to eight row bands
    measure the apparent row-center trend. No reconstruction is performed.
    This is the pair-only estimator used by ``method="opposite-views"``; for
    direct axial center calibration that handles large offsets, rings, and flat
    drift across a half turn or full turn, use ``tomojax.align(scan, fit="center")``.

    Parameters
    ----------
    geometry : Geometry
        Unposed axial parallel geometry, including angles in degrees.
    projections : array-like
        Corrected line integrals shaped (views, rows, columns).
    views : slice, sequence of int, numpy.ndarray or None, optional
        Eligible acquisition views: forward slice, increasing indices or boolean
        mask. None uses all views. Both pair anchors and angular interpolation
        contributors come only from this subset. The returned geometry and pair
        indices stay in the original acquisition coordinates; no full-stack copy
        is made. Exclude validation views from all earlier fitted corrections too.

    Returns
    -------
    CenterEstimate
        Geometry, weighted view-pair constraints, conditional 90% intervals,
        alternative correlation peaks, pair disagreement and row-center slope.
        Global coverage is uncalibrated: sample motion and wrong-mode selection
        are outside the local intervals, including for a single opposing pair.

    Raises
    ------
    ValueError
        If geometry is unsupported, usable opposing data are absent, or
        near-opposite pairs lack angular neighbors within two degrees.
        Exact opposing views do not require angular interpolation.
    """
    return opposite_samples(geometry, views).measure(projections)


def estimate_center(
    geometry: Geometry,
    projections: np.ndarray | jax.Array | ProjectionSamples,
    *,
    views: slice | Sequence[int] | np.ndarray | None = None,
) -> ParallelGeometry:
    """Estimate an axial parallel detector's effective u-center from opposing pairs.

    Opposing projections agree after detector-u reflection and a shift of twice
    the center offset. Gradient correlations of up to 64 corresponding rows are summed,
    retaining signed phase contrast rather than assuming positive absorption.
    At most sixteen near-opposite pairs (within two degrees), spread across the
    scan, and their angular neighbors are read. Pairs within half a detector-edge
    pixel of the best angular match are eligible. Linear angular resampling
    removes the mismatch. Nothing is reconstructed. Non-axial and posed
    geometries raise. The result is an absolute placement in physical units,
    not an increment to the input geometry. It fixes the median sampled-pair
    mean motion to zero; physical center and common sample motion cannot be
    separated from these observations alone. Use ``estimate_center_report``
    to retain the conditional constraints and unresolved-center status, or
    ``tomojax.align(scan, fit="center")`` for direct axial center
    calibration across a half turn or full turn.

    Parameters
    ----------
    geometry : Geometry
        Scan geometry with its view angles and physical detector placement.
    projections : array-like
        Projections with shape (views, nv, nu), in geometry view order.
    views : slice, sequence of int, numpy.ndarray or None, optional
        Eligible original acquisition views, as in ``estimate_center_report``.
        None uses all views; the returned geometry retains all views.

    Returns
    -------
    ParallelGeometry
        Geometry with the effective detector-u center in physical units,
        conditional on the median opposing-pair mean-shift-zero gauge.

    Raises
    ------
    ValueError
        If the scan is non-axial, posed, lacks usable near-opposite projections,
        or has incompatible data.
    """
    return estimate_center_report(geometry, projections, views=views).geometry


__all__ = [
    "CenterEstimate",
    "CenterPair",
    "estimate_center",
    "estimate_center_report",
]
