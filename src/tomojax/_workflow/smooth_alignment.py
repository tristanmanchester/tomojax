"""One joint alignment workflow for declared acquisition geometries."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
import math
from typing import TYPE_CHECKING

import numpy as np

from tomojax._parameters import method_fit
from tomojax._scan.model import Reconstruction, rebuild, record_of, shifted_center, with_grid
from tomojax._workflow.planning import require_geometry, resolve_grid
from tomojax.alignment._integration import (
    CenterSelection,
    acquisition_segments,
    angular_focus,
    disturbed_report,
    fit_poses,
    initial_center_change,
    measure_support,
    opposite_samples,
    sample_workspace,
    survey_orbit,
    trajectory_positions,
)
from tomojax.backends.api import is_oom_error
from tomojax.errors import InvalidParameter
from tomojax.geometry import stack_view_poses
from tomojax.progress import warn

if TYPE_CHECKING:
    from typing import Literal, Unpack

    import jax
    from typing_extensions import TypedDict

    from tomojax._parameters import AlignMethod, Fit, RegionName
    from tomojax._scan.model import Alignment, Scan
    from tomojax._workflow.field_of_view import Cylinder
    from tomojax._workflow.region import RegionEstimate
    from tomojax.alignment import AlignConfig
    from tomojax.alignment._integration import AlignmentReport, FitRecord, FitSchedule, FitSupport
    from tomojax.geometry import Grid, ScanGeometry

    class _AlignmentSettings(TypedDict, total=False, closed=True):
        motion: Literal["independent", "smooth"] | None
        iterations: int | None
        image_iterations: int | None
        tolerance: float | None
        interpolation: Literal["linear", "cubic"] | None
        resolution: int | None


def retained_views(scan: Scan, ranges: tuple[tuple[int, int], ...]) -> np.ndarray | None:
    """Input indices entering the fit, with a measured reference in each trajectory."""
    if not ranges:
        return None
    segments = acquisition_segments(scan.geometry, scan.view_positions)
    keep = np.ones(len(segments), bool)
    for start, stop in ranges:
        if stop > len(keep):
            raise InvalidParameter("exclude_views", f"expected 0 <= start < stop <= {len(keep)}")
        keep[start:stop] = False
    if keep.sum() < 2 or len(np.unique(segments[keep])) != len(np.unique(segments)):
        raise InvalidParameter("exclude_views", "keep at least two views and one per trajectory")
    return np.flatnonzero(keep)


def interpolate_updates(
    delta: np.ndarray,
    train_at: np.ndarray,
    test_at: np.ndarray,
    training_segments: np.ndarray,
    held_segments: np.ndarray,
) -> np.ndarray:
    """Interpolate fitted pose increments in acquisition time separately in each trajectory."""
    fitted = np.empty((len(held_segments), delta.shape[1]))
    for group in np.unique(held_segments):
        a, b = training_segments == group, held_segments == group
        for col in range(delta.shape[1]):
            fitted[b, col] = np.interp(test_at[b], train_at[a], delta[a, col])
    return fitted


def _survey_size(scan: Scan, views: int) -> tuple[int, int]:
    detector = scan.detector
    factor = min(detector.nu, detector.nv, max(1, math.ceil(max(detector.nu, detector.nv) / 384)))
    return min(views, 96), factor


def _survey(scan: Scan, poses: np.ndarray, roll: float, config: AlignConfig) -> FitSupport | None:
    """Read an angular sample, keeping only the survey resolution in host memory."""
    from tomojax._scan.model import binned_geometry
    from tomojax.core.array_ops import mean_detector_pixels
    from tomojax.progress import check_canceled

    count, factor = _survey_size(scan, len(poses))
    indices = np.arange(count) * len(poses) // count
    detector = scan.detector
    survey = binned_geometry(scan.geometry, factor).detector
    frames = np.empty((count, survey.nv, survey.nu), np.float32)
    for k, view in enumerate(indices):
        check_canceled()
        image = np.asarray(scan.projections[int(view)], dtype=np.float32)
        frames[k] = mean_detector_pixels(image[None], factor)[0]
    return measure_support(
        frames,
        poses[indices],
        survey,
        detector,
        scan.grid,
        roll,
        config.resolution,
        config.max_voxels,
    )


def _sample_geometry(
    geometry: ScanGeometry, indices: np.ndarray, factor: int, window: tuple[int, int]
) -> ScanGeometry:
    """Locate the sampled rays of an alignment level on its original detector."""
    from tomojax._data import views_of
    from tomojax._scan.model import binned_geometry, detector_window

    selected = views_of(geometry, indices)
    h, w = window
    crop = detector_window(slice(0, h), slice(0, w), geometry.detector)
    return binned_geometry(rebuild(selected, detector=crop), factor)


def _fit_kept(
    scan: Scan, plan: JointSelection, motion_at: np.ndarray | None, segments: np.ndarray
) -> tuple[jax.Array, Grid, np.ndarray | None, FitRecord, FitSupport | None]:
    """Solve on the retained views and the support chosen for those observations."""
    grid = plan.grid
    initial_center = (
        initial_center_change(scan.geometry, scan.projections, scan.view_positions)
        if "center" in plan.fit
        else 0.0
    )
    poses = np.asarray(stack_view_poses(scan.geometry, len(scan.angles)), np.float64)
    roll = float(getattr(scan.geometry, "detector_roll", 0.0))
    support = _survey(scan, poses, roll, plan.config) if plan.survey else None
    exterior_geometry = shifted_center(scan.geometry, initial_center * scan.detector.du)
    try:
        volume, working, fitted, record = fit_poses(
            scan.projections,
            poses,
            support.grid if support is not None else scan.grid,
            scan.detector,
            fit=plan.fit,
            sample_geometry=partial(_sample_geometry, exterior_geometry),
            initial_center=initial_center,
            keep_grid=grid is not None or support is not None,
            frames=plan.frames,
            detector_roll=roll,
            view_positions=motion_at,
            disturbance_positions=trajectory_positions(scan.view_positions, segments),
            schedule=plan.schedule if support is None else None,
            depth_reference=support.reference if support is not None else None,
            config=plan.config,
        )
    except Exception as exc:
        if grid is None or not is_oom_error(exc):
            raise
        raise MemoryError(
            f"tj.align ran out of device memory on the {grid.nx} x {grid.ny} x {grid.nz} grid it "
            "was given: an explicit grid= is used as given, at its full resolution. Omit grid= "
            "to let the fit bound its own working scale."
        ) from exc
    return volume, working, fitted, record, support


def align_poses(scan: Scan, plan: JointSelection) -> Reconstruction:
    """Jointly fit one image and the selected global and per-view parameters."""
    from tomojax._workflow.calibration import publish_calibration

    grid = plan.grid
    if grid is not None:
        scan = with_grid(scan, grid)
    original = scan
    segments = acquisition_segments(scan.geometry, scan.view_positions)
    kept = plan.kept if plan.kept is not None else np.arange(len(segments))
    motion_at = scan.view_positions
    if plan.kept is not None:
        # A gap can hide a clock reset when the next retained timestamp is larger.
        clocks = acquisition_segments(scan.geometry, motion_at, separate_orbits=False)
        scan = scan.selected(kept)
        motion_at = trajectory_positions(scan.view_positions, clocks[kept])
    volume, working, fitted, record, support = _fit_kept(scan, plan, motion_at, segments[kept])
    native = (scan.detector.du, scan.detector.dv)
    changes = record["calibration"]
    if plan.kept is not None:
        if fitted is not None:
            positions = original.view_positions
            at = np.arange(len(original.angles)) if positions is None else positions
            fitted = interpolate_updates(fitted, at[kept], at, segments[kept], segments)
        for name in ("isolated_views", "unusual_views"):
            record["report"][name] = kept[np.asarray(record["report"][name], dtype=int)].tolist()
    corrected, values = publish_calibration(original, fitted, changes, native_pixel_size=native)
    calibration = {name: {"value": values[name], "change": changes[name]} for name in changes}
    info = {**record, "method": "joint", "calibration": calibration}
    if support is not None and "translations" in plan.fit:
        reference = support.reference
        if len(reference.shears):
            record["report"]["advisories"].append(
                "Layer depth and a periodic detector shift can explain the same projections. "
                "The fit uses motion at other angular frequencies as its shift reference."
            )
        info["depth_reference"] = {
            "unresolved_shears": len(reference.shears),
            "motion_uncertainty_px": reference.motion_sd.tolist(),
            "axis_weights": reference.axis_weights.T.tolist(),
        }
    scores = np.full(len(segments), np.nan)
    scores[kept] = record["disturbance_score"]
    del info["disturbance_score"]
    disturbance = disturbed_report(scores, original.angles, segments)
    info["disturbed_views"] = disturbance
    if disturbance["ranges"] and disturbance["message"] is not None:
        warn(disturbance["message"], stacklevel=3)
    if plan.kept is not None:
        info["fit_views"] = kept.tolist()
    _warn_about_views(record["report"])
    source = record_of(corrected)
    source.geometry_metadata["alignment_info"] = info
    corrected = replace(corrected, source=source)
    return Reconstruction(
        volume, rebuild(corrected.geometry, grid=working), "joint", info, corrected
    )


def _warn_about_views(report: AlignmentReport) -> None:
    """Name the views a user should look at before trusting the corrections."""
    isolated, unusual = report["isolated_views"], report["unusual_views"]
    parts = [text.rstrip(".") for text in report["advisories"]]
    if isolated:
        parts.append(f"{len(isolated)} views jump away from both neighbors ({_first(isolated)})")
    if unusual:
        parts.append(f"{len(unusual)} views fit unusually badly ({_first(unusual)})")
    if not parts:
        return
    warn(
        f"tj.align: {'. '.join(parts)}. Review info['report'] and "
        "https://tomojax.dev/align-a-scan/#check-the-result",
        stacklevel=3,
    )


def _first(views: list[int], count: int = 5) -> str:
    shown = ", ".join(map(str, views[:count]))
    return f"views {shown}, ..." if len(views) > count else f"views {shown}"


@dataclass(frozen=True)
class JointSelection:
    """The parameters to fit, working support, calibrated ray frames and execution schedule."""

    fit: tuple[Fit, ...]
    grid: Grid | None
    config: AlignConfig
    cylinder: Cylinder | None
    info: dict[str, object]
    schedule: FitSchedule
    frames: np.ndarray | None
    kept: np.ndarray | None
    survey: bool

    def sampled_workspace(self, scan: Scan, available: int | None) -> tuple[int, int]:
        """Additional simultaneous storage for the exterior, neighbor or angular image samples."""
        from tomojax._data import views_of

        geometry = scan.geometry
        segments = acquisition_segments(geometry, scan.view_positions)
        at = trajectory_positions(scan.view_positions, segments)
        if self.kept is not None:
            geometry = views_of(geometry, self.kept)
            if at is not None:
                at = at[self.kept]
        return sample_workspace(
            self.schedule,
            geometry,
            partial(_sample_geometry, geometry),
            at,
            self.frames,
            survey=self.survey,
            local="translations" in self.fit or "rotations" in self.fit,
            available=available,
        )


def survey_memory(scan: Scan, views: int, config: AlignConfig) -> tuple[int, int]:
    """Bound the survey scratch and padded working-image cells before sampling any pixels."""
    d = scan.detector
    count, factor = _survey_size(scan, views)
    area = (d.nv // factor) * (d.nu // factor)
    # A native frame, sample and validity array, the FP32 difference and its
    # FP64 centered absolute values for the noise median, and patch spectra.
    host = 4 * d.nv * d.nu + 32 * count * area
    # Rounding each half-width up and adding the border costs at most six cells. The
    # z padding on either end rounds up to a multiple of the coarsest levels.
    area = min(config.max_voxels, (config.resolution + 6) ** 2)
    cells = (
        math.ceil((1 + 2 * config.margin) * config.max_voxels) + 2 * math.lcm(*config.levels) * area
    )
    return host, cells


def _survey_geometry(scan: Scan, kept: np.ndarray | None) -> bool:
    from tomojax.geometry import LaminographyGeometry, RotationAxisGeometry

    if not isinstance(
        getattr(scan.geometry, "base", scan.geometry), LaminographyGeometry | RotationAxisGeometry
    ):
        return False
    poses = np.asarray(stack_view_poses(scan.geometry, len(scan.angles)))
    return survey_orbit(poses if kept is None else poses[kept], scan.detector, scan.grid)


def resolve_alignment(
    scan: Scan,
    *,
    fit: Fit | tuple[Fit, ...] | None = None,
    method: AlignMethod | None = None,
    grid: Grid | None = None,
    region: RegionName | RegionEstimate | None = None,
    config: AlignConfig | None = None,
    shape: tuple[int, int, int] | None = None,
    **settings: Unpack[_AlignmentSettings],
) -> JointSelection | CenterSelection:
    """Resolve the method-specific work without sampling projections.

    A ``fit`` of None selects the method's own fit; an explicit fit the method
    cannot use is rejected.
    """
    from tomojax.alignment import AlignConfig
    from tomojax.alignment._integration import (
        cone_frames,
        fit_schedule,
        parse_fit,
    )

    require_geometry(scan, "alignment")
    supplied = {name: value for name, value in settings.items() if value is not None}
    if method not in (None, "joint", "direct", "opposite-views"):
        raise InvalidParameter("method", "expected joint, direct or opposite-views")
    names = parse_fit(method_fit(method, fit))
    if method in ("direct", "opposite-views") and names != ("center",):
        raise InvalidParameter("fit", f'method="{method}" fits fit="center" alone')
    if method != "joint" and names == ("center",):
        options = dict(supplied, config=config, grid=grid, region=region, shape=shape)
        extras = sorted(key for key, value in options.items() if value is not None)
        if extras:
            choice = f'method="{method}"' if method else 'automatic fit="center"'
            raise InvalidParameter(
                extras[0],
                f"{choice} takes no joint options ({', '.join(extras)}). "
                'Pass method="joint" to fit a working image.',
            )
        if method == "opposite-views":
            return opposite_samples(scan.geometry)
        focus = angular_focus(scan.geometry)
        if focus is not None:
            return opposite_samples(scan.geometry, focus=focus)
        if method == "direct":
            raise InvalidParameter(
                "method",
                'method="direct" needs a well-sampled axial parallel half or full turn '
                'without poses or detector roll. Use method="joint" for this scan.',
            )
    config = replace(AlignConfig() if config is None else config, **supplied)
    kept = retained_views(scan, config.exclude_views)
    grid, cylinder, info = resolve_grid(scan, grid, region, shape=shape)
    if grid is not None:
        scan = with_grid(scan, grid)
    frames = cone_frames(scan.geometry)
    cone = None
    if frames is not None:
        declared = np.asarray(stack_view_poses(scan.with_poses(None).geometry, len(scan.angles)))
        selection = slice(None) if kept is None else kept
        frames = frames[selection]
        cone = (declared[selection], frames)
    schedule = fit_schedule(
        scan.grid, scan.detector, cone, keep_grid=grid is not None, config=config
    )
    survey = grid is None and _survey_geometry(scan, kept)
    return JointSelection(names, grid, config, cylinder, info, schedule, frames, kept, survey)


def transfer_alignment(
    train: Scan,
    test: Scan,
    alignment: Alignment,
    *,
    training_segments: np.ndarray,
    held_segments: np.ndarray,
    local: bool,
) -> Scan:
    """Apply fitted globals and segment-interpolated local updates to unseen views."""
    from scipy.spatial.transform import Rotation

    from tomojax._workflow.calibration import publish_calibration

    calibration = alignment.info["calibration"]
    if not isinstance(calibration, dict):
        raise TypeError("the alignment records no calibration changes to transfer")
    corrections = {key: entry["change"] for key, entry in calibration.items()}
    fitted = None
    if local:
        # publish_calibration composes old * delta and adds lab translations.
        delta = np.array(alignment.poses, dtype=float, copy=True)
        previous = train.poses
        rotations = Rotation.from_euler("YXZ", delta[:, [1, 0, 2]], degrees=True)
        if previous is not None:
            rotations = (
                Rotation.from_euler("YXZ", previous[:, [1, 0, 2]], degrees=True).inv() * rotations
            )
            delta[:, 3:] -= previous[:, 3:]
        delta[:, :3] = rotations.as_euler("YXZ")[:, [1, 0, 2]]
        train_at, test_at = train.view_positions, test.view_positions
        if train_at is None or test_at is None:
            raise ValueError("transferring local motion needs each view's acquisition position")
        fitted = interpolate_updates(delta, train_at, test_at, training_segments, held_segments)
    detector = test.detector
    return publish_calibration(
        test, fitted, corrections, native_pixel_size=(detector.du, detector.dv)
    )[0]
