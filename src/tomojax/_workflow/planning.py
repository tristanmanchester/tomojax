"""Resolve workflow settings and measurement constraints before allocating solver state."""

from __future__ import annotations

from dataclasses import dataclass
import operator
from typing import TYPE_CHECKING, Literal, get_args

import numpy as np

from tomojax._data.geometry_meta import physical_geometry
from tomojax._parameters import Method, ReconMethod
from tomojax._scan.model import Scan, with_grid
from tomojax.core.registration import selected_grid
from tomojax.errors import InvalidParameter
from tomojax.recon.api import (
    MethodConfig,
    configured_method,
    solver_name,
    validate_reconstruction,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from typing import Unpack

    from tomojax._parameters import RegionName
    from tomojax._typed_arrays import Device
    from tomojax._workflow.field_of_view import Cylinder
    from tomojax._workflow.region import RegionEstimate
    from tomojax.geometry import Grid
    from tomojax.recon.types import MethodSettings


def require_geometry(scan: Scan, operation: str) -> None:
    """Require a recorded or declared axis before using a scan's ray geometry."""
    acquisition = (
        {} if scan.source is None else scan.source.geometry_metadata.get("acquisition", {})
    )
    if isinstance(acquisition, dict) and acquisition.get("geometry_status") == "not_recorded":
        raise InvalidParameter(
            "geometry",
            f"{operation} requires declared acquisition geometry. This file records no "
            "rotation axis. Supply geometry=... when loading the scan.",
        )


@dataclass(frozen=True)
class ResolvedReconstruction:
    """Acquisition, support and numerical configuration consumed by the solver."""

    scan: Scan
    config: MethodConfig
    cylinder: Cylinder | None
    reasons: tuple[str, ...]
    info: dict[str, object]
    warm_start: bool
    planes: range | None = None
    devices: tuple[Device, ...] | None = None
    output: Literal["return", "array", "file"] = "return"

    @property
    def direct_to_file(self) -> bool:
        """Whether the solver can fill its NeXus dataset while reconstructing."""
        return self.output == "file" and self.method in {"fbp", "fourier"}

    @property
    def output_grid(self) -> Grid:
        """Physical coordinates of the output planes on the resolved volume grid."""
        return selected_grid(self.scan.grid, self.planes)

    @property
    def iteration_budget(self) -> int | None:
        """Maximum updates in the resolved plan, including an automatic solver's cap."""
        iterations = getattr(self.config, "iterations", None)
        if self.config.method in ("cgls", "sirt") and iterations is None:
            return 50
        return iterations

    @property
    def method(self) -> ReconMethod:
        """Reconstruction method, named by the configuration's class."""
        return self.config.method


def selected_planes(depth: int, slices: object) -> range | None:
    """Resolve a zero-based index or half-open plane interval without clipping."""
    if slices is None:
        return None
    if not isinstance(slices, range | slice):
        if isinstance(slices, bool) or not isinstance(slices, int | np.integer):
            raise InvalidParameter("slices", "expected an integer plane index, slice or range")
        index = operator.index(slices)
        slices = slice(index, index + 1)
    start = 0 if slices.start is None else slices.start
    stop = depth if slices.stop is None else slices.stop
    step = 1 if slices.step is None else slices.step
    if not 0 <= start < stop <= depth or step < 1:
        raise InvalidParameter(
            "slices", f"expected a nonempty forward interval within [0, {depth})"
        )
    planes = range(start, stop, step)
    return None if planes == range(depth) else planes


def plane_dimension(grid: Grid, axis: str, index: int) -> int:
    """Resolve an index against the original reconstruction grid."""
    if axis not in ("x", "y", "z"):
        raise InvalidParameter("axis", "plane axis must be x, y or z")
    dimension = "zyx".index(axis)
    if not 0 <= index < grid.shape[dimension]:
        raise InvalidParameter("index", "plane index outside volume")
    return dimension


def resolve_grid(
    scan: Scan,
    grid: Grid | None,
    region: RegionName | RegionEstimate | None,
    *,
    shape: tuple[int, int, int] | None = None,
) -> tuple[Grid | None, Cylinder | None, dict[str, object]]:
    """Resolve the support and keep its physical mask and provenance together.

    ``shape`` (``(nz, ny, nx)``) resamples the chosen region, or the scan's grid, to
    those voxel counts over the same physical extent; it replaces ``grid``.
    """
    from tomojax._workflow.field_of_view import region_grid

    if shape is not None and (
        not isinstance(shape, tuple)
        or len(shape) != 3
        or any(isinstance(n, bool) or not isinstance(n, int | np.integer) or n <= 0 for n in shape)
    ):
        raise InvalidParameter("shape", "expected three positive voxel counts (nz, ny, nx)")
    if grid is not None:
        from tomojax.geometry import Grid

        if not isinstance(grid, Grid):
            raise InvalidParameter(
                "grid", "grid requires a Grid. Use shape=(nz, ny, nx) for voxel counts."
            )
        if region is not None or shape is not None:
            raise InvalidParameter("grid", "omit grid when specifying region or shape")
    if region is None:
        return (grid if shape is None else scan.grid.resampled(shape=shape)), None, {}
    chosen, cylinder = region_grid(scan, region, shape=shape)
    info: dict[str, object] = {"region": region if isinstance(region, str) else "estimate"}
    if not isinstance(region, str):
        info["region_estimate"] = dict(region.info)
    return chosen, cylinder, info


def resolve_reconstruction(
    scan: Scan,
    method: Method = "auto",
    *,
    grid: Grid | None = None,
    region: RegionName | RegionEstimate | None = None,
    config: MethodConfig | None = None,
    warm_start: bool | None = None,
    plane: tuple[str, int] | None = None,
    slices: range | slice | int | Callable[[int], slice | None] | None = None,
    output: Literal["return", "array", "file"] = "return",
    metadata_only: bool = False,
    shape: tuple[int, int, int] | None = None,
    **overrides: Unpack[MethodSettings],
) -> ResolvedReconstruction:
    """Select the inverse, its grid and all solver settings once for plan and run."""
    require_geometry(scan, "reconstruction")
    grid, cylinder, info = resolve_grid(scan, grid, region, shape=shape)
    if cylinder is not None:
        info["cylindrical_output_mask"] = True
    devices = overrides.pop("devices", None)
    settings = {k: v for k, v in overrides.items() if v is not None}
    if method == "auto":
        method, reason, recommendation = _select_automatic_method(scan)
        reasons = [] if recommendation is None else [recommendation]
        options = {
            k: v
            for k, v in {**settings, "config": config, "warm_start": warm_start}.items()
            if v is not None
        }
        if options:
            taking = _methods_taking(settings, config, warm_start)
            suggestion = f"pass an explicit method that takes them: {', '.join(taking)}"
            raise InvalidParameter(
                sorted(options)[0],
                f"method='auto' would select {method!r} for this scan and does not take "
                f"method-specific options ({', '.join(sorted(options))}); "
                + (suggestion if taking else "no one method takes all of them"),
            )
        center_status = _automatic_axial_setup(scan, method=method, reasons=reasons)
        info["automatic"] = {
            "method": method,
            "reason": reason,
            "status": "limited" if reasons else "ok",
            "reasons": list(reasons),
            "center_status": center_status,
            "geometry": "preserved",
            "warning": (
                "Method selection does not validate geometry, support or detector artifacts."
            ),
        }
        reasons.insert(0, reason)
    else:
        reasons = ["Explicit method selection."]
    info["solver"] = solver_name(method, scan.geometry)
    if devices is not None and method in ("sirt", "mlem", "spdhg"):
        raise InvalidParameter(
            "devices", f"method {method!r} uses the default device and does not take devices"
        )
    if devices is not None and method != "fourier":
        settings["devices"] = devices
    cfg = configured_method(method, config, warm_start, settings)
    scan = scan if grid is None else with_grid(scan, grid)
    axial_index = (
        plane[1] if plane is not None and plane_dimension(scan.grid, *plane) == 0 else None
    )
    selection = slices(scan.grid.nz) if callable(slices) else slices
    planes = selected_planes(scan.grid.nz, selection)
    validate_reconstruction(
        scan.geometry,
        selected_grid(scan.grid, planes) if method in {"fbp", "fourier"} else scan.grid,
        cfg,
        warm_start=bool(warm_start),
        projections=scan.projections,
        check_samples=not metadata_only and planes is None,
        axial_index=axial_index,
        planes=planes,
    )
    if devices is not None:
        from tomojax.core.devices import as_devices

        devices = as_devices(devices)

    return ResolvedReconstruction(
        scan, cfg, cylinder, tuple(reasons), info, bool(warm_start), planes, devices, output
    )


def _methods_taking(
    settings: Mapping[str, object], config: MethodConfig | None, warm_start: bool | None
) -> list[str]:
    """The explicit methods whose settings take all supplied options."""
    taking = []
    for name in get_args(ReconMethod.__value__):
        try:
            _ = configured_method(name, config, warm_start, settings)
        except ValueError:
            continue
        taking.append(name)
    return taking


# Ray directions closer than this, in degrees, are one direction.
_SAME_DIRECTION = 1e-3


def _select_automatic_method(scan: Scan) -> tuple[ReconMethod, str, str | None]:
    """Choose a method with a reason and an optional recommendation."""
    from tomojax.geometry import (
        ConeSegments,
        LaminographyGeometry,
        RotationAxisGeometry,
        beam_of,
    )

    base = physical_geometry(scan.geometry)
    method, reason = "fbp", "Filtered backprojection supports the declared acquisition geometry."
    if isinstance(base, ConeSegments):
        # Segments with detector offsets can still belong to one circular orbit.
        orbits = {
            (beam.source_to_axis, beam.source_height, beam.axis_offset)
            for segment in base.segments
            if (beam := beam_of(segment)) is not None
        }
        if len(base.trajectory_lengths) > 1 or len(orbits) > 1:
            return "cgls", "CGLS fits the cone-beam segments jointly.", None
    elif isinstance(base, LaminographyGeometry | RotationAxisGeometry):
        return (
            "fbp",
            "FBP follows the tilted rotation axis.",
            "Use method='fista' with nonnegative=True to estimate the frequencies no view "
            "measures from nonnegativity and regularization.",
        )
    elif getattr(base, "beam", None) is None:
        return _parallel_method(scan, _coverage_advice(scan))
    from tomojax.recon.fdk import check_angular_coverage

    try:  # One orbit: FDK weights a full turn or 180 degrees plus the fan angle; CGLS any arc.
        check_angular_coverage(scan.geometry, scan.detector, len(scan.angles))
    except ValueError as err:
        method, reason = "cgls", f"CGLS, because {err}."
    return method, reason, None


def _parallel_method(scan: Scan, recommendation: str | None) -> tuple[ReconMethod, str, str | None]:
    """Choose the axial inverse from the measured directions and any out-of-plane motion."""
    from tomojax.geometry.coverage import axial_trajectory, full_rotation

    try:
        directions, shifts = axial_trajectory(scan.geometry, np.asarray(scan.angles))
    except ValueError:
        return "fbp", "FBP uses the scan's per-view geometry.", recommendation
    if shifts is not None:
        return "fbp", "FBP uses the scan's per-view geometry.", recommendation
    if recommendation is None:
        arc = "full-turn" if full_rotation(directions) else "half-turn"
        return "fourier", f"Fourier inversion uses the scan's {arc} coverage.", None
    reason = (
        "FBP, because automatic selection takes Fourier inversion only for 16 or more "
        "directions spread over the half turn."
    )
    return "fbp", reason, recommendation


def _coverage_advice(scan: Scan) -> str | None:
    """What a parallel-beam scan's ray directions leave unmeasured, or None."""
    # Parallel rays, as declared or with per-view poses, run along the lab's +y
    # axis; in the object frame that is row 1 of each view's rotation, so saved
    # rotation corrections count. Opposite views measure the same direction.
    poses = np.asarray([scan.geometry.pose_matrix(i) for i in range(len(scan.angles))])
    directions = np.sort(np.mod(np.degrees(np.arctan2(poses[:, 1, 1], poses[:, 1, 0])), 180.0))
    angles = directions[np.r_[True, np.diff(directions) > _SAME_DIRECTION]]
    if len(angles) > 1 and angles[0] + 180.0 - angles[-1] <= _SAME_DIRECTION:
        angles = angles[:-1]
    gaps = np.diff(np.r_[angles, angles[0] + 180])
    if np.max(gaps) > max(22.5, 2 * float(np.median(gaps))):
        return (
            "The views leave gaps in the half turn: expect streaks along the unmeasured "
            "directions. method='fista' with nonnegative=True fills them from "
            "nonnegativity and regularization."
        )
    if len(angles) < 16:
        return (
            f"The views measure {len(angles)} directions, fewer than 16: expect streaks. "
            "method='fista' with nonnegative=True reduces them through regularization."
        )
    return None


def _automatic_axial_setup(scan: Scan, *, method: Method, reasons: list[str]) -> str | None:
    """The center the scan's file recorded, and unresolved raw-workflow limitations."""
    status = (
        None if scan.source is None else scan.source.geometry_metadata.get("detector_center_status")
    )
    names = {step.name for step in scan.corrections}
    if method == "fourier" and "log" in names and "rings" not in names:
        reasons.append("Apply Rings() if detector rings appear in the reconstruction.")
    return status if isinstance(status, str) else None
