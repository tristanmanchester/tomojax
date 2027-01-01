"""Typed inspection report contracts for NXtomo/HDF5 diagnostics."""

from __future__ import annotations

from typing import NotRequired, TypedDict


class DetectorShapeReport(TypedDict):
    """Detector pixel shape in v/u order."""

    nv: int
    nu: int


class ProjectionStatsReport(TypedDict):
    """Summary statistics for a projection stack."""

    min: float | None
    p01: float | None
    mean: float | None
    p50: float | None
    p99: float | None
    max: float | None


class NonfiniteReport(TypedDict):
    """Non-finite value counts for a projection stack."""

    nan_count: int | None
    posinf_count: int | None
    neginf_count: int | None
    inf_count: int | None


class ProjectionReport(TypedDict):
    """Projection dataset discovery and summary report."""

    found: bool
    path: str | None
    shape: list[int] | None
    dtype: str | None
    n_views: int | None
    # Checkpoints and exports have no dataset statistics.
    detector_shape: NotRequired[DetectorShapeReport | None]
    storage_bytes: NotRequired[int | None]
    stats: NotRequired[ProjectionStatsReport]
    nonfinite: NotRequired[NonfiniteReport]


class DetectorMetadataReport(TypedDict):
    """Detector metadata discovery report."""

    found: bool
    nu: object
    nv: object
    du: object
    dv: object
    center: NotRequired[object]


class AlignmentReport(TypedDict):
    """Persisted alignment metadata discovery report."""

    found: bool
    params_found: bool
    params_shape: NotRequired[list[int] | None]
    angle_offset_found: NotRequired[bool]
    angle_offset_shape: NotRequired[list[int] | None]
    misalign_spec_found: NotRequired[bool]
    gauge_fix_found: NotRequired[bool]


class VolumeReport(TypedDict):
    """Saved reconstruction discovery report."""

    found: bool
    shape: list[int] | None
    axes: str | None
    method: str | None
    reconstruction_info: NotRequired[dict[str, object]]


class AnglesReport(TypedDict):
    """Angle metadata discovery report."""

    found: bool
    path: str | None
    count: int | None
    units: str | None
    min: NotRequired[float | None]
    max: NotRequired[float | None]
    coverage: float | None


class GeometryReport(TypedDict):
    """Persisted geometry metadata discovery report."""

    found: bool
    type: str | None
    meta_found: bool
    meta_keys: list[str]


class FlatsDarksReport(TypedDict):
    """Flat/dark frame discovery report."""

    image_key_found: bool
    image_key_path: NotRequired[str | None]
    image_key_counts: NotRequired[dict[str, int]]
    sample_count: NotRequired[int]
    flats_present: NotRequired[bool]
    darks_present: NotRequired[bool]
    flat_count: int
    dark_count: int


class WorkingSetEstimate(TypedDict):
    """Memory estimate for a reconstruction mode."""

    estimated_working_set_bytes: int


class MemoryEstimatesReport(TypedDict):
    """Heuristic memory estimate report."""

    feasible: bool
    reconstruction_grid_shape: NotRequired[list[int] | None]
    input_projection_bytes: NotRequired[int | None]
    modes: dict[str, WorkingSetEstimate]
    notes: str


class InspectionReport(TypedDict):
    """Top-level dataset inspection report.

    Attributes
    ----------
    schema_version : int
        Version of the inspection report schema.
    input_path : str
        Inspected input path.
    projection : dict
        Projection location, shape, dtype, statistics and nonfinite counts.
    angles : dict
        Rotation-angle discovery, units and angular coverage.
    geometry : dict
        Geometry family and recorded metadata keys.
    detector_metadata : dict
        Detector dimensions, sampling and center.
    flats_darks : dict
        Calibration frame discovery and frame-label counts.
    corrections : list of str
        Recorded steps converting counts to line integrals.
    alignment : dict
        Saved alignment parameter and gauge information.
    memory_estimates : dict
        Heuristic reconstruction working-set estimates, not allocation guarantees.
    volume : dict
        Saved reconstruction shape, axis order and method.
    """

    record: NotRequired[dict[str, object] | None]
    contents: NotRequired[dict[str, dict[str, object]]]
    schema_version: int
    input_path: str
    projection: ProjectionReport
    angles: AnglesReport
    geometry: GeometryReport
    detector_metadata: DetectorMetadataReport
    flats_darks: FlatsDarksReport
    corrections: list[str]  # how the projections were made from detector frames
    alignment: AlignmentReport
    memory_estimates: MemoryEstimatesReport
    volume: VolumeReport


class LoadingReport(TypedDict):
    """What loading the file as a scan reads, with no arguments beyond its path.

    Attributes
    ----------
    message : str or None
        Why the file does not load as it is, naming the argument to supply; None
        when it loads.
    length_unit : str or None
        Unit of the geometry's lengths, such as ``"mm"`` for a raw acquisition
        that records its pixel size, ``"pixel"`` when no pixel size is recorded,
        or None when the file needs extra arguments to load.
    center : str or None
        Where the rotation center comes from (``detector_center_status``):
        ``"recorded"``, ``"provided"``, ``"inferred"``, ``"nominal"``, or
        ``"not_recorded"``, the detector middle until a center is fitted.
    geometry : str or None
        ``"not_recorded"`` when the file records no rotation axis:
        reconstruction and alignment need ``geometry`` declared when loading.
    frame_records : dict or None
        The lengths of the frames, ``image_key`` and angles when they differ, as
        when a scan stopped early; loading reads the frames all of them cover.
    geometry_files : list of str, optional
        Cone-vector tables used for the FleX-ray orbits, in view order.
    repeated_endpoints : int, optional
        Closing exposures omitted because they repeat the first view of an orbit.
    grid_source : str, optional
        Where the reconstruction grid comes from when the file omits it.
    full_turn : bool, optional
        True when an axial parallel orbit closes. With a known axis, distances
        are in detector pixels measured from pixel edges.
    axis_to_edge_px, field_of_view_px, overlap_px : float, optional
        Signed nearest-edge distance (positive inside), outer field diameter,
        and width sampled by both opposing views.
    central_gap_px : float, optional
        Diameter of the unmeasured central disk when the axis lies outside the panel.
    """

    message: str | None
    length_unit: str | None
    center: str | None
    geometry: str | None
    frame_records: dict[str, int] | None
    geometry_files: NotRequired[list[str]]
    repeated_endpoints: NotRequired[int]
    grid_source: NotRequired[str]
    full_turn: NotRequired[bool]
    axis_to_edge_px: NotRequired[float]
    field_of_view_px: NotRequired[float]
    overlap_px: NotRequired[float]
    central_gap_px: NotRequired[float]


class Inspection(InspectionReport):
    """A dataset's inspection report and its check (:func:`tomojax.inspect`).

    Attributes
    ----------
    angles : dict
        Rotation-angle summary (count, range, units, and source path).
    projection : dict
        Projection-stack shape, dtype, dataset path, and sampling summary
        (detector pitch and center live under ``detector_metadata``).
    flats_darks : dict
        Flat-field and dark-field frame counts and ``image_key`` source path.
    memory_estimates : dict
        Aggregate working-set memory estimates per reconstruction mode.
    record : dict or None
        Embedded metadata for a saved object or interchange export.
    contents : dict
        Registered members keyed by name, with their sample shape, type and axes.
    loading : dict or None
        What loading the file as a scan reads (including ``length_unit``,
        ``center``, ``geometry``, ``frame_records``, and full-turn/FleX-ray
        metadata); None when the file holds no projections.
    checkpoint : dict or None
        For a checkpoint directory (``checkpoint=`` of a stopped run), what it
        holds: the run (operation, method, settings, input file, version), how it
        was requested (a command line, or a worker operation and its inputs'
        provenance), when it was created and last saved, each saved entry's
        scalars, its size in bytes, whether a running process holds it, and how to
        resume. None for a dataset, whose sections are then the ones above.
    valid : bool
        Whether the check found no issue.
    issues : list of str
        What the check found: missing calibration, angles or frames.
    """

    loading: LoadingReport | None
    checkpoint: dict[str, object] | None
    valid: bool
    issues: list[str]


__all__ = [
    "AlignmentReport",
    "AnglesReport",
    "DetectorMetadataReport",
    "DetectorShapeReport",
    "FlatsDarksReport",
    "GeometryReport",
    "Inspection",
    "InspectionReport",
    "LoadingReport",
    "MemoryEstimatesReport",
    "NonfiniteReport",
    "ProjectionReport",
    "ProjectionStatsReport",
    "VolumeReport",
    "WorkingSetEstimate",
]
