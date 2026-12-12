"""Typed results prepared by adapters and published by the session owner."""

from __future__ import annotations

from typing import Any, Literal

import msgspec

from tomojax.cli.wire_options import Grid
from tomojax.wire import resources
from tomojax.wire.arrays import Array, Count, Id, Member, Npy, Record
from tomojax.wire.progress import Info
from tomojax.wire.results import ResultRecord

Placement = resources.Placement
Snapshot = resources.Snapshot


class Scan(Record, tag="scan"):
    """A reusable scan with its registered projections."""

    handle: Id
    projections: Array


class Frames(Record, tag="frames"):
    """Lazy raw input, retaining calibration."""

    handle: Id
    counts: Array


class Reconstruction(Record, tag="reconstruction"):
    """A volume can outlive or omit its source scan."""

    handle: Id
    volume: Array
    scan: Member | None
    method: Id


class Alignment(Record, tag="alignment"):
    """Reusable corrected geometry and optional working image."""

    handle: Id
    scan: Member
    poses: Array
    image: Array | None


class Simulation(Record, tag="simulation"):
    """Truth and the synthetic acquisition."""

    handle: Id
    scan: Member
    phantom: Array


class Layout(Record, tag="layout"):
    """Dimensions, units and coordinate sampling, without allocating or issuing pixels."""

    array: dict[str, Any]


class ArrayResult(Record, tag="array"):
    """Registered hyperslab or metadata for the original source."""

    array: Array


class DisplayPlane(Record):
    """A sampled plane and its position on the original axes.

    ``window`` holds the (start, stop, step) of source indices read along each axis.
    """

    array: Array
    dimension: int | None
    index: int
    sampling: tuple[str, ...]
    window: tuple[tuple[int, int, int], ...]


class DisplayPlanes(Record, tag="display_planes"):
    """Requested preview planes from a single source registration."""

    planes: tuple[DisplayPlane, ...]


class StatisticsResult(Record, tag="statistics"):
    """Distribution over finite samples. Empty finite populations have null moments."""

    count: int
    non_finite: int
    mean: float | None
    std: float | None
    percentiles: dict[str, float | None]
    edges: tuple[float, ...]
    histogram: tuple[int, ...]
    unit: str


class PlaneResult(Record, tag="plane"):
    """One registered plane."""

    plane: Array


class Projections(Record, tag="projections"):
    """Forward projection in (view, v, u) order."""

    projections: Array


class Volume(Record, tag="volume"):
    """Backprojected or slab-reconstructed volume."""

    volume: Array


class Sweep(Record, tag="sweep"):
    """Ordered planes with a leading signed center-offset coordinate."""

    planes: Array


class CorrectionResult(Record, tag="correction_preview"):
    """Before and after correction, with retained view IDs for detector bands."""

    before: Array
    after: Array
    views: Array | None = None


class AlignPreviewResult(Record, tag="align_preview"):
    """One plane of a binned copy before and after alignment, and what the fit found.

    ``fitted`` holds ``center``, the rotation axis's offset from the detector's middle in
    input detector pixels, and the largest per-view ``shift`` (length units) and
    ``rotation`` (degrees).
    """

    before: Array
    after: Array
    fitted: dict[str, float]


class Region(Record, tag="region"):
    """Estimated support and registered overlay planes."""

    handle: Id
    grid: Grid
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    arrays: dict[str, Array]


class FeatureResult(Record, tag="feature"):
    """A named mask, its size and extent, and the source values inside it.

    ``bounds`` holds a half-open index interval per axis; ``mean`` and ``std`` are
    over the finite source values inside the mask. ``recipe`` is how it was made,
    with the level, band and noise a seeded region resolved.
    """

    handle: Id
    name: str
    mask: Array
    voxels: int
    bounds: tuple[tuple[int, int], ...]
    mean: float | None
    std: float | None
    recipe: dict[str, Any]


class Files(Record, tag="files"):
    """All committed output destinations."""

    paths: tuple[Id, ...]
    made: ResultRecord | msgspec.UnsetType = msgspec.UNSET


class PythonResult(Record, tag="python"):
    """Captured streams, last expression, registered products and rendered images."""

    stdout: str
    stderr: str
    value: Any
    handles: dict[str, HandleProduct | ArrayResult]
    images: tuple[Npy, ...]


class Evaluation(Record, tag="evaluation"):
    """Additive held-out scores on a frozen native detector split."""

    split_fingerprint: str
    reference: dict[str, Any]
    scores: tuple[dict[str, Any], ...]


class Inspection(Record, tag="inspection"):
    """The public inspection report."""

    report: dict[str, Any]


class ReconPlan(Record, tag="reconstruction_plan"):
    """Public method, numerical solver and selected output grid."""

    method: Id
    solver: Id
    reasons: tuple[str, ...]
    iterations: Count | None
    grid: Grid
    placement: Placement


class Level(Record):
    """A joint-fit level and its iteration budget."""

    grid: Grid
    iterations: Count
    image_iterations: Count


class JointPlan(Record, tag="joint_plan"):
    """Working grids in execution order."""

    reasons: tuple[str, ...]
    levels: tuple[Level, ...]
    placement: Placement
    method: Literal["joint"] = "joint"


class CenterPlan(Record, tag="opposite_views_plan"):
    """Center estimation uses paired projections."""

    pairs: Count
    reasons: tuple[str, ...]
    placement: Placement
    method: Literal["opposite-views"] = "opposite-views"


class FocusPlan(Record, tag="sinogram_focus_plan"):
    """Interior angular samples for the global search and native ray pairs for refinement."""

    views: Count
    binning: Count
    pairs: Count
    reasons: tuple[str, ...]
    placement: Placement
    method: Literal["direct"] = "direct"


class Memory(Record):
    """Estimated peak bytes in host memory and on one device."""

    host_bytes: Count
    device_bytes: Count


class BranchPlan(Memory, tag="branches"):
    """Memory per branch, with componentwise maxima for the allocation."""

    branches: dict[str, Memory]


class Validated(Record, tag="validated"):
    """Successful shared preflight, including resolved inputs and destinations."""

    details: dict[str, Any] = msgspec.field(default_factory=dict)


class Provenance(Record):
    """Ordered input tree, preserving repeated inputs to combine and their histories."""

    operation: Id
    parameters: dict[str, Any]
    inputs: tuple[Provenance, ...]


type HandleProduct = (
    Scan | Frames | Reconstruction | Alignment | Simulation | Region | FeatureResult
)
type DataProduct = (
    Layout
    | DisplayPlanes
    | ArrayResult
    | StatisticsResult
    | PlaneResult
    | Projections
    | Volume
    | Sweep
    | CorrectionResult
    | AlignPreviewResult
    | Files
    | PythonResult
    | Evaluation
    | Inspection
    | ReconPlan
    | JointPlan
    | CenterPlan
    | FocusPlan
    | BranchPlan
    | Validated
)
type Product = HandleProduct | DataProduct


class Output(Record, tag="output"):
    """Published execution result."""

    value: Product
    info: Info
    manifest: Provenance
