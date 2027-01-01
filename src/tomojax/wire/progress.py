"""Version two of the progress stream shared by CLI and worker clients."""

from __future__ import annotations

from typing import Annotated, Literal, get_args

import msgspec

from tomojax.wire.arrays import Array, Count, Id, Positive, Record, Seconds

type PreparationName = Literal[
    "calibrate_axial_fista",
    "compile_alignment_workspace",
    "compile_cuda_kernel",
    "compile_spdhg_updates",
    "correct_view_batch",
    "dispatch_adjoint",
    "dispatch_backprojection",
    "dispatch_cone_backprojection",
    "dispatch_filtered_backprojection",
    "dispatch_fourier_transform",
    "dispatch_projector",
    "estimate_exterior_projection",
    "first_cgls_update",
    "first_fista_update",
    "first_update",
    "fit_detector_rows",
    "select_alignment_views",
    "measure_neighbor_motion",
    "initial_image_update",
    "initialize_cgls",
    "initialize_fista",
    "initialize_solver",
    "plan_fourier_transform",
    "view_statistics",
]
type CorrectionName = Literal[
    "apply_row_corrections",
    "bin_projections",
    "central_sinograms",
    "copy_kept_views",
    "correct_projections",
    "correct_raw_frames",
    "fit_flat_weights",
    "fit_row_corrections",
    "hold_corrected_projections",
    "log_transmission",
    "measure_view_statistics",
]
type TaskName = (
    PreparationName
    | CorrectionName
    | Literal[
        "align",
        "backproject",
        "check_convergence",
        "copy",
        "estimate_region",
        "export",
        "fit_measured_poses",
        "image",
        "inspect",
        "level",
        "line_search",
        "linearize",
        "load",
        "metadata",
        "opposite-views",
        "project",
        "reconstruct",
        "reconstruct_axial_bands",
        "refine",
        "retry",
        "save",
        "simulate",
        "solve",
        "step",
        "write",
    ]
    | Id  # A Python operation can report a task of its own.
)

PREPARATION_TASKS = frozenset(get_args(PreparationName.__value__))
CORRECTION_TASKS = frozenset(get_args(CorrectionName.__value__))

type ErrorKind = Literal[
    "input",
    "invalid_parameter",
    "unavailable",
    "out_of_memory",
    "canceled",
    "superseded",
    "internal",
]
type Scalar = str | int | float | bool | None


INFO_BYTES = 65536


# msgspec needs a nonempty schema for object. All JSON values are valid here.
JSON_VALUE_SCHEMA = {"type": ["object", "array", "string", "number", "boolean", "null"]}
JsonField = Annotated[object, msgspec.Meta(extra_json_schema=JSON_VALUE_SCHEMA)]
JsonObject = dict[str, JsonField]


def canonicalize_json_fields(schema: object) -> None:
    """Keep unconstrained values as {} and omit redundant additionalProperties."""
    if isinstance(schema, list):
        for item in schema:
            canonicalize_json_fields(item)
    elif isinstance(schema, dict):
        if schema == JSON_VALUE_SCHEMA:
            schema.clear()
        for value in schema.values():
            canonicalize_json_fields(value)
        if schema.get("additionalProperties") == {}:
            del schema["additionalProperties"]


class Info(Record):
    """Bounded JSON summary, with bulk members referenced separately by JSON Pointer."""

    summary: JsonObject
    arrays: dict[str, Array]

    def __post_init__(self) -> None:
        if len(msgspec.json.encode(self)) > INFO_BYTES:
            raise ValueError(f"info exceeds {INFO_BYTES} UTF-8 JSON bytes")


class Progress(Record, tag_field="event"):
    """Standalone progress records explicitly identify the schema version."""

    schema: Literal[2]


class Timed(Progress):
    """Time is monotonic seconds since this watch began."""

    task: Positive
    time: Seconds


class Started(Timed, tag="started"):
    """An operation entered on the owning thread."""

    parent: Positive | None
    name: TaskName
    label: str
    total: Count | None
    unit: str


class Placed(Timed, tag="placed"):
    """Participating devices in coordinator order."""

    devices: Annotated[tuple[Id, ...], msgspec.Meta(min_length=1)]


class Advanced(Timed, tag="advanced"):
    """Work completed at one coherent work boundary, ETA in active seconds."""

    done: Count
    total: Count | None
    metrics: dict[str, float | str | None]
    eta: Seconds | None


class Finished(Timed, tag="finished"):
    """End of a task."""

    status: Literal["done", "failed", "canceled"]


type NoteLevel = Literal["debug", "info", "warning", "error", "critical"]


class Note(Progress, tag="note"):
    """A message attributed to the active watch."""

    task: Positive | None
    time: Seconds
    level: NoteLevel
    message: str


class Paused(Timed, tag="paused"):
    """The operation has reached a work boundary and is blocked."""


class Resumed(Timed, tag="resumed"):
    """The operation has left its paused work boundary."""


class Preview(Timed, tag="preview"):
    """Coherent named arrays at this work boundary."""

    arrays: dict[str, Array]


class Result(Progress, tag="result"):
    """Successful CLI terminal."""

    outputs: tuple[str, ...]
    method: str | None
    arrays: dict[str, Array]
    info: Info


class Error(Progress, tag="error"):
    """Operational failure with an optional nested parameter path.

    ``checkpoint`` names the directory holding a stopped run's saved state: the
    same operation with that checkpoint resumes it.
    """

    kind: ErrorKind
    message: str
    path: str | None = None
    checkpoint: str | None = None


type Event = Started | Placed | Advanced | Finished | Note | Paused | Resumed | Preview
type ProgressRecord = Event | Result | Error
