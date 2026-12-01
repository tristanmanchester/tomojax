"""Slice selections, recipe labels and the record embedded in a durable result."""

from __future__ import annotations

from tomojax.wire.arrays import Count, Id, Positive, Record, Seconds
from tomojax.wire.progress import JsonObject
from tomojax.wire.resources import Placement


class Middle(Record, tag="middle"):
    """The central count of planes, starting at floor((depth - count) / 2)."""

    count: Positive


class Every(Record, tag="every"):
    """Planes 0, stride, 2 * stride and so on."""

    stride: Positive


class SliceRange(Record, tag="range"):
    """A nonempty half-open interval of zero-based plane indices."""

    start: Count
    stop: Positive


type Slices = Middle | Every | SliceRange


class ResultStep(Record):
    """One executed way with the settings frozen by the run."""

    operation: Id
    way: Id
    settings: JsonObject


class ResultContext(Record):
    """Studio's labels for the executed prefix of this branch."""

    run_id: Id
    steps: tuple[ResultStep, ...]


class ResultRecord(Record):
    """The reproducible recipe and acquisition facts stored with the result pixels."""

    run_id: Id
    steps: tuple[ResultStep, ...]
    extent: Slices | None
    source: Id
    found: JsonObject
    versions: dict[str, str]
    devices: tuple[Id, ...]
    resources: Placement
    started: Id
    took: Seconds
