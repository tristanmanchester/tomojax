"""Slice selections, recipe labels and the record embedded in a durable result."""

from __future__ import annotations

from typing import Annotated

import msgspec

from tomojax.wire.arrays import Count, Id, Positive, Record
from tomojax.wire.progress import JsonObject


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
    settings: JsonObject | None


class Whole(Record, tag="whole"):
    """All detector rows or all volume planes."""


class ResultSource(Record):
    """The original scan path, name and opening declaration captured by Studio."""

    path: Id
    name: str
    open: JsonObject | None


class ResultContext(Record):
    """The frozen recipe, acquisition and key of one result."""

    run_id: Id
    steps: tuple[ResultStep, ...]
    key: Annotated[str, msgspec.Meta(pattern="^[0-9a-f]{64}$")]
    source: ResultSource
    extent: Whole | Slices
    resources: JsonObject | None = None


class ResultRecord(ResultContext, kw_only=True):
    """The acquisition and run facts stored with the result pixels."""

    found: JsonObject
    versions: dict[str, str]
    devices: tuple[Id, ...]
    started: Count
    took: Count
