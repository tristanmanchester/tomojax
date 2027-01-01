"""Correction history shared by scans and detector frames."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tomojax.core.json_values import JsonValue
    from tomojax.corrections import Correction
    from tomojax.geometry import Detector


def cut(name: str, **settings: JsonValue) -> Correction:
    """The record of a scan or its frames cut down: which views, which window, which binning."""
    from tomojax.corrections import Correction  # imports JAX: only when needed

    return Correction(name, settings)


def cropped_record(rows: slice, cols: slice, detector: Detector) -> Correction:
    """The record of a crop to detector ``rows`` and ``cols``, as [start, stop) pixel bounds."""
    r, c = range(*rows.indices(detector.nv)), range(*cols.indices(detector.nu))
    return cut("cropped", rows=[r.start, r.stop], cols=[c.start, c.stop])


def combined_corrections(
    histories: Sequence[tuple[Correction, ...]], views: list[int]
) -> tuple[Correction, ...]:
    """The corrections every scan shares; differing histories kept per input in order."""
    first = histories[0]
    if all(history == first for history in histories):
        return first
    from tomojax.corrections import Correction  # imports JAX: only when needed

    shared = tuple(c for c in first if all(c in history for history in histories))
    record = Correction(
        "combine",
        {"views": [*views]},
        {"inputs": [[c.to_dict() for c in history] for history in histories]},
    )
    return (*shared, record)
