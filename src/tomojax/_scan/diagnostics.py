"""Typed views of the records shared by live and reloaded results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class AutomaticSelection:
    """Why reconstruction chose a method and what limits that choice."""

    method: str
    reason: str
    status: str
    reasons: tuple[str, ...]
    center_status: str | None

    @classmethod
    def from_record(cls, record: object) -> AutomaticSelection | None:
        if not isinstance(record, Mapping):
            return None
        return cls(
            method=record["method"],
            reason=record["reason"],
            status=record["status"],
            reasons=tuple(record["reasons"]),
            center_status=record.get("center_status"),
        )


@dataclass(frozen=True)
class CenterDiagnostics:
    """Measurements from a center fit. Each estimator supplies a subset."""

    estimator: str | None
    focus_px: float | None
    agreement: float | None
    overlap_px: float | None
    pair_scatter_px: float | None
    row_slope_px_per_row: float | None
    consistency_pvalue: float | None

    @classmethod
    def from_record(cls, record: object) -> CenterDiagnostics | None:
        if not isinstance(record, Mapping):
            return None
        return cls(
            estimator=record.get("estimator"),
            focus_px=record.get("focus_px"),
            agreement=record.get("agreement"),
            overlap_px=record.get("overlap_px"),
            pair_scatter_px=record.get("pair_scatter_px"),
            row_slope_px_per_row=record.get("row_slope_px_per_row"),
            consistency_pvalue=record.get("consistency_pvalue"),
        )
