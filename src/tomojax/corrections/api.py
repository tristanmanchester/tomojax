"""Expert correction helpers for streaming row-slab pipelines."""

from __future__ import annotations

from ._rows import CorrectedRows, corrected_row_source, preview_window, raw_cache_bytes, slab_steps
from ._validation import check_rows, check_scan_steps, positive_finite, validated_views_per_batch

__all__ = [
    "CorrectedRows",
    "check_rows",
    "check_scan_steps",
    "corrected_row_source",
    "positive_finite",
    "preview_window",
    "raw_cache_bytes",
    "slab_steps",
    "validated_views_per_batch",
]
