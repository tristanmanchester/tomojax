"""Shared reconstruction types."""

from __future__ import annotations

from typing import Literal

DataTerm = Literal["absolute", "per_view_contrast"]
Regularizer = Literal["tv", "huber_tv"]


__all__ = ["DataTerm", "Regularizer"]
