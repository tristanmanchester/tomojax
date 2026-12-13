"""Keyword sets shared by tests that vary one option at a time."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypedDict

import jax
import numpy as np

import tomojax as tj
from tomojax.recon.api import MethodConfig


class ReconOptions(TypedDict, total=False):
    iterations: int
    tv_weight: float
    nonnegative: bool
    seed: int
    warm_start: bool
    config: MethodConfig


class PlacementOptions(ReconOptions, total=False):
    devices: list[jax.Device] | tuple[jax.Device, ...]


class Calibration(TypedDict, total=False):
    flats: float | np.ndarray
    darks: float | np.ndarray
    exposure_times: float
    flat_exposure_times: float


class LoadOptions(TypedDict, total=False):
    data_path: str | None
    angles_path: str | None
    image_key_path: str | None
    detector: tj.Detector
    angles: Sequence[float] | np.ndarray
    geometry: tj.geometry.ScanGeometry | tj.DeclaredGeometry
    grid: tj.Grid
    pixel_size: float | tuple[float, float]


class GeometryOptions(LoadOptions, total=False):
    apply_poses: bool
