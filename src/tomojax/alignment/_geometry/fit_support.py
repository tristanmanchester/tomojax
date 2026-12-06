"""Measure the working volume swept out by specimen texture on an oblique orbit."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from tomojax.geometry import Detector, Grid, grid_volume_origin
from tomojax.geometry.coverage import detector_axes, full_rotation

from .depth_profile import PatchSpectrum, matched_depths
from .depth_shear import DepthReference, depth_reference


@dataclass(frozen=True)
class FitSupport:
    """Measured working grid and the reference for unobservable layer motions."""

    grid: Grid
    reference: DepthReference


def survey_orbit(poses: np.ndarray, detector: Detector, grid: Grid) -> bool:
    """Whether the orbit observes patch depth from two directions at detector resolution."""
    ray = poses[:, 1, :3]
    height = abs(ray[:, 2])
    transverse = np.linalg.norm(ray[:, :2], axis=1)
    # A two-dimensional patch must survive projection onto the detector and a
    # displacement through the axial field must produce a resolvable disparity.
    return bool(
        min(detector.nu, detector.nv) * height.min() >= 8
        and transverse.min() * grid.nz * grid.vz >= max(detector.du, detector.dv)
        and full_rotation(np.rad2deg(np.arctan2(ray[:, 0], ray[:, 1])))
    )


def mass_interval(frames: np.ndarray, panel: np.ndarray, aspect: float) -> tuple[float, float]:
    """Estimate the axial extent of finite material from its projected second moments."""
    _, rows, columns = frames.shape
    y, x = np.mgrid[:rows, :columns].astype(float)
    x -= (columns - 1) / 2
    y = (y - (rows - 1) / 2) * aspect
    terms = np.array([np.ones_like(x), x, y, x * x, x * y, y * y]).reshape(6, -1)
    rim = (np.maximum(abs(x) / columns, abs(y) / (rows * aspect)) > 0.45).ravel()
    # Subtract the affine detector background fitted on the rim from every moment.
    basis = terms[:3, rim]
    weights = terms.copy()
    weights[:, rim] -= (terms @ terms[:3].T) @ np.linalg.pinv(basis @ basis.T) @ basis
    moments = np.array([weights @ (frame.ravel() - float(np.median(frame))) for frame in frames])
    mass, first = moments[:, 0], moments[:, 1:3]
    scale = np.mean(mass**2)
    if scale == 0:
        return 0.0, 0.0
    rotation = panel[:, :, :3]
    center = np.linalg.lstsq(
        (mass[:, None, None] * rotation).reshape(-1, 3),
        (first - mass[:, None] * panel[:, :, 3]).ravel(),
        rcond=None,
    )[0]
    # The covariance of a projected mass is R C R^T. Fit the six entries of C
    # without dividing by the flux of a truncated or nearly empty view.
    i, j = np.triu_indices(3)
    outer = np.eye(3)[i, :, None] * np.eye(3)[j, None, :]
    outer = (outer + outer.transpose(0, 2, 1)) / 2
    projected = rotation[:, None] @ outer @ rotation[:, None].transpose(0, 1, 3, 2)
    design = projected[:, :, [0, 0, 1], [0, 1, 1]].transpose(0, 2, 1) * mass[:, None, None] ** 2
    covariance = mass[:, None] * moments[:, 3:] - first[:, [0, 0, 1]] * first[:, [0, 1, 1]]
    fitted = np.linalg.lstsq(design.reshape(-1, 6), covariance.ravel(), rcond=None)[0]
    scatter = np.sqrt(np.mean((covariance - design @ fitted) ** 2)) / scale
    flux = abs(mass.mean())
    fraction = max(0.0, 1 - 2 * mass.std() / flux) if flux else 0.0
    return float(center[2]), float(3 * np.sqrt(max(0.0, fitted[-1] - 2 * scatter)) * fraction)


def _ray_corners(
    frames: np.ndarray, panel: np.ndarray, aspect: float, noise: np.ndarray
) -> np.ndarray:
    """Trace the bounding rectangles of resolved detector signal into specimen coordinates."""
    count, rows, columns = frames.shape
    corners = np.empty((count, 4, 3))
    for k, (frame, pose, sigma) in enumerate(zip(frames, panel, noise, strict=True)):
        image = gaussian_filter(frame, 1)
        low, high = np.percentile(image, [1, 99])
        # Bright and dark compact material can both sit on an unknown detector offset.
        background = np.median(np.r_[image[0], image[-1], image[:, 0], image[:, -1]])
        y, x = np.where(abs(image - background) > max(2 * sigma, 0.005 * (high - low)))
        u = np.array([x.min(), x.max()]) if len(x) else np.array([0, columns - 1])
        v = np.array([y.min(), y.max()]) if len(y) else np.array([0, rows - 1])
        uu, vv = np.meshgrid(u - (columns - 1) / 2, (v - (rows - 1) / 2) * aspect)
        corners[k] = (np.column_stack((uu.ravel(), vv.ravel())) - pose[:, 3]) @ pose[:, :3]
    return corners


def _depth_surfaces(
    frames: np.ndarray, panel: np.ndarray, aspect: float, slopes: np.ndarray, span: float
) -> tuple[PatchSpectrum, np.ndarray, np.ndarray]:
    """Estimate the two faces at the center and their inclinations across four field quadrants."""
    side = min(frames.shape[2], frames.shape[1] * aspect)
    center = PatchSpectrum.measure(frames, panel, aspect, np.zeros(2), 0.9 * min(frames.shape[1:]))
    bounds = center.bounds(slopes, span)
    positions = np.array([[0, 0], [-1, -1], [1, -1], [-1, 1], [1, 1]]) * (0.18 * side)
    samples = np.array(
        [
            PatchSpectrum.measure(frames, panel, aspect, point, 0.5 * side).bounds(slopes, span)
            for point in positions
        ]
    )
    design = np.column_stack((np.ones(len(positions)), positions))
    plane = np.linalg.lstsq(design, samples, rcond=None)[0]
    scatter = np.std(samples - design @ plane, axis=0, ddof=3)
    error = np.sqrt(np.diag(np.linalg.inv(design.T @ design))[1:, None]) * scatter
    surfaces = np.sign(plane[1:]) * np.maximum(0, abs(plane[1:]) - 2 * error)
    return center, bounds, surfaces


def _working_grid(
    native: Detector,
    resolution: int,
    max_voxels: int,
    radius: float,
    bounds: tuple[float, float],
    textured: float,
    axial: float,
    origin: np.ndarray,
) -> Grid:
    """Discretize the surveyed physical domain within the joint fit's existing budgets."""
    binning = max(1, math.ceil(max(native.nu, native.nv) / resolution))
    # A thin layer may need a wide field. Sample its depth at the projected
    # row pitch and its lateral extent at the available detector resolution.
    footprint = binning * max(native.du, native.dv)
    lateral = max(footprint, 2 * radius / resolution)
    # Keep the depth samples that resolve the textured layer and spread them
    # over any smooth material found beyond it.
    dz = max(footprint, binning * native.dv / axial) * max(1.0, (bounds[1] - bounds[0]) / textured)
    nx = 2 * math.ceil(radius / lateral) + 5
    bottom = math.floor(bounds[0] / dz - 0.5)
    top = math.ceil(bounds[1] / dz + 0.5)
    nz = top - bottom + 1
    # Anchor the sampled planes to physical coordinates so that a change in the
    # estimated specimen faces does not shift every plane by a fraction of a cell.
    center = (float(origin[0]), float(origin[1]), float(origin[2] + (bottom + top) * dz / 2))
    factor = 1
    while math.ceil(nx / factor) ** 2 * math.ceil(nz / factor) > max_voxels:
        factor += 1
    n, h = math.ceil(nx / factor), math.ceil(nz / factor)
    return Grid(n, n, h, lateral * nx / n, lateral * nx / n, dz * nz / h, vol_center=center)


def measure_support(
    frames: np.ndarray,
    poses: np.ndarray,
    detector: Detector,
    native: Detector,
    grid: Grid,
    roll: float,
    resolution: int,
    max_voxels: int,
) -> FitSupport | None:
    """Measure the lateral ray footprint between the two observed depth surfaces."""
    # Missing pixels carry zero precision in the subsequent pose fit. Extend
    # their nearest observation for the windowed spectra and spatial derivatives.
    observed = np.isfinite(frames)
    if not observed.all():
        keep = observed.any(axis=(1, 2))
        frames, poses, observed = frames[keep].copy(), poses[keep], observed[keep]
        if len(poses) < 3:
            return None
        for image, valid in zip(frames, observed, strict=True):
            if not valid.all():
                nearest = distance_transform_edt(
                    ~valid, return_distances=False, return_indices=True
                )
                image[~valid] = image[tuple(nearest[:, ~valid])]
    pitch = detector.du
    aspect = detector.dv / pitch
    cs, sn = detector_axes(roll)
    lab = poses[:, [0, 2], :].copy()
    origin = (
        np.asarray(grid_volume_origin(grid))
        + (np.array([grid.nx, grid.ny, grid.nz]) - 1) * np.array([grid.vx, grid.vy, grid.vz]) / 2
    )
    lab[:, :, 3] = (lab[:, :, 3] - detector.center + lab[:, :, :3] @ origin) / pitch
    panel = np.array([[cs, sn], [-sn, cs]]) @ lab
    slopes = np.linalg.solve(panel[:, :, :2], panel[:, :, 2:3])[:, :, 0]
    # Depth survey in survey-pixel units. At least one detector axis projects z.
    axial = np.linalg.norm(panel[:, :, 2], axis=1)
    span = min(
        detector.nv * aspect / np.median(axial),
        2 * grid.nz * grid.vz / pitch + 2 * abs(np.mean(panel[:, :, 3])),
    )
    center, bounds, surfaces = _depth_surfaces(frames, panel, aspect, slopes, span)
    difference = np.diff(np.diff(frames, axis=1), axis=2)
    noise = (
        np.median(abs(difference - np.median(difference, axis=(1, 2), keepdims=True)), axis=(1, 2))
        / 1.349
    )
    corners = _ray_corners(frames, panel, aspect, noise)
    beam = poses[:, 1, :3]
    extent = []
    for z, slope in zip(bounds, surfaces.T, strict=True):
        normal = np.r_[-slope, 1.0]
        with np.errstate(divide="ignore", invalid="ignore"):
            along = (z - corners @ normal) / (beam @ normal)[:, None]
        heights = corners[:, :, 2] + along * beam[:, None, 2]
        extent.append(np.clip(np.nan_to_num(heights, nan=z), -span / 2, span / 2))
    low, high = extent[0].min(), extent[1].max()
    middle, half = mass_interval(frames, panel, aspect)
    if half:
        low, high = min(low, middle - half), max(high, middle + half)
    # Texture spectra miss smooth material whose edges lie far from the central
    # layer, such as the walls of a bubble. Opposite views locate them directly.
    textured = (high - low) * pitch
    matched = matched_depths(frames, panel, aspect, span)
    if matched is not None:
        low, high = min(low, matched[0]), max(high, matched[1])
    radius = (
        max(
            np.max(
                abs(
                    corners[:, :, :2]
                    + ((z - corners[:, :, 2]) / beam[:, None, 2])[:, :, None] * beam[:, None, :2]
                )
            )
            for z in (low, high)
        )
        * pitch
    )
    measured = _working_grid(
        native,
        resolution,
        max_voxels,
        radius,
        (low * pitch, high * pitch),
        textured,
        float(np.median(axial)),
        origin,
    )
    reference = depth_reference(
        center, frames, panel, lab, noise, (pitch, detector.dv), (native.du, native.dv)
    )
    return FitSupport(measured, reference)
