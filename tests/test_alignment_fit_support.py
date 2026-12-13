"""Known-depth layers and the translations that a tilted projection cannot distinguish."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tests._checks import mapping
import tomojax as tj
from tomojax.alignment import AlignConfig
from tomojax.geometry import grid_volume_origin

FIT = AlignConfig(
    levels=(1,),
    resolution=48,
    max_voxels=100_000,
    iterations=1,
    refine_iterations=0,
    image_iterations=2,
    initial_image_iterations=1,
)


def tilted_sheet():
    """Analytic line integrals of one textured sheet on a rolled, off-center detector."""
    angles = np.arange(60) * 6.0
    grid = tj.Grid(41, 43, 81, 1.1, 1.2, 1.0, vol_center=(4.0, -3.0, 5.0))
    detector = tj.Detector(93, 79, 1.1, 1.3, (2.5, -1.5))
    geometry = tj.LaminographyGeometry(grid, detector, angles, tilt=39, detector_roll=17)
    y, x = np.indices((detector.nv, detector.nu))
    xx = (x - (detector.nu - 1) / 2) * detector.du
    vv = (y - (detector.nv - 1) / 2) * detector.dv
    angle = np.deg2rad(geometry.detector_roll)
    panel = np.array(
        [
            np.cos(angle) * xx - np.sin(angle) * vv + detector.center[0],
            np.sin(angle) * xx + np.cos(angle) * vv + detector.center[1],
        ]
    )
    heights = 15.0
    frames = []
    points = []
    for view in range(len(angles)):
        pose = np.asarray(geometry.pose_matrix(view))[[0, 2], :3]
        xy = np.linalg.solve(pose[:, :2], panel.reshape(2, -1) - pose[:, 2:3] * heights)
        x, y = xy
        signal = 1 + 0.3 * np.sin(x / 2.2) * np.cos(y / 3.3) + 0.1 * np.cos((x - 2 * y) / 4.3)
        frames.append(signal.reshape(detector.nv, detector.nu))
        points.append(xy[:, [0, detector.nu - 1, -detector.nu, -1]])
    return (
        tj.Scan(np.asarray(frames, np.float32), geometry),
        np.concatenate(points, axis=1),
        heights,
    )


def test_default_fit_covers_the_rays_at_the_observed_layer():
    scan, corners, z = tilted_sheet()
    fit = tj.align(scan, config=FIT)
    work = fit.grid
    assert work is not None
    assert fit.scan.grid == scan.grid
    lo = np.asarray(grid_volume_origin(work)) - np.array([work.vx, work.vy, work.vz]) / 2
    hi = lo + np.array([work.nx * work.vx, work.ny * work.vy, work.nz * work.vz])
    assert np.all(corners.min(axis=1) >= lo[:2]) and np.all(corners.max(axis=1) <= hi[:2])
    assert lo[2] <= z <= hi[2]
    assert hi[2] - lo[2] < scan.grid.nz * scan.grid.vz
    assert mapping(fit.info["depth_reference"])["unresolved_shears"] == 0


@pytest.mark.parametrize("polarity", [-1.0, 1.0])
def test_projected_mass_recovers_depth_and_width_above_a_sloping_background(polarity):
    # The full projection of a translated 3D Gaussian is a 2D Gaussian with
    # transformed covariance. The independently known axial half-width is 3 sigma.
    detector = tj.Detector(101, 109, 1, 1)
    g = tj.LaminographyGeometry(
        tj.Grid(30, 30, 30, 1, 1, 1), detector, np.arange(0, 360, 9), tilt=41
    )
    panel = np.array([g.pose_matrix(i) for i in range(len(g.angles))])[:, [0, 2]]
    y, x = np.indices((detector.nv, detector.nu))
    x -= detector.nu // 2
    y -= detector.nv // 2
    rays = np.array([x, y]).reshape(2, -1)
    frames = []
    for pose in panel:
        r = pose[:, :3]
        delta = rays - (r @ np.array([3, -4, 7]))[:, None]
        covariance = r @ np.diag([16.0, 25.0, 36.0]) @ r.T
        density = np.exp(-0.5 * (delta * np.linalg.solve(covariance, delta)).sum(axis=0)) / np.sqrt(
            np.linalg.det(covariance)
        )
        frames.append(polarity * density.reshape(x.shape) + 2e-5 * x - 4e-5 * y + 0.1)
    work = tj.align(tj.Scan(np.asarray(frames, np.float32), g), config=FIT).grid
    assert work is not None
    low = grid_volume_origin(work)[2] - work.vz / 2
    # The surfaces must include the finite mass out to three standard deviations.
    assert low <= 7 - 18 and low + work.nz * work.vz >= 7 + 18


def test_missing_survey_pixels_leave_the_inputs_intact():
    scan, _, z = tilted_sheet()
    frames = np.asarray(scan.projections).copy()
    frames[::4, 17:20, 33:35] = np.nan
    frames[5] = np.nan
    fit = tj.align(tj.Scan(frames, scan.geometry), config=FIT)
    work = fit.grid
    assert work is not None and np.prod(work.shape) <= FIT.max_voxels
    origin_z = grid_volume_origin(work)[2] - work.vz / 2
    assert origin_z <= z <= origin_z + work.nz * work.vz
    assert np.isnan(frames[5]).all() and np.isnan(frames[::4, 17:20, 33:35]).all()


def test_separated_line_textures_report_the_unobservable_layer_motion():
    # Project the two layers analytically. Each texture measures motion normal
    # to its own lines. A change of their relative heights can be absorbed by
    # a different common detector translation in every view.
    scan, _, _ = tilted_sheet()
    poses = np.array([scan.geometry.pose_matrix(i) for i in range(len(scan.angles))])
    d = scan.detector
    v, u = np.indices((d.nv, d.nu))
    uv = np.stack(
        ((u - (d.nu - 1) / 2) * d.du + d.center[0], (v - (d.nv - 1) / 2) * d.dv + d.center[1])
    ).reshape(2, -1)
    normals = np.array([[0.8, 0.6], [-0.3, 1.0]])
    rng = np.random.default_rng(74691)
    frames = []
    for panel in poses[:, [0, 2], :3]:
        covectors = normals @ np.linalg.inv(panel[:, :2])
        frequencies = covectors @ uv - (covectors @ panel[:, 2])[:, None] * np.array([[7], [-4]])
        frames.append(
            (np.cos(0.4 * frequencies[0]) + 0.8 * np.sin(0.35 * frequencies[1])).reshape(u.shape)
        )
    signal = np.asarray(frames, np.float32)
    signal += rng.normal(0, 0.01, signal.shape).astype(np.float32)
    fit = tj.align(tj.Scan(signal, replace(scan.geometry, detector_roll=0)), config=FIT)
    ref = fit.info["depth_reference"]
    assert mapping(ref)["unresolved_shears"] == 1
    assert np.isfinite(mapping(ref)["motion_uncertainty_px"]).all()
    # Independently solve the motion that imitates lifting the first family by
    # one physical unit with the second fixed. Remove the rigid origin shared
    # with all other pose fits and check the reported reference on this mode.
    panel = poses[:, [0, 2], :3]
    covectors = normals @ np.linalg.inv(panel[:, :, :2])
    gain = (covectors @ panel[:, :, 2:3])[:, :, 0]
    gain[:, 1] = 0
    shift = np.linalg.solve(covectors, gain[:, :, None])[:, :, 0] / [d.du, d.dv]
    rigid = (panel / np.array([d.du, d.dv])[None, :, None]).reshape(-1, 3)
    motion = (shift.ravel() - rigid @ np.linalg.lstsq(rigid, shift.ravel(), rcond=None)[0]).reshape(
        -1, 2
    )
    weights = np.array(mapping(ref)["axis_weights"][0])
    offset = np.sum(
        weights
        * (motion * (fit.poses[:, 3:5] / [d.du, d.dv])).sum(axis=0)
        / np.sum(motion**2, axis=0)
    )
    # Detector noise and finite sampling perturb the measured wire directions.
    assert abs(offset) * np.sqrt(np.mean(np.sum(motion**2, axis=1))) < 0.01


def sheets(layers, *, views=72, tilt=35.0, seed=3):
    """Analytic projections of laterally infinite sheets, each a texture function at a height."""
    detector = tj.Detector(128, 96, 1, 1)
    geometry = tj.LaminographyGeometry(
        tj.Grid(128, 128, 96, 1, 1, 1), detector, np.arange(views) * 360 / views, tilt=tilt
    )
    poses = np.array([geometry.pose_matrix(i) for i in range(views)])[:, [0, 2]]
    v, u = np.indices((detector.nv, detector.nu))
    uv = np.stack((u - (detector.nu - 1) / 2, v - (detector.nv - 1) / 2)).reshape(2, -1)
    frames = np.zeros((views, detector.nv, detector.nu))
    for k, pose in enumerate(poses):
        for height, texture in layers:
            x, y = np.linalg.solve(pose[:, :2], uv - pose[:, 2:3] * height - pose[:, 3:4])
            frames[k] += texture(x, y).reshape(detector.nv, detector.nu)
    frames += np.random.default_rng(seed).normal(0, 0.02, frames.shape)
    return frames, poses, geometry


def waves(seed, count, low, high, amplitude=1.0):
    """A sum of plane waves with random directions and wavenumbers in [low, high] per pixel."""
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, np.pi, count)
    number = rng.uniform(low, high, count)
    phase = rng.uniform(0, 2 * np.pi, count)
    k = number[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    return (
        lambda x, y: amplitude
        * np.cos(np.outer(x, k[:, 0]) + np.outer(y, k[:, 1]) + phase).sum(axis=1)
        / np.sqrt(count)
    )


def test_a_periodic_sheet_keeps_a_thin_working_grid():
    # A lattice matches itself at many lags between opposite views. Only its
    # own layer, 6 pixels above the center, holds material.
    def lattice(x, y):
        return np.cos(2 * np.pi * x / 5) + np.cos(2 * np.pi * y / 5)

    frames, _, geometry = sheets([(6.0, lattice)])
    work = tj.align(tj.Scan(frames.astype(np.float32), geometry), config=FIT).grid
    assert work is not None
    low = grid_volume_origin(work)[2] - work.vz / 2
    assert low <= 6 <= low + work.nz * work.vz
    assert work.nz * work.vz < 30


def test_working_grid_reaches_smooth_material_far_from_the_textured_layer():
    # A dense smooth disc 40 pixels below a finely textured sheet has texture
    # only at its rim, too little power for the texture spectra to place it.
    def disc(x, y):
        return 3.0 * (x**2 + y**2 < 20**2)

    frames, _, geometry = sheets([(0.0, waves(1, 40, 0.5, 1.0)), (-40.0, disc)])
    work = tj.align(tj.Scan(frames.astype(np.float32), geometry), config=FIT).grid
    assert work is not None
    low = grid_volume_origin(work)[2] - work.vz / 2
    assert low <= -40 <= low + work.nz * work.vz
