"""Tilted rays link material in different depth bands and outside the lateral field."""

import numpy as np

from tests._checks import mapping, sequence
import tomojax as tj
from tomojax.recon import FISTAConfig


def test_truncated_foils_have_detail_at_their_measured_depths():
    # Analytic integrals through two extended foils, each with a different
    # sinusoidal thickness profile. Neither foil ends at the grid boundary.
    grid = tj.Grid(24, 24, 21, 1, 1, 1)
    detector = tj.Detector(24, 24, 1, 1)
    angles = np.arange(60) * 6
    geometry = tj.LaminographyGeometry(grid, detector, angles, tilt=35)
    u, v = np.meshgrid(np.arange(24) - 11.5, np.arange(24) - 11.5)
    y, x = np.indices((24, 24)) - 11.5
    truth = np.zeros(grid.shape)
    data = np.zeros((len(angles), *u.shape), np.float32)
    for h, freq in [(-3, np.array([0.75, 0.3])), (4, np.array([-0.5, 0.9]))]:
        truth[h + 10] = 0.07 + 0.05 * np.cos(freq[0] * x + freq[1] * y)
        for i in range(len(angles)):
            pose = np.asarray(geometry.pose_matrix(i))
            beam = pose[1, :3]
            start = u[..., None] * pose[0, :3] + v[..., None] * pose[2, :3]
            xy = start[..., :2] + (h - start[..., 2, None]) * beam[:2] / beam[2]
            # Integrate the cosine exactly between the two depth faces.
            sinc = np.sinc((freq @ beam[:2]) / (2 * np.pi * beam[2]))
            data[i] += (0.07 + 0.05 * sinc * np.cos(xy @ freq)) / abs(beam[2])
    volume = tj.reconstruct(tj.Scan(data, geometry), "fista").volume
    # The unmeasured plane mean is ambiguous. The distinct measured
    # modulations should each focus on the correct foil.
    for h in (-3, 4):
        pattern = truth[h + 10] - 0.07
        amplitudes = np.mean(volume[:, 3:-3, 3:-3] * pattern[3:-3, 3:-3], axis=(1, 2))
        assert np.argmax(amplitudes) == h + 10
    assert np.linalg.norm(volume - truth) < np.linalg.norm(truth)


def test_native_trial_reuses_the_whole_solves_depth_and_oblique_rays():
    grid = tj.Grid(13, 12, 81, 1.1, 1, 0.3, vol_center=(-0.1, 0.4, 0.6))
    detector = tj.Detector(15, 23, 1, 0.8, (0.3, -0.5))
    geometry = tj.LaminographyGeometry(
        grid, detector, np.arange(24) * 15, tilt=-40, detector_roll=18
    )
    truth = np.zeros(grid.shape, np.float32)
    truth[36:44, 4:8, 3:10] = 0.6
    truth[66:72, 2:10, 5:7] = -0.4
    data = np.asarray(tj.project(geometry, truth))
    scan = tj.Scan(data, geometry)
    cfg = FISTAConfig(iterations=5, tv_prox_iterations=2)
    full = tj.reconstruct(scan, "fista", config=cfg)
    selected = range(34, 47, 2)
    out = np.empty((len(selected), grid.ny, grid.nx), np.float32)
    trial = tj.reconstruct(scan, "fista", slices=selected, out=out, config=cfg)
    assert np.shares_memory(trial.volume, out)
    np.testing.assert_allclose(out, np.asarray(full.volume)[list(selected)], rtol=0, atol=1e-5)
    assert np.min(full.volume) < 0
    assert sequence(trial.info["solved_planes"])[0] > 0
    assert sequence(trial.info["solved_planes"])[1] < grid.nz
    assert trial.info["slab_stopping"] == sequence(full.info["slab_stopping"])[1:2]
    assert np.isfinite(mapping(trial.info["truncation"])["outside_grid"])
    assert np.isfinite(np.asarray(trial.info["resolved_tv_weight"]))

    # A one-plane request in the handover must use both neighbors, with the
    # same weights it had in the whole run even though it is the only output.
    edge = sequence(full.info["slab_stopping"])[1]["start"]
    boundary = tj.reconstruct(scan, "fista", slices=range(edge, edge + 1), config=cfg)
    assert len(sequence(boundary.info["slab_stopping"])) == 2
    np.testing.assert_allclose(boundary.volume[0], full.volume[edge], rtol=0, atol=1e-5)


def test_short_native_iteration_budget_preserves_the_compact_disk():
    simulation = tj.simulate(
        "lamino_disk", size=24, n_views=48, geometry="lamino", translation_sigma=0
    )
    result = tj.reconstruct(simulation.scan, "fista", iterations=20)
    truth = simulation.phantom
    # The previous whole-grid fit achieved 0.387. Stopping the wide background
    # after just 20 updates confounds exterior and interior and gives 0.467.
    assert np.linalg.norm(result.volume - truth) / np.linalg.norm(truth) < 0.39


def test_shifted_oblique_rays_localize_a_foil_at_the_edge_of_the_output():
    grid = tj.Grid(18, 18, 15, 1, 1, 1)
    detector = tj.Detector(22, 24, 1, 1, center=(0.75, -1.25))
    angles = np.arange(40) * 9.0
    geometry = tj.LaminographyGeometry(grid, detector, angles, tilt=40)
    poses = np.zeros((len(angles), 6))
    poses[:, 3] = 1.7 * np.sin(np.deg2rad(3 * angles))
    poses[:, 4] = 1.3 * np.cos(np.deg2rad(2 * angles))
    data = np.zeros((len(angles), detector.nv, detector.nu), np.float32)
    scan = tj.Scan(data, geometry).with_poses(poses)

    # Integrate a laterally unbounded cosine foil of thickness one, centered
    # at z=2. Its true modulation is the same at the center and both edges.
    u, v = np.meshgrid(np.arange(22) - 10.5 + 0.75, np.arange(24) - 11.5 - 1.25)
    frequency = np.array([0.85, 0.35])
    for i in range(len(data)):
        pose = np.asarray(scan.geometry.pose_matrix(i))
        ray = pose[1, :3]
        point = (u - pose[0, 3])[..., None] * pose[0, :3] + (v - pose[2, 3])[..., None] * pose[
            2, :3
        ]
        xy = point[..., :2] + (2 - point[..., 2, None]) * ray[:2] / ray[2]
        amplitude = 0.15 * np.sinc((frequency @ ray[:2]) / (2 * np.pi * ray[2]))
        data[i] = (0.18 + amplitude * np.cos(xy @ frequency)) / abs(ray[2])

    volume = np.asarray(tj.reconstruct(scan, "fista").volume)
    y, x = np.indices(grid.shape[1:]) - 8.5
    rim = np.maximum(abs(x), abs(y)) >= 7
    contrast = volume[:, rim].std(axis=1)
    assert contrast.argmax() == 9
    assert contrast[9] > 0.03
    # Four planes away the output boundary previously retained over one fifth
    # of the focused modulation on a plane with no material.
    assert contrast[5] < 0.05 * contrast[9]
