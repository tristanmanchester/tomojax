"""Independent checks of the synthetic raw scans that the pipeline benchmark times."""

import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from pipeline_speed import scan_rays, true_geometry
import synthetic_scan as ss

# Motion of a few pixels and a degree or two at these small sizes, in 2,560-pixel units.
STRONG = json.dumps(
    {
        "x": [{"type": "sine", "amplitude": 200.0, "cycles": 2.0}],
        "z": [{"type": "jitter", "sigma": 100.0}],
        "alpha": [{"type": "sine", "amplitude": 2.0, "cycles": 1.0, "phase": 30.0}],
        "beta": [{"type": "jitter", "sigma": 1.0}],
        "center_u": [{"type": "offset", "value": 100.0}],
        "center_v": [{"type": "offset", "value": 50.0}],
        "tilt": [{"type": "offset", "value": 1.0}],
        "roll": [{"type": "offset", "value": 1.0}],
    }
)


def _inside(kind: str, local: np.ndarray) -> np.ndarray:
    """Density of the unit primitive at local points, written from its definition."""
    if kind == "gaussian":
        return np.exp(-0.5 * (local**2).sum(-1))
    if kind == "ellipsoid":
        return ((local**2).sum(-1) <= 1).astype(float)
    if kind == "cylinder":
        return (((local[..., :2] ** 2).sum(-1) <= 1) & (np.abs(local[..., 2]) <= 1)).astype(float)
    return (np.abs(local) <= 1).all(-1).astype(float)


@pytest.mark.parametrize("cone", [False, True])
@pytest.mark.parametrize("kind", ss.KINDS)
def test_line_integrals_match_quadrature_through_moved_objects(kind, cone):
    rng = np.random.default_rng(5)
    axes = Rotation.random(random_state=rng).as_matrix() * [5.0, 3.0, 7.0]
    prims = ss.Primitives.of(kind, np.asarray([2.0, -1.5, 1.0]), axes, 0.3)
    angles = np.array([0.0, 37.0, 151.0])
    tracks = {k: rng.normal(0, 1.5, 3) for k in ss.PER_VIEW}
    poses = ss.sample_poses(ss.stage_poses(angles, 20.0), tracks)
    distances = (60.0, 90.0) if cone else None
    rays = ss.lab_rays(poses, (1.5, -0.5), roll=4.0, cone=distances)
    renderer = ss.Renderer(prims, {0: rays}, 24, 20)
    actual = renderer.integrals(np.arange(3))
    t = np.linspace(-80, 80, 800001)
    for view, row, col in [(0, 9, 11), (1, 12, 8), (2, 6, 14), (1, 3, 3)]:
        pixel = rays.center[view] + (col - 11.5) * rays.u[view] + (row - 9.5) * rays.v[view]
        if cone:
            direction = pixel - rays.beam[view]
            direction /= np.linalg.norm(direction)
        else:
            direction = rays.beam[view]
        points = pixel + t[:, None] * direction
        local = (points - prims.center[0]) @ np.linalg.inv(axes).T
        expected = 0.3 * np.trapezoid(_inside(kind, local), t)
        assert actual[view, row, col] == pytest.approx(expected, rel=2e-3, abs=2e-3)


def test_object_motion_moves_the_projection():
    prims = ss.build_scene("particles", 4, 40, 32)
    still = {k: np.zeros(2) for k in ss.PER_VIEW}
    moved = still | {"x": np.array([3.0, 0.0]), "z": np.array([0.0, -2.0])}
    images = []
    for tracks in (still, moved):
        poses = ss.sample_poses(ss.stage_poses(np.zeros(2), 0.0), tracks)
        images.append(
            ss.Renderer(prims, {0: ss.lab_rays(poses, (0, 0))}, 40, 32).integrals(np.arange(2))
        )
    np.testing.assert_allclose(images[1][0, :, 3:], images[0][0, :, :-3], atol=1e-5)
    np.testing.assert_allclose(images[1][1, :-2], images[0][1, 2:], atol=1e-5)


def test_rig_poles_cross_the_beam_only_near_80_and_100_degrees():
    nu, nv = 64, 16
    truth = ss.make_truth(ss.Acquisition(nu, nv, 180), "rig", "none", "clean", 0)
    rays = {i: truth.rays(name) for i, name in enumerate(ss.FRAMES)}
    shadow = ss.Renderer(truth.primitives(), rays, nu, nv).integrals(np.arange(180)).max((1, 2))
    # Each pole stands 2.5 widths off axis with radius width / 25; one that will cross
    # the beam at angle c sits at lab x = -distance * sin(angle - c).
    angles, radius = np.arange(180.0), nu / 25
    x = np.stack([2.5 * nu * np.sin(np.deg2rad(angles - c)) for c in (80, 100)])
    inside = (np.abs(x) < nu / 2 - radius - 1).any(0)
    outside = (np.abs(x) > nu / 2 + radius + 1).all(0)
    assert inside.sum() > 10 and outside.sum() > 100
    assert (shadow[inside] > 0).all()
    assert (shadow[outside] == 0).all()


@pytest.mark.parametrize("geometry", ["parallel", "lamino", "cone"])
def test_true_geometry_in_tomojax_reproduces_the_true_rays(geometry):
    acquisition = {
        "parallel": ss.Acquisition(48, 40, 30),
        "lamino": ss.Acquisition(48, 40, 30, 360.0, "lamino", tilt=30.0),
        "cone": ss.Acquisition(48, 40, 30, 360.0, "cone", 0.0, 192.0, 288.0),
    }[geometry]
    truth = ss.make_truth(acquisition, "blobs", STRONG, "clean", 2)
    import tomojax as tj

    scan = tj.Scan(np.zeros((30, 40, 48), np.float32), true_geometry(truth))
    rms, worst, _ = ss.score(scan_rays(scan), truth.rays(), truth.landmarks())
    assert worst < 1e-4  # float32 rounding of the poses
    nominal, _, _ = ss.score(scan_rays(scan.with_poses(None)), truth.rays(), truth.landmarks())
    assert nominal > 0.5  # the motion is visible, so the check above can fail


def test_tomojax_projector_agrees_with_the_renderer():
    import tomojax as tj

    nu, nv = 48, 40
    truth = ss.make_truth(ss.Acquisition(nu, nv, 24), "blobs", STRONG, "clean", 7)
    rotation = Rotation.from_euler("xyz", [20, 35, -10], degrees=True).as_matrix()
    prims = ss.Primitives.concat(
        [
            ss.Primitives.of("ellipsoid", np.asarray([6, -4, 3]), rotation * [7, 4, 5], 0.05),
            ss.Primitives.of("box", np.asarray([-8, 5, -6]), rotation.T * [3, 5, 4], 0.04),
            ss.Primitives.of("cylinder", np.asarray([0, 9, 8]), rotation * [3, 3, 6], 0.06),
            ss.Primitives.of("gaussian", np.asarray([-5, -6, 6]), rotation * [3, 2, 2.5], 0.08),
        ]
    )
    grid = tj.Grid(64, 64, 48, 1.0, 1.0, 1.0)
    z, y, x = np.indices(grid.shape)
    points = np.stack([x - 31.5, y - 31.5, z - 23.5], -1)
    volume = np.zeros(grid.shape)
    offsets = np.stack(np.meshgrid(*[np.arange(4) / 4 - 0.375] * 3), -1).reshape(-1, 3)
    for k in range(len(prims)):  # each voxel's mean density from 4^3 samples
        inverse = np.linalg.inv(prims.axes[k]).T
        for offset in offsets:
            local = (points + offset - prims.center[k]) @ inverse
            volume += prims.density[k] * _inside(ss.KINDS[prims.kind[k]], local) / len(offsets)
    projected = np.asarray(tj.project(true_geometry(truth, grid), volume.astype(np.float32)))
    rendered = ss.Renderer(prims, {0: truth.rays()}, nu, nv).integrals(np.arange(24))
    norm = np.linalg.norm(rendered)
    error = np.linalg.norm(projected - rendered) / norm
    assert error < 0.1
    for flipped in (projected[:, ::-1], projected[..., ::-1]):
        assert np.linalg.norm(flipped - rendered) / norm > 3 * error


def test_dataset_loads_as_a_diad_scan_and_corrects_to_the_line_integrals(tmp_path):
    import tomojax as tj

    acquisition = ss.Acquisition(40, 24, 30)
    generated = ss.generate(tmp_path / "scan", acquisition, scene="beads", detector="clean", seed=1)
    with h5py.File(generated.path) as f:
        stack = f["entry/imaging/data"]
        assert stack.dtype == np.uint16 and stack.chunks == (1, 24, 40)
        assert stack.shape == (30 + 2 * (ss.FLATS + ss.DARKS), 24, 40)
    frames = tj.load_frames(generated.path)
    scan = frames.corrected()
    truth = ss.Truth.load(tmp_path / "scan")
    np.testing.assert_allclose(scan.angles, truth.acquisition.angles, atol=1e-9)
    rays = {i: truth.rays(name) for i, name in enumerate(ss.FRAMES)}
    clean = ss.Renderer(truth.primitives(), rays, 40, 24).integrals(np.arange(30))
    difference = np.asarray(scan.held().projections) - clean
    assert clean.max() > 0.3
    assert np.abs(np.median(difference)) < 1e-3
    assert np.std(difference) < 0.02  # Poisson noise at 60,000 counts


def test_motion_is_deterministic_zero_mean_and_scaled():
    terms = ss.motion_spec("mixed")
    a, offsets = ss.motion_tracks(terms, 500, 0.25, 9)
    b, _ = ss.motion_tracks(terms, 500, 0.25, 9)
    c, _ = ss.motion_tracks(terms, 500, 0.25, 10)
    for axis in ss.PER_VIEW:
        np.testing.assert_array_equal(a[axis], b[axis])
        assert abs(a[axis].mean()) < 1e-12
    assert not np.array_equal(a["x"], c["x"])
    assert offsets["center_u"] == pytest.approx(0.25 * 12.5)
    assert offsets["roll"] == pytest.approx(0.25)


def test_a_failed_stage_fails_the_benchmark_run_and_names_it(tmp_path, capsys):
    import pipeline_speed

    ss.generate(tmp_path / "scan", ss.Acquisition(40, 24, 30), scene="blobs", seed=1)
    status = pipeline_speed.main(
        [
            str(tmp_path / "scan"),
            "--stages",
            "load",
            "correct",
            "align",
            "--fit",
            "no-such-fit",
            "--repeats",
            "1",
            "--gpus",
            "1",
        ]
    )
    out, err = capsys.readouterr()
    rows = [json.loads(line) for line in out.splitlines() if line[:1] == "{"]
    assert status == 1
    assert [row["stage"] for row in rows] == ["load", "correct", "declared", "align"]
    assert rows[-1]["fit"] == "no-such-fit" and "error" in rows[-1]
    assert "failed in stage align (no-such-fit), repeat 0" in err
