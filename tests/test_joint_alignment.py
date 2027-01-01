"""The joint volume and per-view pose fit behind automatic tj.align."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from tests._checks import mapping, required
import tomojax as tj
from tomojax.alignment import AlignConfig
from tomojax.alignment._joint import (  # check-public-imports: allow-private
    EdgeFilter,
    MotionPrior,
    fit_poses,
)
from tomojax.alignment._joint._operators import Operators  # check-public-imports: allow-private
from tomojax.alignment._joint._projection import (  # check-public-imports: allow-private
    rigid_gauge,
)
from tomojax.core.joseph import forward_project_planes, plane_coefficients, plane_weighted_diagonal
from tomojax.core.poses import posed
from tomojax.geometry import stack_view_poses

from . import _joint_stacks as js


def _laminography(*, nx=5, ny=4, nz=3, nu=7, nv=6, views=4, tilt=-30.0):
    grid = tj.Grid(nx, ny, nz, 1.0, 1.1, 0.9)
    detector = tj.Detector(nu, nv, 1.0, 1.0)
    angles = np.linspace(0, 360, views, endpoint=False)
    geometry = tj.LaminographyGeometry(grid, detector, angles, tilt=tilt)
    return grid, detector, geometry, angles


@pytest.mark.numerical
@pytest.mark.parametrize("backend", ["jax", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize("tilt", [-30.0, 0.0])
@pytest.mark.slow
def test_weighted_diagonal_is_the_explicit_matrix_diagonal(backend, interpolation, tilt):
    # Axial parallel beam (tilt 0) has whole planes the cubic footprint reaches and a
    # linear one does not; a linear diagonal for cubic rays is zero there.
    grid, detector, geometry, angles = _laminography(tilt=tilt)
    poses = jnp.asarray(stack_view_poses(geometry, len(angles)))
    cf = plane_coefficients(poses, grid, detector)
    rng = np.random.default_rng(3)
    sw = jnp.asarray(rng.uniform(0.2, 1.5, (len(angles), detector.nv, detector.nu)), jnp.float32)
    columns = []
    for k in range(grid.nx * grid.ny * grid.nz):
        unit = jnp.zeros(grid.nx * grid.ny * grid.nz, jnp.float32).at[k].set(1.0)
        volume = unit.reshape(grid.nz, grid.ny, grid.nx)
        columns.append(
            forward_project_planes(
                cf, volume, grid, detector, backend="jax", interpolation=interpolation
            )
        )
    matrix = jnp.stack(columns, -1)
    expected = jnp.sum((sw[..., None] * matrix) ** 2, axis=(0, 1, 2)).reshape(
        grid.nz, grid.ny, grid.nx
    )
    zeros = jnp.zeros((grid.nz, grid.ny, grid.nx), jnp.float32)
    got = plane_weighted_diagonal(
        cf, sw, zeros, grid, detector, backend=backend, interpolation=interpolation
    )
    np.testing.assert_allclose(got, expected, rtol=2e-5, atol=1e-6)
    # Every voxel the operator reaches has a positive preconditioner entry.
    assert np.all((np.asarray(got) > 0) == (np.asarray(expected) > 0))


@pytest.mark.gpu
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_weighted_diagonal_gather_matches_the_scatter(dtype):
    grid, detector, geometry, angles = _laminography(nx=19, ny=17, nz=13, nu=23, nv=21, views=7)
    cf = plane_coefficients(jnp.asarray(stack_view_poses(geometry, len(angles))), grid, detector)
    sw = jnp.asarray(np.random.default_rng(4).uniform(0, 1, (len(angles), 21, 23)), jnp.float32)
    start = jnp.full((grid.nz, grid.ny, grid.nx), 0.25, jnp.float32)
    with jax.enable_x64():
        sw, start = sw.astype(dtype), start.astype(dtype)
        cuda = plane_weighted_diagonal(cf, sw, start, grid, detector, backend="cuda")
        scatter = plane_weighted_diagonal(cf, sw, start, grid, detector, backend="jax")
    assert cuda.dtype == jnp.float32
    np.testing.assert_allclose(cuda, scatter, rtol=1e-4, atol=1e-6)


def _dense_constrained(h, constraints, rhs):
    k = constraints.shape[1]
    kkt = np.block([[h, constraints], [constraints.T, np.zeros((k, k))]])
    return np.linalg.solve(kkt, np.concatenate([rhs, np.zeros(k)]))[: len(rhs)]


@pytest.mark.parametrize("dofs", [2, 5])
@pytest.mark.parametrize("independent", [False, True])
def test_global_pose_solves_match_dense_constrained_systems(dofs, independent):
    views, k = 37, dofs
    rng = np.random.default_rng(5)
    gauge = rng.normal(size=(k * views, 6))
    with jax.enable_x64(True):
        prior = MotionPrior(
            views, gauge, knot_spacing=(10,) * k, delta=0.02, independent=independent
        )
        a = rng.normal(size=(views, k, k))
        blocks = np.einsum("nij,nkj->nik", a, a) + 0.5 * np.eye(k)
        w = rng.uniform(0.1, 2.0, (views - 1, k))  # one weight per link and column
        if independent:
            w.fill(0)
        rhs = rng.normal(size=k * views)
        f = np.zeros((k * views, k * views))
        for i in range(views):
            f[k * i : k * i + k, k * i : k * i + k] = blocks[i]
        diff = np.kron(np.diff(np.eye(views), axis=0), np.eye(k))
        laplacian = diff.T @ np.diag(w.reshape(-1)) @ diff
        u, g, c = (np.asarray(m) for m in (prior.U, prior.G, prior.C))
        q = np.eye(k * views) - u @ u.T
        expected = _dense_constrained(f + q @ laplacian @ q, g, rhs)
        got = prior.solve(prior.factor(jnp.asarray(blocks), jnp.asarray(w)), jnp.asarray(rhs))
        np.testing.assert_allclose(got, expected, rtol=1e-7, atol=1e-9)
        expected = _dense_constrained(f + laplacian, c, rhs)
        got = prior.innovation_solve(jnp.asarray(blocks), jnp.asarray(w), jnp.asarray(rhs))
        np.testing.assert_allclose(got, expected, rtol=1e-7, atol=1e-9)


def test_edge_smoothing_matches_zero_extended_gaussian_without_gpu_convolutions():
    shape = (2, 3, 9, 17)
    a = np.random.default_rng(7).normal(size=shape).astype(np.float32)
    sigma_u, sigma_v = 1.5, 4.0  # The vertical kernel extends beyond both edges.
    smooth = jax.jit(EdgeFilter((sigma_u, sigma_v), smoothing=1.0).smooth)
    expected = gaussian_filter(
        a, (sigma_u, sigma_v), axes=(-1, -2), radius=(5, 12), mode="constant"
    )
    np.testing.assert_allclose(smooth(a), expected, rtol=2e-6, atol=2e-7)
    assert "stablehlo.convolution" not in smooth.lower(a).as_text()


def test_full_panel_filter_matches_measured_weights_at_borders_and_padding_views():
    rng = np.random.default_rng(42)
    a, z = (jnp.asarray(rng.normal(size=(4, 3, 9, 17)), jnp.float32) for _ in range(2))
    weight = np.ones((4, 1, 9, 17), np.float32)
    weight[-1] = 0
    full = EdgeFilter((0.5, 0.75), full_panel=(9, 17))
    measured = EdgeFilter((0.5, 0.75))
    np.testing.assert_allclose(full.forward(a, weight), measured.forward(a, weight), atol=1e-6)
    np.testing.assert_allclose(full.transpose(z, weight), measured.transpose(z, weight), atol=1e-6)
    np.testing.assert_allclose(
        jnp.vdot(full.forward(a, weight), z), jnp.vdot(a, full.transpose(z, weight)), atol=2e-5
    )


def test_edge_filter_transpose_is_exact_with_masks_and_odd_sizes():
    rng = np.random.default_rng(6)
    shape = (3, 13, 17)
    precision = rng.uniform(0, 1, shape).astype(np.float32)
    precision[precision < 0.2] = 0
    precision[1, 4] = 0  # an unobserved row
    a, z = (jnp.asarray(rng.normal(size=shape), jnp.float32) for _ in range(2))
    h = EdgeFilter((0.5, 0.75))
    left = float(jnp.vdot(h.forward(a, precision), z))
    right = float(jnp.vdot(a, h.transpose(z, precision)))
    assert abs(left - right) <= 2e-5 * max(abs(left), 1.0)


@pytest.mark.numerical
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_parallel_pose_columns_match_finite_differences_at_nonzero_poses(interpolation):
    grid, detector, geometry, angles = _laminography(
        nx=9, ny=8, nz=7, nu=13, nv=11, views=3, tilt=-37.0
    )
    nominal = np.array(stack_view_poses(geometry, len(angles)))
    nominal[:, :3, 3] = [[0.27, 0.3, -0.42], [-0.39, 0.7, 0.11], [0.17, -0.2, 0.31]]
    rng = np.random.default_rng(118)
    volume = jnp.asarray(rng.uniform(0.1, 1.0, (grid.nz, grid.ny, grid.nx)), jnp.float32)
    with jax.enable_x64(True):
        ops = Operators(
            grid,
            detector,
            nominal,
            lever=5.0,
            native=(0.7, 0.9),
            batch_size=3,
            interpolation=interpolation,
        )
        q = jnp.asarray(rng.uniform(-0.2, 0.2, (len(angles), ops.dofs)), jnp.float32)
        raw = ops.columns(ops.nominal, q, ops.valid, volume)
        for k in range(ops.dofs):
            direction = np.zeros((len(angles), ops.dofs), np.float32)
            direction[:, k] = 0.001
            plus = ops.project(ops.coefficients(ops.nominal, q + direction, ops.valid), volume)
            minus = ops.project(ops.coefficients(ops.nominal, q - direction, ops.valid), volume)
            difference = (np.asarray(plus) - np.asarray(minus)) / 0.002
            exact = np.asarray(raw[:, 1 + k])
            relative = np.linalg.norm(exact - difference) / np.linalg.norm(exact)
            assert relative < 0.02, (k, relative)


@pytest.mark.numerical
@pytest.mark.parametrize("column_dtype", [jnp.float16, jnp.float32])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_parallel_image_pose_cross_blocks_use_the_matched_transpose(column_dtype, interpolation):
    grid, detector, geometry, angles = _laminography()
    nominal = np.asarray(stack_view_poses(geometry, len(angles)))
    rng = np.random.default_rng(119)
    with jax.enable_x64(True):
        ops = Operators(
            grid,
            detector,
            nominal,
            lever=4.0,
            native=(0.7, 0.9),
            batch_size=3,
            interpolation=interpolation,
        )
        q = ops.pad_poses(rng.normal(0, 0.1, (len(angles), ops.dofs)))
        volume = jnp.asarray(rng.normal(size=ops.shape), jnp.float32)
        weights = rng.uniform(0, 1, (len(angles), detector.nv, detector.nu))
        weights[weights < 0.2] = 0
        sw = ops.pad_images(weights)
        # Compressed and full-precision columns must have the same transpose semantics.
        columns = jnp.asarray(
            rng.normal(size=(ops.padded_n, ops.dofs, detector.nv, detector.nu)), column_dtype
        )
        p = jnp.asarray(rng.normal(size=len(angles) * ops.dofs), jnp.float64)
        _, cross = js.weighted_forward(ops, q, volume, sw, columns)
        back = js.pose_back(ops, q, sw, columns, p)
        left = float(jnp.vdot(p, cross))
        right = float(jnp.vdot(volume.astype(jnp.float64), back.astype(jnp.float64)))
        assert abs(left - right) < 2e-5 * max(abs(left), abs(right), 1)


@pytest.mark.numerical
def test_pose_normal_blocks_use_the_same_columns_as_the_schur_operator():
    """A different Gram precision can make the nominally SPD Schur system indefinite."""
    grid, detector, geometry, angles = _laminography()
    nominal = np.asarray(stack_view_poses(geometry, len(angles)))
    rng = np.random.default_rng(122)
    with jax.enable_x64(True):
        ops = Operators(grid, detector, nominal, lever=4.0, native=(0.7, 0.9), batch_size=3)
        q = ops.pad_poses(rng.normal(0, 0.1, (len(angles), ops.dofs)))
        volume = jnp.asarray(rng.uniform(0.1, 1.0, ops.shape), jnp.float32)
        measured = ops.pad_images(rng.normal(size=(len(angles), detector.nv, detector.nu)))
        precision = rng.uniform(0.1, 1.0, measured.shape).astype(np.float32)
        precision[ops.n :] = 0
        _, _, sw, cached, score, blocks, *_ = js.linearize(
            ops, q, volume, measured, jnp.asarray(precision), 100.0
        )
        prediction = ops.project(ops.coefficients(ops.nominal, q, ops.valid), volume)
        # Each view's precision-weighted offset and row ramp are eliminated (no
        # pixel reaches the robust tail at this delta): an independent lstsq.
        error = np.asarray(prediction - measured, np.float64)[: ops.n]
        rows = np.repeat(np.linspace(-1, 1, detector.nv), detector.nu)
        design = np.stack([np.ones_like(rows), rows], 1)
        for view, w in enumerate(np.sqrt(precision[: ops.n])):
            fit = np.linalg.lstsq(design * w.ravel()[:, None], error[view].ravel() * w.ravel())[0]
            error[view] -= (design @ fit).reshape(error.shape[1:])
        residual = np.asarray(sw, np.float64)[: ops.n] * error
        columns = np.asarray(cached, np.float64)[: ops.n]
        expected_score = np.einsum("nkvu,nvu->nk", columns, residual).ravel()
        expected_blocks = np.einsum("nkvu,nlvu->nkl", columns, columns)
        # The fused column kernel and separate projection can differ by a few
        # FP32 ulps; compare the score norm, not cancellation-prone entries.
        score_error = np.linalg.norm(np.asarray(score) - expected_score)
        relative_score_error = score_error / np.linalg.norm(expected_score)
        assert relative_score_error < 2e-6, relative_score_error
        np.testing.assert_allclose(blocks, expected_blocks, rtol=2e-7, atol=1e-8)


def test_rigid_gauge_reproduces_one_shared_object_transform():
    from scipy.linalg import expm
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(120)
    nominal = np.tile(np.eye(4), (7, 1, 1))
    nominal[:, :3, :3] = Rotation.random(7, random_state=rng).as_matrix()
    nominal[:, :3, 3] = rng.normal(size=(7, 3))
    lever, native = 11.0, (0.6, 1.1)
    epsilon = 1e-5
    with jax.enable_x64(True):
        scales = jnp.asarray([1 / lever] * 3 + list(native))
        columns = rigid_gauge(nominal, np.asarray([1 / lever] * 3 + list(native))).reshape(7, 5, 6)
        for axis in range(6):
            generator = np.zeros((4, 4))
            if axis < 3:
                vector = np.eye(3)[axis]
                generator[:3, :3] = np.array(
                    [
                        [0, -vector[2], vector[1]],
                        [vector[2], 0, -vector[0]],
                        [-vector[1], vector[0], 0],
                    ]
                )
            else:
                generator[axis - 3, 3] = 1
            reference = (
                nominal @ expm(-epsilon * generator) - nominal @ expm(epsilon * generator)
            ) / (2 * epsilon)
            positive = posed(jnp.asarray(nominal), epsilon * columns[:, :, axis], scales)
            negative = posed(
                jnp.asarray(nominal), jnp.asarray(-epsilon * columns[:, :, axis]), scales
            )
            actual = np.asarray((positive - negative) / (2 * epsilon))
            np.testing.assert_allclose(actual[:, :3, :3], reference[:, :3, :3], atol=1e-8)
            np.testing.assert_allclose(actual[:, [0, 2], 3], reference[:, [0, 2], 3], atol=1e-8)


def test_pose_composition_preserves_geometry_with_reduced_default_matmul_precision():
    """CUDA must not quantize nominal poses through TF32 or bfloat16 products."""
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(121)
    nominal = np.tile(np.eye(4), (11, 1, 1)).astype(np.float32)
    nominal[:, :3, :3] = Rotation.random(11, random_state=rng).as_matrix()
    nominal[:, :3, 3] = rng.normal(size=(11, 3))
    lever, native = 64.0, (0.7, 0.9)
    calculate = jax.jit(
        lambda n, q: posed(n, q, jnp.asarray([1 / lever] * 3 + list(native), q.dtype))
    )
    with jax.default_matmul_precision("bfloat16"):
        zero = np.asarray(calculate(jnp.asarray(nominal), jnp.zeros((11, 5), jnp.float32)))
        np.testing.assert_array_equal(zero, nominal)
        q = rng.normal(0, 0.7, (11, 5)).astype(np.float32)
        actual = np.asarray(calculate(jnp.asarray(nominal), jnp.asarray(q)))
    expected = nominal.astype(np.float64).copy()
    correction = Rotation.from_euler("YXZ", q[:, [1, 0, 2]].astype(np.float64) / lever)
    expected[:, :3, :3] = expected[:, :3, :3] @ correction.as_matrix()
    expected[:, 0, 3] += native[0] * q[:, 3]
    expected[:, 2, 3] += native[1] * q[:, 4]
    np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=2e-7)


@pytest.mark.parametrize("frame", ["detector", "object"])
@pytest.mark.parametrize("tilt", [0.0, -31.0])
def test_public_joint_alignment_composes_saved_nested_poses(monkeypatch, tmp_path, frame, tilt):
    """The solver fits an increment; the public result stores complete physical poses."""
    from scipy.spatial.transform import Rotation

    # check-public-imports: allow-private
    from tomojax._data.geometry_meta import AugmentedGeometry
    from tomojax._workflow import smooth_alignment as _smooth_alignment

    grid, detector, _, angles = _laminography(views=5)
    calibrated = (
        tj.ParallelGeometry(grid, detector, angles, detector_roll=0.3)
        if tilt == 0
        else tj.LaminographyGeometry(grid, detector, angles, tilt=tilt, detector_roll=0.3)
    )
    rng = np.random.default_rng(123)
    inner, outer, increment = (
        rng.normal(size=(len(angles), 6)) * [0.04, 0.03, 0.02, 0.3, 0.2, 0.1] for _ in range(3)
    )
    increment[:, 5] = 0  # parallel rays cannot fit translation along their beam
    nested = AugmentedGeometry(AugmentedGeometry(calibrated, inner, frame), outer, "detector")
    scan = tj.Scan(np.ones((len(angles), detector.nv, detector.nu), np.float32), nested)
    tj.save(tmp_path / "input.nxs", scan)
    scan = tj.load(tmp_path / "input.nxs")
    before = np.asarray(stack_view_poses(scan.geometry, len(angles)), np.float64)
    expected = before.copy()
    expected[:, :3, :3] = (
        before[:, :3, :3] @ Rotation.from_euler("YXZ", increment[:, [1, 0, 2]]).as_matrix()
    )
    expected[:, :3, 3] += increment[:, [3, 5, 4]]
    record = {
        "fit": ["translations", "rotations"],
        "calibration": {},
        "detector_binning": 1,
        "levels": [{"status": "step_budget_reached", "stacks": {"placement": {}}}],
        "refinement": {"status": "pose_steps_below_tolerance"},
        "disturbance_score": [0.0] * len(angles),
        "report": {"isolated_views": [], "unusual_views": [], "advisories": []},
    }

    def fit(
        projections,
        nominal,
        working,
        current_detector,
        *,
        fit,
        initial_center,
        keep_grid,
        frames,
        detector_roll,
        config=None,
        view_positions,
        disturbance_positions,
        schedule,
        depth_reference,
        sample_geometry,
    ):
        assert depth_reference is None
        measured = sample_geometry(np.array([1, 3]), 1, (detector.nv, detector.nu))
        np.testing.assert_allclose(stack_view_poses(measured, 2), before[[1, 3]], atol=5e-7)
        assert initial_center == 0
        assert disturbance_positions is None
        assert fit == ("translations", "rotations")
        assert frames is None and detector_roll == 0.3 and view_positions is None
        assert schedule.detector_binning == 1
        assert projections is scan.projections
        assert working == grid and current_detector == detector and keep_grid is False
        np.testing.assert_allclose(nominal, before, atol=5e-7)
        return np.zeros((grid.nz, grid.ny, grid.nx), np.float32), grid, increment, record

    monkeypatch.setattr(_smooth_alignment, "fit_poses", fit)
    aligned = tj.align(scan, fit=("translations", "rotations"))
    assert aligned.scan.projections is scan.projections
    assert aligned.scan.detector == detector and aligned.scan.grid == grid
    assert aligned.info == {
        **{key: value for key, value in record.items() if key != "disturbance_score"},
        "disturbed_views": {
            "score": [0.0] * len(angles),
            "ranges": [],
            "angles": [],
            "message": None,
        },
        "method": "joint",
        "calibration": {},
        "placement": {"devices": (), "strategy": "resident", "retries": {}},
    }
    np.testing.assert_allclose(
        stack_view_poses(aligned.scan.geometry, len(angles)), expected, atol=2e-6
    )
    np.testing.assert_allclose(required(aligned.poses), required(aligned.scan.poses), atol=1e-7)
    tj.save(tmp_path / "aligned.nxs", aligned)
    loaded = tj.load(tmp_path / "aligned.nxs")
    np.testing.assert_allclose(stack_view_poses(loaded.geometry, len(angles)), expected, atol=2e-6)


def _moving_scan(slip=0.0, wobble_deg=0.0, jitter=0.0):
    grid = tj.Grid(28, 28, 20, 1.0, 1.0, 1.0)
    detector = tj.Detector(40, 32, 1.0, 1.0)
    views = 90
    angles = np.linspace(0, 360, views, endpoint=False)
    geometry = tj.LaminographyGeometry(grid, detector, angles, tilt=-30)
    z, y, x = np.mgrid[:20, :28, :28]
    volume = np.zeros((20, 28, 28), np.float32)
    for cz, cy, cx, r, mu in ((10, 10, 9, 5, 1.0), (8, 17, 18, 4, 0.6), (13, 19, 8, 3, 1.4)):
        volume[(z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2 <= r * r] = mu
    table = np.zeros((views, 6))
    table[45:, 3] = slip
    phase = np.deg2rad(angles)
    table[:, 0] = wobble_deg * np.sin(3 * phase)  # the public table is in degrees
    table[:, 1] = wobble_deg * np.cos(2 * phase + 0.5)
    if jitter:  # each view's own shift, independent of its neighbors'
        table[:, 3:5] += np.random.default_rng(11).uniform(-jitter, jitter, (views, 2))
    empty = tj.Scan(np.zeros((views, 32, 40), np.float32), geometry)
    projections = np.array(tj.project(empty.with_poses(table).geometry, volume))
    projections += np.random.default_rng(7).normal(0, 0.01, projections.shape).astype(np.float32)
    truth = np.asarray(stack_view_poses(empty.with_poses(table).geometry, views))
    return projections, np.asarray(stack_view_poses(geometry, views)), grid, detector, truth


def _landmark_error(estimated, truth, grid):
    """RMS detector-pixel error of eight landmarks after one common rigid motion."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    marks = np.stack(np.meshgrid(*[[-0.3, 0.3]] * 3, indexing="ij"), -1).reshape(-1, 3)
    marks = marks * np.array([grid.nx, grid.ny, grid.nz])

    def pixels(m, p):
        return (np.einsum("nij,kj->nki", m[:, :3, :3], p) + m[:, None, :3, 3])[..., [0, 2]]

    target = pixels(truth, marks)

    def residual(par):
        moved = marks @ Rotation.from_rotvec(par[:3]).as_matrix().T + par[3:]
        return (pixels(estimated, moved) - target).ravel()

    fit = least_squares(residual, np.zeros(6))
    return float(np.sqrt(np.mean(residual(fit.x).reshape(-1, 2) ** 2) * 2))


@pytest.mark.numerical
@pytest.mark.slow
def test_pose_fit_recovers_a_slip_and_keeps_a_clean_scan_still():
    projections, nominal, grid, detector, _ = _moving_scan(slip=1.5)
    _, _, table, record = fit_poses(projections, nominal, grid, detector)
    # The signed step: a fit with the slip's direction reversed must fail.
    assert table is not None
    jumps = np.diff(table[:, 3])
    assert abs(jumps[44] - 1.5) < 0.15, record["levels"][-1]["status"]
    assert np.median(np.abs(np.delete(jumps, 44))) < 0.05
    projections, nominal, grid, detector, _ = _moving_scan()
    _, _, table, record = fit_poses(projections, nominal, grid, detector)
    assert table is not None
    lever = record["lever"]  # native pixels per degree; the table's rotations are radians
    assert np.sqrt(np.mean(table[:, 3:5] ** 2)) < 0.05
    assert np.sqrt(np.mean((lever * np.degrees(table[:, :3])) ** 2)) < 0.05


@pytest.mark.numerical
@pytest.mark.slow
def test_independent_motion_follows_per_view_jitter_and_smooth_motion_does_not():
    # Up to 0.6 px of independent shift in every view: the default follows it, while
    # motion="smooth" treats it as error that is not motion and leaves it.
    projections, nominal, grid, detector, truth = _moving_scan(jitter=0.6)
    geometry = tj.LaminographyGeometry(
        grid, detector, np.linspace(0, 360, len(nominal), endpoint=False), tilt=-30
    )
    empty = tj.Scan(np.zeros_like(projections), geometry)
    before = _landmark_error(nominal, truth, grid)
    errors = {}
    for motion in ("independent", "smooth"):
        config = AlignConfig(motion=motion)
        _, _, table, _ = fit_poses(projections, nominal, grid, detector, config=config)
        assert table is not None
        public = np.c_[np.degrees(table[:, :3]), table[:, 3:]]
        estimated = np.asarray(stack_view_poses(empty.with_poses(public).geometry, len(nominal)))
        errors[motion] = _landmark_error(estimated, truth, grid)
    assert errors["independent"] < 0.1 * before, (before, errors)
    assert errors["smooth"] > 0.5 * before, (before, errors)


@pytest.mark.numerical
@pytest.mark.slow
def test_pose_fit_is_exactly_covariant_with_the_data_scale():
    # The FP16 step storage must not see the data's units: 2**-17 brings the
    # largest projection to 1.3e-4, where FP16 values would be subnormal.
    projections, nominal, grid, detector, _ = _moving_scan(slip=1.5)
    volume, _, table, _ = fit_poses(projections, nominal, grid, detector)
    small, _, scaled, _ = fit_poses(projections * np.float32(2.0**-17), nominal, grid, detector)
    np.testing.assert_array_equal(scaled, table)
    np.testing.assert_array_equal(np.asarray(small) * np.float32(2.0**17), np.asarray(volume))


@pytest.mark.numerical
@pytest.mark.slow
def test_pose_fit_recovers_per_view_rotations():
    projections, nominal, grid, detector, truth = _moving_scan(wobble_deg=1.0)
    geometry = tj.LaminographyGeometry(
        grid, detector, np.linspace(0, 360, len(nominal), endpoint=False), tilt=-30
    )
    empty = tj.Scan(np.zeros_like(projections), geometry)
    _, _, table, _ = fit_poses(
        projections, nominal, grid, detector, fit=("translations", "rotations")
    )
    # The fit's table is in radians; the public one in degrees.
    assert table is not None
    public = np.c_[np.degrees(table[:, :3]), table[:, 3:]]
    estimated = np.asarray(stack_view_poses(empty.with_poses(public).geometry, len(nominal)))
    before, after = _landmark_error(nominal, truth, grid), _landmark_error(estimated, truth, grid)
    assert after < 0.1 and after < 0.2 * before, (before, after)


@pytest.mark.slow
@pytest.mark.numerical
def test_working_grid_follows_the_declared_geometry_not_the_pose_table():
    # A cone scan whose voxel equals the pixel footprint du / M exactly (M = 288 / 192 = 1.5).
    grid = tj.Grid(12, 12, 12, 1.0, 1.0, 1.0)
    detector = tj.Detector(12, 12, 1.5, 1.5)
    angles = np.linspace(0.0, 360.0, 12, endpoint=False)
    geometry = tj.ConeGeometry(grid, detector, angles, tj.ConeBeam(192, 288))
    z, y, x = np.mgrid[:12, :12, :12] - 5.5
    volume = (np.exp(-(x**2 + (y - 1) ** 2 + z**2) / 6) + 0.5 * (np.abs(x + 2) < 2)).astype(
        np.float32
    )
    scan = tj.Scan(np.asarray(tj.project(geometry, volume)), geometry)
    shapes = []
    for along_beam in (
        0.0,
        1.0,
        -1.0,
    ):  # one voxel either way along lab y: 0.5% of the source distance
        table = np.zeros((len(angles), 6))
        table[:, 5] = along_beam
        result = tj.align(scan.with_poses(table), fit="translations")
        assert result.grid is not None
        shapes.append(result.grid.shape)
    again = tj.align(result.scan, fit="translations")  # a fit restarted from its own end
    assert again.grid is not None
    shapes.append(again.grid.shape)
    assert shapes == [(12, 12, 12)] * 4


@pytest.mark.numerical
@pytest.mark.slow
def test_tilt_roll_and_rotations_together_keep_the_shared_angles():
    # A fine truth (ellipsoids on a grid twice as fine, projected on a detector twice as fine
    # and binned) with an axis tilt of -0.35 deg, a detector roll of 0.25 deg, per-view wobble
    # and translations. Fitting tilt, roll and per-view rotations together, the per-view poses
    # could also carry the shared angles; without the patterns in the gauge the roll ran to
    # 10.4 deg and the tilt to -1.7 deg here.
    from tomojax.geometry import RotationAxisGeometry

    n, views = 48, 60
    rng = np.random.default_rng(7)
    f = 2 * n
    z, y, x = (np.mgrid[:f, :f, :f] - (f - 1) / 2) / f
    fine = np.zeros((f, f, f), np.float32)
    for _ in range(12):
        c, r, a = rng.uniform(-0.25, 0.25, 3), rng.uniform(0.05, 0.15, 3), rng.uniform(0.3, 1.0)
        inside = ((x - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((z - c[2]) / r[2]) ** 2 < 1
        fine += a * inside
    fine *= x**2 + y**2 < 0.4**2
    angles = np.linspace(0, 360, views, endpoint=False)
    tilt = np.deg2rad(-0.35)
    true = RotationAxisGeometry(
        tj.Grid(f, f, f, 0.5, 0.5, 0.5),
        tj.Detector(f, f, 0.5, 0.5),
        angles,
        (0.0, np.sin(tilt), np.cos(tilt)),
        detector_roll=0.25,
    )
    t = np.deg2rad(angles)
    table = np.zeros((views, 6))
    table[:, 0] = 0.05 * np.cos(2 * t + 0.3)  # degrees
    table[:, 1] = 0.04 * np.cos(3 * t + 1.1)
    slip = np.arange(views) >= views // 3
    table[:, 3] = 0.5 * (0.6 * np.cos(2 * t) + 0.4 * np.cos(3 * t + 0.7) + 0.7 * slip)
    table[:, 4] = 0.5 * (0.6 * np.cos(2 * t + 1.9) + 0.8 * np.linspace(0, 1, views))
    blank = tj.Scan(np.zeros((views, f, f), np.float32), true)
    data = np.asarray(tj.project(blank.with_poses(table).geometry, fine))
    data = data.reshape(views, n, 2, n, 2).mean((2, 4)).astype(np.float32)
    declared = tj.ParallelGeometry(tj.Grid(n, n, n, 1, 1, 1), tj.Detector(n, n, 1, 1), angles)
    result = tj.align(tj.Scan(data, declared), fit=("translations", "tilt", "roll", "rotations"))
    calibration = result.info["calibration"]
    assert abs(float(np.ravel(mapping(calibration)["roll"]["value"])[0]) - 0.25) < 0.1
    assert abs(float(np.ravel(mapping(calibration)["tilt"]["value"])[0]) + 0.35) < 0.1


@pytest.mark.numerical
@pytest.mark.slow
def test_a_half_turn_of_a_flat_sharp_object_recovers_its_motion_without_a_pedestal():
    # A watch-like object (three plates, cut with holes and teeth, on a grid four times as
    # fine, projected and binned) on a half turn, moving in u and v with waves, a trend and a
    # slip. Profiling every view's offset and ramp, the level the views share included, left
    # the image a free pedestal the fit filled under this mismatch (1.0x to 1.8x the object's
    # mass where it is empty), and its rim at the detector's edge pulled each view's u shift
    # toward nominal: u error -0.15 to -0.19 x the true motion here (and -0.7 to -0.8 at 24
    # voxels; at 16 it falls to -0.09). Holding the shared level, it is +0.02 to +0.03.
    n, views, f = 32, 120, 128
    rng = np.random.default_rng(7)
    z, y, x = (np.mgrid[:f, :f, :f] - (f - 1) / 2) / f
    r, theta = np.hypot(x, y), np.arctan2(y, x)
    fine = np.zeros((f, f, f), np.float32)
    for z0, thick in ((-0.15, 0.06), (0.0, 0.045), (0.15, 0.075)):
        plate = (np.abs(z - z0) < thick / 2) & (r < 0.46)
        plate &= ~((r > 0.42) & (np.cos(24 * theta) < 0))
        for _ in range(6):
            c, hole = rng.uniform(-0.3, 0.3, 2), rng.uniform(0.02, 0.07)
            plate &= np.hypot(x - c[0], y - c[1]) > hole
        fine += rng.uniform(0.5, 1.0) * plate
    angles = np.linspace(0, 180, views, endpoint=False)
    t, ramp = np.deg2rad(angles), np.linspace(0, 1, views)
    slip = (np.arange(views) >= views // 3).astype(float)
    table = np.zeros((views, 6))
    for column, phase, sign in ((3, 0.3, 1), (4, 1.9, -1)):
        waves = 0.6 * np.cos(2 * t + phase) + 0.4 * np.cos(3 * t + 2 * phase)
        table[:, column] = waves + 0.8 * ramp + 0.7 * sign * slip
    h = n / f
    true = tj.Scan(
        np.zeros((views, f, f), np.float32),
        tj.ParallelGeometry(tj.Grid(f, f, f, h, h, h), tj.Detector(f, f, h, h), angles),
    ).with_poses(table)
    data = np.asarray(tj.project(true.geometry, fine))
    data = data.reshape(views, n, 4, n, 4).mean((2, 4)).astype(np.float32)
    declared = tj.ParallelGeometry(tj.Grid(n, n, n, 1, 1, 1), tj.Detector(n, n, 1, 1), angles)
    result = tj.align(tj.Scan(data, declared), fit="translations")

    def u(geometry):
        return np.asarray(stack_view_poses(geometry, views))[:, 0, 3]

    # The object's own shift (cos, sin of the angle) is the gauge: removed before comparing.
    gauge = np.stack([np.cos(t), np.sin(t)], 1)

    def ungauged(v):
        return v - gauge @ np.linalg.lstsq(gauge, v, rcond=None)[0]

    error = ungauged(u(result.scan.geometry) - u(true.geometry))
    motion = ungauged(u(true.geometry) - u(declared))
    assert abs(error @ motion / (motion @ motion)) < 0.1
    truth = fine.reshape(n, 4, n, 4, n, 4).mean((1, 3, 5))
    empty = truth.sum((1, 2)) == 0
    assert np.asarray(result.image)[empty].sum() < 0.05 * truth.sum()


@pytest.mark.slow
@pytest.mark.numerical
@pytest.mark.parametrize(
    ("size", "views", "shift", "fit", "count"),
    [
        (20, 35, 0.5, "translations", 2),
        (24, 48, 1.0, "translations", 2),
        (20, 35, 0.5, ("translations", "roll"), 4),
    ],
)
@pytest.mark.multi_device
def test_sharing_uneven_view_batches_preserves_the_fit(size, views, shift, fit, count):
    from tomojax.core.devices import sharing

    devices = jax.local_devices()[:count]
    if len(devices) < 2:
        pytest.skip("two devices required")
    scan = tj.simulate("shepp", size=size, n_views=views, translation_sigma=shift).scan
    reference = tj.align(scan, grid=scan.grid, fit=fit)
    assert mapping(reference.info["placement"])["devices"] == (
        f"{devices[0].platform}:{devices[0].id}",
    )
    with sharing(devices):
        shared = tj.align(scan, grid=scan.grid, fit=fit)
    assert mapping(shared.info["placement"])["devices"] == tuple(
        f"{d.platform}:{d.id}" for d in devices
    )
    np.testing.assert_array_equal(shared.poses, reference.poses)
    np.testing.assert_array_equal(shared.image, reference.image)


@pytest.mark.slow
@pytest.mark.numerical
def test_a_laminography_tilt_declared_two_degrees_high_is_fitted_to_the_truth():
    # Fourteen ellipsoids projected as exact chords, not by the projector, at a 35 deg tilt
    # with per-view translations and noise at 1% of the peak, declared at 37 deg. Voxels at
    # the edge of the field, seen by part of the views, took up the tilt error while the
    # truncated image solve stalled: the fit stopped 0.50 deg high here.
    rng = np.random.default_rng(0)
    views, nu, nv = 180, 144, 128
    beads = []
    for _ in range(14):
        centre, radii = rng.uniform([-50, -50, -25], [50, 50, 25]), rng.uniform(4, 15, 3)
        q = rng.normal(size=4)
        a, b, c, d = q / np.linalg.norm(q)
        rotation = np.array([
            [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
            [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
            [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d],
        ])  # fmt: skip
        beads.append((centre, radii, rotation, rng.uniform(0.02, 0.06)))
    angles = np.arange(views) * 360 / views
    detector = tj.Detector(nu, nv, 1, 1)
    grid = tj.Grid(132, 132, 81, 1, 1, 1)
    true = tj.LaminographyGeometry(grid, detector, angles, tilt=35.0)
    t = np.deg2rad(angles)
    shifts = np.column_stack([
        0.9 * np.sin(2 * t + 0.22) + 1.2 * np.cos(5 * t),
        1.2 * np.sin(3 * t - 0.54) + 0.8 * np.cos(4 * t),
    ]) + rng.normal(0, 0.35, (views, 2))  # fmt: skip
    v, u = np.mgrid[:nv, :nu] - np.array([(nv - 1) / 2, (nu - 1) / 2])[:, None, None]
    data = np.zeros((views, nv, nu))
    for i in range(views):
        m = np.asarray(true.pose_matrix(i))
        start = (u - shifts[i, 0])[..., None] * m[0, :3] + (v - shifts[i, 1])[..., None] * m[2, :3]
        for centre, radii, rotation, density in beads:
            ray, point = (rotation.T @ m[1, :3]) / radii, ((start - centre) @ rotation) / radii
            aa, bb = ray @ ray, point @ ray
            miss = np.sum(point**2, -1) - bb * bb / aa
            data[i] += 2 * density / np.sqrt(aa) * np.sqrt(np.maximum(0, 1 - miss))
    data += rng.normal(0, 0.01 * np.percentile(data, 99.5), data.shape)
    declared = tj.LaminographyGeometry(grid, detector, angles, tilt=37.0)
    scan = tj.Scan(data.astype(np.float32), declared)
    result = tj.align(scan, fit=("center", "translations", "tilt"))
    assert abs(mapping(result.info["calibration"])["tilt"]["value"] - 35.0) < 0.05
