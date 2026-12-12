"""Cached solvers must consume fresh geometry, measurements, and support."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tomojax as tj
from tomojax.core.operator_norm import BOUND_GAP, normal_upper_bound
from tomojax.geometry import (
    ConeBeam,
    ConeGeometry,
    ConeSegments,
    Detector,
    Grid,
    LaminographyGeometry,
    ParallelGeometry,
)
from tomojax.recon import FISTAConfig, SPDHGConfig, fista, spdhg

# check-public-imports: allow-private
from tomojax.recon._projection import least_squares_operators, projection_operators


def _physical_tv_parameters(grid, detector, data, weights, config):
    """Independent FP64 physical objective used by the dense recurrences."""
    y = np.asarray(data, np.float64)
    w = np.ones_like(y) if weights is None else np.asarray(weights, np.float64)
    totals = w.sum(axis=(-2, -1), keepdims=True)
    mean = (w * y).sum(axis=(-2, -1), keepdims=True) / np.where(totals > 0, totals, 1)
    scale = np.sqrt(np.sum(w * (y - mean) ** 2) / w.sum())
    h = (grid.vx * grid.vy * grid.vz) ** (1 / 3)
    length = np.sqrt(detector.nu * detector.du * detector.nv * detector.dv)
    lam = config.tv_weight * scale * w.sum() * h**2 / length
    delta = config.huber_delta * scale * h / length**2
    return lam, delta, h / np.asarray([grid.vz, grid.vy, grid.vx])


@pytest.mark.numerical
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("weight_scale", [1, 1e-13, 1e-30])
def test_spdhg_small_weights_preserve_the_dense_weighted_minimizer(stream, weight_scale):
    shape = (1, 1, 2)
    grid = Grid(*shape[::-1], 0.8, 1.1, 1.3)
    detector = Detector(4, 3, 0.7, 0.9, (0.17, -0.23))
    geometry = ParallelGeometry(grid, detector, [13.0, 71.0, 127.0])
    poses = jnp.asarray([geometry.pose_matrix(i) for i in range(3)], dtype=jnp.float32)
    forward, _ = projection_operators(poses, grid, detector, None, "jax", 3, "joseph")
    matrix = np.asarray(jax.jacfwd(lambda x: forward(x.reshape(shape)).ravel())(jnp.zeros(2)))
    matrix = matrix.astype(np.float64)
    truth = np.asarray([0.2, 1.0])
    data = (matrix @ truth + np.random.default_rng(839).normal(0, 0.05, 36)).astype(np.float32)
    weights = (np.linspace(0.3, 1.7, 36) * weight_scale).astype(np.float32)
    # FP64 reference uses the actual rounded inputs, independent of the prox.
    reference_weights = weights.astype(np.float64) / weight_scale
    normal = matrix.T @ (reference_weights[:, None] * matrix)
    expected = np.linalg.solve(normal, matrix.T @ (reference_weights * data))
    assert np.linalg.cond(normal) < 100
    volume, info = spdhg(
        geometry,
        grid,
        detector,
        data.reshape((3, 3, 4)),
        weights=weights.reshape((3, 3, 4)),
        config=SPDHGConfig(
            iterations=2000,
            views_per_block=3,
            tv_weight=0,
            tau=0.2 / (weight_scale * np.linalg.norm(matrix, 2) ** 2),
            sigma_data=0.2 * weight_scale,
            sigma_tv=0.1,
            log_every=2000,
            backend="jax",
            stream=stream,
        ),
    )
    assert np.isfinite(info["loss"]).all()
    actual = np.asarray(volume).ravel()
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 5e-5
    assert np.linalg.norm(actual - truth) / np.linalg.norm(truth) < 0.07


@pytest.mark.numerical
@pytest.mark.parametrize("tilted", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("device_weights", [False, True])
def test_spdhg_zero_weight_mask_recovers_dense_weighted_solution(tilted, stream, device_weights):
    shape = (1, 1, 2)
    grid = Grid(*shape[::-1], 0.8, 1.1, 1.3)
    detector = Detector(4, 3, 0.7, 0.9, (0.17, -0.23))
    angles = [13.0, 71.0, 127.0]
    geometry = (
        LaminographyGeometry(grid, detector, angles, tilt=25)
        if tilted
        else ParallelGeometry(grid, detector, angles)
    )
    poses = jnp.asarray([geometry.pose_matrix(i) for i in range(3)], dtype=jnp.float32)
    forward, _ = projection_operators(poses, grid, detector, None, "jax", 3, "joseph")
    matrix = np.asarray(jax.jacfwd(lambda x: forward(x.reshape(shape)).ravel())(jnp.zeros(2)))
    matrix = matrix.astype(np.float64)
    truth = np.asarray([0.2, 1.0])
    data = matrix @ truth + np.random.default_rng(839).normal(0, 1e-3, matrix.shape[0])
    weights = np.linspace(0.3, 1.7, data.size).astype(np.float32)
    weights[::3] = 0
    data[weights == 0] = 1e4  # Masked observations must not affect the minimizer.
    normal = matrix.T @ (weights[:, None] * matrix)
    expected = np.linalg.solve(normal, matrix.T @ (weights * data))
    assert np.linalg.cond(normal) < 100
    assert np.linalg.norm(expected - truth) / np.linalg.norm(truth) < 0.01
    weights = weights.reshape((3, 3, 4))
    volume, info = spdhg(
        geometry,
        grid,
        detector,
        data.reshape((3, 3, 4)).astype(np.float32),
        weights=jnp.asarray(weights) if device_weights else weights,
        config=SPDHGConfig(
            iterations=2000,
            views_per_block=2,
            tv_weight=0,
            log_every=2000,
            backend="jax",
            stream=stream,
        ),
    )
    assert np.isfinite(info["loss"]).all()
    assert np.linalg.norm(np.asarray(volume).ravel() - expected) / np.linalg.norm(expected) < 5e-5
    assert np.linalg.norm(np.asarray(volume).ravel() - truth) / np.linalg.norm(truth) < 0.01


@pytest.mark.numerical
@pytest.mark.parametrize("solver", ["fista", "spdhg"])
def test_repeated_solver_calls_use_new_arrays(solver):
    grid = Grid(2, 3, 2, 0.8, 1.1, 1.3)
    detector = Detector(4, 3, 0.9, 1.2, (0.17, 0.23))
    rng = np.random.default_rng(92)
    previous = None
    for run in range(2):
        geometry = ParallelGeometry(grid, detector, np.asarray([17.0, 69.0, 137.0]) + run * 8)
        poses = jnp.asarray([geometry.pose_matrix(i) for i in range(3)])
        data = jnp.asarray(rng.normal(size=(3, 3, 4)), dtype=jnp.float32)
        support = jnp.asarray(rng.random((2, 3, 2)) > 0.3)

        forward, _ = projection_operators(poses, grid, detector, None, "jax", 3, "joseph")

        def project(flat, forward=forward):
            return forward(flat.reshape((2, 3, 2))).ravel()

        matrix = np.asarray(jax.jacfwd(project)(jnp.zeros(12)))
        if solver == "fista":
            cfg = FISTAConfig(
                iterations=1,
                lipschitz=20.0,
                tv_weight=0.0,
                views_per_batch=2,
                lower_bound=None,
                support=support,
                backend="jax",
            )
            actual, _ = fista(geometry, grid, detector, data, config=cfg)
            expected = support.ravel() * (matrix.T @ data.ravel()) / 20.0
        else:
            weights = jnp.asarray(rng.uniform(0.5, 1.5, size=data.shape), dtype=jnp.float32)
            cfg = SPDHGConfig(
                iterations=2,
                tau=0.1,
                sigma_data=0.2,
                sigma_tv=0.2,
                tv_weight=0.0,
                views_per_block=3,
                lower_bound=None,
                support=support,
                backend="jax",
            )
            actual, _ = spdhg(geometry, grid, detector, data, weights=weights, config=cfg)
            dual = 0.2 * data * weights / (0.2 + weights)
            expected = 2 * 0.1 * support.ravel() * (matrix.T @ dual.ravel())
        np.testing.assert_allclose(actual.ravel(), expected, rtol=2e-5, atol=2e-6)
        if previous is not None:
            assert not np.allclose(previous, actual)
        previous = np.asarray(actual)


@pytest.mark.numerical
@pytest.mark.parametrize("batch", [2, 5])
def test_fista_streams_host_projections_like_device_projections(tmp_path, batch):
    grid = Grid(5, 4, 3, 0.8, 1.1, 1.3)
    detector = Detector(6, 4, 0.9, 1.2, (0.17, -0.2))
    geometry = LaminographyGeometry(grid, detector, np.linspace(0, 360, 7, endpoint=False), 30)
    data = np.random.default_rng(5).random((7, 4, 6), dtype=np.float32)
    stored = np.memmap(tmp_path / "views.f32", mode="w+", dtype=np.float32, shape=data.shape)
    stored[:] = data
    results = {}
    # The same host arrays either way: only the placement differs.
    for stream, projections in [(False, data), (True, stored)]:
        config = FISTAConfig(
            iterations=4,
            tv_weight=0.01,
            lower_bound=0.0,
            backend="jax",
            views_per_batch=batch,
            stream=stream,
        )
        results[stream] = fista(geometry, grid, detector, projections, config=config)
    # Within rounding: GPU atomics sum in no fixed order.
    np.testing.assert_allclose(results[True][0], results[False][0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(results[True][1]["loss"], results[False][1]["loss"], rtol=1e-5)


@pytest.mark.numerical
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("data_term", ["absolute", "per_view_contrast"])
def test_spdhg_streams_data_weights_and_duals_from_host(tmp_path, weighted, data_term):
    grid = Grid(5, 4, 3, 0.8, 1.1, 1.3)
    detector = Detector(6, 4, 0.9, 1.2, (0.17, -0.2))
    geometry = LaminographyGeometry(grid, detector, np.linspace(0, 360, 9, endpoint=False), 30)
    rng = np.random.default_rng(6)
    data = rng.random((9, 4, 6), dtype=np.float32)
    weights = rng.uniform(0.5, 1.5, data.shape).astype(np.float32) if weighted else None
    stored = np.memmap(tmp_path / "views.f32", mode="w+", dtype=np.float32, shape=data.shape)
    stored[:] = data
    results = {}
    # The same host arrays either way: only the placement differs.
    for stream, projections in [(False, data), (True, stored)]:
        config = SPDHGConfig(
            iterations=20,
            data_term=data_term,
            tv_weight=0.01,
            views_per_block=4,
            stream=stream,
        )
        results[stream] = spdhg(
            geometry, grid, detector, projections, weights=weights, config=config
        )
    # The host and device placements give the same bits with the default projector
    # (JAX on a CPU, CUDA on a GPU).
    np.testing.assert_array_equal(results[True][0], results[False][0])
    np.testing.assert_array_equal(results[True][1]["loss"], results[False][1]["loss"])


@pytest.mark.numerical
@pytest.mark.parametrize("tilted", [False, True])
def test_spdhg_partial_steps_match_dense_first_update_and_preserve_each_override(tilted):
    grid = Grid(2, 3, 2, 0.8, 1.1, 1.3)
    detector = Detector(4, 3, 0.9, 1.2, (0.17, -0.23))
    angles = np.array([13.0, 68.0, 142.0])
    geometry = (
        LaminographyGeometry(grid, detector, angles, tilt=30)
        if tilted
        else ParallelGeometry(grid, detector, angles)
    )
    data = np.random.default_rng(78).normal(size=(3, 3, 4)).astype(np.float32)
    poses = jnp.asarray([geometry.pose_matrix(i) for i in range(3)])
    forward, _ = projection_operators(poses, grid, detector, None, "jax", 3, "joseph")
    matrix = np.asarray(jax.jacfwd(lambda x: forward(x.reshape((2, 3, 2))).ravel())(jnp.zeros(12)))
    config = SPDHGConfig(
        iterations=2,
        tv_weight=0,
        views_per_block=3,
        log_every=1,
        backend="jax",
    )
    weights = np.random.default_rng(91).uniform(0.5, 1.5, data.shape).astype(np.float32)
    _, automatic = spdhg(geometry, grid, detector, data, weights=weights, config=config)
    overrides = {"tau": 0.07, "sigma_data": 0.13, "sigma_tv": 0.19}
    for selected in itertools.product([False, True], repeat=3):
        given = {
            name: value
            for (name, value), use in zip(overrides.items(), selected, strict=True)
            if use
        }
        actual, info = spdhg(
            geometry, grid, detector, data, weights=weights, config=replace(config, **given)
        )
        for name, value in overrides.items():
            assert info[name] == pytest.approx(value if name in given else automatic[name])
        tau, sigma = info["tau"], info["sigma_data"]
        dual = sigma * data * weights / (sigma + weights)
        expected = 2 * tau * (matrix.T @ dual.ravel())
        np.testing.assert_allclose(actual.ravel(), expected, rtol=2e-5, atol=2e-6)


@pytest.mark.numerical
@pytest.mark.parametrize("regularizer", ["tv", "huber_tv"])
def test_spdhg_partial_tv_step_controls_dense_primal_update(regularizer):
    shape = (2, 3, 2)
    grid = Grid(*shape[::-1], 0.8, 1.1, 1.3)
    detector = Detector(4, 3, 0.9, 1.2, (0.17, -0.23))
    geometry = LaminographyGeometry(grid, detector, [13.0, 68.0, 142.0], tilt=30)
    poses = jnp.asarray([geometry.pose_matrix(i) for i in range(3)])
    forward, _ = projection_operators(poses, grid, detector, None, "jax", 3, "joseph")
    matrix = np.asarray(jax.jacfwd(lambda x: forward(x.reshape(shape)).ravel())(jnp.zeros(12)))
    # Independent dense forward differences: each row's dual has three components.
    edges = np.zeros((3, 12, 12))
    for index in np.ndindex(shape):
        row = np.ravel_multi_index(index, shape)
        for axis in range(3):
            neighbor = list(index)
            neighbor[axis] += 1
            if neighbor[axis] < shape[axis]:
                edges[axis, row, row] = -1
                edges[axis, row, np.ravel_multi_index(tuple(neighbor), shape)] = 1
    rng = np.random.default_rng(734)
    initial = rng.normal(size=shape).astype(np.float32)
    data = rng.normal(size=(3, 3, 4)).astype(np.float32)
    config = SPDHGConfig(
        iterations=2,
        tv_weight=0.04,
        regularizer=regularizer,
        huber_delta=0.08,
        views_per_block=3,
        log_every=1,
        backend="jax",
    )
    lam, delta, scales = _physical_tv_parameters(grid, detector, data, None, config)
    edges *= scales[:, None, None]
    for given in [{"sigma_tv": 0.19}, {"tau": 0.07, "sigma_data": 0.13, "sigma_tv": 0.19}]:
        volume, info = spdhg(
            geometry, grid, detector, data, init_x=initial, config=replace(config, **given)
        )
        assert info["sigma_tv"] == pytest.approx(given["sigma_tv"])
        tv_dual = info["sigma_tv"] * (edges @ initial.ravel())
        if regularizer == "huber_tv":
            tv_dual *= lam / (lam + info["sigma_tv"] * delta)
        tv_dual /= np.maximum(1.0, np.linalg.norm(tv_dual, axis=0) / lam)
        sigma = info["sigma_data"]
        data_dual = sigma * (matrix @ initial.ravel() - data.ravel()) / (sigma + 1)
        tv_gradient = sum(edge.T @ dual for edge, dual in zip(edges, tv_dual, strict=True))
        expected = initial.ravel() - 2 * info["tau"] * (matrix.T @ data_dual + tv_gradient)
        np.testing.assert_allclose(volume.ravel(), expected, rtol=2e-5, atol=3e-6)


@pytest.mark.numerical
def test_batched_normal_bound_brackets_the_dense_scaled_spectrum():
    # Physical length units and an unnormalized start must not change the bound.
    scale, start_scale = 1e-4, 1e3
    matrix = jnp.asarray([[1.0, 0.3], [0.3, 2.0]], dtype=jnp.float32) * scale
    support = jnp.asarray([0.4, 1.0]).reshape(1, 1, 2)

    def normal(x):
        return (matrix.T @ (matrix @ (x * support).ravel())).reshape(1, 1, 2) * support

    actual = jax.jit(lambda start: normal_upper_bound(normal, start * support, iterations=3))(
        jnp.full((1, 1, 2), start_scale)
    )
    expected = np.linalg.norm(np.asarray(matrix, np.float64) * np.asarray(support).ravel(), 2) ** 2
    assert expected * (1 - 1e-6) <= actual <= expected * (1 + BOUND_GAP)


@pytest.mark.numerical
def test_normal_bound_is_safe_when_the_start_misses_the_leading_mode():
    # diag(1, 4) from a start nearly orthogonal to its leading mode: three power
    # passes estimate about 1.002, and a step from that would diverge.
    def normal(x):
        return x * jnp.asarray([1.0, 4.0]).reshape(1, 1, 2)

    bound = normal_upper_bound(normal, jnp.asarray([1.001, 0.001]).reshape(1, 1, 2), iterations=3)
    assert 4.0 <= float(bound) <= 4.0 * (1 + BOUND_GAP)


@pytest.mark.numerical
@pytest.mark.parametrize(("regularizer", "stream"), [("tv", False), ("huber_tv", True)])
def test_spdhg_disabled_tv_cannot_corrupt_finite_data_diagnostics(regularizer, stream):
    scale = 1e-4
    grid, detector = Grid(2, 1, 1, scale, scale, scale), Detector(2, 1, scale, scale)
    geometry = ParallelGeometry(grid, detector, [0.0])
    initial = np.array([0.0, 1e20], dtype=np.float32).reshape(1, 1, 2)
    data = (initial.ravel() * np.float32(scale)).reshape(1, 1, 2)
    actual, info = spdhg(
        geometry,
        grid,
        detector,
        data,
        init_x=initial,
        config=SPDHGConfig(
            iterations=1,
            tv_weight=0,
            regularizer=regularizer,
            tau=0.1,
            sigma_data=0.1,
            sigma_tv=0.1,
            log_every=1,
            stream=stream,
            backend="jax",
        ),
    )
    # Each ray sees one plane of length scale: this warm start is already an
    # exact fit. Its absent regularizer must never turn data_loss=0 into NaN.
    np.testing.assert_array_equal(actual, initial)
    np.testing.assert_array_equal(info["loss"], [0.0])


def _three_view_problem():
    grid, detector = Grid(2, 1, 1, 0.8, 1.1, 1.3), Detector(4, 3, 0.7, 0.9, (0.17, -0.23))
    return grid, detector, ParallelGeometry(grid, detector, [13.0, 71.0, 127.0])


@pytest.mark.numerical
@pytest.mark.parametrize(("stream", "missing"), [(False, np.nan), (True, -np.inf)])
def test_spdhg_masked_invalid_data_preserve_solution_and_diagnostics(stream, missing):
    grid, detector, geometry = _three_view_problem()
    truth = np.asarray([0.2, 1.0], np.float32).reshape(1, 1, 2)
    data = np.array(tj.project(geometry, truth))
    weights = np.linspace(0.3, 1.7, data.size).astype(np.float32).reshape(data.shape)
    weights.reshape(-1)[::4] = 0.0
    cfg = SPDHGConfig(
        iterations=100,
        views_per_block=2,
        tv_weight=0,
        log_every=10,
        backend="jax",
        stream=stream,
    )
    reference, ref_info = spdhg(geometry, grid, detector, data, weights=weights, config=cfg)
    data[weights == 0] = missing
    actual, info = spdhg(geometry, grid, detector, data, weights=weights, config=cfg)
    # Independent CUDA norm estimates can differ by an ulp between solves.
    np.testing.assert_allclose(actual, reference, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(info["loss"], ref_info["loss"], rtol=1e-5, atol=1e-10)
    assert np.isfinite(info["loss"]).all()


@pytest.mark.numerical
@pytest.mark.parametrize("stream", [False, True])
def test_spdhg_all_missing_data_preserve_finite_warm_start(stream):
    grid, detector, geometry = _three_view_problem()
    initial = np.asarray([0.2, 1.0], dtype=np.float32).reshape(1, 1, 2)
    actual, info = spdhg(
        geometry,
        grid,
        detector,
        np.full((3, 3, 4), np.nan, dtype=np.float32),
        weights=np.zeros((3, 3, 4), dtype=np.float32),
        init_x=initial,
        config=SPDHGConfig(
            iterations=2,
            views_per_block=2,
            tv_weight=0,
            log_every=1,
            stream=stream,
            backend="jax",
        ),
    )
    np.testing.assert_array_equal(actual, initial)
    np.testing.assert_array_equal(info["loss"], [0.0, 0.0])


@pytest.mark.numerical
@pytest.mark.parametrize(("weighted", "invalid"), [(False, np.nan), (True, 1e40)])
def test_spdhg_streaming_still_rejects_unmasked_nonfinite_data(weighted, invalid):
    grid, detector, geometry = _three_view_problem()
    data = np.zeros((3, 3, 4), dtype=np.float64)
    data[0, 0, 0] = invalid
    weights = np.ones_like(data) if weighted else None
    cfg = SPDHGConfig(
        iterations=1,
        views_per_block=3,
        tv_weight=0,
        stream=True,
        backend="jax",
    )
    with pytest.raises(ValueError, match="finite"):
        spdhg(geometry, grid, detector, data, weights=weights, config=cfg)
    # Reject before ordered dual callbacks: their failed token would otherwise
    # make this valid solve (or a later caller's solve) fail with the old error.
    data[0, 0, 0] = 0.0
    actual, info = spdhg(geometry, grid, detector, data, weights=weights, config=cfg)
    np.testing.assert_array_equal(actual, 0.0)
    np.testing.assert_array_equal(info["loss"], [0.0])


@pytest.mark.numerical
@pytest.mark.parametrize(("regularizer", "stream"), [("tv", False), ("huber_tv", True)])
def test_fista_without_tv_keeps_the_least_squares_solution(regularizer, stream):
    grid, detector = Grid(2, 1, 1, 1.0, 1.0, 1.0), Detector(2, 1, 1.0, 1.0)
    geometry = ParallelGeometry(grid, detector, [0.0])
    initial = np.asarray([0.25, 0.75], dtype=np.float32).reshape(1, 1, 2)
    data = initial.reshape(1, 1, 2)
    actual, info = fista(
        geometry,
        grid,
        detector,
        data,
        init_x=initial,
        config=FISTAConfig(
            iterations=2,
            lipschitz=1.0,
            tv_weight=0.0,
            regularizer=regularizer,
            backend="jax",
            stream=stream,
        ),
    )
    # Each ray sees one unit-length voxel; this ordinary-range warm start
    # is exactly the independent least-squares solution on both paths.
    np.testing.assert_array_equal(actual, initial)
    np.testing.assert_array_equal(info["loss"], [0.0, 0.0])


@pytest.mark.numerical
@pytest.mark.parametrize(("batch", "stream"), [(2, False), (4, True)])
def test_spdhg_segmented_cone_batches_follow_dense_individual_arrangements(batch, stream):
    grid = Grid(3, 2, 2, 0.8, 1.1, 1.3)
    detectors = [Detector(4, 3, 0.7, 0.9, (0.17, -0.23)), Detector(4, 3, 0.7, 0.9, (-0.4, 0.31))]
    segments = [
        ConeGeometry(grid, detectors[0], [13.0, 71.0, 127.0], ConeBeam(9.0, 15.0), tilt=17.0),
        ConeGeometry(
            grid, detectors[1], [7.0, 49.0, 97.0, 155.0], ConeBeam(11.0, 24.0), tilt=-19.0
        ),
    ]
    geometry = ConeSegments(tuple(segments))
    # Build each physical arrangement independently through the public projector:
    # never give a sliced pose stack the combined scan's source/detector model.
    columns = [
        np.concatenate(
            [
                np.asarray(tj.project(segment, basis.reshape(2, 2, 3))).reshape(-1)
                for segment in segments
            ]
        )
        for basis in np.eye(12, dtype=np.float32)
    ]
    matrix = np.stack(columns, axis=1).astype(np.float64)
    truth = np.linspace(0.2, 1.0, 12)
    data = (matrix @ truth + np.random.default_rng(18).normal(0, 0.005, 84)).astype(np.float32)
    weights = np.linspace(0.3, 1.4, 84).astype(np.float32)
    weights[::7] = 0.0
    iterations, tau, sigma = 9, 0.03, 0.2
    cfg = SPDHGConfig(
        iterations=iterations,
        views_per_block=batch,
        tv_weight=0.0,
        tau=tau,
        sigma_data=sigma,
        lower_bound=0.0,
        seed=17,
        stream=stream,
    )
    actual, _ = spdhg(
        geometry,
        grid,
        detectors[0],
        data.reshape(7, 3, 4),
        weights=weights.reshape(7, 3, 4),
        config=cfg,
    )
    # Independent FP64 block-dual/primal recurrence, including the shifted final
    # batch mask. A boundary-crossing block contains views from both arrangements.
    x, gradient_bar, dual = np.zeros(12), np.zeros(12), np.zeros(84)
    blocks = (7 + batch - 1) // batch
    schedule = np.random.default_rng(17).integers(0, blocks, iterations, dtype=np.int32)
    for block in schedule:
        x = np.maximum(x - tau * gradient_bar, 0.0)
        start, stop = int(block) * batch, min((int(block) + 1) * batch, 7)
        rows = slice(start * 12, stop * 12)
        old_dual = dual[rows].copy()
        dual[rows] = (
            (dual[rows] + sigma * (matrix[rows] @ x - data[rows]))
            * weights[rows]
            / (weights[rows] + sigma)
        )
        gradient_bar = matrix.T @ dual + cfg.theta * blocks * (
            matrix[rows].T @ (dual[rows] - old_dual)
        )
    np.testing.assert_allclose(np.asarray(actual).ravel(), x, rtol=2e-6, atol=2e-7)


class _RareMeasuredView(ParallelGeometry):
    def pose_matrix(self, i):
        pose = np.eye(4)
        pose[0, 3] = 0.0 if i == 0 else 20.0
        return tuple(map(tuple, pose))


@pytest.mark.numerical
def test_spdhg_automatic_steps_stay_stable_when_one_view_measures_the_volume():
    # One ray measures the voxel and the other 18 views miss it, so the least-squares
    # minimizer is 3. Block norms without the selection probability give unsafe steps.
    grid, detector = Grid(1, 1, 1, 1, 1, 1), Detector(1, 1, 1, 1)
    geometry = _RareMeasuredView(grid, detector, [0.0] * 19)
    data = np.zeros((19, 1, 1), np.float32)
    data[0] = 3.0
    volume, info = spdhg(
        geometry,
        grid,
        detector,
        data,
        config=SPDHGConfig(
            iterations=1500,
            tv_weight=0,
            views_per_block=1,
            backend="jax",
            seed=8,
            log_every=0,
        ),
    )
    assert info["tau"] * info["sigma_data"] / info["selection_prob"] < 1
    np.testing.assert_allclose(volume, 3.0, rtol=2e-6, atol=2e-6)


@pytest.mark.numerical
@pytest.mark.parametrize("regularizer", ["tv", "huber_tv"])
def test_spdhg_tv_trajectory_matches_dense_primal_dual_reference(regularizer):
    shape = (1, 2, 2)
    grid = Grid(*shape[::-1], 0.8, 1.1, 1.3)
    detector = Detector(4, 3, 0.7, 0.9, (0.17, -0.23))
    geometry = LaminographyGeometry(grid, detector, [13, 71, 127, 193, 241], tilt=25)
    columns = [np.asarray(tj.project(geometry, b.reshape(shape))).ravel() for b in np.eye(4)]
    matrix = np.stack(columns, axis=1).astype(np.float64)
    edges = np.zeros((3, 4, 4))
    for index in np.ndindex(shape):
        for axis in range(3):
            neighbor = list(index)
            neighbor[axis] += 1
            if neighbor[axis] < shape[axis]:
                row = np.ravel_multi_index(index, shape)
                edges[axis, row, row] = -1
                edges[axis, row, np.ravel_multi_index(tuple(neighbor), shape)] = 1
    data = np.random.default_rng(938).normal(0.3, 0.2, matrix.shape[0]).astype(np.float32)
    weights = np.linspace(0, 1.7, data.size).astype(np.float32)
    initial = np.asarray([-0.3, 0.7, 1.3, 0.4], np.float32)
    cfg = SPDHGConfig(
        iterations=14,
        tv_weight=0.2,
        regularizer=regularizer,
        huber_delta=0.4,
        tau=0.015,
        sigma_data=0.07,
        sigma_tv=0.08,
        views_per_block=2,
        seed=12,
        lower_bound=0.0,
        log_every=1,
    )
    lam, delta, scales = _physical_tv_parameters(
        grid, detector, data.reshape(5, 3, 4), weights.reshape(5, 3, 4), cfg
    )
    edges *= scales[:, None, None]
    # Independent dense recurrence: primal first, then the sampled block dual and
    # the deterministic TV dual, each extrapolated by its inverse selection probability.
    x = np.maximum(initial, 0).astype(np.float64)
    dual, tv_dual, gradient_bar = np.zeros(data.size), np.zeros((3, 4)), np.zeros(4)
    losses = []
    for block in np.random.default_rng(12).integers(0, 3, 14, dtype=np.int32):
        x = np.maximum(x - cfg.tau * gradient_bar, 0)
        rows = slice(int(block) * 24, (int(block) + 1) * 24)
        a, w, y = matrix[rows], weights[rows], data[rows]
        old_dual, old_tv = dual[rows].copy(), tv_dual.copy()
        dual[rows] = (old_dual + cfg.sigma_data * (a @ x - y)) * w / (w + cfg.sigma_data)
        differences = edges @ x
        tv_dual += cfg.sigma_tv * differences
        if regularizer == "huber_tv":
            tv_dual *= lam / (lam + cfg.sigma_tv * delta)
        tv_dual /= np.maximum(1, np.linalg.norm(tv_dual, axis=0) / lam)
        gradient_bar = matrix.T @ dual + sum(e.T @ p for e, p in zip(edges, tv_dual, strict=True))
        gradient_bar += 3 * (a.T @ (dual[rows] - old_dual))
        gradient_bar += sum(e.T @ dp for e, dp in zip(edges, tv_dual - old_tv, strict=True))
        lengths = np.linalg.norm(differences, axis=0)
        if regularizer == "huber_tv":
            lengths = np.where(
                lengths <= delta,
                lengths**2 / (2 * delta),
                lengths - 0.5 * delta,
            )
        losses.append(1.5 * np.sum(w * (a @ x - y) ** 2) + lam * lengths.sum())
    actual, info = spdhg(
        geometry,
        grid,
        detector,
        data.reshape(5, 3, 4),
        weights=weights.reshape(5, 3, 4),
        init_x=initial.reshape(shape),
        config=cfg,
    )
    np.testing.assert_allclose(np.asarray(actual).ravel(), x, rtol=2e-5, atol=3e-6)
    np.testing.assert_allclose(info["loss"], losses, rtol=2e-5, atol=3e-6)


@pytest.mark.numerical
def test_spdhg_automatic_norm_bounds_every_block_scaled_by_its_probability():
    shape = (1, 1, 2)
    grid = Grid(*shape[::-1], 0.8, 1.1, 1.3)
    detector = Detector(4, 3, 0.7, 0.9, (0.17, -0.23))
    geometry = ConeGeometry(
        grid, detector, [13, 71, 127, 193, 241], ConeBeam(7, 12, detector_roll=13), tilt=23
    )
    columns = [np.asarray(tj.project(geometry, b.reshape(shape))).ravel() for b in np.eye(2)]
    matrix = np.stack(columns, axis=1).astype(np.float64)
    _, info = spdhg(
        geometry,
        grid,
        detector,
        np.zeros((5, 3, 4), np.float32),
        config=SPDHGConfig(iterations=1, tv_weight=0, views_per_block=2, log_every=0),
    )
    block_norms = [np.linalg.norm(matrix[start * 12 : (start + 2) * 12], 2) for start in (0, 2, 4)]
    assert info["A_norm"] >= np.linalg.norm(matrix, 2)
    assert info["A_norm"] >= np.sqrt(3) * max(block_norms)


@pytest.mark.numerical
def test_spdhg_runs_with_global_x64_and_returns_fp32():
    grid = Grid(2, 1, 1, 0.8, 1.1, 1.3)
    detector = Detector(2, 1, 0.8, 1.3)
    geometry = ParallelGeometry(grid, detector, [0.0] * 5)
    density = np.asarray([0.2, 1.0])
    data = np.broadcast_to(grid.vy * density, (5, 1, 2)).astype(np.float32).copy()
    weights = np.linspace(0.3, 1.7, 10).astype(np.float32).reshape(data.shape)
    lam = 0.1
    weight, _, scales = _physical_tv_parameters(
        grid, detector, data, weights, SPDHGConfig(tv_weight=lam)
    )
    # Both free voxels are beyond the TV corner: stationarity gives the exact minimizer.
    expected = density + np.asarray([weight, -weight]) * scales[2] / (
        grid.vy**2 * weights.sum(axis=(0, 1))
    )
    with jax.enable_x64():
        actual, _ = spdhg(
            geometry,
            grid,
            detector,
            data,
            weights=weights,
            init_x=np.asarray([-1.0, 3.0], np.float32).reshape(1, 1, 2),
            config=SPDHGConfig(
                iterations=1500,
                tv_weight=lam,
                lower_bound=0.0,
                views_per_block=2,
                backend="jax",
                log_every=0,
            ),
        )
    assert actual.dtype == np.dtype("float32")
    np.testing.assert_allclose(np.asarray(actual).ravel(), expected, rtol=3e-5, atol=3e-6)


@pytest.mark.numerical
@pytest.mark.parametrize("regularizer", ["tv", "huber_tv"])
@pytest.mark.parametrize("data_term", ["absolute", "per_view_contrast"])
def test_spdhg_finite_iterates_covary_with_units_signal_and_weight(regularizer, data_term):
    rng = np.random.default_rng(813)
    data = rng.normal(size=(5, 3, 4)).astype(np.float32)
    weights = rng.uniform(0.3, 1.7, data.shape).astype(np.float32)
    weights[:, 1, 2] = 0
    weights[3] = 0
    data[weights == 0] = np.nan
    cfg = SPDHGConfig(
        iterations=25,
        views_per_block=2,
        log_every=1,
        backend="jax",
        regularizer=regularizer,
        data_term=data_term,
    )
    results = []
    for length, amplitude, weight in [(1, 1, 1), (7, 1, 1), (1, 3, 5)]:
        grid = Grid(3, 2, 2, 0.8 * length, 1.1 * length, 1.3 * length)
        detector = Detector(4, 3, 0.9 * length, 1.2 * length)
        geometry = LaminographyGeometry(grid, detector, [13, 71, 127, 193, 241], 25)
        volume, info = spdhg(
            geometry,
            grid,
            detector,
            amplitude * data,
            weights=weight * weights,
            config=cfg,
        )
        results.append(
            (
                np.asarray(volume) * length / amplitude,
                np.asarray(info["loss"]) / (weight * amplitude**2),
            )
        )
    for volume, losses in results[1:]:
        np.testing.assert_allclose(volume, results[0][0], rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(losses, results[0][1], rtol=2e-5, atol=2e-6)


def _check_stored_steps(info, grid, detector, count, blocks, row, column, coverage, scales):
    # RoundedSteps.stable uses stored FP32 steps and the exact sums of the
    # FP32 matrix entries. Recheck the envelope on each actual block below.
    f = 201 / 200
    tau, sigma, tv = (float(np.float32(info[k])) for k in ("tau", "sigma_data", "sigma_tv"))
    h = np.cbrt(grid.vx * grid.vy * grid.vz)
    ratio = 0.1 * count * h**2 / np.sqrt(detector.nu * detector.du * detector.nv * detector.dv)
    length = blocks * np.sqrt(float(row) * h * float(coverage) / float(column))
    nominal = np.array(
        [
            0.99 / (length * (float(column) + 2 * sum(scales) * ratio)),
            0.99 * length / (blocks * float(row)),
            0.99 * length * ratio / (2 * max(scales)),
        ]
    )
    np.testing.assert_allclose([tau, sigma, tv], nominal, rtol=2e-6)
    assert np.all(np.array([tau, sigma, tv]) <= f * nominal)
    assert 4 * np.sum(scales.astype("f").astype(float) ** 2) <= f**2 * 4 * max(scales) * sum(scales)
    return tau, sigma, tv, f


@pytest.mark.numerical
def test_spdhg_custom_grid_schur_bound_and_noise_follow_the_shifted_lattice():
    from tomojax.geometry.detector_grid import zero_center_detector_grid

    # check-public-imports: allow-private
    from tomojax.recon._spdhg_steps import _block_row_column_bounds

    grid = Grid(3, 2, 2, 0.8, 1.1, 1.3)
    detector = Detector(4, 3, 0.9, 1.2)
    geometry = LaminographyGeometry(grid, detector, [13, 71, 127, 193, 241], 25)
    poses = jnp.asarray([geometry.pose_matrix(i) for i in range(5)])
    u, v = zero_center_detector_grid(detector)
    coordinates = (u + 0.31, v - 0.27)
    forward, _ = projection_operators(poses, grid, detector, coordinates, "jax", 5, "joseph")
    matrix = np.stack(
        [np.asarray(forward(jnp.asarray(basis.reshape(2, 2, 3)))).ravel() for basis in np.eye(12)],
        axis=1,
    )
    row, column, coverage = _block_row_column_bounds(
        poses,
        coordinates,
        grid=grid,
        detector=detector,
        projector=("joseph", "jax"),
        views_per_batch=2,
    )
    assert float(row) >= np.abs(matrix).sum(axis=1).max() * (1 - 2e-6)
    columns = [np.abs(matrix[first : first + 24]).sum(axis=0).max() for first in (0, 24, 48)]
    assert float(column) >= max(columns) * (1 - 2e-6)
    np.testing.assert_allclose(float(coverage), np.abs(matrix).sum(axis=0).mean(), rtol=2e-6)
    # Steps.automatic in formal/TomoJAX/Steps.lean. Check both the scalar
    # certificate and its quadratic form on every block, including the tail.
    _, info = spdhg(
        geometry,
        grid,
        detector,
        np.arange(60, dtype=np.float32).reshape(5, 3, 4),
        config=SPDHGConfig(iterations=1, views_per_block=2, tv_weight=0.1, backend="jax"),
        det_grid=coordinates,
    )
    spacing = np.array([grid.vz, grid.vy, grid.vx])
    scales = np.cbrt(spacing.prod()) / spacing
    data = info["sigma_data"] * len(columns)
    bound = data * float(row) * float(column) + info["sigma_tv"] * 4 * max(scales) * sum(scales)
    assert info["tau"] * bound == pytest.approx(0.99**2, rel=2e-6)
    tau, sigma, tv, f = _check_stored_steps(
        info, grid, detector, matrix.shape[0], len(columns), row, column, coverage, scales
    )
    basis = np.eye(12).reshape(2, 2, 3, 12)
    gradient = np.vstack(
        [scale * np.diff(basis, axis=axis).reshape(-1, 12) for axis, scale in enumerate(scales)]
    )
    for start in (0, 24, 48):
        block = matrix[start : start + 24].astype(np.float64)
        assert np.min(block) >= 0
        assert block.sum(axis=1).max() <= f * float(row)
        assert block.sum(axis=0).max() <= f * float(column)
        stored = gradient.astype("f").astype(float)
        rounded = sigma * len(columns) * (block.T @ block) + tv * (stored.T @ stored)
        assert np.linalg.eigvalsh(tau * rounded)[-1] <= f**4 * 0.99**2 < 1
        normal = data * (block.T @ block) + info["sigma_tv"] * (gradient.T @ gradient)
        assert np.linalg.eigvalsh(info["tau"] * normal)[-1] <= 0.99**2 + 2e-6

    # Automatic regularization uses A.T on the same lattice.
    from tomojax.recon.spdhg_tv import _spdhg_noise_rms

    weights = jnp.asarray(np.random.default_rng(717).uniform(0.2, 1.7, (5, 3, 4)), jnp.float32)
    weights = weights.at[:, 1, 2].set(0)
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.key(0), i))(jnp.arange(5))
    noise = jax.vmap(lambda key: jax.random.normal(key, (3, 4), dtype=jnp.float32))(keys)
    mean = jnp.sum(weights * noise, axis=(-2, -1), keepdims=True) / jnp.sum(
        weights, axis=(-2, -1), keepdims=True
    )
    support = jnp.ones((2, 2, 3), jnp.float32).at[0, 0, 0].set(0)
    gradient = (matrix.T @ np.asarray(weights * (noise - mean)).ravel()) * np.asarray(
        support
    ).ravel()
    expected = np.sqrt(np.mean(gradient**2))
    actual = _spdhg_noise_rms(
        grid,
        detector,
        poses,
        coordinates,
        weights,
        None,
        support,
        projector=("joseph", "jax"),
        views_per_batch=2,
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-5)


@pytest.mark.numerical
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("data_term", ["absolute", "per_view_contrast"])
def test_spdhg_automatic_weight_replays_weighted_masked_streaming(stream, data_term):
    grid = Grid(3, 2, 2, 0.8, 1.1, 1.3)
    detector = Detector(6, 4, 0.9, 1.2)
    geometry = LaminographyGeometry(grid, detector, [13, 71, 127, 193, 241], 25)
    rng = np.random.default_rng(312)
    data = rng.normal(size=(5, 4, 6)).astype(np.float32)
    weights = rng.uniform(0.3, 1.7, data.shape).astype(np.float32)
    weights[:, 0, 0] = 0
    data[weights == 0] = np.nan
    cfg = SPDHGConfig(
        iterations=12,
        views_per_block=2,
        log_every=1,
        tv_weight=None,
        data_term=data_term,
        stream=stream,
    )
    volume, info = spdhg(geometry, grid, detector, data, weights=weights, config=cfg)
    assert cfg.tv_weight is None and info["tv_weight"] is None
    from tomojax.recon.spdhg_tv import _prepare_spdhg_runtime

    prepare = partial(
        _prepare_spdhg_runtime, weights=weights, init_x=None, config=cfg, det_grid=None
    )
    first = prepare(geometry, grid, detector, data)
    second = prepare(geometry, grid, detector, data * 2)
    # Physical delta and selected alpha are data, not compilation-cache keys.
    assert jax.tree.structure(first) == jax.tree.structure(second)
    assert info["resolved_tv_weight"] > 5e-5
    fixed = replace(cfg, tv_weight=info["resolved_tv_weight"], stream=False)
    replay, replay_info = spdhg(geometry, grid, detector, data, weights=weights, config=fixed)
    np.testing.assert_allclose(volume, replay, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(info["loss"], replay_info["loss"], rtol=2e-5, atol=2e-6)


@pytest.mark.skipif(jax.device_count() < 2, reason="requires two devices")
def test_uneven_device_reduction_with_weights_and_one_penalty():
    from tomojax.core.devices import view_split
    from tomojax.geometry import stack_view_poses

    from .test_cgls import small_problem

    grid, det, geometry, A = small_problem()
    poses = stack_view_poses(geometry, 5)
    split = view_split(jax.devices()[:2], 5)
    rng = np.random.default_rng(531)
    x = rng.normal(size=(2, 2, 3)).astype("f")
    data = rng.normal(size=(5, 4, 5)).astype("f")
    r = A @ x.ravel() - data.ravel()
    apply = least_squares_operators(poses, grid, det, "jax", 2, split=split)
    y = split.place(data)
    plain, unweighted = apply(jnp.asarray(x), y)
    np.testing.assert_allclose(plain, r @ r / 2, rtol=2e-6)
    np.testing.assert_allclose(np.ravel(unweighted), A.T @ r, atol=1e-5)

    # A user-supplied weighted objective on the sharded projector pair.
    forward, transpose = projection_operators(poses, grid, det, None, "jax", 2, split=split)
    weights = rng.uniform(0.3, 1.7, size=data.shape).astype("f")
    weights[1] = 0
    residual = forward(jnp.asarray(x)) - y
    weighted = split.place(weights) * residual
    scale = 1 / float(weights.sum(dtype=float))
    reg = 0.12
    value = scale * jnp.vdot(residual, weighted) / 2 + reg * jnp.vdot(x, x) / 2
    grad = scale * transpose(weighted) + reg * x
    expected = weights.ravel() * r
    np.testing.assert_allclose(value, scale * expected @ r / 2 + reg * np.sum(x**2) / 2, rtol=2e-6)
    np.testing.assert_allclose(np.ravel(grad), scale * A.T @ expected + reg * x.ravel(), atol=3e-6)
