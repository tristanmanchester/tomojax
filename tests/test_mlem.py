"""Matched Poisson updates, angular subsets and reconstruction accuracy."""

from dataclasses import replace
from importlib import import_module

import numpy as np
import pytest

from tests._checks import mapping
import tomojax as tj
from tomojax.geometry import (
    ConeBeam,
    ConeGeometry,
    ConeSegments,
    Detector,
    Grid,
    LaminographyGeometry,
)
from tomojax.recon import MLEMConfig, mlem


@pytest.fixture(params=["lamino", "cone"])
def problem(request):
    grid = Grid(3, 2, 2, 0.8, 1.1, 1.3)
    detector = Detector(5, 4, 0.7, 1.2, (0.17, -0.23))
    angles = [83, 13, 161, 49, 122]
    geometry = LaminographyGeometry(grid, detector, angles, tilt=23)
    if request.param == "cone":
        geometry = ConeSegments(
            (
                ConeGeometry(grid, detector, angles[:2], ConeBeam(12, 24)),
                ConeGeometry(
                    grid, replace(detector, center=(-0.2, 0.4)), angles[2:], ConeBeam(15, 27)
                ),
            )
        )
    basis = np.eye(12, dtype=np.float32).reshape(12, 2, 2, 3)
    # Assemble only forwards; NumPy's dense transpose supplies an independent
    # reference for all normalizations and multiplicative subset updates.
    matrix = np.stack([np.asarray(tj.project(geometry, x)).ravel() for x in basis], axis=1)
    return grid, detector, geometry, matrix.astype(np.float64)


@pytest.mark.numerical
@pytest.mark.parametrize("subsets", [1, 2, 3])
@pytest.mark.parametrize("batch", [2, 4])
def test_mlem_dense_subset_updates_with_support(problem, subsets, batch):
    grid, detector, geometry, matrix = problem
    support = np.ones((2, 2, 3), bool)
    support[0] = False
    truth = np.linspace(0.2, 1.1, 12) * support.ravel()
    data = matrix @ truth
    expected = np.full(12, 0.7) * support.ravel()
    order = np.argsort(geometry.angles, kind="stable")
    for _ in range(3):
        for group in range(subsets):
            rows = (order[group::subsets, None] * 20 + np.arange(20)).ravel()
            a = matrix[rows]
            den = a @ expected
            ratio = np.divide(data[rows], den, out=np.zeros_like(den), where=den > 0)
            sensitivity = a.sum(axis=0)
            expected *= np.divide(a.T @ ratio, sensitivity, out=np.ones(12), where=sensitivity > 0)
    volume, info = mlem(
        geometry,
        grid,
        detector,
        data.reshape(5, 4, 5),
        init_x=np.full((2, 2, 3), 0.7, np.float32),
        config=MLEMConfig(iterations=3, subsets=subsets, support=support, views_per_batch=batch),
    )
    np.testing.assert_allclose(np.asarray(volume).ravel(), expected, rtol=2e-5, atol=2e-6)
    assert info["subset_updates"] == 3 * subsets


@pytest.mark.numerical
@pytest.mark.parametrize("host", [False, True])
def test_known_exterior_updates_decrease_the_full_poisson_objective(problem, host, monkeypatch):
    from tomojax.recon.mlem import run_mlem

    grid, detector, geometry, matrix = problem
    if host and not isinstance(geometry, ConeSegments):
        pytest.skip("the cone sweep uses coupled host slabs")
    monkeypatch.setattr(
        import_module("tomojax.recon._cone_slabs"), "slab_depth", lambda *a, **kw: 1
    )
    background = np.linspace(0.3, 2, len(matrix), dtype=np.float32)
    data = matrix @ np.linspace(0.2, 1.8, matrix.shape[1]) + background
    x = np.full(matrix.shape[1], 0.8)
    y = data.reshape(5, 4, 5).astype(np.float32)
    b = background.reshape(y.shape)
    sensitivity = matrix.sum(0)
    for _ in range(3):
        interior = matrix @ x
        mean = interior + background
        ratio = data / mean
        score = matrix.T @ ratio
        gradient = score - sensitivity
        curvature = matrix.T @ (ratio * interior / mean)
        incumbent = np.sum(mean - data * np.log(mean))
        expected = x.copy()
        up = (gradient >= 0) & (curvature > 0)
        down = gradient < 0
        expected[up] *= 1 + gradient[up] * score[up] / (sensitivity[up] * curvature[up])
        expected[down] *= curvature[down] / (curvature[down] - gradient[down])
        expected[sensitivity == 0] = 0
        output = np.empty(grid.shape, np.float32) if host else None
        fitted, _ = run_mlem(
            geometry,
            y,
            grid=grid,
            detector=detector,
            init_x=x.reshape(grid.shape),
            config=MLEMConfig(iterations=1),
            background=b,
            out=output,
        )
        x = np.asarray(fitted, dtype=np.float64).ravel()
        np.testing.assert_allclose(x, expected, rtol=2e-5, atol=2e-6)
        new_mean = matrix @ x + background
        assert np.sum(new_mean - data * np.log(new_mean)) < incumbent


@pytest.mark.numerical
def test_mlem_public_workflow_improves_likelihood_and_image(problem):
    grid, detector, geometry, matrix = problem
    truth = np.linspace(0.2, 1.1, 12)
    data = matrix @ truth
    scan = tj.Scan(data.reshape(5, 4, 5).astype(np.float32), geometry)
    previous = np.ones(12)
    valid = data > 0

    def likelihood(p):
        return np.sum(p[valid] - data[valid] * np.log(p[valid]))

    for iterations in [1, 10, 100]:
        volume = np.asarray(tj.reconstruct(scan, "mlem", iterations=iterations).volume).ravel()
        old, new = matrix @ previous, matrix @ volume
        assert likelihood(new) <= likelihood(old) + 1e-5
        assert np.linalg.norm(volume - truth) < np.linalg.norm(previous - truth)
        previous = volume
    assert np.linalg.norm(previous - truth) / np.linalg.norm(truth) < 0.04
    zero, _ = mlem(
        geometry, grid, detector, np.zeros((5, 4, 5), np.float32), config=MLEMConfig(iterations=2)
    )
    np.testing.assert_array_equal(np.asarray(zero).ravel()[matrix.sum(axis=0) > 0], 0)
    if isinstance(geometry, LaminographyGeometry):
        initial = np.maximum(np.asarray(tj.reconstruct(scan, "fbp").volume), 0)
        expected, _ = mlem(
            geometry, grid, detector, np.asarray(scan.projections), init_x=initial,
            config=MLEMConfig(iterations=1),
        )  # fmt: skip
        warm = tj.reconstruct(scan, "mlem", iterations=1, warm_start=True)
        np.testing.assert_allclose(warm.volume, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.numerical
@pytest.mark.parametrize("subsets", [1, 2])
def test_unobserved_activity_is_zero_not_the_initial_constant(subsets):
    geometry = tj.ParallelGeometry(Grid(3, 1, 3, 1, 1, 1), Detector(1, 1, 1, 1), [0, 90, 0])
    volume, _ = mlem(
        geometry, geometry.grid, geometry.detector, np.array([2, 6, 2], np.float32)[:, None, None],
        init_x=np.full((3, 1, 3), 7, np.float32),
        config=MLEMConfig(iterations=100, subsets=subsets),
    )  # fmt: skip
    np.testing.assert_allclose(
        np.asarray(volume), np.asarray([[[0, 2, 0]]] * 3).transpose(2, 1, 0), atol=1e-5
    )


@pytest.mark.numerical
def test_uncached_sensitivities_preserve_visibility_and_updates(monkeypatch):
    module = import_module("tomojax.recon.mlem")
    geometry = tj.ParallelGeometry(Grid(3, 2, 3, 1, 1, 1), Detector(2, 1, 1, 1), [90, 0, 0])
    data = np.array([2, 1, 3, 2, 3, 2], np.float32).reshape(3, 1, 2)
    for iterations in (0, 1, 3):
        config = MLEMConfig(iterations=iterations, subsets=2)
        expected = tj.reconstruct(tj.Scan(data, geometry), "mlem", config=config).volume
        with monkeypatch.context() as patch:
            patch.setattr(module, "_SENSITIVITY_CACHE_BYTES", 0)
            patch.setattr(module, "device_free_memory_bytes", lambda: 0)
            actual = tj.reconstruct(tj.Scan(data, geometry), "mlem", config=config).volume
        np.testing.assert_array_equal(np.asarray(actual)[[0, 2]], 0)
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)


@pytest.mark.numerical
@pytest.mark.parametrize(("subsets", "batch"), [(1, 2), (3, 1)])
def test_streamed_counts_match_resident_subsets_and_release_sources(
    problem, monkeypatch, subsets, batch
):
    module = import_module("tomojax.recon.mlem")
    host = import_module("tomojax.backends.host_stream")
    grid, detector, geometry, matrix = problem
    data = (matrix @ np.linspace(0.2, 1.1, 12)).reshape(5, 4, 5).astype(np.float32)
    config = MLEMConfig(iterations=3, subsets=subsets, views_per_batch=batch)
    expected = mlem(geometry, grid, detector, data, config=config)[0]
    original, reads = host._read, []

    def read(key, start, weights_key, indices, *, size):
        reads.append(np.asarray(indices).copy())
        assert size == batch and indices.shape == (batch,)
        return original(key, start, weights_key, indices, size=size)

    monkeypatch.setattr(host, "_read", read)
    monkeypatch.setattr(module, "should_stream", lambda *args, **kwargs: True)
    registered = set(host._SOURCES)
    for scale in (1, 2):
        actual = mlem(geometry, grid, detector, data * scale, config=config)[0]
        np.testing.assert_allclose(actual, expected * scale, rtol=2e-6, atol=2e-6)
        assert set(host._SOURCES) == registered
    assert set(np.concatenate(reads)) == set(range(5))


def test_watched_axial_visibility_occupies_at_most_one_plane(monkeypatch):
    from jax.tree import leaves

    from tomojax import progress

    grid = Grid(5, 4, 3, 1, 1, 1)
    detector = Detector(5, 3, 1, 1)
    geometry = tj.ParallelGeometry(grid, detector, [0, 45, 90])
    module = import_module("tomojax.recon.mlem")
    segment = module._segment
    mask_sizes = []

    def measured(*args, **kwargs):
        result = segment(*args, **kwargs)
        mask_sizes.extend(a.size for a in leaves(result) if a.dtype == bool and a.ndim > 0)
        return result

    monkeypatch.setattr(module, "_segment", measured)
    with progress.watch(lambda _: None):
        mlem(
            geometry,
            grid,
            detector,
            np.ones((3, 3, 5), np.float32),
            config=MLEMConfig(iterations=2, subsets=2),
        )
    assert max(mask_sizes, default=0) <= grid.nx * grid.ny


@pytest.mark.numerical
def test_single_plane_sensitivities_match_full_axial_norms(monkeypatch):
    module = import_module("tomojax.recon.mlem")
    monkeypatch.setattr(module, "_SENSITIVITY_CACHE_BYTES", 0)
    monkeypatch.setattr(module, "device_free_memory_bytes", lambda: 2**30)
    rng = np.random.default_rng(9)
    grid = Grid(5, 4, 3, 0.8, 1.1, 1.3, vol_origin=(1.3, -2.7, 2.5 - 2 * 1.3 / 2))
    detector = Detector(8, 3, 0.8, 1.3, (0.2, 2.5))
    geometry = tj.ParallelGeometry(grid, detector, [11, 89, 141, 63, 122])
    truth = rng.uniform(0.1, 1, (3, 4, 5)).astype(np.float32)
    scan = tj.Scan(np.asarray(tj.project(geometry, truth)), geometry)
    support = rng.uniform(size=truth.shape) > 0.3
    for iterations in (0, 3):
        cfg = MLEMConfig(iterations=iterations, subsets=3, support=support)
        actual = tj.reconstruct(scan, "mlem", config=cfg).volume
        with monkeypatch.context() as patch:
            patch.setattr(module, "independent_planes", lambda *_: False)
            expected = tj.reconstruct(scan, "mlem", config=cfg).volume
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)


@pytest.mark.numerical
def test_separately_allocated_norms_match_inline_cache(problem, monkeypatch):
    module = import_module("tomojax.recon.mlem")
    grid, detector, geometry, matrix = problem
    data = (matrix @ np.linspace(0.2, 1.1, 12)).reshape(5, 4, 5).astype(np.float32)
    cfg = MLEMConfig(iterations=3, subsets=3, views_per_batch=2)
    expected = mlem(geometry, grid, detector, data, config=cfg)[0]
    monkeypatch.setattr(module, "_SENSITIVITY_CACHE_BYTES", 0)
    monkeypatch.setattr(module, "device_free_memory_bytes", lambda: 2**30)
    for _ in range(2):
        actual = mlem(geometry, grid, detector, data, config=cfg)[0]
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)


@pytest.fixture
def host_slabs(monkeypatch):
    """Force cone EM onto one-plane host slabs."""
    monkeypatch.setattr(import_module("tomojax.recon.mlem"), "host_volumes", lambda *_, **__: True)
    monkeypatch.setattr(
        import_module("tomojax.recon._cone_slabs"), "slab_depth", lambda *_, **__: 1
    )


@pytest.mark.numerical
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_host_cone_updates_match_dense_transpose_without_consuming_inputs(
    problem, host_slabs, dtype
):
    grid, detector, geometry, matrix = problem
    if not isinstance(geometry, ConeSegments):
        pytest.skip("coupled volume partition is for cone geometry")
    support = np.ones((2, 2, 3), bool)
    support[0] = False
    initial = np.full((2, 2, 3), 0.7, np.float32)
    initial[0] = np.nan  # excluded values must not enter the likelihood
    data = (matrix @ np.linspace(0.2, 1.1, 12)).reshape(5, 4, 5).astype(dtype)
    for iterations in (0, 2):
        expected = np.where(support, initial, 0).ravel().astype(np.float64)
        order = np.argsort(geometry.angles, kind="stable")
        for _ in range(iterations):
            for group in range(3):
                a = matrix[(order[group::3, None] * 20 + np.arange(20)).ravel()]
                measured = data[order[group::3]].ravel()
                prediction = a @ expected
                ratio = np.divide(
                    measured, prediction, out=np.zeros_like(measured), where=prediction > 0
                )
                norm = a.sum(axis=0)
                expected *= np.divide(a.T @ ratio, norm, out=np.ones(12), where=norm > 0)
        expected[matrix.sum(axis=0) == 0] = 0
        volume, info = mlem(
            geometry,
            grid,
            detector,
            data,
            init_x=initial,
            config=MLEMConfig(iterations=iterations, subsets=3, support=support, views_per_batch=2),
        )
        assert isinstance(volume, np.ndarray) and info["host_slabs"]
        assert volume.flags.c_contiguous
        np.testing.assert_allclose(volume.ravel(), expected, rtol=2e-5, atol=2e-6)
    assert np.isnan(initial[0]).all()
    np.testing.assert_array_equal(initial[1:], np.float32(0.7))


@pytest.mark.numerical
def test_host_cone_warm_start_fills_out_before_em(monkeypatch, tmp_path):
    grid = Grid(7, 5, 9, 0.8, 1.1, 0.6, vol_center=(0.1, -0.2, 0.3))
    detector = Detector(11, 9, 0.9, 0.8)
    angles = np.linspace(0, 360, 12, endpoint=False)
    geometry = ConeSegments(
        tuple(
            ConeGeometry(grid, detector, angles, ConeBeam(20, 35, source_height=h))
            for h in (-0.7, 1.2)
        )
    )
    data = np.random.default_rng(925).uniform(0.1, 1, (24, 9, 11)).astype(np.float32)
    # This comparison isolates FDK initialization followed by the primitive's
    # observed-count update. The zero-ended rows have no exterior intensity.
    data[..., :2] = data[..., -2:] = 0
    cfg = MLEMConfig(iterations=1, subsets=3, views_per_batch=3)
    from tomojax.recon.fdk import fdk_host

    start = np.maximum(fdk_host(geometry, grid, detector, data), 0)
    expected, _ = mlem(geometry, grid, detector, data, init_x=start, config=cfg)
    out = np.lib.format.open_memmap(
        tmp_path / "x.npy", "w+", np.float32, (9, 5, 7), fortran_order=False
    )
    monkeypatch.setattr(import_module("tomojax.recon._cone_slabs"), "slab_depth", lambda *_: 2)
    actual = tj.reconstruct(tj.Scan(data, geometry), "mlem", config=cfg, warm_start=True, out=out)
    assert actual.volume is out and actual.info["host_slabs"]
    assert mapping(actual.info["placement"])["strategy"] == "slabbed"
    np.testing.assert_allclose(out, expected, rtol=4e-5, atol=2e-6)


@pytest.mark.numerical
@pytest.mark.parametrize("shifted", [False, True])
def test_mlem_matches_dense_updates_with_an_explicit_detector_grid(shifted):
    import jax.numpy as jnp

    # check-public-imports: allow-private
    from tomojax.core.geometry.base import get_detector_grid_device
    from tomojax.geometry import stack_view_poses

    # check-public-imports: allow-private
    from tomojax.recon._projection import projection_operators

    grid = Grid(3, 2, 2, 0.8, 1.1, 1.3)
    detector = Detector(5, 4, 0.7, 1.2, (0.17, -0.23))
    angles = [83, 13, 161, 49, 122]
    geometry = LaminographyGeometry(grid, detector, angles, tilt=23)
    det_grid = None
    if shifted:  # the lattice moved a third of a pixel along u
        u, v = get_detector_grid_device(detector)
        det_grid = (u + 0.7 / 3, v)
    poses = stack_view_poses(geometry, 5)
    forward, _ = projection_operators(poses, grid, detector, det_grid, "jax", 5, "joseph")
    basis = np.eye(12, dtype=np.float32).reshape(12, 2, 2, 3)
    matrix = np.stack([np.asarray(forward(jnp.asarray(x))).ravel() for x in basis], axis=1)
    matrix = matrix.astype(np.float64)
    truth = np.linspace(0.2, 1.1, 12)
    data = matrix @ truth
    expected = np.full(12, 0.7)
    order = np.argsort(angles, kind="stable")
    for _ in range(3):
        for group in range(2):
            rows = (order[group::2, None] * 20 + np.arange(20)).ravel()
            a = matrix[rows]
            den = a @ expected
            ratio = np.divide(data[rows], den, out=np.zeros_like(den), where=den > 0)
            sensitivity = a.sum(axis=0)
            expected *= np.divide(a.T @ ratio, sensitivity, out=np.ones(12), where=sensitivity > 0)
    config = MLEMConfig(iterations=3, subsets=2, backend="jax")
    volume, _ = mlem(
        geometry, grid, detector, data.reshape(5, 4, 5).astype(np.float32),
        init_x=np.full((2, 2, 3), 0.7, np.float32), config=config, det_grid=det_grid,
    )  # fmt: skip
    np.testing.assert_allclose(np.asarray(volume).ravel(), expected, rtol=2e-5, atol=2e-6)
