"""Normalized algebraic updates against a dense matched matrix."""

from contextlib import nullcontext
from dataclasses import replace
import importlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests._checks import required
import tomojax as tj
from tomojax import progress
from tomojax.geometry import ConeSegments
from tomojax.recon import SIRTConfig, sirt


@pytest.mark.gpu
@pytest.mark.parametrize(("subsets", "acceleration"), [(4, False), (1, True)])
def test_chunk_scratch_holds_one_gradient_and_two_view_batches(monkeypatch, subsets, acceleration):
    from tomojax import progress

    module = importlib.import_module("tomojax.recon.sirt")
    segment = module._segment
    temporary = []

    def measured(*args, **kwargs):
        if "norms" in kwargs and not temporary:
            temporary.append(
                required(
                    segment.lower(*args, **kwargs).compile().memory_analysis()
                ).temp_size_in_bytes
            )
        return segment(*args, **kwargs)

    monkeypatch.setattr(module, "_segment", measured)
    n, batch = 256, 64
    grid, detector = tj.Grid(n, n, n, 1, 1, 1), tj.Detector(n, n, 1, 1)
    geometry = tj.ParallelGeometry(grid, detector, np.linspace(0, 180, n, endpoint=False))
    config = SIRTConfig(
        iterations=2,
        backend="cuda",
        views_per_batch=batch,
        subsets=subsets,
        acceleration=acceleration,
    )
    with progress.watch(lambda _: None):
        sirt(geometry, grid, detector, jnp.zeros((n, n, n), jnp.float32), config=config)
    plane = n * n * np.dtype(np.float32).itemsize
    # The pose and indexing buffers and the row/column slices fit in two axial planes.
    assert len(temporary) == 1
    assert temporary[0] <= (n + 2 * batch + 2) * plane


@pytest.fixture(scope="module", params=["parallel", "axial", "cone", "segments"])
def dense_system(request):
    kind = request.param
    grid = tj.Grid(3, 3, 2, 0.8, 1.2, 1.3)
    detector = tj.Detector(5, 4, 0.9, 1.1, (0.1, -0.2))
    if kind == "axial":
        detector = replace(detector, nv=grid.nz, dv=grid.vz, center=(0.1, 0.0))
    angles = [13, 47, 89, 123, 166]
    geometry = (
        tj.ParallelGeometry(grid, detector, angles)
        if kind in {"parallel", "axial"}
        else tj.ConeGeometry(grid, detector, angles, tj.ConeBeam(15, 24))
    )
    if kind == "segments":
        geometry = ConeSegments(
            (
                replace(geometry, angles=angles[:2]),
                replace(
                    geometry,
                    angles=angles[2:],
                    beam=tj.ConeBeam(19, 28),
                    detector=replace(detector, center=(-0.2, 0.4)),
                ),
            )
        )
    # Assemble A one column at a time, independent of the solver and transpose.
    basis = np.eye(18, dtype=np.float32).reshape((18, *grid.shape))
    matrix = np.stack([np.asarray(tj.project(geometry, x)).ravel() for x in basis], axis=1)
    return geometry, grid, detector, matrix


# Exercise every schedule with both storage paths and both support modes.
# Alternate the masks so each path sees both full and masked volumes.
@pytest.mark.numerical
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("subsets", "acceleration", "batch", "mask_streamed"),
    [
        (1, False, 2, True),
        (2, False, 2, False),
        (5, False, 2, True),
        (1, True, 2, False),
        (1, False, 4, False),
    ],
)
def test_sirt_dense_updates_with_bounds_support_and_tail(
    monkeypatch, dense_system, subsets, acceleration, batch, stream, mask_streamed
):
    monkeypatch.setattr(
        importlib.import_module(sirt.__module__), "should_stream", lambda *a, **k: stream
    )
    geometry, grid, detector, matrix = dense_system
    shape = grid.shape
    masked = stream == mask_streamed
    rng = np.random.default_rng(12)
    truth = rng.uniform(0.1, 0.8, size=18)
    support = np.ones(18, np.float32)
    if masked:
        support[[2, 7, 13]] = 0
    truth *= support
    data = matrix @ truth
    expected = np.full(18, 0.2) * support
    extrapolated, time = expected.copy(), 1.0
    relaxation = 1.0 if acceleration else 1.1
    for _ in range(4):
        for index in range(subsets):
            ids = np.arange(5)[index::subsets]
            a = matrix.reshape(5, -1, 18)[ids].reshape(-1, 18).astype(np.float64)
            b = data.reshape(5, -1)[ids].ravel()
            rows, columns = a @ support, a.sum(axis=0)
            point = extrapolated if acceleration else expected
            residual = np.divide(b - a @ point, rows, out=np.zeros_like(b), where=rows > 0)
            update = np.divide(a.T @ residual, columns, out=np.zeros(18), where=columns > 0)
            current = np.clip(point + relaxation * update, 0.05, 0.7) * support
            if acceleration:
                next_time = (1 + np.sqrt(1 + 4 * time**2)) / 2
                extrapolated = current + (time - 1) / next_time * (current - expected)
                time = next_time
            expected = current
    volume, info = sirt(
        geometry,
        grid,
        detector,
        data.reshape(5, detector.nv, detector.nu),
        init_x=np.full(shape, 0.2),
        config=SIRTConfig(
            iterations=4,
            subsets=subsets,
            relaxation=relaxation,
            acceleration=acceleration,
            lower_bound=0.05,
            upper_bound=0.7,
            support=support.reshape(shape) if masked else None,
            views_per_batch=batch,
        ),
    )
    np.testing.assert_allclose(np.asarray(volume).ravel(), expected, atol=3e-6, rtol=3e-5)
    assert info["subset_updates"] == 4 * subsets
    assert info["stream"] is stream


@pytest.mark.parametrize(
    ("options", "step"),
    [
        ({"iterations": 3}, 1.75),
        ({"acceleration": False}, 1.75),
        ({}, 1.0),
        ({"iterations": 3, "acceleration": True}, 1.0),
        ({"iterations": 3, "subsets": 2}, 1.0),
        ({"iterations": 3, "relaxation": 0.5}, 0.5),
    ],
)
def test_plain_full_data_sirt_takes_an_over_relaxed_step(options, step):
    """Momentum needs a unit step and ordered subsets can cycle; plain SIRT takes 1.75."""
    assert SIRTConfig(**options).step == step


def test_default_plain_sirt_step_scales_the_first_update():
    # A single unit voxel gives a one-by-one system with A = 1.
    grid = tj.Grid(1, 1, 1, 1, 1, 1)
    geometry = tj.ParallelGeometry(grid, tj.Detector(1, 1, 1, 1), [0.0])
    volume, _ = sirt(
        geometry,
        grid,
        geometry.detector,
        np.ones((1, 1, 1), np.float32),
        config=SIRTConfig(iterations=1),
    )
    np.testing.assert_allclose(volume, 1.75)


@pytest.mark.numerical
@pytest.mark.parametrize("subsets", [1, 3])
def test_public_sirt_converges_on_consistent_data(subsets):
    grid = tj.Grid(5, 5, 1, 1, 1, 1)
    geometry = tj.ParallelGeometry(grid, tj.Detector(9, 1, 1, 1), np.arange(0, 180, 10))
    truth = jnp.zeros((1, 5, 5)).at[:, 1:4, 1:4].set(1)
    data = np.asarray(tj.project(geometry, truth))
    result = tj.reconstruct(
        tj.Scan(data, geometry),
        "sirt",
        config=SIRTConfig(subsets=subsets, lower_bound=0, iterations=100),
    )
    jax.block_until_ready(result.volume)
    assert np.linalg.norm(np.asarray(result.volume) - truth) / np.linalg.norm(truth) < 0.025


@pytest.mark.numerical
@pytest.mark.parametrize(("subsets", "acceleration"), [(1, False), (3, False), (1, True)])
@pytest.mark.parametrize("watched", [False, True])
def test_axial_memory_slabs_preserve_the_full_constrained_solve(
    monkeypatch, subsets, acceleration, watched
):
    import tomojax.backends

    grid = tj.Grid(5, 4, 3, 0.8, 1.2, 1.3, vol_center=(0.2, -0.3, 0.7))
    detector = tj.Detector(7, 3, 0.9, 1.3, (0.1, 0.7))
    geometry = tj.ParallelGeometry(grid, detector, np.arange(0, 180, 20))
    rng = np.random.default_rng(42)
    truth = rng.uniform(size=(3, 4, 5)).astype(np.float32)
    data = np.asarray(tj.project(geometry, truth))
    cfg = SIRTConfig(
        iterations=5,
        subsets=subsets,
        acceleration=acceleration,
        lower_bound=0,
        upper_bound=0.9,
        support=truth > 0.3,
    )
    initial = truth * 0.1
    full, _ = sirt(geometry, grid, detector, data, init_x=initial, config=cfg)
    monkeypatch.setattr(tomojax.backends, "device_free_memory_bytes", lambda: 1)
    with progress.watch(lambda _: None) if watched else nullcontext():
        slabs, info = sirt(geometry, grid, detector, data, init_x=initial, config=cfg)
    assert info["host_slabs"] and isinstance(slabs, np.ndarray)
    np.testing.assert_allclose(slabs, full, atol=3e-6, rtol=3e-5)


def test_axial_slabs_release_each_result_before_solving_the_next(monkeypatch):
    import weakref

    import tomojax.backends

    # check-public-imports: allow-private
    from tomojax.recon._axial_slabs import axial_slabs

    geometry = tj.ParallelGeometry(tj.Grid(3, 3, 3, 1, 1, 1), tj.Detector(3, 3, 1, 1), [0])
    previous = []

    def solve(local, *_):
        assert not previous or previous[-1]() is None
        volume = np.ones((local.grid.nz, 3, 3), np.float32)
        previous.append(weakref.ref(volume))
        return volume, {}

    monkeypatch.setattr(tomojax.backends, "device_free_memory_bytes", lambda: 1)
    result = axial_slabs(
        geometry,
        geometry.grid,
        geometry.detector,
        np.zeros((1, 3, 3)),
        initial=None,
        support=None,
        config=SIRTConfig(),
        solve=solve,
        restore=lambda _: pytest.fail("unexpected checkpoint restore"),
    )
    assert result is not None and len(previous) == 3 and previous[-1]() is None


@pytest.mark.numerical
@pytest.mark.parametrize("warm_start", [False, True])
def test_host_columns_belong_to_the_workflow_not_the_slab_or_next_scan(monkeypatch, warm_start):
    import tomojax.backends

    module = importlib.import_module("tomojax.recon.sirt")
    grid = tj.Grid(7, 5, 5, 0.8, 1.1, 1.0)
    detector = tj.Detector(9, 5, 0.9, 1.0)
    truth = np.random.default_rng(17).uniform(size=(5, 5, 7)).astype(np.float32)
    cfg = SIRTConfig(iterations=2, subsets=3, support=truth > 0.3, upper_bound=0.9)
    monkeypatch.setattr(tomojax.backends, "device_free_memory_bytes", lambda: 10000)
    for offset in (0, 7):
        geometry = tj.ParallelGeometry(grid, detector, np.linspace(0, 180, 17) + offset)
        scan = tj.Scan(np.asarray(tj.project(geometry, truth)), geometry)
        monkeypatch.setattr(module, "_HOST_COLUMN_MIN_BYTES", 2**60)
        reference = tj.reconstruct(scan, "sirt", config=cfg, warm_start=warm_start)
        monkeypatch.setattr(module, "_HOST_COLUMN_MIN_BYTES", 0)
        result = tj.reconstruct(scan, "sirt", config=cfg, warm_start=warm_start)
        assert result.info["host_slabs"] and result.info["slices_per_batch"] == 2
        np.testing.assert_allclose(result.volume, reference.volume, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("accelerated", [False, True])
def test_discrepancy_reports_the_projected_sirt_point_and_replays(accelerated):
    sim = tj.simulate("shepp", size=16, n_views=25, geometry="parallel")
    y = np.asarray(sim.scan.projections)
    y = y + np.float32(0.1 * y.std()) * np.random.default_rng(31).standard_normal(
        y.shape, dtype=np.float32
    )
    scan = tj.Scan(y, sim.scan.geometry)

    def run(steps=None):
        return tj.reconstruct(
            scan, "sirt", config=SIRTConfig(iterations=steps, acceleration=accelerated)
        )

    result = run()
    stop = result.info["effective_iterations"]
    assert 2 < stop < 50
    previous = np.asarray(run(stop - 1).volume)
    if accelerated:
        times = [1.0]
        for _ in range(stop - 1):
            times.append((1 + np.sqrt(1 + 4 * times[-1] ** 2)) / 2)
        previous = previous + (times[-2] - 1) / times[-1] * (
            previous - np.asarray(run(stop - 2).volume)
        )
    rms = np.sqrt(np.mean((np.asarray(tj.project(scan.geometry, previous)) - y) ** 2))
    assert result.info["pre_update_residual_rms"] == pytest.approx(rms, rel=2e-4)
    assert rms <= result.info["projection_error_rms"]
    np.testing.assert_allclose(result.volume, run(stop).volume, rtol=3e-5, atol=3e-6)
