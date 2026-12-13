"""Axial output extents preserve the ray model, selected coordinates and corrections."""

from dataclasses import replace

import numpy as np
import pytest

from tests._checks import sequence
import tomojax as tj
from tomojax.core.projections import ProjectionSource
from tomojax.geometry import grid_volume_origin
from tomojax.recon import FBPConfig, FISTAConfig, FourierConfig


@pytest.mark.parametrize("kind", ["fourier", "fbp", "fdk", "fista"])
@pytest.mark.parametrize("fitted", [False, True])
def test_twenty_selected_planes_match_the_whole_volume(kind, fitted):
    grid = tj.Grid(9, 8, 41, 1, 1, 0.8, vol_center=(0.2, -0.5, 0.7))
    detector = tj.Detector(15, 55, 1, 0.8, (0.25, 0.3))
    angles = np.arange(19) * (360 if kind == "fdk" else 180) / 19
    geometry = (
        tj.ConeGeometry(grid, detector, angles, tj.ConeBeam(60, 75))
        if kind == "fdk"
        else tj.ParallelGeometry(grid, detector, angles)
    )
    rng = np.random.default_rng(16)
    pixels = rng.uniform(0.1, 1, (len(angles), detector.nv, detector.nu)).astype(np.float32)
    config = {
        "fourier": FourierConfig(backend="numpy"),
        "fbp": FBPConfig(backend="jax"),
        "fdk": FBPConfig(backend="jax"),
        "fista": FISTAConfig(backend="jax", tv_weight=0.0007, iterations=2, tv_prox_iterations=2),
    }[kind]
    scan = tj.Scan(pixels, geometry)
    if fitted:
        poses = np.zeros((len(angles), 6))
        poses[:, 3:5] = rng.uniform(-1.3, 1.3, (len(angles), 2))
        scan = scan.with_poses(poses)
    full = tj.reconstruct(scan, config.method, config=config).volume
    touched = set()

    def read(ids, first, stop):
        touched.update(range(first, stop))
        return pixels[ids, first:stop]

    scan = replace(scan, projections=ProjectionSource(pixels.shape, read))
    for selection in (range(10, 30), range(1, 41, 2)):
        touched.clear()
        part = tj.reconstruct(scan, config.method, config=config, slices=selection)
        np.testing.assert_allclose(
            part.volume, np.asarray(full)[list(selection)], atol=np.ptp(full) * 0.001, rtol=0
        )
        if kind == "fista":
            # Two outer steps, each with a two-plane ray reach and two TV updates.
            assert part.info["solved_planes"] == [
                max(0, selection[0] - 8),
                min(grid.nz, selection[-1] + 9),
            ]
        origin = grid_volume_origin(part.grid)
        assert origin[2] == pytest.approx(grid_volume_origin(grid)[2] + selection.start * grid.vz)
        assert part.grid.vz == grid.vz * selection.step
        if kind in {"fourier", "fbp"}:
            assert min(touched) > 0 and max(touched) < detector.nv - 1


@pytest.mark.parametrize("extent", [7, -1, True, 1.5, slice(1, 1), range(1, 9), slice(-1, 4)])
def test_bad_extent_fails_without_reading_measurements(extent):
    grid = tj.Grid(5, 5, 7, 1, 1, 1)
    geometry = tj.ParallelGeometry(grid, tj.Detector(5, 7, 1, 1), [0, 60, 120])

    def refused(*args):
        pytest.fail("invalid extent read detector rows")

    scan = tj.Scan(ProjectionSource((3, 7, 5), refused), geometry)
    with pytest.raises(tj.InvalidParameter) as error:
        tj.reconstruct(scan, "fourier", slices=extent)
    assert error.value.path == "slices"


def test_stride_reads_disjoint_native_rows():
    grid = tj.Grid(7, 7, 33, 1, 1, 1)
    geometry = tj.ParallelGeometry(grid, tj.Detector(7, 33, 1, 1), np.arange(12) * 15)
    rows = set()

    def read(ids, first, stop):
        rows.update(range(first, stop))
        return np.ones((len(ids), stop - first, 7), np.float32)

    scan = tj.Scan(ProjectionSource((12, 33, 7), read), geometry)
    tj.reconstruct(scan, "fourier", slices=slice(None, None, 8))
    assert rows == set(range(0, 33, 8))


def test_axial_fista_calibrates_from_the_same_sample_and_holds_only_contributing_rows():
    grid = tj.Grid(9, 9, 65, 1, 1, 1)
    detector = tj.Detector(9, 65, 1, 1)
    geometry = tj.ParallelGeometry(grid, detector, np.arange(20) * 9)
    rng = np.random.default_rng(42)
    pixels = rng.uniform(0.15, 1, (20, 65, 9)).astype(np.float32)
    pixels[:, ::5, :] *= 3
    config = FISTAConfig(iterations=2, tv_prox_iterations=2, tv_weight=0.003, backend="jax")
    reference = tj.reconstruct(tj.Scan(pixels, geometry), "fista", config=config)
    touched = set()

    def read(ids, lo, hi):
        touched.update(range(lo, hi))
        return pixels[ids, lo:hi]

    part = tj.reconstruct(
        tj.Scan(ProjectionSource(pixels.shape, read), geometry),
        "fista",
        config=config,
        slices=range(30, 35),
    )
    assert set(range(30, 35)) <= touched
    assert len(touched) < grid.nz // 2 and min(touched) < 10 and max(touched) > 55
    assert part.info["lipschitz"] == pytest.approx(reference.info["lipschitz"])
    assert part.info["effective_tv_weight"] == pytest.approx(reference.info["effective_tv_weight"])
    np.testing.assert_allclose(
        part.volume,
        np.asarray(reference.volume)[30:35],
        atol=np.ptp(reference.volume) * 0.001,
        rtol=0,
    )


@pytest.mark.gpu
def test_shifted_fourier_trial_publishes_all_three_planes_from_corrected_device_slabs():
    import jax

    from tomojax import progress
    from tomojax.corrections import Rings

    if jax.default_backend() != "gpu":
        pytest.skip("requires CUDA")
    grid = tj.Grid(9, 8, 13, 1, 1, 1)
    geometry = tj.ParallelGeometry(grid, tj.Detector(11, 13, 1, 1), np.arange(24) * 7.5)
    counts = np.random.default_rng(42).integers(20, 180, size=(24, 13, 11), dtype=np.uint16)
    scan = tj.Frames(counts, geometry, white_level=200).corrected(Rings())
    poses = np.zeros((24, 6), np.float32)
    poses[:, 4] = np.sin(np.deg2rad(geometry.angles))
    scan = scan.with_poses(poses)
    expected = tj.reconstruct(scan.held(), "fourier", config=FourierConfig(backend="numpy"))
    events = []
    with progress.watch(events.append, previews=True):
        trial = tj.reconstruct(
            scan, "fourier", config=FourierConfig(backend="cupy"), slices=range(1, 12, 2)
        )
    np.testing.assert_allclose(
        trial.volume, expected.volume[1:12:2], atol=np.ptp(expected.volume) * 1e-5, rtol=0
    )
    preview = [event for event in events if isinstance(event, progress.Preview)][-1]
    for axis, name in enumerate("zyx"):
        np.testing.assert_array_equal(
            preview.arrays[name].data, np.take(trial.volume, trial.volume.shape[axis] // 2, axis)
        )


def test_default_fista_trial_shares_calibration_and_band_boundaries_with_whole_run():
    from tomojax import progress

    depth = 97
    grid, detector = tj.Grid(7, 7, depth, 1, 1, 1), tj.Detector(7, depth, 1, 1)
    geometry = tj.ParallelGeometry(grid, detector, np.arange(15) * 12)
    pixels = np.random.default_rng(59).uniform(0.1, 1.0, (15, depth, 7)).astype(np.float32)
    pixels[:, depth // 2 :, :3] *= 3
    config = FISTAConfig(backend="jax", exterior="zero")
    expected = tj.reconstruct(tj.Scan(pixels, geometry), "fista", config=config)
    assert min(r["stop"] - r["start"] for r in sequence(expected.info["slab_stopping"])) >= 16
    reads = set()

    def read(ids, first, stop):
        reads.update(range(first, stop))
        return pixels[ids, first:stop]

    scan = tj.Scan(ProjectionSource(pixels.shape, read), geometry)
    selection = range(27, 37, 2)  # across the boundary of the central band
    events = []
    with progress.watch(events.append, previews=True):
        trial = tj.reconstruct(scan, "fista", config=config, slices=selection)
    starts = [event for event in events if isinstance(event, progress.Started)]
    (owner,) = [event for event in starts if event.name == "reconstruct_axial_bands"]
    assert owner.unit == "bands" and owner.total == len(sequence(trial.info["slab_stopping"]))
    assert any(event.name == "reconstruct" and event.parent == owner.task for event in starts)
    assert len(reads) < depth and min(reads) < selection.start and max(reads) > selection.stop
    assert trial.info["lipschitz"] == pytest.approx(expected.info["lipschitz"])
    assert trial.info["effective_tv_weight"] == pytest.approx(expected.info["effective_tv_weight"])
    assert [
        r
        for r in sequence(expected.info["slab_stopping"])
        if any(r["start"] <= z < r["stop"] for z in selection)
    ] == trial.info["slab_stopping"]
    contrast = np.ptp(expected.volume)
    np.testing.assert_allclose(
        trial.volume, expected.volume[selection], atol=0.001 * contrast, rtol=0
    )
    preview = [event for event in events if isinstance(event, progress.Preview)][-1]
    for axis, name in enumerate("zyx"):
        np.testing.assert_array_equal(
            preview.arrays[name].data, np.take(trial.volume, trial.volume.shape[axis] // 2, axis)
        )


def test_dense_axial_fista_uses_every_measurement_and_tracks_the_full_loss():
    # The two measurements at each angle differ. Their normal operators are
    # identical, so either angular quadrature gives the exact displacement.
    rng = np.random.default_rng(814)
    count = 192
    angles = np.repeat(np.arange(count) * 180 / count, 2)
    order = rng.permutation(2 * count)
    grid = tj.Grid(9, 9, 5, 1, 1, 1)
    detector = tj.Detector(9, 5, 1, 1)
    geometry = tj.ParallelGeometry(grid, detector, angles[order])
    truth = np.zeros(grid.shape, np.float32)
    truth[:, 2:5, 4:7] = 0.1
    data = np.asarray(tj.project(geometry, truth)).copy()
    data += (0.02 * (order % 2 - 0.5))[:, None, None]
    scan = tj.Scan(data, geometry)
    config = FISTAConfig(iterations=7, backend="jax", exterior="zero")
    fast = tj.reconstruct(scan, "fista", config=config)

    # An explicit tolerance of zero fixes the iteration count and evaluates the
    # full objective. Compare at the exact update where the automatic fit ended.
    dense = tj.reconstruct(
        scan,
        "fista",
        config=replace(config, iterations=fast.info["effective_iterations"], tolerance=0.0),
    )
    assert fast.info["loss_full_view_interval"] == 2
    np.testing.assert_allclose(fast.volume, dense.volume, atol=1e-5 * truth.max(), rtol=0)
    steps = fast.info["effective_iterations"]
    np.testing.assert_allclose(
        np.asarray(fast.info["loss"])[:steps], np.asarray(dense.info["loss"]), rtol=2e-5
    )
