"""The levels' observations come from one front-to-back pass over the frames.

Coarsened observations average finite pixels and weight each block by its observed fraction.
"""

from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest

from tests._checks import mapping, number
import tomojax as tj
from tomojax.alignment import AlignConfig

# check-public-imports: allow-private
from tomojax.alignment._joint import _background, _fit, _neighbor, _noise, _visibility
from tomojax.geometry import stack_view_poses

pytestmark = pytest.mark.numerical


@pytest.mark.parametrize("missing", [False, True])
def test_coarsening_memory_map_matches_dense_fp32(tmp_path, missing):
    source = np.lib.format.open_memmap(tmp_path / "views.npy", "w+", dtype="f8", shape=(3, 6, 8))
    source[:] = np.random.default_rng(81).normal(size=source.shape)
    if missing:
        source[1, 2, 3] = np.nan
    (actual, *_), *rest = _fit._read(source, [2], views_per_batch=1)
    (expected, *_), *expected_rest = _fit._read(source.astype(np.float32), [2], views_per_batch=3)
    assert (actual[1] is None) is not missing
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    assert rest == expected_rest


def test_partial_blocks_average_their_finite_pixels():
    measured = np.arange(4 * 4 * 4, dtype=np.float32).reshape(4, 4, 4)
    measured[1, 0, 0] = np.nan
    measured[2, 2:, 2:] = np.nan
    [(y, precision)], _, _ = _fit._read(measured, [2], views_per_batch=1)
    np.testing.assert_allclose(y[1, 0, 0], np.mean([17, 20, 21]))
    assert precision is not None
    np.testing.assert_allclose(precision[1, 0, 0], 0.75)
    assert y[2, 1, 1] == 0 and precision[2, 1, 1] == 0
    np.testing.assert_array_equal(precision[2, :, 0], 1)
    np.testing.assert_array_equal(precision[[0, 3]], 1)


@pytest.mark.parametrize("sparse_contrasts", [False, True])
def test_the_native_detector_window_is_released_after_binning(tmp_path, sparse_contrasts):
    maps = Path("/proc/self/smaps")
    if not maps.exists():
        pytest.skip("mapping RSS requires Linux procfs")
    path = tmp_path / "native.bin"
    projections = np.memmap(path, np.float32, "w+", shape=(33, 257, 263))
    projections[:] = np.random.default_rng(4).normal(size=projections.shape)
    if sparse_contrasts:
        projections[:, :, ::4] = np.nan
    projections.flush()

    def resident_bytes():
        selected = False
        total = 0
        for line in maps.read_text().splitlines():
            if "-" in line.split(maxsplit=1)[0]:
                selected = line.endswith(str(path))
            elif selected and line.startswith("Rss:"):
                total += int(line.split()[1]) * 1024
        return total

    # Fault the whole mapping back in after writeback, before measuring what binning releases.
    np.count_nonzero(projections)
    assert resident_bytes() >= projections.nbytes
    _fit._read(projections[:, :256, :256], [4, 8], views_per_batch=3)
    assert resident_bytes() < projections[0].nbytes


@pytest.mark.parametrize("on_device", [False, True])
@pytest.mark.parametrize("missing_columns", [False, True])
def test_one_pass_gives_each_binning_the_scale_and_the_noise_of_separate_reads(
    missing_columns, on_device
):
    # More windows than the noise estimate samples, so they are drawn at random and fall in
    # every slab; with every fourth column missing no fourth-order window is whole and the
    # estimate falls back to lower orders.
    values = np.random.default_rng(83).normal(1.0, 0.1, size=(40, 53, 57))
    if missing_columns:
        values[:, :, ::4] = np.nan
    src = jax.device_put(values.astype(np.float32)) if on_device else values
    binned, scale, sd = _fit._read(src, [2, 4], views_per_batch=3)
    for b, (y, precision) in zip([2, 4], binned, strict=True):
        [(alone, alone_precision)], _, _ = _fit._read(values, [b], views_per_batch=7)
        np.testing.assert_array_equal(y, alone)
        np.testing.assert_array_equal(precision, alone_precision)
        assert (precision is None) is (alone_precision is None) is not missing_columns
    sample = values[:: len(values) // 16].astype(np.float32)
    peak = np.max(np.abs(sample[np.isfinite(sample)]))
    assert scale == 2.0 ** -np.round(np.log2(peak))
    assert sd == _noise.estimate_noise(values, dtype=np.float32)


def test_coarsening_reads_one_view_batch_at_a_time():
    values = np.random.default_rng(82).normal(size=(5, 6, 8))

    class Source:
        shape = values.shape

        def __init__(self):
            self.reads: list[int] = []

        def __getitem__(self, key):
            block = values[key]
            self.reads.append(len(block))
            return block

        def __array__(self, *args, **kwargs):
            raise AssertionError("the whole stack must not be converted at once")

    source = Source()
    [(actual, _)], _, _ = _fit._read(source, [2], views_per_batch=2)
    [(expected, _)], _, _ = _fit._read(values.astype(np.float32), [2], views_per_batch=5)
    np.testing.assert_array_equal(actual, expected)
    assert source.reads == [2, 2, 1]  # a partial last batch, never more than two views


class _Recorded(np.ndarray):
    """Frames that record the views each indexing asks for (a slice as a range)."""

    def __array_finalize__(self, obj):
        self.reads = getattr(obj, "reads", None)

    def __getitem__(self, key):
        views = key[0] if isinstance(key, tuple) else key
        if not (isinstance(views, slice) and views == slice(None)):  # a crop keeps every view
            assert self.reads is not None
            self.reads.append(range(len(self))[views] if isinstance(views, slice) else "gather")
        return super().__getitem__(key)


@pytest.mark.slow
def test_the_fit_reads_the_frames_front_to_back_once():
    # A memory map read at random stops reading ahead, and a sweep after that reads a page per
    # fault: every level's observations, the scale and the noise come from one sweep.
    grid, detector, views = tj.Grid(16, 16, 8, 1.0, 1.0, 1.0), tj.Detector(24, 12, 1.0, 1.0), 40
    geometry = tj.ParallelGeometry(grid, detector, np.linspace(0, 180, views, endpoint=False))
    volume = np.zeros((8, 16, 16), np.float32)
    volume[2:6, 4:11, 5:12] = 1.0
    projections = np.array(tj.project(geometry, volume)).view(_Recorded)
    projections.reads = []
    nominal = np.asarray(stack_view_poses(geometry, views))
    _fit.fit_poses(projections, nominal, grid, detector)
    assert projections.reads == [range(s, min(s + 16, views)) for s in range(0, views, 16)]


def test_column_calibration_respects_missing_rays_at_both_resolutions():
    rng = np.random.default_rng(31)
    data = rng.normal(0, 0.01, (64, 16, 32)).astype(np.float32)
    data[:, 4:10, 9:20] += 0.8
    data += rng.normal(0, 0.06, 32).astype(np.float32)
    data[::5, :, 7] = np.nan
    data[:, 8:, 3::5] = np.nan
    data[:, :, -1] = np.nan
    levels, _, noise = _fit._read(data, [2, 1])
    _fit.calibrate_columns(levels, [2, 1], noise, model="both", coverage=True)
    coarse, fine = levels
    weighted = (fine[0] * fine[1]).reshape(64, 8, 2, 16, 2).mean(axis=(2, 4))
    np.testing.assert_allclose(coarse[0] * coarse[1], weighted, rtol=1e-6, atol=2e-7)
    assert np.std(fine[0][:, :3, :-1].mean((0, 1))) < 0.03


@pytest.mark.slow
def test_column_shadow_on_a_stationary_object_keeps_pose_and_image():
    sim = tj.simulate("shepp", size=48, n_views=96, geometry="parallel")
    data = np.asarray(sim.scan.projections)
    profile = data.mean(axis=1)
    shadow = np.zeros_like(profile)
    u = np.arange(data.shape[-1])
    for i, row in enumerate(profile):
        shift = 3 * np.sin(i * 0.8) * np.exp(-(((i - 27) / 7) ** 2))
        shadow[i] = np.interp(u - shift, u, row) - row
    measured = replace(sim.scan, projections=data + shadow[:, None, :])
    config = AlignConfig(detector_columns="both", image_tv_weight="coverage")
    result = tj.align(measured, fit="translations", grid=measured.grid, config=config)
    assert np.sqrt(np.mean(result.poses[:, 3] ** 2)) < 0.02
    relative_error = np.linalg.norm(result.image - sim.phantom) / np.linalg.norm(sim.phantom)
    assert relative_error < 0.16


def test_masked_column_covariance_has_matched_transpose_and_preserves_flux():
    import jax.numpy as jnp

    column_filter = _fit.column_filter

    rng = np.random.default_rng(711)
    x, z = rng.normal(size=(2, 4, 3, 8, 7)).astype(np.float32)
    w = rng.uniform(0.15, 1, (4, 8, 7)).astype(np.float32)
    w[0] = 0
    w[1, :, 3] = 0
    w[2, 2:5, :4] = 0
    forward = column_filter(x, 0.85, w)
    masked = np.where(w[:, None] > 0, x, np.nan)
    np.testing.assert_array_equal(column_filter(masked, 0.85, w), forward)
    adjoint = column_filter(jnp.asarray(z), 0.85, jnp.asarray(w), transpose=True)
    np.testing.assert_allclose(np.vdot(forward, z), np.vdot(x, adjoint), rtol=2e-6)
    np.testing.assert_allclose(
        (forward * w[:, None]).sum((2, 3)), (x * w[:, None]).sum((2, 3)), atol=2e-6
    )
    columns = np.broadcast_to(x[:, :, :1, :], x.shape)
    filtered = column_filter(columns, 0.85, None)
    contrast = columns - columns.mean(axis=-1, keepdims=True)
    np.testing.assert_allclose(filtered, columns - 0.85 * contrast, atol=3e-7)


def test_column_calibration_requires_evidence_in_distant_rows():
    rng = np.random.default_rng(13)
    n, v, u = 96, 32, 48
    data = rng.normal(0, 0.01, (n, v, u)).astype(np.float32)
    t = np.arange(n)[:, None]
    x = np.linspace(-1, 1, u)
    signal = (0.2 * np.exp(-(((t - 24) / 3) ** 2)) * np.sin(2 * np.pi * x)).astype(np.float32)
    localized = data.copy()
    localized[:, v // 4 : 3 * v // 4] += signal[:, None]
    common = data + signal[:, None]
    residual = []
    for original in (localized, common):
        levels, _, noise = _fit._read(original, [1])
        _fit.calibrate_columns(levels, [1], noise, model="both", coverage=True)
        result = levels[0][0]
        # Score the imposed field at its peak, relative to exposures far from it.
        difference = (result[24] - result[60:80].mean(axis=0))[v // 4 : 3 * v // 4].mean(axis=0)
        residual.append(np.vdot(difference, signal[24]) / np.vdot(signal[24], signal[24]))
    assert residual[0] == pytest.approx(1.0, abs=0.05)
    assert residual[1] < 0.1


def test_image_prior_uses_the_rolled_and_cropped_detector_footprint():
    g = tj.Grid(5, 5, 5, 1, 1, 1)
    d = tj.Detector(3, 5, 1, 1, center=(-1, 0))
    ops = _fit.Operators(
        g,
        d,
        np.stack([np.eye(4), np.eye(4)]),
        native=(1, 1),
        lever=2,
        detector_roll=90,
        detector_pivot=(0, 0),
    )
    weight = _visibility.visibility_gradient(ops)
    # The high-column crop removes lab-z = 1 and 2 after a quarter turn.
    np.testing.assert_allclose(weight[:, 2, 2], [0, 0, 1, 0, 0], atol=1e-6)


def test_image_nodes_follow_the_magnified_corner_motion_and_each_acquisition():
    grid = tj.Grid(4, 4, 4, 1, 1, 1)
    detector = tj.Detector(16, 16, 1, 1)
    at = np.tile(np.arange(9), 2)
    order = _fit.ViewOrder(len(at), at)
    poses = np.tile(np.eye(4), (len(at), 1, 1))
    poses[:, 0, 3] = at / 8
    flat = _fit.image_views(grid, detector, 1, poses, None, 0.0, order)
    np.testing.assert_array_equal(flat, [0, 8, 9, 17])
    # Source y=-12, closest box face y=-2: projection magnifies the motion 20/10.
    frame = [[0, 8, 0], [1, 0, 0], [0, 0, 1], [0, -12, 0]]
    cone = _fit.image_views(grid, detector, 1, poses, np.tile(frame, (len(at), 1, 1)), 0.0, order)
    np.testing.assert_array_equal(cone, [0, 4, 8, 9, 13, 17])


def test_equal_weight_image_nodes_represent_equal_numbers_of_exposures_per_orbit():
    grid = tj.Grid(4, 4, 4, 1, 1, 1)
    detector = tj.Detector(16, 16, 1, 1)
    # The first half moves slowly enough to skip three views at a time.
    # A two-view stride resolves both halves with the same exposure weight.
    travel = np.r_[0, np.cumsum([0.24] * 6 + [0.46] * 5)]
    poses = np.tile(np.eye(4), (len(travel), 1, 1))
    poses[:, 0, 3] = travel
    nodes = _fit.image_views(grid, detector, 1, poses, None, 0.0, _fit.ViewOrder(len(poses)))
    np.testing.assert_array_equal(nodes, [0, 2, 4, 6, 8, 10, 11])


def test_two_subpixel_steps_cannot_be_merged_across_an_unresolved_interval():
    grid = tj.Grid(4, 4, 4, 1, 1, 1)
    detector = tj.Detector(16, 16, 1, 1)
    poses = np.tile(np.eye(4), (7, 1, 1))
    poses[:, 0, 3] = 0.75 * np.arange(7)
    nodes = _fit.image_views(grid, detector, 1, poses, None, 0.0, _fit.ViewOrder(7))
    np.testing.assert_array_equal(nodes, np.arange(7))


@pytest.mark.slow
def test_angular_sampling_still_fits_a_jump_between_image_nodes():
    grid, detector, n = tj.Grid(12, 12, 6, 1, 1, 1), tj.Detector(18, 8, 1, 1), 256
    geometry = tj.ParallelGeometry(grid, detector, np.linspace(0, 180, n, endpoint=False))
    z, y, x = np.indices(grid.shape)
    volume = np.exp(-((x - 3.4) ** 2 + (y - 7.1) ** 2 + (z - 1.8) ** 2) / 3).astype(np.float32)
    nominal = np.asarray(stack_view_poses(geometry, n))
    scan = tj.Scan(np.zeros((n, 8, 18), np.float32), geometry)
    shifts = np.zeros((n, 6))
    shifts[1, 3] = 0.8
    data = np.asarray(tj.project(scan.with_poses(shifts).geometry, volume))
    _, _, table, info = _fit.fit_poses(data, nominal, grid, detector)
    assert table is not None and info["image_view_count"] < n
    assert info["measured_poses"] is not None and info["measured_poses"]["steps"]
    assert table[1, 3] - 0.5 * (table[0, 3] + table[2, 3]) == pytest.approx(0.8, abs=0.12)


def test_row_fitted_input_reads_each_row_once_across_detector_blocks_and_noise_windows():
    from tomojax.core.projections import ProjectionSource

    data = np.random.default_rng(42).normal(size=(23, 21, 33)).astype(np.float32)
    data[:, 6:12, 12:18] = np.nan
    requests = []

    def read(views, lo, hi):
        np.testing.assert_array_equal(views, np.arange(len(data)))
        requests.append((lo, hi))
        return data[:, lo:hi]

    source = ProjectionSource(data.shape, read)
    source.row_batch = 5
    expected, scale, sigma = _fit._read(data, [6, 3], window=(18, 30))
    actual, factor, noise = _fit._read(source, [6, 3], window=(18, 30))
    assert requests == [(0, 5), (5, 10), (10, 15), (15, 18)]
    assert factor == scale and noise == sigma
    for (values, weights), (want, mask) in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(values, want)
        np.testing.assert_array_equal(weights, mask)


@pytest.mark.gpu
def test_device_row_sampling_preserves_masks_partial_squares_and_native_noise():
    from tomojax.core.projections import ProjectionSource

    data = np.random.default_rng(39).normal(size=(27, 24, 35)).astype(np.float32)
    data[:, 6:12, 12:18] = np.nan
    requests = []

    def read_rows(first, stop):
        requests.append((first, stop))
        return jax.device_put(data[:, first:stop])

    source = ProjectionSource(data.shape, lambda ids, first, stop: data[ids, first:stop])
    source.row_batch = 2
    source.device_rows = read_rows
    expected, scale, noise = _fit._read(data, [6, 3], window=(24, 30))
    actual, measured_scale, measured_noise = _fit._read(source, [6, 3], window=(24, 30))
    assert sorted(requests) == [(i, i + 2) for i in range(0, 24, 2)]
    assert measured_scale == scale and measured_noise == noise
    for (values, weights), (reference, observed) in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(values, reference)
        np.testing.assert_array_equal(weights, observed)


def test_only_column_changes_shared_by_distant_rows_reduce_their_precision():
    # Different affine trends meet at a reset in acquisition time. The predicted
    # row means should have no innovation on either side of the reset.
    times = np.tile([0, 2, 5, 6, 8], 2)
    trend = np.r_[times[:5] + 30, -times[5:]]
    profile = np.arange(12, dtype=np.float32) - 5.5
    noise = np.random.default_rng(42).normal(0, 0.1, size=(8, 12))
    y = (trend[:, None, None] * profile + noise).astype(np.float32)
    y[:5, :2, 1] = np.nan

    def estimate():
        _, full, _, _, _, _ = _fit._observations(
            y, [1], y.shape[1:], AlignConfig(), times, np.delete(np.arange(10), 4)
        )
        assert full is not None
        return full[1].attenuation

    assert estimate() == pytest.approx(0, abs=1e-8)
    y[2, :2] += 4 * profile
    assert estimate() == pytest.approx(0, abs=1e-4)
    y[2, -2:] += 4 * profile
    assert estimate() > 0.9


@pytest.mark.slow
def test_angularly_sampled_cone_fit_recovers_a_shared_horizontal_center_without_local_poses():
    grid = tj.Grid(8, 8, 6, 0.8, 0.8, 1.1)
    detector = tj.Detector(23, 18, 0.9, 1.2)
    angles = np.linspace(0, 360, 360, endpoint=False)
    geometry = tj.ConeGeometry(grid, detector, angles, tj.ConeBeam(40, 65), tilt=16)
    measured = replace(geometry, detector=replace(detector, center=(0.25, -0.2)))
    z, y, x = np.indices(grid.shape)
    volume = np.exp(-((x - 2.8) ** 2 + (y - 4.1) ** 2 + (z - 2.3) ** 2) / 3.3).astype(np.float32)
    data = np.asarray(tj.project(measured, volume))
    result = tj.align(tj.Scan(data, geometry), fit="center", grid=grid, method="joint")
    assert number(result.info["image_view_count"]) < len(angles)
    np.testing.assert_array_equal(result.poses, np.zeros((len(angles), 6)))
    horizontal, _ = mapping(result.info["calibration"])["center"]["change"]
    assert horizontal == pytest.approx(0.25 / detector.du, abs=0.01)


def test_neighbor_motion_recovers_masked_jitter_and_preserves_a_quadratic_on_each_orbit():
    # The geometry accelerates within each orbit, then starts over. Only the
    # injected jitter is measurable from the high-pass part of the images.
    t = np.linspace(0, 1, 120) ** 1.2
    distance = np.tile(3 * t, 2)
    positions = np.tile(t, 2)
    corners = np.broadcast_to(distance[:, None, None], (len(distance), 8, 2))
    h, w = 26, 34
    v, u = np.indices((h, w))
    rng = np.random.default_rng(42)
    shift = rng.normal(0, 0.14, size=(len(distance), 2))

    def feature(cx, cy, width):
        x = u - cx - shift[:, 0, None, None]
        y = v - cy - shift[:, 1, None, None]
        return np.exp(-(x * x + y * y) / (2 * width**2))

    data = (feature(8, 10, 3) + feature(24, 16, 4) + feature(19, 5, 2)).astype(np.float32)
    mass = np.ones_like(data)
    mass[:, 11:14, 3:6] = 0
    data[mass == 0] = 30
    motion = _neighbor.NeighborMotion.measure(data, mass, corners, positions, (1.0, 1.0))
    trend = distance**2
    trend[len(t) :] += 12
    np.testing.assert_allclose(motion.reference @ trend, trend, atol=1e-10)
    expected = shift - motion.reference @ shift
    assert np.sqrt(np.mean((motion.shift[:, :2] - expected) ** 2)) < 0.025
    assert np.max(np.abs(motion.shift[:, 2])) < 0.08
    np.testing.assert_allclose(
        motion.observable, np.broadcast_to(np.eye(3), motion.observable.shape), atol=1e-8
    )


def test_registration_respects_each_views_observed_pixels_in_a_slab():
    rng = np.random.default_rng(42)
    columns = rng.normal(size=(4, 3, 5, 6))
    truth = rng.normal(size=(4, 3))
    residual = np.einsum("nk,nkij->nij", truth, columns)
    weight = np.ones_like(residual)
    weight[1, :, ::2] = 0
    weight[2] = 0
    residual[weight == 0] = 100
    tiles = np.arange(30)
    shift, covariance, observable = _neighbor._normal(columns, residual, weight, tiles)
    valid = [0, 1, 3]
    np.testing.assert_allclose(shift[valid], truth[valid], atol=1e-12)
    np.testing.assert_allclose(observable[valid], np.broadcast_to(np.eye(3), (3, 3, 3)), atol=1e-12)
    for result in (shift, covariance, observable):
        np.testing.assert_array_equal(result[2], 0)


def test_neighbor_registration_keeps_motion_parallel_to_a_straight_wire():
    # A vertical wire measures horizontal translation and rotation. Its image
    # supplies no information about translation along the length of the wire.
    n, h, w = 96, 27, 35
    rng = np.random.default_rng(16)
    jitter = rng.normal(0, 0.18, n)
    column = np.arange(w) - (w - 1) / 2
    wire = np.exp(-0.5 * ((column - jitter[:, None]) / 2.5) ** 2)
    data = np.broadcast_to(wire[:, None, :], (n, h, w)).astype(np.float32)
    positions = np.arange(n)
    corners = np.broadcast_to(positions[:, None, None] / 30, (n, 8, 2))
    motion = _neighbor.NeighborMotion.measure(data, None, corners, positions, (1.0, 1.0))
    observed = np.broadcast_to(np.diag([1.0, 0.0, 1.0]), (n, 3, 3))
    np.testing.assert_allclose(motion.observable, observed, atol=1e-9)
    discrepancy = motion.shift.copy()
    discrepancy[:, 1] = rng.normal(0, 25, n)
    update = motion._update(discrepancy)
    assert np.max(np.abs(update[:, 1])) < 1e-8
    assert np.sqrt(np.mean((update[:, 0] - jitter) ** 2)) < 0.07


def test_exterior_reliability_uses_the_signed_error_in_attenuation_units():
    intensity = np.array([3, -1, 2, 0], np.float32).reshape(2, 1, 2)
    assert _background.attenuation_gain(intensity) == pytest.approx(2 / 3)
    assert _background.attenuation_gain(intensity * 0.003) == pytest.approx(2 / 3)
    assert _background.attenuation_gain(np.abs(intensity)) == 1
    assert _background.attenuation_gain(intensity - 2) == 0
