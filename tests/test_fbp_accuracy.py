"""Independent analytic checks for FBP filtering and physical normalization."""

from __future__ import annotations

from typing import Literal

import jax.numpy as jnp
import numpy as np
import pytest

from tests._checks import required
import tomojax as tj
from tomojax.geometry import Detector, Grid, LaminographyGeometry, ParallelGeometry
from tomojax.recon import FBPConfig, fbp, fbp_host

# check-public-imports: allow-private
from tomojax.recon._fbp_cuda import backproject_filtered_cuda
from tomojax.recon.fbp import _backproject_voxels_jax, continued_rows, row_filter
from tomojax.recon.filters import fft_filter_rows, rfft_filter_array


@pytest.mark.parametrize("nu", [1, 7, 16, 31])
@pytest.mark.parametrize("du", [0.4, 1.0, 2.5])
def test_ramp_filter_matches_linear_convolution(nu: int, du: float) -> None:
    """The finite detector must not wrap the last pixel onto the first."""
    rows = np.random.default_rng(42).normal(size=(3, nu)).astype(np.float32)
    offsets = np.arange(nu)[:, None] - np.arange(nu)[None, :]
    kernel = np.zeros((nu, nu), dtype=np.float64)
    kernel[offsets == 0] = 1.0 / (4.0 * du)
    odd = (offsets % 2) != 0
    kernel[odd] = -1.0 / (np.pi**2 * offsets[odd] ** 2 * du)
    expected = rows @ kernel.T

    filtered = fft_filter_rows(jnp.asarray(rows), rfft_filter_array("ramp", nu, du, jnp.float32))

    np.testing.assert_allclose(filtered, expected, rtol=2e-5, atol=2e-7)


@pytest.mark.parametrize("spacing", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("nu", [64, 96])
def test_fbp_reconstructs_analytic_gaussian_in_physical_units(spacing: float, nu: int) -> None:
    n, n_views = 64, 180
    sigma = 8.0 * spacing
    grid = Grid(n, n, 1, spacing, spacing, spacing)
    detector = Detector(nu, 1, spacing, spacing)
    angles = np.linspace(0.0, 180.0, n_views, endpoint=False, dtype=np.float32)
    geometry = ParallelGeometry(grid, detector, angles)
    x = (np.arange(n) - (n - 1) / 2.0) * spacing
    u = (np.arange(nu) - (nu - 1) / 2.0) * spacing
    profile = np.sqrt(2.0 * np.pi) * sigma * np.exp(-(u**2) / (2.0 * sigma**2))
    projections = jnp.asarray(np.broadcast_to(profile, (n_views, 1, nu)), dtype=jnp.float32)
    expected = np.exp(-(x[:, None] ** 2 + x[None, :] ** 2) / (2.0 * sigma**2))

    actual = np.asarray(fbp(geometry, grid, detector, projections))[0]

    nrmse = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    assert nrmse < 0.01
    np.testing.assert_allclose(actual[n // 2, n // 2], expected[n // 2, n // 2], rtol=0.005)


@pytest.mark.parametrize(
    "backend",
    [
        "jax",
        pytest.param("cuda", marks=pytest.mark.gpu),
    ],
)
@pytest.mark.parametrize("nu", [4, 5])
@pytest.mark.parametrize("batch", [1, 2, 7])
def test_fbp_keeps_filtered_tails_at_shifted_volume_corners(
    monkeypatch, backend: Literal["jax", "cuda", "auto"], nu: int, batch: int
) -> None:
    """Compare all output voxels with an infinite discrete-convolution sum of the continued rows."""
    import importlib

    import jax

    if backend != "jax" and jax.default_backend() != "gpu":
        pytest.skip("requires a CUDA GPU")
    module = importlib.import_module("tomojax.recon.fbp")
    monkeypatch.setattr(module, "parallel_filter_batch_size", lambda *_: batch)
    grid = Grid(9, 7, 1, 0.8, 1.2, 1.0, vol_center=(1.7, -2.3, 0.0))
    detector = Detector(nu, 1, 0.7, 1.0, (0.27, 0.0))
    angles = np.array([0.0, 31.0, 117.0], dtype=np.float32)
    geometry = ParallelGeometry(grid, detector, angles)
    data = np.random.default_rng(901).uniform(0.1, 2.0, size=(3, 1, nu)).astype(np.float32)
    # Rows that end above zero continue one detector width past each edge.
    radius2 = row_filter("ramp", detector, data, exterior="cylinder").radius2
    continued = np.asarray(continued_rows(jnp.asarray(data), detector, radius2), np.float64)[:, 0]
    x = (np.arange(9) - 4) * 0.8 + 1.7
    y = (np.arange(7) - 3) * 1.2 - 2.3
    # Midpoint angular quadrature over the scanned arc: end views cover half a gap beyond.
    weights = np.deg2rad([31.0, 58.5, 86.0])
    expected = np.zeros((7, 9), dtype=np.float64)
    outside_samples = 0
    for angle, row, view_weight in zip(angles, continued, weights, strict=True):
        radians = np.deg2rad(float(angle))
        u = np.cos(radians) * x[None, :] - np.sin(radians) * y[:, None]
        pixel = (u - 0.27) / 0.7 + (nu - 1) / 2
        lower = np.floor(pixel).astype(int)
        fraction = pixel - lower
        outside_samples += np.count_nonzero((pixel < 0) | (pixel > nu - 1))
        for index, weight in [(lower, 1 - fraction), (lower + 1, fraction)]:
            offset = index[..., None] - np.arange(-nu, 2 * nu)
            kernel = np.zeros_like(offset, dtype=np.float64)
            kernel[offset == 0] = 0.25 / 0.7
            odd = offset % 2 != 0
            kernel[odd] = -1 / (np.pi**2 * offset[odd] ** 2 * 0.7)
            expected += view_weight * weight * np.sum(kernel * row, axis=-1)
    assert outside_samples > expected.size
    config = FBPConfig(backend=backend, exterior="cylinder")
    actual = np.asarray(fbp(geometry, grid, detector, data, config=config))[0]
    np.testing.assert_allclose(actual, expected, rtol=4e-5, atol=2e-6)


@pytest.mark.parametrize("backend", ["jax", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("batch", [1, 3, 8])
@pytest.mark.parametrize("separable", [True, False])
def test_streamed_fbp_matches_whole_stack_with_partial_batches(
    backend: Literal["jax", "cuda", "auto"], batch: int, separable: bool
) -> None:
    import jax

    # check-public-imports: allow-private
    from tomojax.recon.fbp import _run_fbp_streamed

    if backend == "cuda" and jax.default_backend() != "gpu":
        pytest.skip("requires a CUDA GPU")
    grid = Grid(7, 6, 3, 0.8, 1.2, 0.7)
    detector = Detector(13, 9, 0.9, 1.0, (0.17, 0.21))
    geometry = ParallelGeometry(grid, detector, [0.0, 31.0, 78.0, 117.0, 161.0])
    poses = jnp.array([geometry.pose_matrix(i) for i in range(5)], dtype=jnp.float32)
    rng = np.random.default_rng(384)
    rows = jnp.array(rng.normal(size=(5, 5, 9)), dtype=jnp.float32)
    scale = jnp.array(rng.uniform(0.5, 1.5, size=5), dtype=jnp.float32)
    params = jnp.array(
        np.column_stack([rng.uniform(0.5, 1, (5, 4)), np.arange(5.0), rng.uniform(0.1, 0.3, 5)]),
        dtype=jnp.float32,
    )
    ramp = row_filter("ramp", detector, rows)

    def run(batch_size: int, kernel: str) -> jnp.ndarray:
        return _run_fbp_streamed(
            poses,
            rows,
            scale,
            params,
            ramp,
            jnp.float32(3.5),
            grid=grid,
            detector=detector,
            backend=kernel,
            batch_size=batch_size,
            z_mode="general",
            separable=separable,
        )

    np.testing.assert_allclose(run(batch, backend), run(5, "jax"), rtol=3e-5, atol=2e-6)


@pytest.mark.parametrize("use_explicit_detector_grid", [False, True])
def test_fbp_is_invariant_to_change_of_length_units(use_explicit_detector_grid: bool) -> None:
    """Scaling all lengths and line integrals leaves attenuation values unchanged."""
    angles = np.asarray([0.0, 37.0, 81.0, 127.0], dtype=np.float32)
    projections = np.random.default_rng(17).normal(size=(4, 3, 9)).astype(np.float32)
    reconstructions = []
    for scale in [1.0, 3.0]:
        grid = Grid(7, 8, 3, 0.8 * scale, 1.1 * scale, 1.3 * scale)
        detector = Detector(9, 3, 0.9 * scale, 1.3 * scale)
        geometry = ParallelGeometry(grid, detector, angles)
        det_grid = None
        if use_explicit_detector_grid:
            u = (np.arange(detector.nu) - (detector.nu - 1) / 2) * detector.du
            v = (np.arange(detector.nv) - (detector.nv - 1) / 2) * detector.dv
            det_grid = (
                jnp.asarray(np.tile(u, detector.nv)),
                jnp.asarray(np.repeat(v, detector.nu)),
            )
        reconstructions.append(
            fbp(
                geometry,
                grid,
                detector,
                jnp.asarray(projections * scale),
                config=FBPConfig(),
                det_grid=det_grid,
            )
        )
    np.testing.assert_allclose(reconstructions[0], reconstructions[1], rtol=5e-5, atol=5e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("z_mode", ["general", "fixed", "integer"])
@pytest.mark.parametrize("n_views", [5, 129])
def test_voxel_cuda_fbp_matches_jax_on_partial_blocks(z_mode: str, n_views: int) -> None:
    import jax

    grid = Grid(7, 6, 3, 0.8, 1.2, 1.0 if z_mode == "integer" else 0.7)
    detector = Detector(9, 5, 0.9, 1.0, (0.17, 0.0 if z_mode == "integer" else 0.21))
    angles = (
        [0.0, 31.0, 78.0, 117.0, 161.0]
        if n_views == 5
        else np.linspace(13, 187, n_views, endpoint=False)
    )
    geometry = ParallelGeometry(grid, detector, angles)
    poses = jnp.asarray([geometry.pose_matrix(i) for i in range(n_views)], dtype=jnp.float32)
    if z_mode == "fixed":
        poses = poses.at[:, 2, 3].set(0.375)
    projections = jnp.asarray(
        np.random.default_rng(18).normal(size=(n_views, 5, 9)), dtype=jnp.float32
    )
    ramp = rfft_filter_array("ramp", 9, detector.du, jnp.float32)
    expected = jax.jit(
        lambda y: _backproject_voxels_jax(
            poses, fft_filter_rows(y, ramp), grid=grid, detector=detector
        )
    )(projections)
    # Automatic tiles and both small and large explicit overrides must
    # retain partial-block masks and fractional/integer-row interpolation.
    for run in [None, 1, 16]:
        actual = backproject_filtered_cuda(
            poses,
            fft_filter_rows(projections, ramp),
            grid=grid,
            detector=detector,
            z_mode=z_mode,
            run=run,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("first_row", [-2, 3])
def test_integer_slice_tiles_mask_both_axes_and_accumulate(first_row):
    import jax

    grid = Grid(17, 9, 19, 0.8, 1.2, 1.0, vol_origin=(-8.1, -4.2, first_row))
    detector = Detector(11, 20, 0.9, 1.0, (0.17, 9.5))
    geometry = ParallelGeometry(grid, detector, [0.0, 31.0, 78.0, 117.0, 161.0])
    poses = jnp.asarray([geometry.pose_matrix(i) for i in range(5)], dtype=jnp.float32)
    rng = np.random.default_rng(18)
    filtered = jnp.asarray(rng.normal(size=(5, 20, 11)), dtype=jnp.float32)
    expected = jax.jit(
        lambda rows: _backproject_voxels_jax(poses, rows, grid=grid, detector=detector)
    )(filtered)
    offset = jnp.asarray(rng.normal(size=expected.shape), dtype=jnp.float32)
    for accumulate in [False, True]:
        actual = jax.jit(
            lambda p, y, acc: backproject_filtered_cuda(
                p, y, grid=grid, detector=detector, z_mode="integer", run=16, accumulate=acc
            )
        )(poses, filtered, offset if accumulate else None)
        np.testing.assert_allclose(
            actual, expected + (offset if accumulate else 0), rtol=1e-5, atol=5e-6
        )


@pytest.mark.gpu
def test_fixed_rows_preserve_a_common_nonbinary_translation() -> None:
    """Hoisting agrees with the generic kernel even near cancellation after many views."""

    grid = Grid(7, 6, 3, 0.8, 1.2, 0.7)
    detector = Detector(9, 5, 0.9, 1.0, (0.17, 0.21))
    geometry = ParallelGeometry(grid, detector, np.linspace(13, 187, 129, endpoint=False))
    poses = jnp.asarray([geometry.pose_matrix(i) for i in range(129)], dtype=jnp.float32)
    poses = poses.at[:, 2, 3].set(0.31)
    rows = jnp.asarray(np.random.default_rng(18).normal(size=(129, 5, 9)), dtype=jnp.float32)
    filtered = fft_filter_rows(rows, rfft_filter_array("ramp", 9, detector.du, jnp.float32))
    for run in [None, 1]:
        expected = backproject_filtered_cuda(
            poses, filtered, z_mode="general", grid=grid, detector=detector, run=run
        )
        actual = backproject_filtered_cuda(
            poses, filtered, z_mode="fixed", grid=grid, detector=detector, run=run
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_explicit_cuda_fbp_requires_cuda_arrays() -> None:
    import jax

    if jax.default_backend() == "gpu":
        pytest.skip("checks the CPU rejection")
    grid = Grid(4, 4, 3, 1.0, 1.0, 1.0)
    detector = Detector(6, 3, 1.0, 1.0)
    geometry = LaminographyGeometry(grid, detector, [0.0, 90.0], tilt=30)
    with pytest.raises(ValueError, match="requires CUDA"):
        fbp(
            geometry,
            grid,
            detector,
            jnp.ones((2, 3, 6)),
            config=FBPConfig(backend="cuda"),
        )


@pytest.mark.gpu
@pytest.mark.parametrize("vz", [1.0, 0.9])
@pytest.mark.parametrize(("n", "nz", "nu"), [(512, 11, 767), (1024, 17, 1535)])
def test_fbp_tiles_recover_independent_off_axis_gaussian(vz, n, nz, nu):
    import jax

    if jax.default_backend() != "gpu":
        pytest.skip("requires CUDA")
    grid = Grid(n, n, nz, 1.0, 1.0, vz)
    detector = Detector(nu, nz, 1.0, 1.0, (0.23, 0.0))
    angles = np.linspace(7, 187, 181, endpoint=False)
    geometry = ParallelGeometry(grid, detector, angles)
    x = np.arange(grid.nx) - (grid.nx - 1) / 2
    y = np.arange(grid.ny) - (grid.ny - 1) / 2
    z = (np.arange(grid.nz) - (grid.nz - 1) / 2) * vz
    u = detector.center[0] + np.arange(detector.nu) - (detector.nu - 1) / 2
    v = np.arange(detector.nv) - (detector.nv - 1) / 2
    theta = np.deg2rad(angles)
    sx, sy, sz = 8.0, 10.0, 4.0
    mean = 100 * np.cos(theta) + 70 * np.sin(theta)
    variance = (sx * np.cos(theta)) ** 2 + (sy * np.sin(theta)) ** 2
    profile = np.sqrt(2 * np.pi) * sx * sy / np.sqrt(variance[:, None])
    profile = profile * np.exp(-0.5 * (u[None, :] - mean[:, None]) ** 2 / variance[:, None])
    data = (profile[:, None, :] * np.exp(-0.5 * (v / sz) ** 2)[None, :, None]).astype(np.float32)
    truth = np.exp(-0.5 * (((x[None, :] - 100) / sx) ** 2 + ((y[:, None] + 70) / sy) ** 2))
    truth = truth[None, :, :] * np.exp(-0.5 * (z / sz) ** 2)[:, None, None]
    actual = np.asarray(fbp(geometry, grid, detector, data))
    assert np.linalg.norm(actual - truth) / np.linalg.norm(truth) < 0.008


@pytest.mark.parametrize("backend", ["jax", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("z_mode", ["integer", "fixed", "general"])
@pytest.mark.parametrize("shape", [(10, 6), (11, 7)])
@pytest.mark.parametrize("padding", [(1024, 0), (0, 1024), (512, 512)])
def test_fbp_interpolation_preserves_physical_fractions_under_zero_padding(
    backend, z_mode, shape, padding
):
    """Integer detector origins must not round away physical subpixel positions."""
    import jax
    from scipy.ndimage import map_coordinates

    if backend == "cuda" and jax.default_backend() != "gpu":
        pytest.skip("requires CUDA")
    nu, nv = shape
    # Dyadic grid positions isolate interpolation from coordinate-grid rounding.
    center_z = (0.5 if nv % 2 == 0 else 0.0) if z_mode == "integer" else 0.125
    grid = Grid(
        13,
        11,
        3,
        0.5,
        1.25,
        1.0 if z_mode == "integer" else 0.75,
        vol_center=(0.25, -0.125, center_z),
    )
    detector = Detector(nu, nv, 0.875, 1.0, (0.375, 0.0 if z_mode == "integer" else 0.125))
    angles = [7.0, 31.0, 78.0, 117.0, 161.0]
    geometry = (
        ParallelGeometry(grid, detector, angles)
        if z_mode != "general"
        else LaminographyGeometry(grid, detector, angles, tilt=17.0)
    )
    poses = np.asarray([geometry.pose_matrix(i) for i in range(5)], np.float32)
    if z_mode == "fixed":
        poses[:, 2, 3] = 0.375
    filtered = np.random.default_rng(739).normal(size=(5, nv, nu)).astype(np.float32)
    coordinates = [
        (np.arange(n) - (n - 1) / 2) * spacing + center
        for n, spacing, center in zip(
            (grid.nx, grid.ny, grid.nz),
            (grid.vx, grid.vy, grid.vz),
            required(grid.vol_center),
            strict=True,
        )
    ]
    xyz = np.stack(np.meshgrid(*coordinates[::-1], indexing="ij")[::-1])
    expected = np.zeros((grid.nz, grid.ny, grid.nx))
    for pose, image in zip(poses, filtered, strict=True):
        world = np.einsum("ij,jxyz->ixyz", pose[:3, :3].astype(np.float64), xyz)
        world += pose[:3, 3, None, None, None]
        u = (world[0] - detector.center[0]) / detector.du + (nu - 1) / 2
        v = (world[2] - detector.center[1]) / detector.dv + (nv - 1) / 2
        expected += map_coordinates(
            image.astype(np.float64), np.stack([v, u]), order=1, mode="grid-constant"
        )

    def run(pad_u, pad_v):
        expanded = Detector(
            nu + 2 * pad_u, nv + 2 * pad_v, detector.du, detector.dv, detector.center
        )
        rows = jnp.asarray(np.pad(filtered, ((0, 0), (pad_v, pad_v), (pad_u, pad_u))))

        def call(p, y):
            if backend == "jax":
                return _backproject_voxels_jax(p, y, grid=grid, detector=expanded)
            return backproject_filtered_cuda(p, y, grid=grid, detector=expanded, z_mode=z_mode)

        return np.asarray(jax.jit(call)(jnp.asarray(poses), rows))

    original, padded = run(0, 0), run(*padding)
    np.testing.assert_allclose(padded, expected, rtol=4e-5, atol=2e-6)
    np.testing.assert_array_equal(padded, original)


@pytest.mark.parametrize("host", [False, True])
def test_fbp_rejects_nonfinite_angles_before_any_work(host) -> None:
    grid = Grid(3, 2, 1, 1, 1, 1)
    detector = Detector(5, 1, 1, 1)
    geometry = ParallelGeometry(grid, detector, [0, float("nan"), 120])
    run = fbp_host if host else fbp
    projections = np.ones((3, 1, 5), np.float32) if host else jnp.ones((3, 1, 5))
    with pytest.raises(ValueError, match="must be finite"):
        run(geometry, grid, detector, projections)


def test_fbp_rejects_nonfinite_scale_at_construction():
    from tomojax import InvalidParameter

    with pytest.raises(InvalidParameter, match="scale must be finite") as error:
        FBPConfig(scale=float("nan"))
    assert error.value.path == "scale"


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["integer", "fixed", "general"])
@pytest.mark.parametrize("run", [1, 4, 16])
@pytest.mark.parametrize(("nz", "first_row"), [(19, -2), (20, -4), (20, 0)])
def test_cuda_fbp_partial_blocks_and_accumulation(mode, run, nz, first_row):
    import jax

    grid = Grid(17, 9, nz, 0.8, 1.2, 1.0, vol_origin=(-8.1, -4.2, first_row))
    detector = Detector(11, 20, 0.9, 1.0, (0.17, 9.5))
    geometry = ParallelGeometry(grid, detector, np.linspace(7, 187, 129, endpoint=False))
    poses = jnp.asarray([geometry.pose_matrix(i) for i in range(129)], dtype=jnp.float32)
    if mode == "fixed":
        poses = poses.at[:, 2, 3].set(0.31)
    elif mode == "general":
        poses = poses.at[:, 0, 2].set(0.02).at[:, 2, 0].set(-0.02)
    rng = np.random.default_rng(18)
    filtered = jnp.asarray(rng.normal(size=(129, 20, 11)), dtype=jnp.float32)
    offset = jnp.asarray(rng.normal(size=(nz, 9, 17)), dtype=jnp.float32)
    expected = jax.jit(
        lambda rows: _backproject_voxels_jax(poses, rows, grid=grid, detector=detector)
    )(filtered)
    for initial in [None, offset]:
        actual = jax.jit(
            lambda rows, acc: backproject_filtered_cuda(
                poses, rows, grid=grid, detector=detector, z_mode=mode, accumulate=acc, run=run
            )
        )(filtered, initial)
        np.testing.assert_allclose(
            actual, expected + (0 if initial is None else offset), rtol=5e-5, atol=3e-5
        )


@pytest.mark.parametrize("arc", ["half", "irregular"])
def test_fbp_of_a_rolled_detector_matches_its_unrolled_equivalent(arc: str) -> None:
    grid = Grid(32, 32, 8, 1.0, 1.0, 0.8)
    detector = Detector(56, 28, 1.0, 0.7, center=(-0.6, 0.3))
    angles = (
        np.arange(0, 180, 2.0)
        if arc == "half"
        else np.sort(np.random.default_rng(3).uniform(0, 150, 80))
    )
    theta = np.deg2rad(angles)
    sigma = 3.1
    volumes = []
    for roll_deg in (0.0, 4.0):
        roll = np.deg2rad(roll_deg)
        xr = (np.arange(detector.nu) - (detector.nu - 1) / 2) * detector.du
        zr = (np.arange(detector.nv) - (detector.nv - 1) / 2) * detector.dv
        u = detector.center[0] + np.cos(roll) * xr[None, :] - np.sin(roll) * zr[:, None]
        v = detector.center[1] + np.sin(roll) * xr[None, :] + np.cos(roll) * zr[:, None]
        center_u = 1.2 * np.cos(theta) + 2.0 * np.sin(theta)
        data = (
            np.sqrt(2 * np.pi)
            * sigma
            * np.exp(-0.5 * ((u - center_u[:, None, None]) ** 2 + (v - 0.7) ** 2) / sigma**2)
        )
        geometry = ParallelGeometry(grid, detector, angles, detector_roll=roll_deg)
        scan = tj.Scan(data.astype(np.float32), geometry)
        volumes.append(np.asarray(tj.reconstruct(scan, "fbp").volume))
    scale = np.linalg.norm(volumes[0])
    assert np.linalg.norm(volumes[1] - volumes[0]) < 5e-3 * scale


def test_fbp_rejects_a_detector_grid_that_is_not_a_moved_lattice() -> None:
    grid = Grid(4, 4, 2, 1.0, 1.0, 1.0)
    detector = Detector(6, 2, 1.0, 1.0)
    geometry = ParallelGeometry(grid, detector, [0.0, 60.0, 120.0])
    u = (np.arange(6) - 2.5) * 1.3  # stretched pitch: not a rigid motion
    det_grid = (jnp.asarray(np.tile(u, 2)), jnp.asarray(np.repeat([-0.5, 0.5], 6)))
    with pytest.raises(ValueError, match="rotated and shifted"):
        fbp(geometry, grid, detector, jnp.zeros((3, 2, 6)), det_grid=det_grid)


@pytest.mark.parametrize("filter_name", ["hann", "shepp-logan"])
def test_oblique_fbp_window_follows_the_ramp_direction(filter_name) -> None:
    # check-public-imports: allow-private
    from tomojax.recon.fbp import _filter_views

    # A ramp purely along v (rotation about lab x) must filter columns exactly as
    # the separable path filters rows: window included, not just the ramp.
    detector = Detector(40, 40, 1.0, 1.0)
    spectrum = rfft_filter_array(filter_name, detector.nu, detector.du, jnp.float32)
    rows = jnp.asarray(np.random.default_rng(3).normal(size=(1, 40, 40)), jnp.float32)
    params = jnp.asarray([[[0.0], [1.0], [1.0], [0.0], [0.0], [1.0]]], jnp.float32)[..., 0]
    actual = _filter_views(
        rows,
        jnp.ones(1),
        params,
        row_filter(filter_name, detector, rows),
        jnp.float32(0.0),
        detector=detector,
        separable=False,
    )
    expected = jnp.swapaxes(fft_filter_rows(jnp.swapaxes(rows, 1, 2), spectrum), 1, 2)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-3)


def test_cone_fbp_refuses_a_constant_scale_it_would_ignore() -> None:
    from tomojax.geometry import ConeBeam, ConeGeometry

    grid, detector = Grid(4, 4, 4, 1.0, 1.0, 1.0), Detector(6, 6, 1.0, 1.0)
    geometry = ConeGeometry(
        grid, detector, np.linspace(0, 360, 8, endpoint=False), ConeBeam(20, 30)
    )
    with pytest.raises(ValueError, match="exact view weights"):
        fbp(geometry, grid, detector, jnp.zeros((8, 6, 6)), config=FBPConfig(scale=0.3))


def _field_of_view(nu: int, center: float = 0.0) -> tuple[Detector, np.ndarray]:
    """A one-row detector spanning [-1, 1] about ``center``, and each continued ray's distance."""
    detector = Detector(nu, 1, 2.0 / nu, 1.0, (center, 0.0))
    distance = (np.arange(3 * nu) - nu - (nu - 1) / 2) * detector.du + center
    return detector, distance


def _continue(rows: np.ndarray, detector: Detector) -> tuple[np.ndarray, np.ndarray]:
    """``rows``, one view each of one detector row, continued; and that row's squared radius."""
    stack = jnp.asarray(rows, jnp.float32)[:, None, :]
    radius2 = row_filter("ramp", detector, stack, exterior="cylinder").radius2
    return np.asarray(continued_rows(stack, detector, radius2))[:, 0], np.asarray(radius2)


@pytest.mark.parametrize("center", [0.0, 0.3])
@pytest.mark.parametrize("radius", [1.4, 2.0, 2.9])
def test_rows_continue_exactly_as_a_cylinder_about_the_axis(radius: float, center: float) -> None:
    # A uniform cylinder about the axis projects to 2 mu sqrt(R^2 - s^2): the continuation
    # must reproduce it beyond both edges from the measured columns alone.
    nu = 64
    detector, distance = _field_of_view(nu, center)
    profile = 2 * 0.7 * np.sqrt(np.maximum(radius**2 - distance**2, 0))

    continued, radius2 = _continue(np.broadcast_to(profile[nu : 2 * nu], (5, nu)), detector)

    # Squared radii are in units of the farthest continued ray.
    assert np.sqrt(radius2[0, 0]) * np.abs(distance).max() == pytest.approx(radius, rel=1e-5)
    np.testing.assert_allclose(continued, np.broadcast_to(profile, (5, 3 * nu)), atol=2e-5)


def test_rows_that_end_at_zero_continue_as_zero() -> None:
    nu = 32
    detector, distance = _field_of_view(nu)
    bump = np.exp(-0.5 * (distance[nu : 2 * nu] / 0.1) ** 2)
    bump[:2] = bump[-2:] = 0  # the fitted columns: the outermost sixteenth, at least two

    continued, _ = _continue(bump[None], detector)

    np.testing.assert_array_equal(continued[0, :nu], 0)
    np.testing.assert_array_equal(continued[0, 2 * nu :], 0)


def test_level_rows_take_the_widest_cylinder_the_added_columns_hold() -> None:
    nu = 32
    detector, distance = _field_of_view(nu)

    continued, _ = _continue(np.ones((1, nu)), detector)

    # No fall to fit: the profile of a cylinder reaching the last added column.
    after = continued[0, 2 * nu :]
    widest = np.abs(distance).max()
    expected = np.sqrt(
        (widest**2 - distance[2 * nu :] ** 2) / (widest**2 - distance[2 * nu - 1] ** 2)
    )
    np.testing.assert_allclose(after, expected, atol=2e-6)
    assert after[-1] == 0 and np.all(np.diff(after) < 0)


def test_continuation_of_noise_about_zero_is_zero_on_average() -> None:
    nu, views = 64, 40_000
    detector, _ = _field_of_view(nu)
    noise = np.random.default_rng(5).normal(size=(views, nu))

    continued, _ = _continue(noise, detector)

    # The first added column is the amplitude at the edge times the cylinder's fall over one
    # column, under one. A least-squares line through k unit-variance values has variance
    # 2 (2k - 1) / (k (k + 1)) at its end. Five standard errors of the mean.
    window = nu // 16
    spread = np.sqrt(2 * (2 * window - 1) / (window * (window + 1)))
    for nearest in (continued[:, nu - 1], continued[:, 2 * nu]):
        assert abs(nearest.mean()) < 5 * spread / np.sqrt(views)
        assert 0.5 * spread < nearest.std() <= spread * 1.05  # the amplitudes follow the noise


def test_an_edge_on_the_axis_side_of_an_offset_detector_continues_level() -> None:
    # The axis lies beyond the low edge: rays between that edge and the axis are nearer the
    # axis than any measured one, where a cylinder's projection is level to first order.
    nu = 32
    detector, distance = _field_of_view(nu, 1.5)
    assert distance[nu] > 0

    continued, _ = _continue(np.full((1, nu), 3.0), detector)

    between = np.abs(distance[:nu]) <= distance[nu]
    assert between.sum() > 4
    np.testing.assert_allclose(continued[0, :nu][between], 3.0, rtol=1e-6)
