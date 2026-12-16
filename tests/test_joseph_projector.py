"""Independent physical-ray matrices verify the plane model and its transpose."""

from __future__ import annotations

from functools import partial
import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tests._checks import jit_cache, required

# check-public-imports: allow-private
from tomojax.core import _cuda_axial as axial, _cuda_joseph as cuda

# check-public-imports: allow-private
from tomojax.core.cuda_projector._joseph import adjoint_cuda, forward_cuda

# check-public-imports: allow-private
from tomojax.core.joseph import (
    active_voxels,
    adjoint_jax,
    forward_jax,
    forward_project_planes,
    plane_coefficients,
    sum_backproject_pair,
    sum_backproject_planes,
)
from tomojax.geometry import Detector, Grid, ParallelGeometry, grid_volume_origin
from tomojax.recon import CGLSConfig, cgls


def matrix(poses, g, d, interpolation="linear"):
    # Scalar FP64 cubic polynomial is independent of the JAX/CUDA weight code.
    def cubic(t):
        r = abs(t)
        if r <= 1:
            return (3 * r**3 - 5 * r**2 + 2) / 2
        if r < 2:
            return (-(r**3) + 5 * r**2 - 8 * r + 4) / 2
        return 0.0

    offsets = [0, 1] if interpolation == "linear" else [-1, 0, 1, 2]
    shape = (g.nx, g.ny, g.nz)
    voxel = np.array([g.vx, g.vy, g.vz])
    origin = np.array(grid_volume_origin(g))
    out = np.zeros((len(poses) * d.nv * d.nu, np.prod(shape)))
    for vi, t in enumerate(poses.astype(np.float64)):
        direction = t[1, :3]
        axis = np.argmax(np.abs(direction / voxel))
        b = (axis + 1) % 3
        c = (axis + 2) % 3
        for iv in range(d.nv):
            for iu in range(d.nu):
                camera = np.array(
                    [
                        (iu - (d.nu - 1) / 2) * d.du + d.center[0],
                        0,
                        (iv - (d.nv - 1) / 2) * d.dv + d.center[1],
                    ]
                )
                base = t[:3, :3].T @ (camera - t[:3, 3])
                row = (vi * d.nv + iv) * d.nu + iu
                for k in range(shape[axis]):
                    raytime = (origin[axis] + k * voxel[axis] - base[axis]) / direction[axis]
                    q = (base + raytime * direction - origin) / voxel
                    ib = int(np.floor(q[b]))
                    ic = int(np.floor(q[c]))
                    wb = q[b] - ib
                    wc = q[c] - ic
                    for db in offsets:
                        for dc in offsets:
                            idx = [0, 0, 0]
                            idx[axis] = k
                            idx[b] = ib + db
                            idx[c] = ic + dc
                            if all(0 <= i < n for i, n in zip(idx, shape, strict=False)):
                                out[row, np.ravel_multi_index(idx[::-1], shape[::-1])] += (
                                    (
                                        (wb if db else 1 - wb)
                                        if interpolation == "linear"
                                        else cubic(wb - db)
                                    )
                                    * (
                                        (wc if dc else 1 - wc)
                                        if interpolation == "linear"
                                        else cubic(wc - dc)
                                    )
                                    * voxel[axis]
                                    / abs(direction[axis])
                                )
    return out


def problem(voxel=(0.8, 1.1, 1.3), spacing=(0.7, 1.2)):
    grid = Grid(5, 3, 4, *voxel, vol_origin=(-1.7, -0.9, -1.1))
    detector = Detector(9, 7, *spacing, (0.17, -0.23))
    poses = np.broadcast_to(np.eye(4, dtype=np.float32), (6, 4, 4)).copy()
    poses[:, :3, :3] = Rotation.from_euler(
        "xyz",
        [[0, 0, 0], [0, 0, 90], [90, 0, 0], [20, 30, 17], [0, 0, 45], [80, 130, -10]],
        degrees=True,
    ).as_matrix()
    poses[:, :3, 3] = [0.13, -0.17, 0.29]
    return grid, detector, poses


@pytest.mark.parametrize("backend", ["jax", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_absolute_cubic_sensitivity_bounds_the_signed_physical_normal(backend):
    grid = Grid(5, 3, 7, 0.8, 1.1, 1.2)
    detector = Detector(9, 3, 0.7, 1.2, (0.17, -0.23))
    poses = np.broadcast_to(np.eye(4), (6, 4, 4)).copy()
    poses[:, :3, :3] = Rotation.from_euler(
        "z", np.arange(6)[:, None] * 29, degrees=True
    ).as_matrix()
    poses[:, 2, 3] = np.linspace(-0.49, 0.49, 6)
    a = matrix(poses, grid, detector, "cubic")
    # Halo voxels can have a negative raw normal row sum, not a tiny sensitivity.
    assert np.min(a.T @ a.sum(axis=1)) < 0
    weights = np.linspace(0.5, 1.7, a.shape[0]).reshape(6, 3, 9).astype(np.float32)
    coeff = plane_coefficients(jnp.asarray(poses), grid, detector)

    @jax.jit
    def sensitivity(x):
        projected = forward_project_planes(
            coeff, x, grid, detector, backend=backend, interpolation="cubic", absolute_weights=True
        )
        return projected, sum_backproject_planes(
            coeff,
            jnp.asarray(weights**2 * projected),
            grid,
            detector,
            backend=backend,
            interpolation="cubic",
            absolute_weights=True,
        )

    projected, bound = sensitivity(jnp.ones((7, 3, 5), jnp.float32))
    expected_projection = np.abs(a).sum(axis=1)
    expected_bound = np.abs(a).T @ (weights.ravel() ** 2 * expected_projection)
    np.testing.assert_allclose(projected.ravel(), expected_projection, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(bound.ravel(), expected_bound, rtol=2e-5, atol=2e-6)
    assert np.min(bound) >= 0
    weighted = weights.ravel()[:, None] * a
    majorizer = np.diag(np.asarray(bound).ravel()) - weighted.T @ weighted
    assert np.linalg.eigvalsh(majorizer).min() > -1e-5


@pytest.mark.gpu
@pytest.mark.parametrize("nz", [1, 11, 257])
def test_uniform_cuda_projection_keeps_rounded_boundary_and_plane_sums(nz):
    from dataclasses import replace

    if not cuda.cuda_gather_available():
        pytest.skip("requires CUDA and CuPy")
    grid, detector, poses = problem()
    grid = replace(grid, nx=23, ny=17, nz=nz, vol_origin=(-5.1, -2.3, -3.7))
    detector = replace(detector, nu=31, nv=23)
    coeff = plane_coefficients(jnp.asarray(poses), grid, detector)
    expected = forward_cuda(coeff, jnp.ones((nz, 17, 23), jnp.float32), grid, detector)
    actual = jax.jit(lambda c: cuda.project_ones_cuda(c, grid, detector))(coeff)
    np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(actual) == 0, np.asarray(expected) == 0)


@pytest.mark.gpu
def test_uniform_ray_preserves_the_sequential_sum_across_both_box_edges():
    if not cuda.cuda_gather_available():
        pytest.skip("requires CUDA and CuPy")
    grid, detector = Grid(513, 8, 3, 1, 1, 1), Detector(3, 1, 1, 1)
    coeff = np.zeros((3, 14), np.float32)
    coeff[:, 1] = coeff[:, 6] = 1
    coeff[:, 3] = [1 / 32, -1 / 32, 0]
    coeff[:, 4] = [-2.25, 10.25, 1.5]
    coeff[:, 8] = 1
    coeff[:, 9] = 1.3
    expected = np.empty((3, 1, 3), np.float32)
    for view, c in enumerate(coeff):
        planes = c[3] * np.arange(grid.nx, dtype=np.float32) + c[4]
        for u in range(detector.nu):
            y = planes + u
            covered = np.clip(np.minimum(y + 1, grid.ny - y), 0, 1)
            expected[view, 0, u] = np.add.accumulate(covered * c[9])[-1]
    actual = cuda.project_ones_cuda(jnp.asarray(coeff), grid, detector)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("voxel", "spacing"),
    [((0.8, 1.1, 1.3), (0.7, 1.2)), ((2.0, 0.4, 1.3), (0.3, 0.5)), ((0.5, 0.6, 0.7), (1.4, 1.8))],
)
@pytest.mark.parametrize("backend", ["jax", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_plane_operators_match_independent_physical_ray_matrix(
    voxel, spacing, backend, interpolation
):
    if backend == "cuda" and jax.default_backend() != "gpu":
        pytest.skip("requires CUDA")
    grid, detector, poses = problem(voxel, spacing)
    expected = matrix(poses, grid, detector, interpolation)
    rng = np.random.default_rng(37)
    volume = jnp.asarray(rng.normal(size=(4, 3, 5)), jnp.float32)
    images = jnp.asarray(rng.normal(size=(6, 7, 9)), jnp.float32)
    coefficients = plane_coefficients(jnp.asarray(poses), grid, detector)
    fp, bp = (forward_cuda, adjoint_cuda) if backend == "cuda" else (forward_jax, adjoint_jax)
    forward = jax.jit(lambda x: fp(coefficients, x, grid, detector, interpolation=interpolation))
    adjoint = jax.jit(lambda y: bp(coefficients, y, grid, detector, interpolation=interpolation))
    projected = np.asarray(forward(volume))
    backprojected = np.asarray(adjoint(images))
    pairs = [(projected, backprojected)]
    if backend == "cuda":
        # The gather transpose has no floating-point atomics or scheduling-dependent sum.
        np.testing.assert_array_equal(adjoint(images), backprojected)
        if interpolation == "linear":
            import cupy as cp

            from tomojax.core.joseph_cuda import JosephCUDA

            plan = JosephCUDA(poses, grid, detector, views_per_batch=4)
            # NumPy and device reductions can round the ray origins differently.
            # Check the host-prepared geometry against the same physical rays.
            native_forward = plan.forward(cp.from_dlpack(volume)).get()
            native_adjoint = plan.adjoint(cp.from_dlpack(images)).get()
            pairs.append((native_forward, native_adjoint))
            # With identical coordinates the CUDA forward kernels sum identical taps.
            shared = jnp.from_dlpack(plan.coeff)
            np.testing.assert_array_equal(
                native_forward, forward_cuda(shared, volume, grid, detector)
            )
            np.testing.assert_allclose(
                native_adjoint, adjoint_cuda(shared, images, grid, detector), rtol=2e-5, atol=2e-6
            )
    for projected, backprojected in pairs:
        for actual, reference in [
            (projected.ravel(), expected @ np.asarray(volume).ravel()),
            (backprojected.ravel(), expected.T @ np.asarray(images).ravel()),
        ]:
            assert np.linalg.norm(actual - reference) / np.linalg.norm(reference) < 8e-6
        assert abs(
            np.vdot(projected, images) - np.vdot(volume, backprojected)
        ) < 2e-6 * np.linalg.norm(projected) * np.linalg.norm(images)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("interpolation", "absolute"), [("linear", False), ("cubic", False), ("cubic", True)]
)
@pytest.mark.parametrize("z_fast", [False, True])
def test_generic_gather_detector_columns_match_physical_matrix(interpolation, absolute, z_fast):
    # Exercise the generic UV layout directly, including unit rows, mixed
    # major axes, sequential vmap, both volume layouts and accumulation.
    from tomojax.core.cuda_projector import (
        _joseph_generic as generic,  # check-public-imports: allow-private
    )

    grid, detector, poses = problem()
    rng = np.random.default_rng(57)
    images = jnp.asarray(rng.normal(size=(2, 6, 7, 9)), jnp.float32)
    initial = rng.normal(size=(2, 4, 3, 5)).astype(np.float32)
    coefficients = plane_coefficients(jnp.asarray(poses), grid, detector)
    physical = matrix(poses, grid, detector, interpolation)
    if absolute:
        physical = np.abs(physical)
    expected = np.stack([(physical.T @ np.asarray(y).ravel()).reshape(4, 3, 5) for y in images])
    expected += initial
    if z_fast:
        initial = initial.transpose(0, 3, 2, 1)
        expected = expected.transpose(0, 3, 2, 1)
    execute = jax.jit(
        jax.vmap(
            lambda y, x: generic.adjoint(
                coefficients,
                y,
                x,
                grid,
                detector,
                interpolation=interpolation,
                absolute_weights=absolute,
                z_fast=z_fast,
            )
        )
    )
    actual = execute(images, jnp.asarray(initial))
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=5e-6)
    np.testing.assert_array_equal(execute(images, jnp.asarray(initial)), actual)


@pytest.mark.gpu
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize("z_fast", [False, True])
def test_gather_limited_to_active_work_matches_physical_matrix(monkeypatch, interpolation, z_fast):
    # Cubic: each view adds its transpose to exactly the voxels whose 4x4 tile,
    # in that view's major-axis plane, holds a masked voxel. Linear: the voxels
    # whose 4-voxel z run holds one. The others keep initial.
    linear = interpolation == "linear"
    # The CuPy run gather, or the generic tile gather; mixed views are not axial.
    monkeypatch.setenv("TOMOJAX_CUDA_KERNELS", "1" if linear else "0")
    grid = Grid(9, 6, 7, 0.8, 1.1, 1.3, vol_origin=(-3.7, -2.9, -3.1))
    detector = Detector(13, 11, 0.9, 1.2, (0.17, -0.23))
    _, _, poses = problem()
    rng = np.random.default_rng(58)
    mask = np.zeros((7, 6, 9), bool)  # (z, y, x)
    mask[[0, 3, 6, 6], [5, 2, 0, 4], [8, 4, 1, 1]] = True
    images = rng.normal(size=(6, 11, 13)).astype(np.float32)
    initial = rng.normal(size=(7, 6, 9)).astype(np.float32)
    physical = matrix(poses, grid, detector, interpolation).reshape(6, -1, 7 * 6 * 9)
    voxel = np.array([grid.vx, grid.vy, grid.vz])
    xyz = mask.transpose(2, 1, 0)
    expected = initial.copy()
    for view, pose in enumerate(poses.astype(np.float64)):
        axis = int(np.argmax(np.abs(pose[1, :3] / voxel)))
        order = (axis, (axis + 1) % 3, (axis + 2) % 3)
        abc = np.moveaxis(xyz, order, (0, 1, 2))
        a, b, c = np.indices(abc.shape)
        tiles = np.zeros((abc.shape[0], -(-abc.shape[1] // 4), -(-abc.shape[2] // 4)), bool)
        i, j, k = np.nonzero(abc)
        tiles[i, j // 4, k // 4] = True
        keep = np.moveaxis(tiles[a, b // 4, c // 4], (0, 1, 2), order).transpose(2, 1, 0)
        if linear:
            runs = np.zeros((2, 6, 9), bool)
            runs[np.nonzero(mask)[0] // 4, *np.nonzero(mask)[1:]] = True
            keep = runs[np.arange(7)[:, None, None] // 4, np.arange(6)[:, None], np.arange(9)]
        full = (physical[view].T @ images[view].ravel()).reshape(7, 6, 9)
        expected += np.where(keep, full, 0).astype(np.float32)
    assert 0 < np.mean(expected != initial) < 1
    volume = jnp.asarray(mask.transpose(2, 1, 0) if z_fast else mask)
    active = active_voxels(volume, backend="cuda", interpolation=interpolation, z_fast=z_fast)
    start = initial.transpose(2, 1, 0) if z_fast else initial
    actual = sum_backproject_planes(
        plane_coefficients(jnp.asarray(poses), grid, detector),
        jnp.asarray(images),
        grid,
        detector,
        backend="cuda",
        interpolation=interpolation,
        accumulate=jnp.asarray(start),
        z_fast=z_fast,
        active=active,
    )
    actual = np.asarray(actual).transpose(2, 1, 0) if z_fast else np.asarray(actual)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=5e-6)


@pytest.mark.parametrize("warm_start", [False, True])
@pytest.mark.parametrize("backend", ["jax", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_plane_cgls_matches_independent_damped_system_with_tail_batch(
    warm_start, backend, interpolation
):
    if backend == "cuda" and jax.default_backend() != "gpu":
        pytest.skip("requires CUDA")
    grid, detector, poses = problem()
    reference = matrix(poses, grid, detector, interpolation)

    class PosedGeometry:
        def pose_matrix(self, i):
            return poses[i]

    rng = np.random.default_rng(14)
    data = rng.normal(size=(6, 7, 9)).astype(np.float32)
    initial = rng.normal(size=(4, 3, 5)).astype(np.float32) if warm_start else None
    damping = 0.3
    expected = np.linalg.lstsq(
        np.concatenate([reference, damping * np.eye(60)]),
        np.concatenate([data.ravel(), np.zeros(60)]),
        rcond=None,
    )[0]
    volume, info = cgls(
        PosedGeometry(),
        grid,
        detector,
        data,
        init_x=initial,
        config=CGLSConfig(
            iterations=120,
            tolerance=1e-7,
            damping=damping,
            views_per_batch=4,
            backend=backend,
            interpolation=interpolation,
        ),
    )
    np.testing.assert_allclose(np.asarray(volume).ravel(), expected, atol=5e-5, rtol=3e-4)
    assert info["interpolation"] == interpolation
    gradient = (
        reference.T @ (data.ravel() - reference @ np.asarray(volume).ravel())
        - damping**2 * np.asarray(volume).ravel()
    )
    assert np.linalg.norm(gradient) < 5e-6 * np.linalg.norm(reference.T @ data.ravel()), info


def test_plane_model_rejects_a_detector_grid_that_is_not_a_lattice():
    from tomojax.geometry import ParallelGeometry

    grid, detector, _ = problem()
    geometry = ParallelGeometry(grid, detector, np.arange(6))
    scattered = np.random.default_rng(5).normal(size=(2, 63)).astype(np.float32)
    with pytest.raises(ValueError, match="affine detector grid"):
        cgls(
            geometry,
            grid,
            detector,
            jnp.zeros((6, 7, 9)),
            config=CGLSConfig(),
            det_grid=(jnp.asarray(scattered[0]), jnp.asarray(scattered[1])),
        )


@pytest.mark.parametrize("backend", ["jax", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_changing_poses_switches_plane_axes_without_recompiling(backend):
    if backend == "cuda" and jax.default_backend() != "gpu":
        pytest.skip("requires CUDA")
    grid, detector, poses = problem()
    volume = jnp.asarray(np.random.default_rng(39).normal(size=(4, 3, 5)), jnp.float32)
    projector = forward_cuda if backend == "cuda" else forward_jax
    project = jax.jit(
        lambda t, x: projector(plane_coefficients(t, grid, detector), x, grid, detector)
    )
    outputs = []
    for turn in (0.0, 90.0):
        changed = poses.copy()
        changed[:, :3, :3] = (
            Rotation.from_euler("z", turn, degrees=True).as_matrix() @ poses[:, :3, :3]
        )
        changed[:, :3, 3] += turn * 0.002
        expected = matrix(changed, grid, detector) @ np.asarray(volume).ravel()
        result = np.asarray(project(jnp.asarray(changed), volume)).ravel()
        assert np.linalg.norm(result - expected) / np.linalg.norm(expected) < 8e-6
        outputs.append(result)
    assert jit_cache(project)._cache_size() == 1
    assert not np.allclose(outputs[0], outputs[1])


@pytest.mark.gpu
@pytest.mark.parametrize("spacing", [(0.43, 0.72), (1.71, 2.19)])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_long_oblique_planes_and_gather_bounds_agree_with_autodiff(spacing, interpolation):
    if jax.default_backend() != "gpu":
        pytest.skip("requires CUDA")
    grid = Grid(129, 127, 5, 0.8, 1.1, 1.3, vol_center=(0.3, -0.6, 0.2))
    detector = Detector(151, 17, *spacing, (0.31, -0.43))
    _, _, poses = problem()
    coeff = plane_coefficients(jnp.asarray(poses), grid, detector)
    rng = np.random.default_rng(400)
    volume = jnp.asarray(rng.normal(size=(5, 127, 129)), jnp.float32)
    images = jnp.asarray(rng.normal(size=(6, 17, 151)), jnp.float32)
    reference_forward = jax.jit(
        lambda x: forward_jax(coeff, x, grid, detector, interpolation=interpolation)
    )
    reference_adjoint = (
        jax.jit(lambda y: adjoint_jax(coeff, y, grid, detector, interpolation=interpolation))
        .lower(images)
        .compile()
    )
    # Workspace must fit below even one saved float per ray per plane.
    assert required(reference_adjoint.memory_analysis()).temp_size_in_bytes < images.nbytes * max(
        grid.shape
    )
    forward = jax.jit(lambda x: forward_cuda(coeff, x, grid, detector, interpolation=interpolation))
    adjoint = jax.jit(lambda y: adjoint_cuda(coeff, y, grid, detector, interpolation=interpolation))
    for actual, expected in [
        (forward(volume), reference_forward(volume)),
        (adjoint(images), reference_adjoint(images)),
    ]:
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 3e-5
    dot_error = abs(np.vdot(forward(volume), images) - np.vdot(volume, adjoint(images)))
    assert dot_error < 2e-6 * np.linalg.norm(forward(volume)) * np.linalg.norm(images)


@pytest.mark.parametrize("bad", ["singular_pose", "scaled_pose", "bottom_row"])
def test_joseph_rejects_invalid_geometry_before_kernel_execution(bad):
    grid, detector, poses = problem()
    if bad == "singular_pose":
        poses[0, :3, :3] = 0
    if bad == "scaled_pose":
        poses[0, :3, :3] *= 2
    if bad == "bottom_row":
        poses[0, 3, 0] = 1

    class PosedGeometry:
        def pose_matrix(self, i):
            return poses[i]

    with pytest.raises(ValueError, match="rigid homogeneous"):
        cgls(
            PosedGeometry(),
            grid,
            detector,
            jnp.ones((6, 7, 9)),
            config=CGLSConfig(iterations=1),
        )


@pytest.mark.gpu
@pytest.mark.parametrize("reverse_rows", [False, True])
@pytest.mark.parametrize("row_scale", [1.0, 0.75, 1.25])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize("absolute_weights", [False, True])
def test_separable_row_adjoint_matches_physical_matrix_and_dynamic_tilts(
    reverse_rows, row_scale, interpolation, absolute_weights
):
    if jax.default_backend() != "gpu":
        pytest.skip("requires CUDA")
    g, d, poses = problem(spacing=(0.47, 1.3 * row_scale))
    poses[:, :3, :3] = Rotation.from_euler(
        "z", np.array([0, 90, 31, 88, 145, 179])[:, None], degrees=True
    ).as_matrix()
    if reverse_rows:
        poses[:, :3, :3] = poses[:, :3, :3] @ np.diag([1, -1, -1])
    rng = np.random.default_rng(94)
    images = jnp.asarray(rng.normal(size=(6, d.nv, d.nu)), jnp.float32)
    bp = jax.jit(
        lambda t, y: adjoint_cuda(
            plane_coefficients(t, g, d),
            y,
            g,
            d,
            interpolation=interpolation,
            absolute_weights=absolute_weights,
        )
    )
    changed_poses = []
    for tilt in (0.0, 0.001, 17.0):
        changed = poses.copy()
        changed[:, :3, :3] = (
            Rotation.from_euler("y", tilt, degrees=True).as_matrix() @ poses[:, :3, :3]
        )
        changed_poses.append(changed)
        operator = matrix(changed, g, d, interpolation)
        if absolute_weights:
            operator = np.abs(operator)
        expected = operator.T @ np.asarray(images).ravel()
        actual = bp(jnp.asarray(changed), images)
        np.testing.assert_allclose(np.asarray(actual).ravel(), expected, rtol=2e-5, atol=8e-6)
    assert jit_cache(bp)._cache_size() == 1
    # A batched transpose can choose a different row path for each pose stack.
    actual_batch = jax.jit(jax.vmap(bp, in_axes=(0, None)))(jnp.asarray(changed_poses), images)
    for actual, poses_i in zip(actual_batch, changed_poses, strict=True):
        assert np.linalg.norm(actual - bp(jnp.asarray(poses_i), images)) < 1e-5


@pytest.mark.gpu
@pytest.mark.parametrize("row_scale", [1.0, 1 - 1e-4, 1 + 1e-4])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_long_separable_rows_preserve_small_spacing_changes_and_tilts(row_scale, interpolation):
    if jax.default_backend() != "gpu":
        pytest.skip("requires CUDA")
    g = Grid(3, 4, 257, 0.8, 1.1, 1.3, vol_center=(0.37, -0.51, 0.13))
    d = Detector(7, 263, 0.47, g.vz * row_scale, (0.17, -0.23))
    poses = np.broadcast_to(np.eye(4, dtype=np.float32), (3, 4, 4)).copy()
    poses[:, :3, :3] = Rotation.from_euler(
        "z", np.array([0, 90, 31])[:, None], degrees=True
    ).as_matrix()
    images = jnp.asarray(np.random.default_rng(115).normal(size=(3, d.nv, d.nu)), jnp.float32)
    candidate = jax.jit(
        lambda t: adjoint_cuda(
            plane_coefficients(t, g, d), images, g, d, interpolation=interpolation
        )
    )
    reference = jax.jit(
        lambda t: adjoint_jax(
            plane_coefficients(t, g, d), images, g, d, interpolation=interpolation
        )
    )
    for tilt in (0.0, 0.001):
        changed = poses.copy()
        changed[:, :3, :3] = (
            Rotation.from_euler("y", tilt, degrees=True).as_matrix() @ poses[:, :3, :3]
        )
        actual, expected = candidate(jnp.asarray(changed)), reference(jnp.asarray(changed))
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 2e-6


@pytest.mark.parametrize("backend", ["jax", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_cubic_cancellation_bound_uses_magnitudes_of_physical_weights(backend):
    if backend == "cuda" and jax.default_backend() != "gpu":
        pytest.skip("requires CUDA")
    # check-public-imports: allow-private
    from tomojax.recon._cgls_jax import _operators

    g, d, poses = problem()
    a = matrix(poses, g, d, "cubic")
    rng = np.random.default_rng(587)
    data = np.exp(rng.normal(size=(len(poses), d.nv, d.nu))).astype(np.float32)
    _, absolute_adjoint = _operators(
        jnp.asarray(poses), g, d, None, backend, 4, "joseph", "cubic", absolute_weights=True
    )
    actual = np.asarray(jax.jit(absolute_adjoint)(jnp.asarray(data))).ravel()
    expected = np.abs(a).T @ data.ravel()
    np.testing.assert_allclose(actual, expected, rtol=8e-6, atol=8e-6)
    assert np.all(actual >= 0)
    # Signed cubic weights cancel and underestimate the bound even for positive
    # data. This difference matters for componentwise FP32 stagnation checks.
    assert np.linalg.norm(a.T @ data.ravel() - expected) > 0.01 * np.linalg.norm(expected)


@pytest.mark.gpu
@pytest.mark.parametrize("nz", [1, 2, 4, 5, 7, 13, 257])
@pytest.mark.parametrize(
    ("voxel", "spacing"), [((0.8, 1.1, 1.3), (0.7, 1.2)), ((2.0, 0.4, 1.3), (0.3, 0.5))]
)
def test_cuda_gather_matches_reference_transpose_and_accumulates(nz, voxel, spacing):
    if not cuda.cuda_gather_available():
        pytest.skip("requires CUDA and CuPy")
    g, d, poses = problem(voxel, spacing)
    g = Grid(g.nx, g.ny, nz, *voxel, vol_origin=(-1.7, -0.9, -1.1))
    coeff = plane_coefficients(jnp.asarray(poses), g, d)
    rng = np.random.default_rng(nz)
    images = jnp.asarray(rng.normal(size=(len(poses), d.nv, d.nu)), jnp.float32)
    start = jnp.asarray(rng.normal(size=(g.nz, g.ny, g.nx)), jnp.float32)
    expected = adjoint_jax(coeff, images, g, d)
    swapped = jnp.transpose(images, (0, 2, 1))
    actual = jax.jit(lambda c, y, x: cuda.gather_transpose_cuda(c, y, g, d, x))(
        coeff, swapped, start
    )
    np.testing.assert_allclose(actual - start, expected, rtol=2e-5, atol=2e-5)
    # The forward projection and this gather are matched transposes.
    volume = jnp.asarray(rng.normal(size=(g.nz, g.ny, g.nx)), jnp.float32)
    lhs = float(jnp.vdot(forward_cuda(coeff, volume, g, d), images))
    rhs = float(jnp.vdot(volume, cuda.gather_transpose_cuda(coeff, swapped, g, d)))
    assert abs(lhs - rhs) <= 1e-5 * max(abs(lhs), 1.0)


@pytest.mark.gpu
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize("offset", [0.0, 12.0])
def test_gather_clipped_to_small_shifted_detector_matches_physical_matrix(
    interpolation, offset, monkeypatch
):
    # Fine detector sampling gives footprints wider than the measured window;
    # shifted windows put whole voxel tiles outside the detector.
    monkeypatch.setenv("TOMOJAX_CUDA_KERNELS", "0")
    grid = Grid(5, 3, 4, 0.8, 1.1, 1.3, vol_origin=(-1.7, -0.9, -1.1))
    detector = Detector(5, 3, 0.07, 0.13, center=(offset, -0.23))
    poses = np.broadcast_to(np.eye(4, dtype=np.float32), (3, 4, 4)).copy()
    poses[:, :3, :3] = Rotation.from_euler(
        "xyz", [[23, 0, 0], [23, 0, 37], [23, 0, 180]], degrees=True
    ).as_matrix()
    expected = matrix(poses, grid, detector, interpolation)
    coeff = plane_coefficients(jnp.asarray(poses), grid, detector)
    rng = np.random.default_rng(73)
    images = rng.normal(size=(3, 3, 5)).astype(np.float32)
    initial = rng.normal(size=(4, 3, 5)).astype(np.float32)
    actual = adjoint_cuda(
        coeff,
        jnp.asarray(images),
        grid,
        detector,
        interpolation=interpolation,
        accumulate=jnp.asarray(initial),
    )
    reference = initial.ravel() + expected.T @ images.ravel()
    np.testing.assert_allclose(np.asarray(actual).ravel(), reference, rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.numerical
@pytest.mark.parametrize("pixels", [(7, 1), (1, 7), (1, 1)])
def test_explicit_singleton_detector_keeps_physical_matrix_and_transpose(pixels, monkeypatch):
    monkeypatch.setenv("TOMOJAX_CUDA_KERNELS", "1")
    grid = Grid(3, 4, 2, 0.7, 1.1, 1.4)
    detector = Detector(*pixels, 0.4, 0.9, (0.13, -0.21))
    u = (np.arange(detector.nu) - (detector.nu - 1) / 2) * detector.du + detector.center[0]
    v = (np.arange(detector.nv) - (detector.nv - 1) / 2) * detector.dv + detector.center[1]
    uu, vv = (jnp.asarray(a.ravel(), jnp.float32) for a in np.meshgrid(u, v))
    poses = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))
    poses[:, :3, :3] = Rotation.from_euler(
        "xyz", [[0, 0, 0], [17, -21, 38], [0, 0, 90]], degrees=True
    ).as_matrix()
    poses[:, :3, 3] = [0.12, -0.09, 0.17]
    expected = matrix(poses, grid, detector)
    coeff = plane_coefficients(jnp.asarray(poses), grid, detector, (uu, vv))
    rng = np.random.default_rng(296)
    volume = jnp.asarray(rng.uniform(0.1, 1, (2, 4, 3)), jnp.float32)
    images = jnp.asarray(rng.normal(size=(3, detector.nv, detector.nu)), jnp.float32)
    actual = forward_cuda(coeff, volume, grid, detector)
    np.testing.assert_allclose(actual.ravel(), expected @ volume.ravel(), rtol=2e-5, atol=3e-6)
    back = adjoint_cuda(coeff, images, grid, detector)
    np.testing.assert_allclose(back.ravel(), expected.T @ images.ravel(), rtol=2e-5, atol=3e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize(
    ("nz", "fractional", "v_center", "tilt"),
    [
        (5, False, 0, 0),
        (5, True, -0.23, 0),
        (8, False, 0, 0),
        (8, True, -0.23, 0),
        (8, False, -5.2, 0),
        (8, False, 5.2, 0),
        (8, False, 0, 7),
        (8, True, -0.23, 180),
    ],
)
def test_axial_cuda_pair_matches_physical_matrix_near_axis(
    nz, fractional, v_center, tilt, interpolation, monkeypatch
):
    monkeypatch.setenv("TOMOJAX_CUDA_KERNELS", "auto")
    monkeypatch.setattr(cuda, "_MIN_AXIAL_VOXELS", 1)
    g = Grid(7, 6, nz, 0.8, 1.1, 1.3)
    d = Detector(9, nz + 2 if fractional else nz, 0.7, 1.2 if fractional else 1.3, (0.17, v_center))
    # Cross the native forward's view-batch boundary, including its final tail,
    # and split the transpose into chunks of five views.
    monkeypatch.setattr("tomojax.core._axial_kernels._SCRATCH", 5 * 9 * nz)
    angles = np.r_[0, 1e-7, 43, 90, 179, np.linspace(2, 178, 12)]
    poses = np.broadcast_to(np.eye(4, dtype=np.float32), (len(angles), 4, 4)).copy()
    poses[:, :3, :3] = Rotation.from_euler("z", angles[:, None], degrees=True).as_matrix()
    tilt_rotation = (
        np.diag([1, -1, -1])
        if tilt == 180
        else Rotation.from_euler("x", tilt, degrees=True).as_matrix()
    )
    poses[:, :3, :3] = tilt_rotation @ poses[:, :3, :3]
    expected = matrix(poses, g, d, interpolation)
    coeff = plane_coefficients(jnp.asarray(poses), g, d)
    rng = np.random.default_rng(72)
    volume = jnp.asarray(rng.normal(size=(nz, 6, 7)), jnp.float32)
    data = jnp.asarray(rng.normal(size=(len(poses), d.nv, 9)), jnp.float32)
    fp = jax.jit(lambda x: forward_cuda(coeff, x, g, d, interpolation=interpolation))
    bp = jax.jit(lambda y: adjoint_cuda(coeff, y, g, d, interpolation=interpolation))
    np.testing.assert_allclose(
        adjoint_cuda(
            coeff, data, g, d, interpolation=interpolation, accumulate=jnp.ones_like(volume)
        ),
        bp(data) + 1,
        atol=5e-6,
        rtol=1e-5,
    )
    actual_fp, expected_fp = np.asarray(fp(volume)).ravel(), expected @ np.asarray(volume).ravel()
    if interpolation == "cubic":
        # The independent physical matrix forms coordinates in FP64. Its
        # coefficient-rounding error is normwise; signed lobes can cancel to zero.
        assert np.linalg.norm(actual_fp - expected_fp) / np.linalg.norm(expected_fp) < 2e-6
    else:
        np.testing.assert_allclose(actual_fp, expected_fp, atol=5e-6, rtol=1e-5)
    actual_bp, expected_bp = np.asarray(bp(data)).ravel(), expected.T @ np.asarray(data).ravel()
    if tilt or interpolation == "cubic":
        tolerance = 8e-6 if tilt else 2e-6
        assert np.linalg.norm(actual_bp - expected_bp) / np.linalg.norm(expected_bp) < tolerance
    else:
        np.testing.assert_allclose(actual_bp, expected_bp, atol=5e-6, rtol=1e-5)
    np.testing.assert_allclose(
        jnp.vdot(fp(volume), data), jnp.vdot(volume, bp(data)), atol=1e-5, rtol=1e-5
    )


@pytest.mark.gpu
@pytest.mark.parametrize(("nz", "offset"), [(16, 0), (17, -0.23)])
@pytest.mark.parametrize("z_fast", [False, True])
def test_native_axial_pair_on_a_volume_taller_than_the_detector(nz, offset, z_fast):
    import cupy as cp

    from tomojax.core.joseph_cuda import JosephCUDA

    grid = Grid(7, 5, nz, 0.8, 1.1, 1)
    detector = Detector(9, 8, 0.7, 1, (0.3, offset))
    geometry = ParallelGeometry(grid, detector, [0, 27, 90, 141])
    poses = np.asarray([geometry.pose_matrix(i) for i in range(4)], dtype=np.float32)
    reference = matrix(poses, grid, detector)
    plan = JosephCUDA(poses, grid, detector, views_per_batch=3, z_fast=z_fast)
    rng = np.random.default_rng(321)
    x = rng.normal(size=grid.shape).astype(np.float32)
    y = rng.normal(size=(4, 8, 9)).astype(np.float32)
    projected = plan.forward(cp.asarray(x.T if z_fast else x)).get()
    backprojected = plan.adjoint(cp.asarray(y)).get()
    gradient = backprojected.T if z_fast else backprojected
    for actual, expected in (
        (projected.ravel(), reference @ x.ravel()),
        (gradient.ravel(), reference.T @ y.ravel()),
    ):
        # The independent matrix constructs physical coordinates in FP64.
        assert np.linalg.norm(actual - expected) <= 2e-6 * np.linalg.norm(expected)
    lhs, rhs = np.vdot(projected.astype(float), y), np.vdot(x.astype(float), gradient)
    assert abs(lhs - rhs) <= 1e-6 * np.linalg.norm(projected) * np.linalg.norm(y)


@pytest.mark.gpu
@pytest.mark.parametrize(("angle", "point"), [(8, (204, 230, 0)), (74.5, (255, 97, 0))])
def test_axial_cuda_keeps_positive_footprint_edge(angle, point, monkeypatch):
    monkeypatch.setenv("TOMOJAX_CUDA_KERNELS", "1")
    grid, detector = Grid(256, 256, 8, 1, 1, 1), Detector(256, 8, 1, 1)
    pose = ParallelGeometry(grid, detector, [angle]).pose_matrix(0)
    coeff = plane_coefficients(jnp.asarray([pose]), grid, detector)
    ray = (0, 0, 188 if angle == 8 else 190)
    x = jnp.zeros((8, 256, 256), jnp.float32).at[point[::-1]].set(1)
    y = jnp.zeros((1, 8, 256), jnp.float32).at[ray].set(1)
    fp = jax.jit(lambda x: forward_cuda(coeff, x, grid, detector))(x)[ray]
    bp = jax.jit(lambda y: adjoint_cuda(coeff, y, grid, detector))(y)[point[::-1]]
    assert fp > 1e-5
    np.testing.assert_allclose(bp, fp, rtol=1e-6, atol=1e-9)


@pytest.mark.gpu
def test_batched_cubic_transpose_matches_each_geometry(monkeypatch):
    monkeypatch.setenv("TOMOJAX_CUDA_KERNELS", "auto")
    monkeypatch.setattr(cuda, "_MIN_AXIAL_VOXELS", 1)
    grid, detector = Grid(5, 6, 3, 0.8, 1.1, 1.3), Detector(7, 5, 0.7, 1.2)
    poses = np.broadcast_to(np.eye(4, dtype=np.float32), (3, 2, 4, 4)).copy()
    poses[:, :, :3, :3] = Rotation.from_euler("z", [[23], [87]], degrees=True).as_matrix()
    poses[1, :, :3, :3] = (
        Rotation.from_euler("x", 7, degrees=True).as_matrix() @ poses[1, :, :3, :3]
    )
    poses[:, :, 2, 3] = np.array([0.17, -0.23, 0.31])[:, None]
    coeff = jax.vmap(lambda p: plane_coefficients(p, grid, detector))(jnp.asarray(poses))
    rng = np.random.default_rng(741)
    data = rng.normal(size=(3, 2, 5, 7)).astype(np.float32)
    initial = rng.normal(size=(3, 3, 6, 5)).astype(np.float32)
    execute = jax.jit(
        jax.vmap(
            lambda c, y, x: adjoint_cuda(c, y, grid, detector, interpolation="cubic", accumulate=x)
        )
    )
    actual = np.asarray(execute(coeff, jnp.asarray(data), jnp.asarray(initial)))
    expected = np.stack(
        [
            (matrix(p, grid, detector, "cubic").T @ y.ravel()).reshape(3, 6, 5) + x
            for p, y, x in zip(poses, data, initial, strict=True)
        ]
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=5e-6)


@pytest.mark.gpu
@pytest.mark.parametrize(("nz", "v_center"), [(72, 0.0), (40, -8.0), (8, 12.0)])
def test_banded_axial_forward_equals_generic_kernel_bits(nz, v_center, monkeypatch):
    # Several 32-plane bands, a partial last band and detector rows beyond the volume.
    monkeypatch.setenv("TOMOJAX_CUDA_KERNELS", "1")
    if not cuda.cuda_gather_available():
        pytest.skip("requires CUDA and CuPy")
    g, d = Grid(37, 29, nz, 1, 1, 1), Detector(41, nz + 16, 1, 1, (0.3, v_center))
    angles = np.r_[0, 1e-7, 30, 45, 90, 137, 179]
    poses = np.broadcast_to(np.eye(4, dtype=np.float32), (len(angles), 4, 4)).copy()
    poses[:, :3, :3] = Rotation.from_euler("z", angles[:, None], degrees=True).as_matrix()
    coeff = plane_coefficients(jnp.asarray(poses), g, d)
    volume = jnp.asarray(np.random.default_rng(5).normal(size=(nz, 29, 37)), jnp.float32)
    banded = np.asarray(forward_cuda(coeff, volume, g, d))
    monkeypatch.setattr(axial, "axial_coefficients", lambda c: jnp.bool_(False))
    generic = np.asarray(inspect.unwrap(forward_cuda)(coeff, volume, g, d))
    np.testing.assert_array_equal(banded.view(np.uint32), generic.view(np.uint32))
    assert np.any(banded == 0) and np.any(banded != 0)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("tilt", "v_center", "interpolation", "nz"),
    [
        (0, 0, "linear", 72),
        (0, 0.3, "linear", 72),
        (0, 0, "linear", 45),
        (3, 0, "linear", 72),
        (0, 0, "cubic", 72),
    ],
)
def test_z_fast_storage_projects_and_transposes_the_same_bits(
    tilt, v_center, interpolation, nz, monkeypatch
):
    # Aligned bands with a partial last band, fractional rows, a scalar last
    # band, nonseparable views and the cubic pair.
    monkeypatch.setenv("TOMOJAX_CUDA_KERNELS", "1")
    if not cuda.cuda_gather_available():
        pytest.skip("requires CUDA and CuPy")
    g, d = Grid(37, 29, nz, 1, 1, 1), Detector(41, nz + 8, 1, 1, (0.3, v_center))
    angles = np.r_[0, 30, 45, 90, 137]
    poses = np.broadcast_to(np.eye(4, dtype=np.float32), (len(angles), 4, 4)).copy()
    poses[:, :3, :3] = Rotation.from_euler(
        "zx", np.c_[angles, np.full(5, tilt)], degrees=True
    ).as_matrix()
    coeff = plane_coefficients(jnp.asarray(poses), g, d)
    rng = np.random.default_rng(9)
    volume = jnp.asarray(rng.normal(size=(nz, 29, 37)), jnp.float32)
    data = jnp.asarray(rng.normal(size=(5, nz + 8, 41)), jnp.float32)
    private = jnp.transpose(volume, (2, 1, 0))
    options = {"interpolation": interpolation}
    public_fp = forward_cuda(coeff, volume, g, d, **options)
    private_fp = forward_cuda(coeff, private, g, d, z_fast=True, **options)
    public_bp = adjoint_cuda(coeff, data, g, d, **options)
    private_bp = adjoint_cuda(coeff, data, g, d, z_fast=True, **options)
    for private_result, public_result in (
        (private_fp, public_fp),
        (jnp.transpose(private_bp, (2, 1, 0)), public_bp),
    ):
        np.testing.assert_array_equal(
            np.asarray(private_result).view(np.uint32), np.asarray(public_result).view(np.uint32)
        )
    if not tilt:
        for z_fast in (False, True):
            call = partial(
                axial.transpose_axial_vu_cuda,
                grid=g,
                interpolation=interpolation,
                z_fast=z_fast,
                batch=2,
            )
            for count in (0, len(data)):
                zero = jnp.zeros(volume.size, jnp.float32)
                fresh = np.asarray(call(coeff[:count], data[:count], None))
                initialized = np.asarray(call(coeff[:count], data[:count], zero))
                np.testing.assert_array_equal(fresh.view(np.uint32), initialized.view(np.uint32))


@pytest.mark.gpu
def test_vertical_scratch_bands_add_to_columns_of_the_full_private_volume():
    if not cuda.cuda_gather_available():
        pytest.skip("requires CUDA and CuPy")
    grid, detector = Grid(7, 4, 93, 1, 1, 1), Detector(16, 98, 1, 1)
    poses = jnp.tile(jnp.eye(4, dtype=jnp.float32), (8, 1, 1))
    coeff = plane_coefficients(poses, grid, detector)
    rng = np.random.default_rng(10)
    images = jnp.asarray(rng.normal(size=(8, 98, 16)), jnp.float32)
    initial = jnp.asarray(rng.normal(size=(93, 4, 7)), jnp.float32)
    add = partial(axial.transpose_axial_vu_cuda, grid=grid, interpolation="linear")
    public = add(coeff, images, initial)
    private = add(coeff, images, initial.T, z_fast=True)
    np.testing.assert_array_equal(private.T, public)


@pytest.mark.parametrize(
    ("views", "batch"), [(0, 3), (1, 3), (5, 3), (6, 3), (33, 3), (33, 32), (5, 40)]
)
def test_axial_cpu_reference_respects_batch_bound(views, batch, monkeypatch):
    from tomojax.core import joseph

    with jax.default_device(jax.devices("cpu")[0]):
        grid, detector = Grid(7, 5, 4, 1, 1, 1), Detector(9, 4, 1, 1)
        poses = jnp.tile(jnp.eye(4, dtype=jnp.float32), (views, 1, 1))
        coefficients = plane_coefficients(poses, grid, detector)
        images = jnp.asarray(np.random.default_rng(19).normal(size=(views, 4, 9)), jnp.float32)
        expected = adjoint_jax(coefficients, images, grid, detector)
        traced_sizes = []

        def bounded(c, y, *args):
            traced_sizes.append(c.shape[0])
            return adjoint_jax(c, y, *args)

        monkeypatch.setattr(joseph, "adjoint_jax", bounded)
        actual = jax.jit(
            lambda c, y: joseph.backproject_bands(c, y, grid, detector, batch=batch, axial=True)
        )(coefficients, images)
        assert actual.devices() == {jax.devices("cpu")[0]}
        assert traced_sizes == ([min(batch, views)] if views else [])
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=3e-6)


@pytest.mark.gpu
def test_eager_coefficient_device_roundoff_is_bounded():
    # The same poses can give different eager coefficient arithmetic on CPU/GPU.
    # This fixed cross-construction case reached 1.484444672e-6 scaled max error;
    # it is not a lowering error: both coefficient arrays execute on the CPU.
    rng = np.random.default_rng(1571)
    for shape, views in [((12, 9, 13), 3), ((3, 4, 5), 3), ((8, 7, 9), 33)]:
        volume = rng.normal(size=shape).astype(np.float32)
        rng.normal(size=(views, shape[0], shape[2] + 2))
    grid, detector = Grid(9, 7, 8, 1.1, 1.3, 1.7), Detector(11, 8, 1.1, 1.7)
    geometry = ParallelGeometry(grid, detector, np.linspace(0, 180, 33, endpoint=False))
    poses = np.asarray([geometry.pose_matrix(i) for i in range(33)], np.float32)
    cpu = jax.devices("cpu")[0]
    value = jax.device_put(volume, cpu)
    outputs = []
    for device in (cpu, jax.devices("gpu")[0]):
        with jax.default_device(device):
            coefficients = plane_coefficients(jax.device_put(poses, device), grid, detector)
        assert coefficients.devices() == {device}
        coefficients = jax.device_put(coefficients, cpu)
        actual = jax.jit(lambda x, c=coefficients: forward_jax(c, x, grid, detector))(value)
        assert actual.devices() == {cpu}
        outputs.append(np.asarray(actual).astype(np.float64))
    difference = outputs[1] - outputs[0]
    assert np.max(np.abs(difference)) / max(1.0, np.max(np.abs(outputs[0]))) <= 1.48445e-6
    assert np.linalg.norm(difference) / np.linalg.norm(outputs[0]) <= 4.40001e-7


def test_explicit_detector_grid_gives_the_canonical_lattice_on_a_wide_detector():
    from tomojax.core._plane_coefficients import (  # check-public-imports: allow-private
        coefficients,
    )
    from tomojax.core.geometry.base import (  # check-public-imports: allow-private
        get_detector_grid_device,
    )

    # FP32 neighbors 0.7 apart differ by 0.69995: 0.2 lengths of drift over 4097 columns.
    grid, detector = Grid(8, 8, 8, 1.0, 1.0, 1.0), Detector(4097, 3, 0.7, 0.7)
    poses = np.eye(4, dtype=np.float32)[None]
    u, v = get_detector_grid_device(detector)
    grid_values = (np.asarray(u), np.asarray(v))
    explicit = coefficients(poses, grid, detector, grid_values, xp=np)
    canonical = coefficients(poses, grid, detector, xp=np)
    np.testing.assert_allclose(explicit, canonical, rtol=2e-6, atol=2e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("nz", [8, 37])
def test_two_axial_transposes_match_both_separate_accumulations(nz, monkeypatch):
    monkeypatch.setenv("TOMOJAX_CUDA_KERNELS", "1")
    grid = Grid(11, 7, nz, 1, 0.8, 0.9)
    detector = Detector(13, 19, 0.7, 1.1, (0.4, -0.23))
    angles = np.linspace(0, 180, 7, endpoint=False)
    geometry = ParallelGeometry(grid, detector, angles)
    poses = np.stack([geometry.pose_matrix(i) for i in range(len(angles))])
    coeff = plane_coefficients(jnp.asarray(poses, jnp.float32), grid, detector)
    rng = np.random.default_rng(7)
    images = tuple(jnp.asarray(rng.normal(size=(7, 19, 13)), jnp.float32) for _ in range(2))
    initial = tuple(jnp.asarray(rng.normal(size=(11, 7, nz)), jnp.float32) for _ in range(2))
    pair = sum_backproject_pair(
        coeff,
        (images[0], images[1]),
        grid,
        detector,
        backend="cuda",
        interpolation="linear",
        absolute_weights=False,
        accumulate=(initial[0], initial[1]),
        z_fast=True,
    )
    for result, image, start in zip(pair, images, initial, strict=True):
        separate = axial.transpose_axial_vu_cuda(
            coeff, image, start, grid=grid, interpolation="linear", z_fast=True
        )
        np.testing.assert_array_equal(result, separate)


@pytest.mark.gpu
@pytest.mark.parametrize(("offset", "voxel", "row"), [(-0.9, 1, 9), (-0.9000001, 0, 19)])
def test_cuda_rounded_crossing_matches_forward_tap(offset, voxel, row):
    # March along y so each z run has one voxel. A longer run would
    # widen the support interval and hide the upper crossing.
    grid = Grid(2, 1, 1, 1, 1, 1)
    detector = Detector(1, 32, 1, 1)
    coeff = jnp.array([[1, 1, 0, 0, 0, 0.25, 0.1, 0, offset, 1, 1, 0, -2.5, 10]], jnp.float32)
    image = jnp.zeros((1, 32, 1), jnp.float32).at[0, row, 0].set(1)
    volume = jnp.zeros(grid.shape, jnp.float32).at[0, 0, voxel].set(1)
    expected = forward_cuda(coeff, volume, grid, detector)[0, row, 0]
    actual = adjoint_cuda(coeff, image, grid, detector)[0, 0, voxel]
    assert expected > 0
    np.testing.assert_array_equal(actual, expected)
