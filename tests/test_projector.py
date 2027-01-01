"""The reusable projector is the matched functional pair, with stable geometry."""

from dataclasses import replace
import importlib.util
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests._checks import jit_cache
import tomojax as tj


def _geometry(kind):
    grid = tj.Grid(7, 5, 3, 0.8, 1.1, 1.3, vol_center=(0.2, -0.1, 0.3))
    detector = tj.Detector(9, 5, 0.9, 1.2, (0.17, -0.23))
    args = grid, detector, np.array([0.0, 31.0, 91.0, 179.0])
    if kind == "cone":
        return tj.ConeGeometry(*args, tj.ConeBeam(30.0, 50.0), tilt=3)
    if kind == "lamino":
        return tj.LaminographyGeometry(*args, tilt=31)
    if kind == "lamino-rolled":
        return tj.LaminographyGeometry(*args, tilt=31, detector_roll=7.0)
    if kind == "parallel-rolled":
        return tj.ParallelGeometry(*args, detector_roll=7.0)
    return tj.ParallelGeometry(*args)


@pytest.mark.cuda
@pytest.mark.parametrize("kind", ["parallel", "parallel-rolled", "lamino", "lamino-rolled", "cone"])
def test_operator_matches_functions_and_independent_transpose(kind):
    geometry = _geometry(kind)
    operator = tj.Projector(geometry)
    rng = np.random.default_rng(6)
    x = jnp.asarray(rng.normal(size=operator.volume_shape), dtype=jnp.float32)
    y = jnp.asarray(rng.normal(size=operator.projection_shape), dtype=jnp.float32)
    projected, adjoint = operator(x), operator.adjoint(y)
    np.testing.assert_allclose(projected, tj.project(geometry, x), atol=3e-6, rtol=3e-6)
    np.testing.assert_allclose(adjoint, tj.backproject(geometry, y), atol=1e-5, rtol=3e-5)
    expected = jax.vjp(operator, x)[1](y)[0]
    np.testing.assert_allclose(adjoint, expected, atol=1e-5, rtol=3e-5)
    np.testing.assert_allclose(jnp.vdot(projected, y), jnp.vdot(x, adjoint), atol=1e-4, rtol=2e-5)
    compiled = jax.jit(lambda v: operator.adjoint(operator(v)))
    np.testing.assert_allclose(compiled(x), operator.adjoint(projected), atol=1e-5, rtol=3e-5)


@pytest.mark.parametrize("kind", ["parallel", "lamino"])
def test_rolled_detector_projects_as_the_alignment_folds_it(kind):
    # The joint fit writes a parallel detector roll on the poses (an inverse rotation about the
    # beam through the detector center) and projects with Joseph planes; tj.project on the
    # rolled geometry must be the same model, not a different one.
    from tomojax.forward import project_joseph
    from tomojax.geometry import stack_view_poses

    rolled, flat = _geometry(f"{kind}-rolled"), _geometry(kind)
    poses = np.asarray(stack_view_poses(flat, len(flat.angles)), np.float64)
    a = np.deg2rad(7.0)
    inverse = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    pivot = np.array([flat.detector.center[0], 0.0, flat.detector.center[1]])
    folded = poses.copy()
    folded[:, :3, :3] = inverse @ poses[:, :3, :3]
    folded[:, :3, 3] = (poses[:, :3, 3] - pivot) @ inverse.T + pivot
    volume = jnp.asarray(np.random.default_rng(11).normal(size=(3, 5, 7)), jnp.float32)
    expected = project_joseph(volume, jnp.asarray(folded, jnp.float32), flat.grid, flat.detector)
    np.testing.assert_allclose(tj.project(rolled, volume), expected, atol=3e-6, rtol=3e-6)


@pytest.mark.parametrize("kind", ["parallel-rolled", "lamino-rolled"])
@pytest.mark.parametrize("backend", ["jax", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_explicit_rolled_detector_grid_is_a_matched_pair(kind, backend):
    # FISTA and SPDHG pass the geometry's rolled lattice to the batched operators as a
    # detector grid; that pair must be the matched one tj.project gives the rolled geometry.
    if backend == "cuda" and jax.default_backend() != "gpu":
        pytest.skip("requires CUDA")
    from tomojax.geometry import stack_view_poses
    from tomojax.geometry.detector_grid import detector_grid_from_geometry_inputs

    # check-public-imports: allow-private
    from tomojax.recon._projection import projection_operators

    geometry = _geometry(kind)
    det_grid = detector_grid_from_geometry_inputs(geometry.detector, geometry)
    assert det_grid is not None
    poses = stack_view_poses(geometry, len(geometry.angles))
    forward, adjoint = projection_operators(
        poses, geometry.grid, geometry.detector, det_grid, backend, 3
    )
    rng = np.random.default_rng(17)
    x = jnp.asarray(rng.normal(size=(3, 5, 7)), jnp.float32)
    y = jnp.asarray(rng.normal(size=(4, 5, 9)), jnp.float32)
    projected, transposed = forward(x), adjoint(y)
    np.testing.assert_allclose(projected, tj.project(geometry, x), atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(jnp.vdot(projected, y), jnp.vdot(x, transposed), rtol=2e-5)
    np.testing.assert_allclose(transposed, jax.vjp(forward, x)[1](y)[0], atol=1e-5, rtol=3e-5)


def test_snapshot_grid_override_and_shape_checks():
    geometry = _geometry("parallel")
    grid = tj.Grid(5, 6, 2, 0.9, 1.0, 1.2)
    operator = tj.Projector(geometry, grid=grid)
    assert operator.volume_shape == (2, 6, 5)
    x = np.random.default_rng(8).normal(size=operator.volume_shape).astype(np.float32)
    expected = np.asarray(tj.project(geometry, x, grid=grid))
    geometry.angles[:] += 50
    np.testing.assert_allclose(operator(x), expected, atol=3e-6, rtol=3e-6)
    # Calls share a projector only for equal arguments, so they see the change.
    assert not np.allclose(tj.project(geometry, x, grid=grid), expected, atol=1e-3)
    with pytest.raises(ValueError, match="volume shape"):
        operator(x.transpose(2, 1, 0))
    with pytest.raises(ValueError, match="projections shape"):
        operator.adjoint(expected[:, :-1])


@pytest.mark.cuda
def test_equal_calls_share_a_projector_until_a_setting_changes(monkeypatch):
    # check-public-imports: allow-private
    from tomojax.recon._operators import _projector

    monkeypatch.setenv("TOMOJAX_CUDA_KERNELS", "1")
    x = jnp.ones((3, 5, 7))
    first = _projector(_geometry("parallel"), None, None, x)
    assert _projector(_geometry("parallel"), None, None, x) is first
    with jax.default_device(jax.devices("cpu")[0]):
        assert _projector(_geometry("parallel"), None, None, x) is not first
    monkeypatch.setenv("TOMOJAX_CUDA_KERNELS", "0")
    assert _projector(_geometry("parallel"), None, None, x) is not first
    # One built inside a trace stays there.
    traced = jax.jit(lambda v: tj.project(_geometry("lamino"), v))(x)
    np.testing.assert_allclose(tj.project(_geometry("lamino"), x), traced, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kind", ["parallel", "lamino", "cone"])
def test_single_slice_is_only_a_squeeze_of_the_three_dimensional_pair(kind):
    geometry = replace(
        _geometry(kind), grid=tj.Grid(7, 5, 1, 0.8, 1.1, 1.3), detector=tj.Detector(9, 1, 0.9, 1.3)
    )
    operator = tj.Projector(geometry)
    x = jnp.arange(35, dtype=jnp.float32).reshape(5, 7) / 35
    y = jnp.arange(36, dtype=jnp.float32).reshape(4, 9) / 36
    np.testing.assert_allclose(operator(x), operator(x[None])[:, 0], atol=1e-6)
    np.testing.assert_allclose(operator.adjoint(y), operator.adjoint(y[:, None])[0], atol=1e-6)
    np.testing.assert_allclose(jax.jit(operator)(x), tj.project(geometry, x), atol=1e-6)
    np.testing.assert_allclose(operator.adjoint(y), tj.backproject(geometry, y), atol=1e-6)
    np.testing.assert_allclose(
        jax.grad(lambda v: jnp.vdot(operator(v), y))(x), operator.adjoint(y), atol=1e-5, rtol=3e-5
    )
    np.testing.assert_allclose(
        jnp.vdot(operator(x), y), jnp.vdot(x, operator.adjoint(y)), atol=1e-5, rtol=3e-5
    )


class _LastViewTilted(tj.ParallelGeometry):
    """A parallel scan whose last view leans 1 mrad: axial and non-axial views mixed."""

    @staticmethod
    def stack_poses(geometry, n_views, dtype):
        plain = tj.ParallelGeometry(geometry.grid, geometry.detector, geometry.angles)
        poses = np.array([plain.pose_matrix(i) for i in range(n_views)], np.float64)
        c, s = np.cos(1e-3), np.sin(1e-3)
        poses[-1] = np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]]) @ poses[-1]
        return jnp.asarray(poses.astype(dtype))


@pytest.mark.gpu
@pytest.mark.parametrize("nz", [4, 8, 12, 28, 32, 36])
def test_a_thin_volume_stages_only_its_planes_with_the_same_bits(monkeypatch, nz):
    if jax.default_backend() != "gpu":
        pytest.skip("needs the CUDA kernels")
    # check-public-imports: allow-private
    from tomojax.core import joseph
    from tomojax.geometry import stack_view_poses

    monkeypatch.setenv("TOMOJAX_CUDA_KERNELS", "1")
    grid = tj.Grid(48, 40, nz, 1.0, 1.0, 1.0)
    detector = tj.Detector(48, nz, 1.0, 1.0)
    angles = np.linspace(0.0, 180.0, 9, dtype=np.float32)
    poses = stack_view_poses(tj.ParallelGeometry(grid, detector, angles), len(angles))
    coefficients = joseph.plane_coefficients(poses, grid, detector)
    assert joseph.forward_kind(coefficients, grid, detector) == "bands"
    private = np.random.default_rng(nz).random((48, 40, nz), np.float32)
    public = jnp.asarray(private.transpose(2, 1, 0).copy())
    direct = joseph.forward_project_planes(
        coefficients, jnp.asarray(private), grid, detector, z_fast=True, backend="cuda"
    )
    staged = joseph.forward_project_planes(coefficients, public, grid, detector, backend="cuda")
    assert np.asarray(staged).tobytes() == np.asarray(direct).tobytes()


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["parallel", "lamino"])
def test_private_storage_calls_give_the_public_bits(kind, monkeypatch):
    # A call takes a z-fast copy when it fits or inside a trace; without room it
    # reads the (z, y, x) array. Four planes make the parallel forward band-staged.
    monkeypatch.setenv("TOMOJAX_CUDA_KERNELS", "1")
    geometry = replace(
        _geometry(kind), grid=tj.Grid(7, 5, 4, 1, 1, 1), detector=tj.Detector(9, 4, 1, 1)
    )
    rng = np.random.default_rng(3)
    x = jnp.asarray(rng.normal(size=(4, 5, 7)), dtype=jnp.float32)
    y = jnp.asarray(rng.normal(size=(4, 4, 9)), dtype=jnp.float32)
    # The prerequisites, checked apart from the feature: then the builder must exist.
    if jax.default_backend() != "gpu" or importlib.util.find_spec("cupy") is None:
        pytest.skip("requires CUDA and CuPy")
    operator = tj.Projector(geometry)
    assert operator._build_private is not None
    results = [operator(x), operator.adjoint(y)]
    traced = jax.jit(lambda v, w: (tj.project(geometry, v), tj.backproject(geometry, w)))(x, y)
    monkeypatch.setattr("tomojax.recon._operators.device_free_memory_bytes", lambda: 0)
    monkeypatch.setattr("tomojax.recon._operators.claim_working_memory", lambda compiled: False)
    for public in ([operator(x), operator.adjoint(y)], traced):
        for private, other in zip(results, public, strict=True):
            np.testing.assert_array_equal(
                np.asarray(private).view(np.uint32), np.asarray(other).view(np.uint32)
            )
    # The transpose fills 32-plane bands in one call, adding the batches' sums in turn,
    # through a partial last band and a last batch shifted back over earlier views.
    monkeypatch.setattr("tomojax.recon._operators.PROJECTOR_BLOCK_VIEWS", 3)
    monkeypatch.setattr("tomojax.recon._operators._AXIAL_STACK_BYTES", 0)
    grid = tj.Grid(7, 5, 37, 0.8, 1.1, 1.3, vol_center=(0.2, -0.1, 0.3))
    tall = replace(geometry, grid=grid, detector=tj.Detector(9, 40, 0.9, 1.2, (0.17, -0.23)))
    batched = tj.Projector(tall)
    assert batched._bands[1]
    y = jnp.asarray(rng.normal(size=(4, 40, 9)), dtype=jnp.float32)
    one_call, per_batch = (
        np.asarray(v).view(np.uint32) for v in (batched.adjoint(y), batched._adjoint(y))
    )
    np.testing.assert_array_equal(one_call, per_batch)
    # A forward whose copy does not fit takes z-fast bands, here 8 planes and a halo,
    # with the kernel of the whole roster: scalar axial, generic, or generic for a mix.
    x = jnp.asarray(rng.normal(size=batched.volume_shape), dtype=jnp.float32)
    rosters = {"axial": tall} if kind == "parallel" else {"generic": tall}
    if kind == "parallel":
        rosters["generic"] = _LastViewTilted(
            **{f: getattr(tall, f) for f in ("grid", "detector", "angles")}
        )
    for expected, scan in rosters.items():
        banded, calls = tj.Projector(scan), []
        for planes in (0, 9, 10**6):  # flat, bands, copy
            free = 4 * (math.prod(banded.projection_shape) + 7 * 5 * planes)
            monkeypatch.setattr(
                "tomojax.recon._operators.device_free_memory_bytes", lambda f=free: f
            )
            monkeypatch.setattr(
                "tomojax.recon._operators.claim_working_memory",
                lambda compiled, fits=planes == 10**6: fits,
            )
            calls.append(np.asarray(banded(x)).view(np.uint32))
        assert banded._bands[0] == expected and jit_cache(banded._band_forward)._cache_size() == 1
        np.testing.assert_array_equal(calls[0], calls[1])
        np.testing.assert_array_equal(calls[2], calls[1])


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["parallel", "lamino", "cone"])
@pytest.mark.parametrize("first", ["cpu", "gpu"])
def test_cpu_calls_and_explicit_placement_on_cuda_host(kind, first, monkeypatch):
    monkeypatch.setenv("TOMOJAX_CUDA_KERNELS", "1")
    geometry = _geometry(kind)
    operator = tj.Projector(geometry)
    rng = np.random.default_rng(1571)
    x = rng.normal(size=operator.volume_shape).astype(np.float32)
    y = rng.normal(size=operator.projection_shape).astype(np.float32)
    cpu, gpu = jax.devices("cpu")[0], jax.devices("gpu")[0]
    order = (cpu, gpu, cpu) if first == "cpu" else (gpu, cpu, gpu)
    for device in order:
        xx, yy = jax.device_put(x, device), jax.device_put(y, device)
        forward, adjoint = jax.jit(operator)(xx), operator.adjoint(yy)
        gradient = jax.grad(lambda v, target: jnp.vdot(operator(v), target))(xx, yy)
        assert forward.devices() == adjoint.devices() == gradient.devices() == {device}
        np.testing.assert_allclose(gradient, adjoint, rtol=3e-5, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(xx).view(np.uint32), x.view(np.uint32))
        np.testing.assert_array_equal(np.asarray(yy).view(np.uint32), y.view(np.uint32))
    for value, function in ((x, tj.project), (y, tj.backproject)):
        placed = function(geometry, jax.device_put(value, gpu), devices=cpu)
        assert placed.devices() == {cpu}
        assert np.isfinite(placed).all()
        with jax.default_device(cpu):
            contextual = function(geometry, value)
            assert contextual.devices() == {cpu}
            assert np.isfinite(contextual).all()
