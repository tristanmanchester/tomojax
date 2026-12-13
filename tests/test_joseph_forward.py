"""Public Joseph projection and fused first-order loss contract."""

from dataclasses import replace
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.test_joseph_projector import matrix, problem
from tomojax.forward import joseph_l2_value_and_grad, project_joseph


@pytest.mark.parametrize("backend", ["jax", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_public_joseph_matches_physical_matrix_and_loss_derivative(backend, interpolation):
    if backend == "cuda" and jax.default_backend() != "gpu":
        pytest.skip("requires CUDA")
    g, d, poses = problem()
    rng = np.random.default_rng(10)
    x = jnp.asarray(rng.normal(size=(g.nz, g.ny, g.nx)), jnp.float32)
    y = jnp.asarray(rng.normal(size=(len(poses), d.nv, d.nu)), jnp.float32)
    poses = jnp.asarray(poses)
    a = matrix(np.asarray(poses), g, d, interpolation)

    def forward(v, t):
        return project_joseph(v, t, g, d, backend=backend, interpolation=interpolation)

    pred = jax.jit(forward)(x, poses)
    np.testing.assert_allclose(
        np.asarray(pred).ravel(), a @ np.asarray(x).ravel(), rtol=2e-5, atol=8e-6
    )
    actual = jax.jit(
        lambda v, t, y: joseph_l2_value_and_grad(
            v, t, y, g, d, backend=backend, interpolation=interpolation
        )
    )(x, poses, y)
    expected = jax.jit(
        jax.value_and_grad(lambda v, t: 0.5 * jnp.sum((forward(v, t) - y) ** 2), argnums=(0, 1))
    )(x, poses)
    for av, ev in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(av, ev, rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(
        np.asarray(actual[1][0]).ravel(),
        a.T @ (a @ np.asarray(x).ravel() - np.asarray(y).ravel()),
        rtol=3e-5,
        atol=3e-5,
    )
    # A target predicted by this same model must have only roundoff-level loss.
    zero, (gx, gt) = jax.jit(
        lambda v, t, y: joseph_l2_value_and_grad(
            v, t, y, g, d, backend=backend, interpolation=interpolation
        )
    )(x, poses, pred)
    assert float(zero) <= 1e-12 * float(jnp.sum(pred**2))
    assert np.linalg.norm(gx) < 1e-5 * max(np.linalg.norm(x), 1)
    assert np.isfinite(np.asarray(gt)).all()


@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_reference_supports_second_volume_derivatives(interpolation):
    g, d, poses = problem()
    x = jnp.ones((g.nz, g.ny, g.nx), jnp.float32)
    direction = jnp.linspace(-1, 1, x.size).reshape(x.shape)

    def gradient(v):
        return joseph_l2_value_and_grad(
            v, poses, jnp.zeros((6, d.nv, d.nu)), g, d, interpolation=interpolation
        )[1][0]

    _, hessian_vector = jax.jit(lambda v, dv: jax.jvp(gradient, (v,), (dv,)))(x, direction)
    a = matrix(poses, g, d, interpolation)
    np.testing.assert_allclose(
        np.asarray(hessian_vector).ravel(),
        a.T @ (a @ np.asarray(direction).ravel()),
        rtol=3e-5,
        atol=2e-5,
    )


@pytest.mark.parametrize(
    "bad",
    [
        "volume_shape",
        "pose_shape",
        "empty",
        "complex_volume",
        "complex_pose",
        "spacing",
        "backend",
    ],
)
def test_public_projection_rejects_invalid_static_inputs(bad):
    g, d, poses = problem()
    volume = np.zeros((g.nz, g.ny, g.nx), np.float32)
    backend = "jax"
    if bad == "volume_shape":
        volume = volume[:, :, :-1]
    elif bad == "pose_shape":
        poses = poses[:, :3, :3]
    elif bad == "empty":
        poses = poses[:0]
    elif bad == "complex_volume":
        volume = volume.astype(np.complex64)
    elif bad == "complex_pose":
        poses = poses.astype(np.complex64)
    elif bad == "spacing":
        # A zero pitch never reaches the projector: the detector itself rejects it.
        with pytest.raises(ValueError, match="du must be finite and positive"):
            replace(d, du=0)
        return
    else:
        backend = "automatic"
    with pytest.raises(ValueError, match="Joseph projection"):
        project_joseph(
            jnp.asarray(volume),
            poses,
            g,
            d,
            backend=backend,  # ty: ignore[invalid-argument-type]
        )


@pytest.mark.parametrize("bad", ["shape", "complex"])
def test_public_loss_rejects_invalid_target(bad):
    g, d, poses = problem()
    y = np.zeros((6, d.nv, d.nu), np.float32)
    y = y[:5] if bad == "shape" else y.astype(np.complex64)
    with pytest.raises(ValueError, match="target must be real with shape"):
        joseph_l2_value_and_grad(
            jnp.asarray(np.zeros((g.nz, g.ny, g.nx))), poses, jnp.asarray(y), g, d
        )


def test_explicit_cuda_never_silently_falls_back():
    if jax.default_backend() == "gpu":
        pytest.skip("requires CPU to test explicit CUDA rejection")
    g, d, poses = problem()
    with pytest.raises(ValueError, match="requires an NVIDIA CUDA"):
        project_joseph(jnp.asarray(np.zeros((g.nz, g.ny, g.nx))), poses, g, d, backend="cuda")


@pytest.mark.parametrize("interpolation", ["nearest", "CUBIC", "automatic"])
def test_invalid_interpolation_is_rejected(interpolation):
    g, d, poses = problem()
    x = np.zeros((g.nz, g.ny, g.nx), np.float32)
    y = np.zeros((len(poses), d.nv, d.nu), np.float32)
    with pytest.raises(ValueError, match="interpolation"):
        project_joseph(jnp.asarray(x), poses, g, d, interpolation=interpolation)
    with pytest.raises(ValueError, match="interpolation"):
        joseph_l2_value_and_grad(
            jnp.asarray(x), poses, jnp.asarray(y), g, d, interpolation=interpolation
        )


def test_cgls_rejects_an_unknown_interpolation():
    from tomojax.geometry import ParallelGeometry
    from tomojax.recon import CGLSConfig, cgls

    g, d, poses = problem()
    geometry = ParallelGeometry(g, d, np.arange(len(poses)))
    with pytest.raises(ValueError, match="interpolation"):
        cgls(
            geometry,
            g,
            d,
            np.zeros((len(poses), d.nv, d.nu)),
            config=CGLSConfig(interpolation=cast("Any", "nearest")),
        )


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
def test_cuda_joseph_reads_non_fp32_volumes_by_value(dtype):
    if jax.default_backend() != "gpu":
        pytest.skip("requires CUDA")
    g, d, poses = problem()
    rng = np.random.default_rng(11)
    x = jnp.asarray(rng.normal(size=(g.nz, g.ny, g.nx)), dtype)
    pose = jnp.asarray(poses[1:2])

    def forward(v):
        return project_joseph(v, pose, g, d, backend="cuda")

    np.testing.assert_allclose(
        np.asarray(forward(x)), np.asarray(forward(x.astype(jnp.float32))), rtol=1e-6, atol=1e-6
    )
