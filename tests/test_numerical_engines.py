from __future__ import annotations

from typing import TypedDict

import jax.numpy as jnp
import numpy as np
import pytest

from tomojax.geometry import Detector, Grid, ParallelGeometry
from tomojax.recon import SPDHGConfig, spdhg

# check-public-imports: allow-private
from tomojax.recon._tv_ops import div3, grad3, gradient_norm_squared, isotropic_tv_value

from ._helpers import difference_matrices


def test_constant_volume_has_zero_tv() -> None:
    assert float(isotropic_tv_value(jnp.ones((3, 3, 3), dtype=jnp.float32))) == 0.0


def test_spdhg_one_iteration_smoke_is_finite_and_positive() -> None:
    grid = Grid(nx=2, ny=2, nz=2, vx=1.0, vy=1.0, vz=1.0)
    detector = Detector(nu=2, nv=2, du=1.0, dv=1.0)
    geometry = ParallelGeometry(
        grid=grid,
        detector=detector,
        angles=np.asarray([0.0, 90.0], dtype=np.float32),
    )
    projections = jnp.ones((2, 2, 2), dtype=jnp.float32)

    volume, info = spdhg(
        geometry,
        grid,
        detector,
        projections,
        config=SPDHGConfig(
            iterations=1,
            tv_weight=0.0,
            views_per_block=1,
            seed=123,
            tau=0.1,
            sigma_data=0.1,
            sigma_tv=0.1,
            lower_bound=0.0,
            log_every=1,
        ),
    )

    assert volume.shape == (2, 2, 2)
    assert bool(jnp.all(jnp.isfinite(volume)))
    assert float(jnp.min(volume)) >= 0.0
    assert info["loss"] == [4.0]
    assert info["A_norm"] is None
    assert info["regularizer"] == "tv"
    assert info["views_per_batch"] == 1
    assert info["num_blocks"] == 2


@pytest.mark.numerical
@pytest.mark.parametrize("z_fast", [False, True])
@pytest.mark.parametrize(
    ("shape", "scales"),
    [
        ((3, 4, 5), None),
        ((1, 1, 1), (0.5, 1.2, 2.0)),
        ((1, 3, 1), (0.5, 1.2, 2.0)),
        ((1, 2, 4), (0.65, 1.7, 2.25)),
        ((3, 1, 2), (0.65, 1.7, 2.25)),
        ((4, 3, 1), (0.65, 1.7, 2.25)),
        ((2, 3, 4), (0.65, 1.7, 2.25)),
    ],
)
def test_tv_incidence_matrix(shape, scales, z_fast):
    rng = np.random.default_rng(108)
    u = rng.normal(size=shape).astype("f")
    p = rng.normal(size=(3, *shape)).astype("f")

    # Components are always x, y, z. Omit default arguments to test their actual values.
    edges = difference_matrices(shape)

    class GradientOptions(TypedDict, total=False):
        z_fast: bool
        gradient_scale_xyz: tuple[float, float, float]

    options: GradientOptions = {}
    if z_fast:
        options["z_fast"] = True
    else:
        edges = edges[::-1]
    if scales is not None:
        options["gradient_scale_xyz"] = scales
        edges *= np.asarray(scales)[:, None, None]

    matrix = edges.reshape(-1, u.size)
    expected = (edges @ u.ravel()).reshape(3, *shape)
    x = jnp.asarray(u)
    np.testing.assert_allclose(grad3(x, **options), expected, atol=1e-6)
    np.testing.assert_allclose(
        div3(*jnp.asarray(p), **options), (-matrix.T @ p.ravel()).reshape(shape), atol=1e-6
    )
    np.testing.assert_allclose(
        isotropic_tv_value(x, **options), np.linalg.norm(expected, axis=0).sum(), rtol=2e-6
    )
    np.testing.assert_allclose(
        gradient_norm_squared(shape, **options), np.linalg.norm(matrix, 2) ** 2, rtol=1e-12
    )
