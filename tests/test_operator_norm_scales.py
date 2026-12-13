"""Norm estimates must retain physical units without squaring away the signal."""

import jax.numpy as jnp
import numpy as np
import pytest

from tests._checks import number
from tomojax.geometry import Detector, Grid, ParallelGeometry
from tomojax.recon import FISTAConfig, fista

from ._helpers import difference_matrices


@pytest.mark.numerical
@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e4])
def test_auto_step_fista_recovers_same_one_voxel_image_in_any_length_units(scale):
    grid, detector = Grid(1, 1, 1, scale, scale, scale), Detector(1, 1, scale, scale)
    geometry = ParallelGeometry(grid, detector, [0.0])
    # This axis-aligned voxel integrates to [scale].
    actual, info = fista(
        geometry,
        grid,
        detector,
        jnp.full((1, 1, 1), 3 * scale),
        config=FISTAConfig(
            iterations=1,
            tv_weight=0,
            backend="jax",
            power_iterations=3,
        ),
    )
    np.testing.assert_allclose(actual, 3.0, rtol=3e-6)
    np.testing.assert_allclose(np.asarray(info["lipschitz"]), scale**2, rtol=3e-6)


@pytest.mark.numerical
@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e4])
def test_spdhg_auto_steps_use_the_physical_data_norm_without_floors(scale):
    from tomojax.recon import SPDHGConfig, spdhg

    grid, detector = Grid(1, 1, 1, scale, scale, scale), Detector(1, 1, scale, scale)
    geometry = ParallelGeometry(grid, detector, [0.0])
    _, info = spdhg(
        geometry,
        grid,
        detector,
        jnp.zeros((1, 1, 1)),
        config=SPDHGConfig(iterations=0, tv_weight=0.1, backend="jax"),
    )
    # One axis-aligned voxel has exact Schur bound A=[scale]; Lref=scale.
    np.testing.assert_allclose(np.asarray(info["A_norm"]), scale, rtol=3e-6)
    np.testing.assert_allclose(np.asarray(info["sigma_data"]), 0.99, rtol=3e-6)


@pytest.mark.numerical
@pytest.mark.parametrize("shape", [(1, 1, 1), (2, 1, 1), (3, 2, 1), (4, 3, 2)])
@pytest.mark.parametrize("tv_weight", [0.0, 0.1])
def test_spdhg_uses_exact_active_gradient_norm_and_keeps_explicit_steps(shape, tv_weight):
    from tomojax.recon import SPDHGConfig, spdhg

    grid, detector = Grid(*shape, 1.0, 1.0, 1.0), Detector(3, 2, 1.0, 1.0)
    geometry = ParallelGeometry(grid, detector, [0.0])
    _, info = spdhg(
        geometry,
        grid,
        detector,
        jnp.zeros((1, 2, 3)),
        config=SPDHGConfig(iterations=0, tv_weight=tv_weight, tau=0.2, sigma_data=0.3),
    )
    edges = difference_matrices(shape).reshape(-1, np.prod(shape))
    expected_norm = np.linalg.norm(edges, 2) if tv_weight else 0
    np.testing.assert_allclose(np.asarray(info["grad_norm"]), expected_norm, rtol=3e-6)
    # Overriding both data steps must preserve the independent automatic TV step.
    _, automatic = spdhg(
        geometry,
        grid,
        detector,
        jnp.zeros((1, 2, 3)),
        config=SPDHGConfig(iterations=0, tv_weight=tv_weight),
    )
    np.testing.assert_allclose(
        np.asarray(info["sigma_tv"]), np.asarray(automatic["sigma_tv"]), rtol=3e-6
    )
    assert info["tau"] == 0.2
    assert info["sigma_data"] == 0.3
    assert info["A_norm"] == (automatic["A_norm"] if tv_weight else None)


@pytest.mark.numerical
@pytest.mark.parametrize("tv_weight", [0.0, 0.1])
def test_spdhg_zero_combined_operator_has_defined_auto_steps_and_retains_start(tv_weight):
    from tomojax.recon import SPDHGConfig, spdhg

    grid, detector = Grid(1, 1, 1, 1.0, 1.0, 1.0), Detector(1, 1, 1.0, 1.0, (100.0, 100.0))
    geometry = ParallelGeometry(grid, detector, [0.0])
    actual, info = spdhg(
        geometry,
        grid,
        detector,
        jnp.ones((1, 1, 1)),
        init_x=jnp.ones((1, 1, 1)),
        config=SPDHGConfig(iterations=3, tv_weight=tv_weight, backend="jax"),
    )
    np.testing.assert_array_equal(actual, 1)
    assert info["A_norm"] == 0
    assert info["grad_norm"] == 0
    for name in ["tau", "sigma_data"]:
        assert np.isfinite(number(info[name])) and number(info[name]) > 0
    assert np.isfinite(np.asarray(info["sigma_tv"])) and number(info["sigma_tv"]) >= 0
