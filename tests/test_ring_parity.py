from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest

# check-public-imports: allow-private
from tomojax.corrections._ring_parity import _plan, _uniform_interp, opposed_contrast, regularize
from tomojax.corrections._rings import (  # check-public-imports: allow-private
    _feasible_response,
    _invert,
    _view_plan,
    _weighted_quadratics,
)


def test_fractional_opposed_rays_cancel_the_scene_and_measure_column_response() -> None:
    axis = 19.3
    u = np.arange(47) - axis
    # Linear and cubic terms reverse sign after half a turn. Each even
    # profile belongs to a distinct pair of angular arcs.
    angle = np.arange(8)[:, None] * np.pi / 4
    scene = (2 + np.cos(2 * angle)) * (u / 20) ** 2 + np.sin(angle) * (u / 20) ** 3
    field = 0.03 * u
    delta = np.asarray(opposed_contrast(jnp.asarray(scene + field, jnp.float32), axis))
    paired = 2 * axis - np.arange(len(u)) >= 0
    expected = np.where(paired, np.sqrt(2) * field, 0)
    np.testing.assert_allclose(delta, np.broadcast_to(expected, delta.shape), atol=1e-6)


@pytest.mark.parametrize("size", [63, 64])
def test_local_variance_matches_dense_reflection_covariance(size: int) -> None:
    edges, _, filters, weights, *_ = _plan(size)
    powers = np.linspace(0.2, 2, len(edges) - 1)
    spectrum = np.r_[powers[0], np.repeat(powers, np.diff(edges))]
    eye = np.eye(size)
    even = (eye + eye[::-1]) / 2
    covariance = np.fft.irfft(np.fft.rfft(eye, axis=0) * spectrum[:, None], n=size, axis=0)
    np.testing.assert_allclose(filters.sum(0), 1, atol=1e-14)
    for k in [0, 2, len(filters) - 1]:
        operator = np.fft.irfft(np.fft.rfft(eye, axis=0) * filters[k, :, None], n=size, axis=0)
        exact = np.diag(operator @ even @ covariance @ even @ operator.T)
        np.testing.assert_allclose(powers @ weights[k], exact, atol=1e-12)


@pytest.mark.parametrize(("size", "axis"), [(127, 63.0), (128, 63.5), (128, 66.5)])
def test_parity_prior_preserves_odd_fields_and_units(size: int, axis: float) -> None:
    u = np.arange(size) - axis
    odd = jnp.asarray(np.sin(u / 3), jnp.float32)
    np.testing.assert_array_equal(regularize(odd, axis), odd)
    rng = np.random.default_rng(8647)
    profile = jnp.asarray(
        0.02 * rng.normal(size=size) + 0.1 * np.exp(-((u / 12) ** 2)), jnp.float32
    )
    fixed = np.asarray(regularize(profile, axis))
    for scale in [0.01, 100]:
        rescaled = np.asarray(regularize(profile * scale, axis)) / scale
        assert np.linalg.norm(rescaled - fixed) < 2e-6 * np.linalg.norm(fixed)


@pytest.mark.parametrize("beta", [0.0, 0.1, 1.0, 10.0, 100.0])
def test_response_inverse_including_negative_attenuation(beta: float) -> None:
    truth = jnp.linspace(-3.0, 10.0, 101)[:, None]
    alpha, slope = jnp.array([0.2]), jnp.array([beta])
    observed = truth + alpha - slope * jnp.expm1(-truth)
    recovered = _invert(observed, alpha, slope)
    np.testing.assert_allclose(recovered, truth, atol=2e-5, rtol=2e-6)


def test_feasible_negative_response_is_unchanged() -> None:
    slope = jnp.array([-100.0, -2.0, -0.9, -0.5, -0.1, -0.001])
    truth = jnp.log(-2 * slope) + jnp.linspace(0.1, 4.0, 101)[:, None]
    alpha = jnp.array([0.0, 0.2, -0.1, 0.0, 0.1, 0.0])
    observed = truth + alpha - slope * jnp.expm1(-truth)
    fitted_alpha, fitted_slope = _feasible_response(observed, truth, alpha, slope)
    np.testing.assert_array_equal(fitted_alpha, alpha)
    np.testing.assert_array_equal(fitted_slope, slope)
    # Forward float32 rounding grows with the response offset; inverse slope is at most two.
    error = np.max(np.abs(np.asarray(_invert(observed, alpha, slope) - truth)), axis=0)
    np.testing.assert_array_less(error, 2e-6 + 2 * np.finfo(np.float32).eps * np.abs(slope))


def test_regularized_response_is_refit_before_inversion() -> None:
    # Similar to a coarse real-scan fit: the original law has no real root
    # for its lowest observations, despite all inputs being finite.
    observed = jnp.linspace(0.08, 1.45, 121)[:, None]
    alpha, slope = jnp.array([0.342]), jnp.array([-0.64])
    assert float(observed[0, 0] - alpha[0]) < float(jnp.log(-slope[0]) + slope[0] + 1)
    fitted_alpha, fitted_slope = _feasible_response(observed, observed, alpha, slope)
    recovered = _invert(observed, fitted_alpha, fitted_slope)
    assert np.isfinite(recovered).all()
    derivative = 1 + fitted_slope * jnp.exp(-recovered)
    assert float(derivative.min()) >= 0.5 - 1e-6
    mapped = recovered + fitted_alpha - fitted_slope * jnp.expm1(-recovered)
    np.testing.assert_allclose(mapped, observed, atol=3e-7, rtol=2e-6)
    perturbed = _invert(observed + 1e-4, fitted_alpha, fitted_slope)
    assert float(jnp.abs(perturbed - recovered).max()) <= 2.01e-4


def test_feasibility_boundary_refit_is_continuous() -> None:
    slope, alpha = jnp.array([-2.0]), jnp.array([0.0])
    lower = jnp.log(-2 * slope) + slope + 0.5
    q = lower + jnp.linspace(-1e-4, 1.0, 21)[:, None]
    a, b = _feasible_response(q, q, alpha, slope)
    assert float(jnp.abs(a - alpha).max() + jnp.abs(b - slope).max()) < 1e-3
    p = _invert(q, a, b)
    np.testing.assert_allclose(p + a - b * jnp.expm1(-p), q, atol=5e-7)


def test_parity_scales_match_scalar_reference():
    profile = np.random.default_rng(4827).normal(0, 0.02, 128).astype(np.float32)
    even, odd = (profile + profile[::-1]) / 2, (profile - profile[::-1]) / 2
    edges, counts, filters, weights, log_df, log_critical = _plan(128)
    power = 2 * abs(np.fft.rfft(odd)) ** 2 / 128
    power[-1] *= 0.5
    spectra = np.array([power[a:b].mean() for a, b in pairwise(edges)])
    expected = odd.astype(np.float64)
    for filt, weight in zip(filters, weights, strict=True):
        coefficient = np.fft.irfft(np.fft.rfft(even) * filt, n=128)
        terms = weight * spectra[:, None]
        variance = terms.sum(0)
        degrees = np.clip(variance**2 / (terms**2 / counts[:, None]).sum(0), 1, 128 // 2 + 1)
        scale = np.exp(np.interp(np.log(degrees), log_df, log_critical))
        expected += np.minimum(scale * variance / coefficient**2, 1) * coefficient
    np.testing.assert_allclose(
        regularize(jnp.asarray(profile), 63.5),
        expected,
        atol=4 * np.finfo(np.float32).eps * np.max(np.abs(profile)),
    )


def test_weighted_quadratics_reproduce_quadratic() -> None:
    x = jnp.arange(81, dtype=jnp.float32) / 40
    values = (1 + x + x * x)[None]
    for fit in _weighted_quadratics(values, jnp.ones_like(values), (30, 20, 14, 9, 6), 1):
        np.testing.assert_allclose(fit[:, 30:-30], values[:, 30:-30], rtol=1e-6)


@pytest.mark.parametrize("size", [16, 511, 2560, 4096])
def test_uniform_interpolation_preserves_rounded_knot_intervals(size: int) -> None:
    knots, values = [jnp.asarray(a, jnp.float32) for a in _plan(size)[-2:]]
    x = jnp.concatenate(
        [
            jnp.linspace(-1, float(knots[-1]) + 1, 10001),
            knots,
            jnp.nextafter(knots, -jnp.inf),
            jnp.nextafter(knots, jnp.inf),
        ]
    )
    np.testing.assert_array_equal(
        jax.jit(_uniform_interp)(x, knots, values), jax.jit(jnp.interp)(x, knots, values)
    )


def test_unbalanced_repeats_cancel_the_specimen_on_each_detector_row() -> None:
    # Each antipodal family contributes equal weight to its two sides, even
    # when one view is repeated. The 80-degree view has no counterpart.
    import tomojax as tj

    angles = np.array([10.0, 10.0, 30.0, 80.0, 190.0, 210.0])
    axis, width = 18.25, 45
    detector = tj.Detector(width, 2, 1, 1, center=((width - 1) / 2 - axis, 0.0))
    plan = _view_plan(tj.ParallelGeometry(tj.Grid(width, width, 2, 1, 1, 1), detector, angles))
    assert plan is not None and plan.paired is not None
    u = np.arange(width) - axis
    # The odd term reverses at the opposed view. Cubic interpolation is exact.
    radians = np.deg2rad(angles)[:, None]
    odd = np.cos(radians) * u / 20
    scene = (2 + np.sin(2 * radians)) * (u / 20) ** 2 + odd
    observed = np.stack([scene, 2 * scene + u / 20], axis=1)
    contrasts = np.asarray(
        plan.paired.contrasts(jnp.asarray(observed[list(plan.order)], jnp.float32))
    )
    paired = (2 * axis - np.arange(width) >= 0) & (2 * axis - np.arange(width) <= width - 1)
    np.testing.assert_allclose(contrasts[0, 0], 0, atol=1e-6)
    np.testing.assert_allclose(contrasts[1, 0], np.where(paired, 2 * u / 20, 0), atol=2e-6)
