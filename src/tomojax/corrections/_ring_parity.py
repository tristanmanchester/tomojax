"""Stationary detector-field priors from opposed rays."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from math import sqrt

import jax
import jax.numpy as jnp
import numpy as np

from tomojax.geometry.coverage import group_repeats


@dataclass(frozen=True)
class PairedViews:
    """Two estimates of the mean over the measured antipodal angles of a parallel scan."""

    axis: float
    measured: tuple[float, ...]
    adjacent: tuple[float, ...]

    @classmethod
    def from_angles(
        cls, axis: float, angles: np.ndarray, neighbors: np.ndarray, interpolation: np.ndarray
    ) -> PairedViews | None:
        radians = np.deg2rad(angles)
        # Doubling the angle groups the two directions of one parallel ray family.
        _, family, _ = group_repeats(2 * radians)
        _, first = np.unique(family, return_index=True)
        side = np.cos(radians - radians[first[family]]) < 0
        counts = np.bincount(2 * family + side, minlength=2 * len(first)).reshape(-1, 2)
        paired = np.all(counts > 0, axis=1)
        if not paired.any():
            return None
        weights = paired[family] / (2 * paired.sum() * counts[family, side.astype(int)])
        # Give each direction half its family's weight, including when a view
        # was repeated. Apply the same quadrature to angular neighbor estimates.
        adjacent = np.zeros_like(weights)
        np.add.at(adjacent, neighbors, weights[:, None] * interpolation)
        return cls(axis, tuple(weights), tuple(adjacent))

    def contrasts(self, ordered: jax.Array) -> jax.Array:
        weights = jnp.asarray((self.measured, self.adjacent), dtype=ordered.dtype)
        means = jnp.tensordot(weights, ordered, axes=1, precision=jax.lax.Precision.HIGHEST)
        # The measured mean cancels the specimen upon reflection. Neighboring
        # angles estimate the same contrast with different measurements.
        return jnp.swapaxes(opposed_contrast(means[None], self.axis)[0] * sqrt(2.0), 0, 1)


def opposed_contrast(arcs: jax.Array, axis: float) -> jax.Array:
    """Difference of conjugate rays, normalized to single-column noise power."""
    columns = arcs.shape[-1]
    mirror = 2 * axis - np.arange(columns)
    degree = min(3, columns - 1)
    first = np.clip(np.floor(mirror).astype(int) - degree // 2, 0, columns - degree - 1)
    h = np.clip(mirror, 0, columns - 1) - first
    opposite = jnp.roll(arcs, len(arcs) // 2, axis=0)
    reflected = jax.lax.full(arcs.shape, 0, arcs.dtype)
    for i in range(degree + 1):
        weight = np.ones(columns)
        for j in range(degree + 1):
            if i != j:
                weight *= (h - j) / (i - j)
        reflected += opposite[..., first + i] * weight
    paired = (mirror >= 0) & (mirror <= columns - 1)
    return jnp.where(paired, (arcs - reflected) / sqrt(2.0), 0)


@lru_cache(maxsize=16)
def _plan(size: int) -> tuple[np.ndarray, ...]:
    """An undecimated partition and its reflection-aware, band-shared variances.

    The odd field estimates one real Gaussian mode per frequency. For a filter
    with covariance C, its even coefficient at i has variance
    (C(0) + C(2*i - size + 1))/2, including correlated mirror neighbors.
    DC has no odd observation: extending the first band's PSD to it is a prior.
    """
    from scipy.stats import f as fisher

    frequency = np.fft.rfftfreq(size)
    low = np.ones_like(frequency)
    filters = []
    for level in range(int(np.ceil(np.log2(size)))):
        smooth = low * np.cos(np.pi * frequency * 2**level) ** 4
        filters.append(low - smooth)
        low = smooth
    filters.append(low)
    edges = np.unique(np.r_[1, np.geomspace(2, len(frequency), 24).astype(int)])
    masks = np.zeros((len(edges) - 1, len(frequency)))
    for k, (lo, hi) in enumerate(pairwise(edges)):
        masks[k, lo:hi] = 1
    masks[0, 0] = 1
    lag = (2 * np.arange(size) - (size - 1)) % size
    weights = []
    for filt in filters:
        covariance = np.fft.irfft(masks * filt[None, :] ** 2, n=size, axis=1)
        weights.append(np.maximum(0.5 * (covariance[:, :1] + covariance[:, lag]), 0))
    degrees = np.geomspace(1, size // 2 + 1, 512)
    # A pointwise test across thousands of coefficients invents residual stripes.
    # This is a per-scale simultaneous threshold, not a calibrated scan-wide bound:
    # the stationary PSD and Satterthwaite degrees are themselves estimated.
    critical = fisher.isf(0.05 / size, 1, degrees)
    return (
        edges,
        np.diff(edges).astype(float),
        np.stack(filters),
        np.stack(weights),
        np.log(degrees),
        np.log(critical),
    )


def _uniform_interp(x: jax.Array, knots: jax.Array, values: jax.Array) -> jax.Array:
    """Interpolate a zero-origin uniform table using its actual rounded knots.

    Arithmetic locates the interval without a binary search per coefficient.
    Checking adjacent knots preserves the interval at floating-point boundaries.
    """
    last = len(knots) - 1
    index = jnp.clip(jnp.floor(x * (last / knots[-1])).astype(jnp.int32) + 1, 1, last)
    index = jnp.clip(
        index - (x < knots[index - 1]).astype(jnp.int32) + (x >= knots[index]).astype(jnp.int32),
        1,
        last,
    )
    fraction = (x - knots[index - 1]) / (knots[index] - knots[index - 1])
    interpolated = values[index - 1] + fraction * (values[index] - values[index - 1])
    return jnp.where(x < knots[0], values[0], jnp.where(x > knots[-1], values[-1], interpolated))


def regularize(profile: jax.Array, axis: float) -> jax.Array:
    """Retain odd detector response and locally supported even response.

    A complete paired interval avoids a half-profile FFT boundary at the axis.
    The undecimated filters have no privileged spatial origin and sum to one.
    The odd component sets a simultaneous significance threshold at each scale.
    """
    n = profile.size
    lo, hi = max(0, int(2 * axis - n + 1)), min(n, int(2 * axis) + 1)
    size = hi - lo
    if size < 16:
        return profile
    paired = profile[lo:hi]
    even, odd = 0.5 * (paired + paired[::-1]), 0.5 * (paired - paired[::-1])
    fe, fo = jnp.fft.rfft(even), jnp.fft.rfft(odd)
    power = 2 * jnp.abs(fo) ** 2 / size
    if size % 2 == 0:
        power = power.at[-1].multiply(0.5)
    edges, counts, filters, weights, log_degrees, log_critical = _plan(size)
    spectra = jnp.stack([power[a:b].mean() for a, b in pairwise(edges)])
    coefficients = jnp.fft.irfft(fe * jnp.asarray(filters, profile.dtype), n=size, axis=1)
    terms = jnp.asarray(weights, profile.dtype) * spectra[None, :, None]
    variance = terms.sum(1)
    # All frequencies in a band share one estimated PSD. Collapse its
    # location-dependent weights before computing effective degrees.
    fractions = terms / jnp.where(variance > 0, variance, 1)[:, None, :]
    inverse_df = (fractions**2 / jnp.asarray(counts[:, None], profile.dtype)).sum(1)
    degrees = jnp.clip(1 / jnp.where(inverse_df > 0, inverse_df, 1), 1, size // 2 + 1)
    scale = jnp.exp(
        _uniform_interp(
            jnp.log(degrees),
            jnp.asarray(log_degrees, profile.dtype),
            jnp.asarray(log_critical, profile.dtype),
        )
    )
    squared = coefficients * coefficients
    gain = jnp.minimum(scale * variance / jnp.where(squared > 0, squared, 1), 1)
    # Preserve the scale accumulation order: tiny changes in the corrected
    # profile can steer the next response fit's robust weights on dead edges.
    estimate = sum(gain * coefficients)
    return profile.at[lo:hi].set(odd + estimate)
