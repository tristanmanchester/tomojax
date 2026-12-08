"""Full-turn axis registration on the detector columns shared by opposing rays."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from tomojax import progress
from tomojax._typed_arrays import linspace_indices

from .center_statistics import filter_columns

if TYPE_CHECKING:
    import jax
    from numpy.typing import NDArray

    from tomojax._typed_arrays import Float64Array, ProjectionSamples


def _angular_samples(
    angles: Float64Array, count: int
) -> tuple[NDArray[np.intp], NDArray[np.intp], Float64Array]:
    """Bracket both halves of the same angular grid, retaining acquisition indices."""
    nodes, order = np.unique(np.remainder(angles, 360.0), return_index=True)
    targets: Float64Array = np.remainder(
        float(nodes.item(0)) + np.arange(2 * count, dtype=np.float64) * (180 / count), 360.0
    )
    hi = np.searchsorted(nodes, targets) % len(nodes)
    lo = (hi - 1) % len(nodes)
    weight = np.remainder(nodes[hi] - targets, 360.0) / np.remainder(nodes[hi] - nodes[lo], 360.0)
    return order[lo], order[hi], weight[:, None]


def _covariance(
    a: Float64Array, b: Float64Array, lags: NDArray[np.intp], *, envelope: bool
) -> Float64Array:
    """Cross-products and energies restricted to the actual overlap at each lag.

    With ``envelope`` the cross-product is the magnitude of the analytic
    correlation, which a phase common to every frequency does not change.
    """
    width = len(a.T)
    nfft = 1 << (2 * width - 2).bit_length()
    cross = np.zeros(nfft // 2 + 1, dtype=np.complex128)
    for i in range(0, len(a), 64):
        x, y = (np.fft.rfft(v[i : i + 64], nfft) for v in (a, b))
        _ = np.add(cross, (x * y.conj()).sum(axis=0, dtype=np.complex128), out=cross)
    xx, yy = (
        np.append(0.0, np.cumsum(np.einsum("ij,ij->j", v, v), dtype=np.float64)) for v in (a, b)
    )
    energy = xx[np.clip(width + lags, 0, width)] - xx[np.maximum(lags, 0)]
    energy += yy[np.clip(width - lags, 0, width)] - yy[np.maximum(-lags, 0)]
    if envelope:
        one_sided = np.zeros(nfft, dtype=np.complex128)
        one_sided[: len(cross)] = cross
        one_sided[1 : nfft // 2] *= 2
        product = np.abs(np.fft.ifft(one_sided))
    else:
        product = np.fft.irfft(cross, nfft)
    return np.stack((2 * product[lags % nfft], energy))


def turn_center(
    projections: np.ndarray | jax.Array | ProjectionSamples, angles: np.ndarray, pair_count: int
) -> tuple[float, dict[str, object]] | None:
    """Match angular contrast across a full turn, marginalizing fixed gain and linear drift.

    At the correct center, the angular pattern of a detector column repeats
    half a turn later at its conjugate. Normalize on measured common support
    at every lag so distant, unpaired structures cannot dilute a narrow match.
    Native contrast selects the global mode. Resolved gradients at one, two
    and four pixels locate it more precisely in the presence of slow shading.
    Each gradient band is matched by the envelope of its correlation. A
    detector whose response is not symmetric, such as one that smears along
    its rows, gives conjugate views mirrored responses; their cross-spectrum
    gains a phase that is close to constant over a band of fine detail and
    would move the peak of the plain correlation by pixels.
    ``agreement`` is the native correlation of conjugate columns at that center,
    less what chance gives on that many shared pixels; a scan that is not a
    parallel turn about an axis across the beam, such as laminography declared
    as parallel, leaves it low and is reported.
    """
    _, height, width = map(int, projections.shape)
    lags = np.arange(1 - width, width, dtype=np.intp)
    lo, hi, weight = _angular_samples(np.asarray(angles, np.float64), pair_count)
    count = len(lo) // 2
    if count < 3:  # Removing a mean and slope leaves no angular contrast.
        return None
    t = np.linspace(-1.0, 1.0, count)
    bands = (0, 1, 2, 4)
    cov = np.zeros((len(bands), 2, len(lags)), np.float64)
    rows = linspace_indices(0, height - 1, min(8, height))
    for row in rows:
        progress.check_canceled()
        a = np.asarray(projections[hi, row, :], dtype=np.float64)
        samples = a + weight * (np.asarray(projections[lo, row, :]) - a)
        a, b = np.split(samples, 2)
        b = b[:, ::-1]
        for v in (a, b):
            v[:] -= v.mean(axis=0)
            v[:] -= t[:, None] * ((t @ v) / (t @ t))
        for i, sigma in enumerate(bands):
            x, y = (filter_columns(v, sigma, order=1) for v in (a, b)) if sigma else (a, b)
            cov[i] += _covariance(x, y, lags, envelope=sigma > 0)
    numerator, energy = cov[:, 0], cov[:, 1]
    rho = np.divide(numerator, energy, out=np.zeros_like(energy), where=energy > 0).clip(0, 1)
    pairs = count * (width - abs(lags))
    # A correlation in a few shared pixels is more likely to occur by chance.
    lower = np.asarray(rho[0] - np.sqrt(2 * math.log(len(lags)) / pairs), np.float64)
    if lower.max() <= 0:
        return None
    score = lower.copy()
    for index, scale in enumerate(bands[1:], start=1):
        # Excess explained gradient variance, in sampling-error units.
        _ = np.add(score, np.sqrt(pairs / scale) * rho[index] ** 2, out=score)
    best = int(np.argmax(score))
    delta = 0.0
    if 0 < best < len(score) - 1:
        a0, mid, b0 = (score.item(i) for i in range(best - 1, best + 2))
        delta = 0.5 * (a0 - b0) / (a0 - 2 * mid + b0)
    center = -0.5 * (lags.item(best) + delta)
    agreement = lower.item(best)
    if agreement < 0.5:
        progress.warn(
            f"Rays half a turn apart agree poorly at the measured center (correlation "
            f"{agreement:.2f}; a parallel turn about an axis across the beam gives close to 1), "
            "so this center does not describe the scan. If the rotation axis is tilted, as in "
            "laminography, declare that geometry and its tilt.",
            stacklevel=7,
        )
    return float(center), {
        "estimator": "opposing-ray correlation",
        "pairs": count,
        "rows": len(rows),
        "overlap_px": float(width - 2 * abs(center)),
        "agreement": agreement,
    }
