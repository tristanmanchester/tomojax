"""Full-turn axis registration on the detector columns shared by opposing rays."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import scipy.fft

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


def _covariance(a: Float64Array, b: Float64Array, lags: NDArray[np.intp]) -> Float64Array:
    """Cross-products and energies restricted to the actual overlap at each lag."""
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
    return np.stack((2 * np.fft.irfft(cross, nfft)[lags % nfft], energy))


def _envelope(a: np.ndarray, b: np.ndarray, lag: int) -> Float64Array:
    """Twice the magnitude of each band's analytic correlation on the columns both views share.

    ``a`` and ``b`` hold the bands along their first axis. The quadrature part
    correlates one view with the other's discrete Hilbert transform, both taken
    on the shared columns alone, so material only one view measured cannot
    enter it; the in-phase part is the plain cross-product.
    """
    width = a.shape[-1]
    m = width - abs(lag)
    # A transform this long holds the linear convolution with the Hilbert
    # kernel's 2m - 1 taps without aliasing.
    n = scipy.fft.next_fast_len(2 * m - 1, real=True)
    k = np.arange(1, m)
    taps = np.where(k % 2, 2 / (np.pi * k), 0.0)
    kernel = np.zeros(n)
    kernel[1:m], kernel[n - m + 1 :] = taps, -taps[::-1]
    response = scipy.fft.rfft(kernel).astype(np.complex64)
    x = scipy.fft.rfft(a[..., max(lag, 0) : width + min(lag, 0)], n, workers=-1)
    y = scipy.fft.rfft(b[..., max(-lag, 0) : width - max(lag, 0)], n, workers=-1)
    # A real signal's spectrum holds each frequency other than zero and an even
    # length's last one twice.
    ends = [0] if n % 2 else [0, -1]
    totals = [
        (2 * np.vdot(v, w) - np.vdot(v[..., ends], w[..., ends])).real / n
        for u, v in zip(x, y, strict=True)
        for w in (u, u * response)
    ]
    in_phase, quadrature = np.reshape(totals, (len(a), 2)).T
    return 2 * np.hypot(in_phase, quadrature)


_BANDS = (0, 1, 2, 4)


def _score(lower: Float64Array, pairs: NDArray[np.intp], rho: Float64Array) -> Float64Array:
    """Native lower bound plus each gradient band's excess explained variance.

    The excess is in sampling-error units.
    """
    total = lower.copy()
    for index, scale in enumerate(_BANDS[1:], start=1):
        _ = np.add(total, np.sqrt(pairs / scale) * rho[index] ** 2, out=total)
    return total


def _matched_peak(
    filtered: np.ndarray,
    energy: Float64Array,
    rho: Float64Array,
    lags: NDArray[np.intp],
    lower: Float64Array,
    pairs: NDArray[np.intp],
    mode: int,
) -> tuple[int, float]:
    """Rescore the lags within reach of the widest band by each band's shared-column envelope.

    The envelope is smooth over a band's width: every other lag is scored,
    then the neighbors of the best one until both are known. Returns the best
    lag's index and its parabolic offset.
    """
    reach = 4 * _BANDS[-1]
    near = slice(max(mode - reach, 0), min(mode + reach + 1, len(lags)))
    matched = rho[:, near].copy()
    known = np.zeros(near.stop - near.start, bool)
    window = np.full(len(known), -np.inf)
    best = 0
    pending = list(range(0, len(known), 2))
    while pending:
        for k in pending:
            shared = energy[1:, near.start + k]
            product = _envelope(filtered[:, 0], filtered[:, 1], int(lags[near.start + k]))
            matched[1:, k] = np.divide(product, shared, out=np.zeros_like(shared), where=shared > 0)
            known[k] = True
        window = np.where(known, _score(lower[near], pairs[near], matched.clip(0, 1)), -np.inf)
        best = int(np.argmax(window))
        pending = [j for j in (best - 1, best + 1) if 0 <= j < len(known) and not known[j]]
    delta = 0.0
    if 0 < best < len(window) - 1:
        a0, mid, b0 = (window.item(i) for i in range(best - 1, best + 2))
        delta = 0.5 * (a0 - b0) / (a0 - 2 * mid + b0)
    return near.start + best, delta


def turn_center(
    projections: np.ndarray | jax.Array | ProjectionSamples, angles: np.ndarray, pair_count: int
) -> tuple[float, dict[str, object]] | None:
    """Match angular contrast across a full turn, marginalizing fixed gain and linear drift.

    At the correct center, the angular pattern of a detector column repeats
    half a turn later at its conjugate. Normalize on measured common support
    at every lag so distant, unpaired structures cannot dilute a narrow match.
    Native contrast selects the global mode. Resolved gradients at one, two
    and four pixels locate it more precisely in the presence of slow shading.
    Near that mode, within the reach of the widest gradient, each gradient is
    matched by the envelope of its correlation on the shared columns. A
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
    bands = _BANDS
    cov = np.zeros((len(bands), 2, len(lags)), np.float64)
    rows = linspace_indices(0, height - 1, min(8, height))
    filtered = np.zeros((len(bands) - 1, 2, len(rows), count, width), np.float32)
    for r, row in enumerate(rows):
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
            cov[i] += _covariance(x, y, lags)
            if sigma:
                filtered[i - 1, :, r] = x, y
    numerator, energy = cov[:, 0], cov[:, 1]
    rho = np.divide(numerator, energy, out=np.zeros_like(energy), where=energy > 0).clip(0, 1)
    pairs = count * (width - abs(lags))
    # A correlation in a few shared pixels is more likely to occur by chance.
    lower = np.asarray(rho[0] - np.sqrt(2 * math.log(len(lags)) / pairs), np.float64)
    if lower.max() <= 0:
        return None

    mode = int(np.argmax(_score(lower, pairs, rho)))
    best, delta = _matched_peak(filtered, energy, rho, lags, lower, pairs, mode)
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
