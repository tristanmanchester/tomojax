"""Finite detector block means and calibrated noise samples, reduced where the views live."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from tomojax import progress
from tomojax.core.host_volume import gather_views, mapping_owner, release_planes, usable_cores
from tomojax.core.projections import ProjectionSource

from ._noise import Windows, estimate_noise
from ._row_sampling import read_rows

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from numpy.typing import NDArray

    from ._noise import ProjectionSource as ViewReader

type Binned = tuple[np.ndarray, np.ndarray | None]


def _block_sums(data: NDArray[np.generic], width: int) -> NDArray[np.float64]:
    """Sum whole detector squares in FP64, reducing contiguous rows first."""
    nv, nu = data.shape[-2:]
    h, w = nv // width, nu // width
    blocks = data[..., : h * width, : w * width].reshape(-1, h, width, w, width)
    return blocks.sum(axis=2, dtype=np.float64).sum(axis=-1)


def bin_frames(src: np.ndarray, bins: Sequence[int], common: int) -> list[Binned]:
    """Reuse the unrounded sums and finite-pixel counts of common detector blocks."""
    finite = np.isfinite(src)
    sums = src if finite.all() else np.where(finite, src, 0)
    counts = None if sums is src else finite
    if common > 1:
        sums = _block_sums(sums, common)
        counts = None if counts is None else _block_sums(counts, common)
    result: list[Binned] = []
    for b in bins:
        factor = b // common
        total = sums if factor == 1 else _block_sums(sums, factor)
        if counts is None:
            result.append(((total / (b * b)).astype(np.float32), None))
        else:
            count = counts if factor == 1 else _block_sums(counts, factor)
            result.append(
                (
                    (total / np.maximum(count, 1)).astype(np.float32),
                    (count / (b * b)).astype(np.float32),
                )
            )
    return result


def _reduce(
    src: jax.Array, at: jax.Array, taps: jax.Array, bins: tuple[int, ...]
) -> tuple[list[tuple[jax.Array, jax.Array]], jax.Array, jax.Array]:
    def sums(data: jax.Array, b: int) -> jax.Array:
        n, h, w = data.shape
        rows, cols = h // b, w // b
        return data[:, : rows * b, : cols * b].reshape(n, rows, b, cols, b).sum(2).sum(-1)

    finite = jnp.isfinite(src)
    values = jnp.where(finite, src, 0)
    common = math.gcd(*bins)
    total = sums(values.astype(np.float64), common)
    count = sums(finite.astype(np.int32), common)
    levels: list[tuple[jax.Array, jax.Array]] = []
    for b in bins:
        v, hits = sums(total, b // common), sums(count, b // common)
        levels.append(((v / jnp.maximum(hits, 1)).astype(np.float32), hits))
    samples = src[at[:, 0, None], at[:, 1, None] + taps[:, 0], at[:, 2, None] + taps[:, 1]]
    return levels, jnp.max(jnp.abs(values), axis=(1, 2)), samples


_reduce_frames: Callable[
    [jax.Array, np.ndarray, np.ndarray, tuple[int, ...]],
    tuple[list[tuple[jax.Array, jax.Array]], jax.Array, jax.Array],
] = jax.jit(_reduce, static_argnames=("bins",))


def device_frames(
    src: jax.Array, start: int, bins: Sequence[int], noise: Windows, stride: int
) -> tuple[list[Binned], np.float32]:
    """Download only the binned levels, peaks and preselected native contrast windows."""
    inside = np.flatnonzero((noise.views >= start) & (noise.views < start + len(src)))
    at = np.column_stack((noise.views[inside] - start, noise.rows[inside], noise.columns[inside]))
    # Stable gather shapes keep changing noise-window counts from recompiling the detector pass.
    length = 1 << (max(1, len(inside)) - 1).bit_length()
    at = np.pad(at, ((0, length - len(inside)), (0, 0)))
    with jax.enable_x64(True):
        device_levels, peak, gathered = _reduce_frames(src, at, np.asarray(noise.taps), tuple(bins))
    samples, peaks = np.asarray(gathered), np.asarray(peak)
    levels = [(np.asarray(v), np.asarray(count)) for v, count in device_levels]
    for tap, values in enumerate(noise.values):
        values[inside] = samples[: len(inside), tap]
    return [
        (v, None if np.all(count == b * b) else (count / (b * b)).astype(np.float32))
        for b, (v, count) in zip(bins, levels, strict=True)
    ], np.max(peaks[-start % stride :: stride], initial=np.float32(0))


def _sample(
    block: np.ndarray | jax.Array,
    start: int,
    bins: Sequence[int],
    noise: Windows,
    stride: int,
    pool: ThreadPoolExecutor,
    workers: int,
) -> tuple[Iterable[list[Binned]], np.float32]:
    """Reduce and sample a slab without moving native detector frames off their device."""
    if isinstance(block, jax.Array):
        reduced, peak = device_frames(block.astype(np.float32), start, bins, noise, stride)
        return [reduced], peak
    src = np.asarray(block, np.float32)
    parts = np.array_split(src, min(len(src), workers))
    common = math.gcd(*bins)
    results = (
        pool.map(lambda part: bin_frames(part, bins, common), parts)
        if len(parts) > 1
        else [bin_frames(src, bins, common)]
    )
    sample = src[-start % stride :: stride]
    peak = np.max(np.abs(sample), where=np.isfinite(sample), initial=np.float32(0))
    noise.gather(src, start=start)
    return results, peak


def _slabs(measured: ViewReader, batch: int) -> Iterator[tuple[int, np.ndarray | jax.Array]]:
    if isinstance(measured, ProjectionSource):
        yield from measured.batches(batch)
        return
    mapped = isinstance(measured, np.ndarray) and mapping_owner(measured) is not None
    for start in range(0, measured.shape[0], batch):
        stop = min(start + batch, measured.shape[0])
        if mapped and isinstance(measured, np.ndarray):
            yield start, gather_views(measured, np.arange(start, stop))
        else:
            yield start, measured[start:stop]


def _view_levels(
    measured: ViewReader,
    bins: Sequence[int],
    views_per_batch: int,
    shape: tuple[int, int, int],
    noise: Windows,
    step: int,
) -> tuple[list[Binned], np.float32]:
    """Collect all detector resolutions and noise samples in native view order."""
    n, nv, nu = shape
    peak = np.float32(0)
    means = [np.empty((n, nv // b, nu // b), np.float32) for b in bins]
    weights: list[np.ndarray | None] = [None] * len(bins)
    # Keep one slab in flight. Independent frames share the host memory bandwidth.
    workers = min(
        views_per_batch, usable_cores(), max(1, views_per_batch * nv * nu * 4 // (8 << 20))
    )
    with ThreadPoolExecutor(workers) as pool:
        for s, block in _slabs(measured, views_per_batch):
            progress.check_canceled()
            stop = s + len(block)
            results, maximum = _sample(block[:, :nv, :nu], s, bins, noise, step, pool, workers)
            peak = max(peak, maximum)
            start = s
            for result in results:
                section = slice(start, start + len(result[0][0]))
                for i, (values, w) in enumerate(result):
                    means[i][section] = values
                    if w is not None:
                        target = weights[i]
                        if target is None:
                            target = weights[i] = np.ones_like(means[i])
                        target[section] = w
                start = section.stop
            if isinstance(measured, np.ndarray):
                release_planes(measured, s, stop)
    return list(zip(means, weights, strict=True)), peak


def read_levels(
    measured: ViewReader,
    bins: Sequence[int],
    views_per_batch: int = 16,
    *,
    window: tuple[int, int] | None = None,
) -> tuple[list[Binned], float | np.float64, float]:
    """Collect all levels in the source's preferred order, by view or by detector row.

    Returns each binning's block means over complete b x b pixel blocks and observed
    fraction, the power of two bringing the observations near one, and the native-pixel
    noise SD (``estimate_noise``). Each slab of views is converted to FP32 once and gives
    all of them: a block mean uses only its finite pixels and its precision is their
    fraction, None when every pixel is finite; the scale comes from about 16 evenly spaced
    views and the noise windows are gathered from the same slab. If every sampled
    contrast intersects a mask, lower-order windows are sampled after the sweep.
    """
    n, nv, nu = measured.shape
    if window is not None:
        nv, nu = window
    step = max(1, n // 16)
    noise = Windows((n, nv, nu))
    if isinstance(measured, ProjectionSource) and measured.row_batch is not None:
        binned, peak = read_rows(measured, measured.row_batch, (n, nv, nu), bins, noise, step)
    else:
        binned, peak = _view_levels(measured, bins, views_per_batch, (n, nv, nu), noise, step)
    scale = 2.0 ** -np.round(np.log2(peak)) if peak > 0 else 1.0
    sd = noise.sd()
    if sd is None:  # no first-order window wholly finite: lower orders, gathered directly
        sd = estimate_noise(measured, dtype=np.float32, window=window)
        if isinstance(measured, np.ndarray):
            release_planes(measured, 0, n)
    return binned, scale, sd
