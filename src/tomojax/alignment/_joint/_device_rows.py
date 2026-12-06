"""Reduce corrected detector rows on their GPU before transferring alignment observations."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import partial
import math
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from tomojax import progress
from tomojax.core.devices import announce

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from tomojax._typed_arrays import Device

    from ._noise import Windows


@partial(jax.jit, static_argnames=("bins", "offsets", "stride", "columns"))
def _reduce(
    data: jax.Array,
    at: jax.Array,
    bins: tuple[int, ...],
    offsets: tuple[int, ...],
    stride: int,
    columns: int,
) -> tuple[list[tuple[jax.Array, jax.Array]], jax.Array, jax.Array]:
    finite = jnp.isfinite(data)
    valid = jnp.where(finite, data, 0)
    n, h, w = data.shape

    def total(z: jax.Array, width: int, offset: int) -> jax.Array:
        groups = w // width
        rows = z[:, :, : groups * width].reshape(n, h, groups, width).sum(-1)
        padded = jnp.pad(rows, ((0, 0), (offset, (-offset - h) % width), (0, 0)))
        return padded.reshape(n, -1, width, groups).sum(2)

    parts = [
        (total(valid.astype(jnp.float64), b, a), total(finite.astype(jnp.int32), b, a))
        for b, a in zip(bins, offsets, strict=True)
    ]
    samples = data[at[:, 0, None], at[:, 1, None], at[:, 2, None] + jnp.arange(columns)]
    return parts, jnp.max(jnp.abs(valid[::stride])), samples


def device_rows(
    read: Callable[[int, int], jax.Array],
    size: int,
    height: int,
    width: int,
    bins: Sequence[int],
    noise: Windows,
    stride: int,
    devices: Sequence[Device],
    append: Callable[[int, int, list[tuple[np.ndarray, np.ndarray]]], None],
) -> np.float32:
    """Assign detector bands to GPUs and collect their partial sums in row order."""
    common = math.gcd(*bins)
    if size >= common:
        size = size // common * common
    starts = range(0, height, size)
    ordinary_precision = jax.config.x64_enabled
    vorder, uorder = noise.orders

    def band(first: int) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.float32]:
        stop = min(first + size, height)
        with jax.default_device(devices[first // size % len(devices)]):
            with jax.enable_x64(ordinary_precision):
                data = jnp.asarray(read(first, stop), jnp.float32)[:, :, :width]
            indices = [
                np.flatnonzero((noise.rows + v >= first) & (noise.rows + v < stop))
                for v in range(vorder + 1)
            ]
            at = np.concatenate(
                [
                    np.column_stack((noise.views[i], noise.rows[i] + v - first, noise.columns[i]))
                    for v, i in enumerate(indices)
                ]
            )
            length = 1 << (max(1, len(at)) - 1).bit_length()
            at = np.pad(at, ((0, length - len(at)), (0, 0)))
            with jax.enable_x64(True):
                parts, peak, gathered = jax.device_get(
                    _reduce(
                        data,
                        jnp.asarray(at),
                        tuple(bins),
                        tuple(first % b for b in bins),
                        stride,
                        uorder + 1,
                    )
                )
            # Each sampled native row belongs to exactly one band.
            cursor = 0
            for v, inside in enumerate(indices):
                for u in range(uorder + 1):
                    noise.values[v * (uorder + 1) + u][inside] = gathered[
                        cursor : cursor + len(inside), u
                    ]
                cursor += len(inside)
        return [(np.asarray(values), np.asarray(counts)) for values, counts in parts], np.float32(
            peak
        )

    announce(devices)
    peak = np.float32(0)
    # One slab per device. A copy of the caller's context shares its raw read-ahead
    # and progress observer with the correction running on each thread.
    with ThreadPoolExecutor(len(devices)) as pool:
        for i in range(0, len(starts), len(devices)):
            progress.check_canceled()
            group = starts[i : i + len(devices)]
            tasks = [pool.submit(copy_context().run, band, first) for first in group]
            for first, task in zip(group, tasks, strict=True):
                parts, maximum = task.result()
                append(first, min(first + size, height), parts)
                peak = max(peak, maximum)
    return peak
