"""Stream view batches from host arrays into compiled solver loops.

A host array is registered under an integer key for the duration of a solve.
Compiled code receives only the key, as an ordinary traced integer, and reads
one batch at a time through a pure callback. The compiled program therefore
depends on shapes alone, and the full projection stack never occupies the
device.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import partial
import itertools
import math
from typing import TYPE_CHECKING

import jax
from jax.experimental import io_callback
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Generator

    from numpy.typing import ArrayLike, DTypeLike


_SOURCES: dict[int, np.ndarray] = {}
_KEYS = itertools.count(1)


@contextmanager
def host_source(array: np.ndarray) -> Generator[jax.Array]:
    """Register ``array`` and yield its key; reads are valid inside the block only."""
    key = next(_KEYS)
    _SOURCES[key] = array
    try:
        yield jnp.int32(key)
    finally:
        del _SOURCES[key]


def _read(
    key: np.ndarray,
    start: np.ndarray,
    weights_key: np.ndarray | None,
    indices: np.ndarray | None,
    *,
    size: int,
) -> np.ndarray:
    source, first = _SOURCES[int(key)], int(start)
    selection = slice(first, first + size) if indices is None else indices
    views = np.ascontiguousarray(source[selection], dtype=np.float32)
    if weights_key is not None:
        weights = _SOURCES[int(weights_key)][selection]
        views = np.where(weights > 0, views, np.float32(0))
    if not np.isfinite(views).all():
        raise ValueError("streamed projections must be finite in FP32")
    return views


def read_views(
    key: jax.Array,
    start: jax.Array,
    shape: tuple[int, int, int],
    *,
    weights_key: jax.Array | None = None,
    indices: jax.Array | None = None,
) -> jax.Array:
    """Read a host batch, excluding zero-weight samples before finite checks.

    ``indices`` selects exactly this batch's original view indices instead of
    the contiguous range at ``start``; no whole subset is copied on the host.
    """
    out = jax.ShapeDtypeStruct(shape, np.float32)
    return jax.pure_callback(partial(_read, size=shape[0]), out, key, start, weights_key, indices)


def should_stream(
    projections: ArrayLike | jax.Array,
    *,
    fraction: float = 0.4,
    reserve_bytes: int = 0,
    copies: int = 1,
) -> bool:
    """Stream host data that exceeds the remaining device budget.

    ``reserve_bytes`` accounts for solver state and scratch beyond arrays
    already resident on the device. ``copies`` counts the measurement-shaped
    arrays held with them (weights, data duals). Only ``fraction`` of the
    remainder is available for those, leaving room for their batched products.
    Resident device data is never copied back just to change its placement.
    """
    if isinstance(projections, jax.Array) or jax.default_backend() != "gpu":
        return False
    from tomojax.backends import device_free_memory_bytes

    free = device_free_memory_bytes()
    return stream_view_bytes(
        math.prod(np.shape(projections)) * 4 * copies,
        free,
        fraction=fraction,
        reserve_bytes=reserve_bytes,
    )


def stream_view_bytes(
    nbytes: int, free: int | None, *, fraction: float = 0.4, reserve_bytes: int = 0
) -> bool:
    """Whether the specified measurement buffers exceed their share of the available bytes."""
    return free is not None and nbytes > fraction * max(0, free - reserve_bytes)


@contextmanager
def host_buffer(shape: tuple[int, ...]) -> Generator[jax.Array]:
    """Register a zero-filled float32 host array, for state too large for the device."""
    with host_source(np.zeros(shape, np.float32)) as key:
        yield key


def _read_block(key: np.ndarray, start: np.ndarray, *, size: int) -> np.ndarray:
    # The callback copies its result to the device before later ordered writes.
    first = int(start)
    return _SOURCES[int(key)][first : first + size]


def _write_block(key: np.ndarray, start: np.ndarray, block: np.ndarray) -> np.int32:
    first = int(start)
    _SOURCES[int(key)][first : first + block.shape[0]] = block
    return np.int32(0)


def read_block(
    key: jax.Array,
    start: int | jax.Array,
    shape: tuple[int, ...],
    dtype: DTypeLike = np.float32,
    *,
    immutable: bool = False,
) -> jax.Array:
    """Read rows of a registered buffer, ordered after earlier writes.

    ``shape`` is the block's (rows first) and ``dtype`` the buffer's: a float16 buffer is
    read as float16, not converted on the host. A completed buffer held immutable
    for a sharded solve can be read independently on each device.
    """
    out = jax.ShapeDtypeStruct(shape, dtype)
    read = partial(_read_block, size=shape[0])
    if immutable:
        return jax.pure_callback(read, out, key, start)
    return io_callback(read, out, key, start, ordered=True)


def write_block(key: jax.Array, start: jax.Array, block: jax.Array) -> jax.Array:
    """Write rows of a registered buffer, ordered before later reads."""
    out = jax.ShapeDtypeStruct((), np.int32)
    return io_callback(_write_block, out, key, start, block, ordered=True)
