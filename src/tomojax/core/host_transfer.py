"""Synchronous copies between host storage and one explicitly selected device."""

from __future__ import annotations

from functools import partial
from itertools import product
import math
from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from tomojax._typed_arrays import Device


def _copy_windows(shape: tuple[int, ...], itemsize: int) -> Iterator[tuple[slice, ...]]:
    """Partition logical indices into at most 64 MiB contiguous host tiles."""
    if any(length == 0 for length in shape):
        return
    block = list(shape)
    for axis, length in enumerate(shape):
        tail = math.prod(block[axis + 1 :])
        block[axis] = min(length, max(1, (64 << 20) // (itemsize * tail)))
        if math.prod(block) * itemsize <= 64 << 20:
            break
    for start in product(*(range(0, n, b) for n, b in zip(shape, block, strict=True))):
        yield tuple(slice(s, min(n, s + b)) for s, n, b in zip(start, shape, block, strict=True))


def _pitched_rows(array: np.ndarray) -> tuple[int, int, int] | None:
    """Byte width, pitch and count when storage is a regular sequence of rows."""
    width, pitch, rows = array.dtype.itemsize, 0, 1
    for length, stride in zip(reversed(array.shape), reversed(array.strides), strict=True):
        if length == 1:
            continue
        if not pitch:
            if stride == width:
                width *= length
                continue
            if stride < width:
                return None
            pitch, rows = stride, length
        else:
            if stride != rows * pitch:
                return None
            rows *= length
    return width, pitch or width, rows


@partial(jax.jit, static_argnames=("shape",))
def _allocate(value: jax.Array, *, shape: tuple[int, ...]) -> jax.Array:
    # A dynamic parameter makes this a fresh output, not a reusable constant.
    return jnp.broadcast_to(value, shape)


update_device_axis: Callable[[jax.Array, np.ndarray | jax.Array, int, int], jax.Array] = jax.jit(
    jax.lax.dynamic_update_slice_in_dim, static_argnames=("axis",), donate_argnums=(0,)
)


def allocate_device(
    shape: tuple[int, ...], *, dtype: np.dtype[np.generic], device: Device
) -> jax.Array:
    """Allocate private storage in JAX's pool, ready for a synchronous host copy."""
    value = jax.device_put(np.zeros((), dtype=dtype), device=device)
    result = _allocate(value, shape=shape)
    result.block_until_ready()
    return result


def upload_host(array: np.ndarray, device: Device) -> jax.Array:
    """Upload without array-sized pinned staging; never donate the caller's input.

    Regular row windows copy directly; other strided inputs are packed once.
    CPU uploads own a private host copy. CUDA storage belongs to JAX's allocator;
    copies complete on the current CuPy stream before returning. On either
    platform the caller may immediately reuse host storage.
    """
    if device.platform != "gpu":
        return jax.device_put(np.array(array, copy=True), device)
    import cupy as cp

    dtype = jax.dtypes.canonicalize_dtype(array.dtype)
    layout = _pitched_rows(array)
    source = (
        np.ascontiguousarray(array, dtype=dtype)
        if layout is None or array.dtype != dtype
        else array
    )
    with cp.cuda.Device(device.local_hardware_id):
        result = allocate_device(source.shape, dtype=source.dtype, device=device)
        target = cp.from_dlpack(result)
        stream = cp.cuda.get_current_stream()
        if source.flags.c_contiguous:
            cp.cuda.runtime.memcpyAsync(
                target.data.ptr, source.ctypes.data, source.nbytes,
                cp.cuda.runtime.memcpyHostToDevice, stream.ptr,
            )  # fmt: skip
        else:
            assert layout is not None
            width, pitch, rows = layout
            cp.cuda.runtime.memcpy2DAsync(
                target.data.ptr, width, source.ctypes.data, pitch, width, rows,
                cp.cuda.runtime.memcpyHostToDevice, stream.ptr,
            )  # fmt: skip
        stream.synchronize()
        return result


def copy_to_host(
    array: jax.Array,
    target: np.ndarray,
    *,
    casting: Literal["no", "equiv", "safe", "same_kind", "unsafe"] = "no",
) -> None:
    """Copy into host storage, writing contiguous file-backed slabs in bounded tiles.

    The copy is complete on return. Neither the source device array nor storage
    outside the destination view is modified. Other layouts and dtype conversions
    use at most 64 MiB of host and device scratch. ``casting`` follows NumPy's
    copy rules; by default the source and destination dtypes must match.
    """
    from tomojax.core.host_volume import contiguous_output, write_at

    device = next(iter(array.devices()))
    if not target.flags.writeable:
        raise ValueError("destination is read-only")
    if not np.can_cast(array.dtype, target.dtype, casting=casting):
        raise TypeError(f"Cannot cast {array.dtype} to {target.dtype} with casting={casting!r}")
    file = contiguous_output(target)
    if device.platform != "gpu":
        values = np.asarray(array)
        if file is None:
            np.copyto(target, values, casting=casting)
        else:
            values = np.broadcast_to(values, target.shape)
            position = file[1]
            for window in _copy_windows(target.shape, target.itemsize):
                tile = np.ascontiguousarray(values[window], dtype=target.dtype)
                write_at(file[0], tile, position)
                position += tile.nbytes
        return
    import cupy as cp

    with cp.cuda.Device(device.local_hardware_id):
        source = cp.broadcast_to(cp.from_dlpack(array), target.shape)
        stream = cp.cuda.get_current_stream()
        same_dtype = target.dtype == source.dtype
        matching = (source.flags.c_contiguous and target.flags.c_contiguous) or (
            source.flags.f_contiguous and target.flags.f_contiguous
        )
        layout = _pitched_rows(target)
        if file is None and same_dtype and matching:
            cp.cuda.runtime.memcpyAsync(
                target.ctypes.data, source.data.ptr, target.nbytes,
                cp.cuda.runtime.memcpyDeviceToHost, stream.ptr,
            )  # fmt: skip
        elif file is None and same_dtype and source.flags.c_contiguous and layout is not None:
            width, pitch, rows = layout
            cp.cuda.runtime.memcpy2DAsync(
                target.ctypes.data, pitch, source.data.ptr, width, width, rows,
                cp.cuda.runtime.memcpyDeviceToHost, stream.ptr,
            )  # fmt: skip
        else:
            # Any packing done by get() belongs to this copy, not CuPy's shared pool.
            with cp.cuda.using_allocator(None):
                # The downloaded tile stays alive while NumPy casts it for pwrite.
                tile_bytes = source.dtype.itemsize + (0 if same_dtype else target.itemsize)
                for window in _copy_windows(target.shape, tile_bytes):
                    part = source[window]
                    temporary = np.empty(part.shape, source.dtype)
                    part.get(out=temporary, blocking=True)
                    tile = target[window] if window else target
                    if file is None:
                        np.copyto(tile, temporary, casting=casting)
                    else:
                        position = file[1] + tile.ctypes.data - target.ctypes.data
                        write_at(file[0], temporary.astype(target.dtype, copy=False), position)
                    del temporary
            return
        stream.synchronize()
