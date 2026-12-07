"""Synchronous copies between host storage and one explicitly selected device."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import cache, partial
from itertools import product
import math
from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import cupy as cp

    from tomojax._typed_arrays import Device
    from tomojax.core.host_volume import HostStack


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


def _upload_rows(
    source: np.ndarray, layout: tuple[int, int, int], destination: int, stream: cp.cuda.Stream
) -> None:
    """Gather strided host rows while the previous contiguous tile crosses the device link."""
    import cupy as cp

    width, pitch, rows = layout
    tile_bytes = 16 << 20
    rows_per_tile, columns = tile_bytes // width, width // source.itemsize
    buffers: list[np.ndarray] = []
    if rows_per_tile >= 4 and source.nbytes > tile_bytes:
        try:
            buffers = [
                np.ndarray(
                    (rows_per_tile, columns),
                    source.dtype,
                    buffer=cp.cuda.alloc_pinned_memory(tile_bytes),
                )
                for _ in range(2)
            ]
        except cp.cuda.runtime.CUDARuntimeError as error:
            if error.status != 2:  # cudaErrorMemoryAllocation: pageable rows can still be uploaded.
                raise
    if not buffers:
        cp.cuda.runtime.memcpy2DAsync(
            destination, width, source.ctypes.data, pitch, width, rows,
            cp.cuda.runtime.memcpyHostToDevice, stream.ptr,
        )  # fmt: skip
        stream.synchronize()
        return

    source_rows = source.reshape(rows, columns)
    with ThreadPoolExecutor(4, thread_name_prefix="tomojax-pack") as packers:
        try:
            for index, first in enumerate(range(0, rows, rows_per_tile)):
                count = min(rows_per_tile, rows - first)
                packed = buffers[index % 2][:count]
                band = source_rows[first : first + count]
                _ = list(packers.map(np.copyto, np.array_split(packed, 4), np.array_split(band, 4)))
                # Finish the previous tile before its buffer is reused on the next iteration.
                stream.synchronize()
                cp.cuda.runtime.memcpyAsync(
                    destination + first * width, packed.ctypes.data, packed.nbytes,
                    cp.cuda.runtime.memcpyHostToDevice, stream.ptr,
                )  # fmt: skip
        finally:
            stream.synchronize()


def upload_host(array: np.ndarray, device: Device) -> jax.Array:
    """Upload without array-sized pinned staging; never donate the caller's input.

    Large pitched windows use two pinned tiles of at most 16 MiB each.
    Smaller row windows copy directly. Other strided inputs are packed once.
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
            stream.synchronize()
        else:
            assert layout is not None
            _upload_rows(source, layout, target.data.ptr, stream)
        return result


@cache
def _transfer_stream(device: int) -> cp.cuda.Stream:
    import cupy as cp

    with cp.cuda.Device(device):
        return cp.cuda.Stream(non_blocking=True)


def upload_beside(array: np.ndarray, device: Device) -> jax.Array:
    """Upload while ``device`` computes; storage comes from CuPy's pool, shared with JAX.

    JAX starts a host transfer, and :func:`upload_host` its allocation, only once
    the device's queued computations finish, so a batch prefetched for the next
    kernel would wait for the current one. This copy runs on a stream of its own,
    through pinned tiles, and is complete on return. The caller may immediately
    reuse host storage.
    """
    if device.platform != "gpu":
        return upload_host(array, device)
    import cupy as cp

    source = np.ascontiguousarray(array, dtype=jax.dtypes.canonicalize_dtype(array.dtype))
    row = source.itemsize * (source.shape[-1] if source.ndim else 1)
    with cp.cuda.Device(device.local_hardware_id):
        stream = _transfer_stream(device.local_hardware_id)
        with stream:
            target = cp.empty(source.shape, source.dtype)
            if source.size:
                _upload_rows(source, (row, row, source.nbytes // row), target.data.ptr, stream)
            return jax.dlpack.from_dlpack(target)


def copy_to_host(
    array: jax.Array,
    target: HostStack,
    *,
    casting: Literal["no", "equiv", "safe", "same_kind", "unsafe"] = "no",
) -> None:
    """Copy into host storage, writing contiguous file-backed slabs in bounded tiles.

    The copy is complete on return. Neither the source device array nor storage
    outside the destination view is modified. Other layouts and dtype conversions
    use at most 64 MiB of host and device scratch. ``casting`` follows NumPy's
    copy rules; by default the source and destination dtypes must match.
    """
    from tomojax.core.host_volume import WorkArray, contiguous_output, write_at

    device = next(iter(array.devices()))
    if isinstance(target, np.ndarray) and not target.flags.writeable:
        raise ValueError("destination is read-only")
    if not np.can_cast(array.dtype, target.dtype, casting=casting):
        raise TypeError(f"Cannot cast {array.dtype} to {target.dtype} with casting={casting!r}")
    if isinstance(target, WorkArray):
        if not target.layout.flags.c_contiguous:
            raise ValueError("device output needs a contiguous file window")
        file = target.file.descriptor, target.offset
    else:
        file = contiguous_output(target)
    if device.platform != "gpu":
        values = np.asarray(array)
        if file is None:
            assert isinstance(target, np.ndarray)
            np.copyto(target, values, casting=casting)
        else:
            values = np.broadcast_to(values, target.shape)
            descriptor, position = file
            for window in _copy_windows(target.shape, target.dtype.itemsize):
                tile = np.ascontiguousarray(values[window], dtype=target.dtype)
                write_at(descriptor, tile, position)
                position += tile.nbytes
        return
    _download(array, target, file, device, casting)


def _download(
    array: jax.Array,
    target: HostStack,
    file: tuple[int, int] | None,
    device: Device,
    casting: Literal["no", "equiv", "safe", "same_kind", "unsafe"],
) -> None:
    """Download to a host buffer or a file, packing or converting at most one tile at a time."""
    import cupy as cp

    from tomojax.core.host_volume import write_at

    with cp.cuda.Device(device.local_hardware_id):
        source = cp.broadcast_to(cp.from_dlpack(array), target.shape)
        if (
            isinstance(target, np.ndarray)
            and file is None
            and target.dtype == source.dtype
            and _direct_download(source, target)
        ):
            return
        with cp.cuda.using_allocator(None):
            # get() may pack strided device data. Release its scratch after each tile.
            tile_bytes = source.dtype.itemsize + (
                0 if source.dtype == target.dtype else target.dtype.itemsize
            )
            position = file[1] if file is not None else 0
            for window in _copy_windows(target.shape, tile_bytes):
                part = source[window]
                temporary = np.empty(part.shape, source.dtype)
                part.get(out=temporary, blocking=True)
                if file is None:
                    assert isinstance(target, np.ndarray)
                    np.copyto(target[window] if window else target, temporary, casting=casting)
                else:
                    tile = temporary.astype(target.dtype, copy=False)
                    write_at(file[0], tile, position)
                    position += tile.nbytes
                    del tile
                del temporary


def _direct_download(source: cp.ndarray, target: np.ndarray) -> bool:
    """Copy matching layouts in place, including a contiguous source and pitched host rows."""
    import cupy as cp

    stream = cp.cuda.get_current_stream()
    if (source.flags.c_contiguous and target.flags.c_contiguous) or (
        source.flags.f_contiguous and target.flags.f_contiguous
    ):
        cp.cuda.runtime.memcpyAsync(
            target.ctypes.data, source.data.ptr, target.nbytes,
            cp.cuda.runtime.memcpyDeviceToHost, stream.ptr,
        )  # fmt: skip
    elif source.flags.c_contiguous and (layout := _pitched_rows(target)) is not None:
        width, pitch, rows = layout
        cp.cuda.runtime.memcpy2DAsync(
            target.ctypes.data, pitch, source.data.ptr, width, width, rows,
            cp.cuda.runtime.memcpyDeviceToHost, stream.ptr,
        )  # fmt: skip
    else:
        return False
    stream.synchronize()
    return True
