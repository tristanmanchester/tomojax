"""Bounded reads of a logical detector stack in acquisition coordinates."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from contextvars import Context
import math
from typing import TYPE_CHECKING

import numpy as np

from tomojax import progress

if TYPE_CHECKING:
    import jax
    from numpy.typing import NDArray

type AxisIndex = int | slice | np.ndarray
type Read = Callable[[np.ndarray, int, int], np.ndarray]
type GatherRows = Callable[[slice, Context | None], None]


def read_batches(
    read: Read, ids: np.ndarray, first: int, stop: int, width: int, batch: int
) -> np.ndarray:
    """Collect just the requested output while bounding the input to each transform."""
    progress.check_canceled()
    if not len(ids) or first == stop:
        return np.empty((len(ids), stop - first, width), np.float32)
    if len(ids) <= batch:
        return read(ids, first, stop)
    result = np.empty((len(ids), stop - first, width), np.float32)
    for start in range(0, len(ids), batch):
        progress.check_canceled()
        part = slice(start, start + batch)
        result[part] = read(ids[part], first, stop)
    return result


def _axis_indices(size: int, index: AxisIndex) -> np.ndarray:
    """Materialize only the requested interval for ordinary batch and row reads."""
    if isinstance(index, slice):
        return np.arange(*index.indices(size), dtype=np.intp)
    return np.asarray(np.arange(size)[index])


class ProjectionSource:
    """A view and row reader over float32 line integrals."""

    dtype = np.dtype(np.float32)
    ndim = 3
    itemsize = dtype.itemsize

    def __init__(
        self, shape: tuple[int, int, int], read: Read, *, batch: int | None = None
    ) -> None:
        self.shape = shape
        self.read = read
        self.checkpoint_input: object | None = None
        self.device_rows: Callable[[int, int], jax.Array] | None = None
        self.row_batch: int | None = None
        self.prefetch: Callable[[int, int], AbstractContextManager[Context | None]] = (
            lambda _lo, _hi: nullcontext()
        )
        self.sampled: Callable[[np.ndarray, np.ndarray, GatherRows], None] = (
            lambda _rows, _views, gather: gather(slice(None), None)
        )
        self.batch = min(shape[0], batch or max(1, (64 << 20) // (4 * shape[1] * shape[2])))

    def __len__(self) -> int:
        return self.shape[0]

    @property
    def size(self) -> int:
        """Number of logical detector samples."""
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        """Bytes needed to hold all corrected samples."""
        return self.size * self.dtype.itemsize

    def rows(self, first: int, stop: int) -> np.ndarray:
        """Read a half-open detector row interval of every view."""
        return self.views(slice(None), first, stop)

    def views(
        self, batch: slice | np.ndarray, first: int = 0, stop: int | None = None
    ) -> np.ndarray:
        """Read the selected views and optional half-open detector row interval."""
        stop = self.shape[1] if stop is None else stop
        if not 0 <= first <= stop <= self.shape[1]:
            raise IndexError("detector rows outside the source")
        return self.read(_axis_indices(len(self), batch), first, stop)

    def batches(
        self, size: int, *, views: slice | None = None
    ) -> Iterator[tuple[int, np.ndarray | jax.Array]]:
        """Yield full panels in groups of min(size, self.batch), with a shorter final group.

        The offset of each group is its first view in the original stack.
        """
        if size < 1:
            raise ValueError("the view batch size must be positive")
        selected = range(len(self))[views or slice(None)]
        if selected.step != 1:
            raise ValueError("view batches require consecutive views")
        if selected:
            yield from self._batches(min(size, self.batch), selected)

    def _batches(self, size: int, selected: range) -> Iterator[tuple[int, np.ndarray | jax.Array]]:
        for start in range(selected.start, selected.stop, size):
            yield start, self.views(slice(start, min(start + size, selected.stop)))

    def held(self, *, device_bytes: int | None = None) -> np.ndarray | jax.Array:
        """Hold once for repeated passes, reserving the consumer's estimated working set."""
        from tomojax.core.host_volume import discard_failed_outputs, mapped, store

        along_rows = self.row_batch is not None
        batch = self.row_batch or self.batch
        axis = int(along_rows)
        size = self.shape[axis]
        starts = range(0, size, batch)
        workspace = 3 * self.nbytes // size * batch

        def pixels(start: int) -> np.ndarray | jax.Array:
            if along_rows:
                stop = min(size, start + batch)
                return (self.device_rows or self.rows)(start, stop)
            return self.views(slice(start, start + batch))

        with (
            progress.task(
                "hold_corrected_projections",
                "hold corrected projections",
                len(starts),
                "held batches",
            ),
            self.prefetch(0, size) if along_rows else nullcontext(),
        ):
            if device_bytes is not None:
                from tomojax.core.devices import block_fits, current_device

                device = current_device()
                stats = device.memory_stats() if device.platform == "gpu" else None
                if (
                    stats
                    and device_bytes + workspace <= stats["bytes_limit"] - stats["bytes_in_use"]
                    and block_fits(self.nbytes, stats)
                ):
                    from tomojax.core.host_transfer import allocate_device, update_device_axis

                    held = allocate_device(self.shape, dtype=self.dtype, device=device)
                    for start in starts:
                        held = update_device_axis(
                            held, pixels(start), start, axis
                        ).block_until_ready()
                        progress.step("held batches")
                    return held
            with discard_failed_outputs() as owned:
                result = owned.stack(self.shape, workspace=workspace)
                for start in starts:
                    progress.check_canceled()
                    part = slice(start, min(size, start + batch))
                    store(
                        result[:, part] if along_rows else result[part], np.asarray(pixels(start))
                    )
                    progress.step("held batches")
                array = mapped(result)
                if isinstance(array, np.memmap):
                    import logging

                    from tomojax.core.host_volume import scratch_directory

                    logging.getLogger(__name__).info(
                        "Corrected projections held in a temporary file in %s",
                        scratch_directory(array),
                    )
                return array

    def transformed(
        self, shape: tuple[int, int, int], read: Read, *, native_rows: int = 1
    ) -> ProjectionSource:
        """Bound each upstream read by native frame bytes before cropping or averaging."""

        def bounded(ids: np.ndarray, first: int, stop: int) -> np.ndarray:
            height = max(1, (stop - first) * native_rows)
            batch = max(1, self.batch * self.shape[1] // height)
            return read_batches(read, ids, first, stop, shape[2], batch)

        result = ProjectionSource(
            shape, bounded if self.row_batch is None else read, batch=self.batch
        )
        if self.row_batch:
            result.row_batch = max(1, self.row_batch // native_rows)
        return result

    def subset(self, indices: np.ndarray | slice, rows: slice, cols: slice) -> ProjectionSource:
        """A logical selection that retains its upstream fits and reads only its window."""
        ids = _axis_indices(len(self), indices)
        window = range(self.shape[1])[rows]
        width = len(range(self.shape[2])[cols])

        def read(selected: np.ndarray, lower: int, upper: int) -> np.ndarray:
            section = window[lower:upper]
            if section.step == 1:
                return self.read(ids[selected], section.start, section.stop)[:, :, cols]
            return self._row_window(ids[selected], section, cols)

        result = self.transformed((len(ids), len(window), width), read)
        result.checkpoint_input = ("subset", self, ids, rows, cols)
        result.sampled = lambda rs, vs, gather: self.sampled(
            window.start + rs * window.step, np.unique(ids[vs]), gather
        )
        if window.step == 1 and len(ids) == len(self) and np.array_equal(ids, np.arange(len(self))):
            result.prefetch = lambda lo, hi: self.prefetch(window.start + lo, window.start + hi)
            if device_rows := self.device_rows:
                result.device_rows = lambda lo, hi: device_rows(
                    window.start + lo, window.start + hi
                )[:, :, cols]
                # A cropped panel can read complete detector rows directly onto the device.
                # Keep the native batch's pixel budget when changing the direction of the read.
                if len(window) < self.shape[1] and result.row_batch is None:
                    depth = self.batch * self.shape[1] // len(self)
                    result.row_batch = min(len(window), depth) or None
        return result

    def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
        raise TypeError("corrected projections are read on demand; call scan.held() for an array")

    def _row_window(self, views: AxisIndex, rows: range, cols: AxisIndex) -> np.ndarray:
        ids = _axis_indices(len(self), views)
        flat = ids.ravel()
        if not rows:
            block = np.empty((len(flat), 0, self.shape[2]), self.dtype)
        elif abs(rows.step) == 1:
            lo, hi = min(rows[0], rows[-1]), max(rows[0], rows[-1]) + 1
            block = self.read(flat, lo, hi)[:, :: rows.step]
        else:
            block = np.concatenate([self.read(flat, row, row + 1) for row in rows], axis=1)
        if isinstance(cols, slice):
            return block.reshape((*ids.shape, len(rows), self.shape[2]))[..., cols]
        # Keep the original kind of view index. NumPy pairs array indices across
        # the intervening row slice, and a scalar view removes the view axis.
        local: AxisIndex = slice(None)
        if not isinstance(views, slice):
            local = np.arange(ids.size).reshape(ids.shape) if ids.ndim else 0
        return block[local, :, cols]

    def __getitem__(self, key: AxisIndex | tuple[AxisIndex, ...]) -> np.ndarray:
        """Read a batch, row window or broadcast view/row sample without coercing the stack."""
        parts = key if isinstance(key, tuple) else (key,)
        if len(parts) > self.ndim:
            raise IndexError("too many indices for a 3-dimensional projection source")
        views, rows, cols = parts + (slice(None),) * (self.ndim - len(parts))
        if isinstance(rows, slice):
            return self._row_window(views, range(self.shape[1])[rows], cols)

        # Advanced indices occur in focus/turn estimators, Fourier interpolation and
        # joint noise samples. Group by native row to avoid reading the gaps between them.
        vi: NDArray[np.int64] = _axis_indices(len(self), views)
        ri: NDArray[np.int64] = _axis_indices(self.shape[1], rows)
        if isinstance(views, slice):
            vi = vi.reshape(
                (-1,) + (1,) * max(ri.ndim, 0 if isinstance(cols, slice) else np.ndim(cols))
            )
        vi, ri = np.broadcast_arrays(vi, ri)
        if isinstance(cols, slice):
            return self._sample_rows(vi, ri, cols)
        vi, ri, ci = np.broadcast_arrays(vi, ri, np.arange(self.shape[2])[cols])
        samples = np.empty(vi.size, self.dtype)
        for row in np.unique(ri).astype(np.int64):
            at = np.flatnonzero(ri.ravel() == row)
            ids, inverse = np.unique(vi.ravel()[at], return_inverse=True)
            data = self.read(ids, int(row), int(row) + 1)
            samples[at] = data[inverse, 0, ci.ravel()[at]]
        return samples.reshape(vi.shape)

    def _sample_rows(self, vi: NDArray[np.int64], ri: NDArray[np.int64], cols: slice) -> np.ndarray:
        width = len(range(self.shape[2])[cols])
        samples = np.empty((vi.size, width), self.dtype)

        def gather(row: int) -> None:
            at = np.flatnonzero(ri.ravel() == row)
            samples[at] = self.read(vi.ravel()[at], row, row + 1)[:, 0, cols]

        unique = np.unique(ri).astype(np.int64)
        rows = memoryview(unique).tolist()

        def gather_group(part: slice, binding: Context | None) -> None:
            indices = range(len(rows))[part]
            if self.row_batch and len(unique) > 1:
                import jax

                from tomojax.core.devices import local_devices, shared_devices

                devices = shared_devices() or local_devices()
                if len(devices) > 1 and devices[0].platform == "gpu":
                    context = binding or Context()

                    def gather_on(index: int) -> None:
                        with jax.default_device(devices[index % len(devices)]):
                            gather(rows[index])

                    with ThreadPoolExecutor(len(devices)) as pool:
                        for _ in pool.map(lambda i: context.copy().run(gather_on, i), indices):
                            progress.check_canceled()
                    return
            for index in indices:
                gather(rows[index])

        if len(rows) > 1:
            self.sampled(unique, np.unique(vi), gather_group)
        else:
            gather_group(slice(None), None)
        return samples.reshape((*vi.shape, width))


def device_source(projections: jax.Array) -> ProjectionSource:
    """A device stack whose detector rows stay on the device for device readers.

    A reader's rows come to the device current where it reads them; host reads
    fetch only the requested views and rows.
    """
    import jax

    from tomojax.core.devices import current_device

    def read(ids: np.ndarray, first: int, stop: int) -> np.ndarray:
        return np.asarray(projections[ids, first:stop], np.float32)

    views, rows, cols = projections.shape
    source = ProjectionSource((views, rows, cols), read)
    source.device_rows = lambda first, stop: jax.device_put(
        projections[:, first:stop].astype(np.float32), current_device()
    )
    return source


def joined(stacks: tuple[ProjectionSource | np.ndarray | jax.Array, ...]) -> ProjectionSource:
    """Read concatenated projection stacks in their input order, including across boundaries."""
    offsets = np.cumsum([0, *(len(stack) for stack in stacks)])
    _, nv, nu = stacks[0].shape

    def read(ids: np.ndarray, first: int, stop: int) -> np.ndarray:
        values = np.empty((len(ids), stop - first, nu), np.float32)
        for i, stack in enumerate(stacks):
            at = (ids >= offsets[i]) & (ids < offsets[i + 1])
            if at.any():
                values[at] = np.asarray(stack[ids[at] - offsets[i], first:stop])
        return values

    source = ProjectionSource((int(offsets[-1]), nv, nu), read)
    source.checkpoint_input = ("combine", stacks)
    return source
