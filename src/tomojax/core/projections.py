"""Bounded reads of a logical detector stack in acquisition coordinates."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import math
from typing import TYPE_CHECKING

import numpy as np

from tomojax import progress

if TYPE_CHECKING:
    import jax
    from numpy.typing import NDArray

type AxisIndex = int | slice | np.ndarray
type Read = Callable[[np.ndarray, int, int], np.ndarray]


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
        return self.read(np.arange(len(self))[batch], first, stop)

    def batches(self, size: int) -> Iterator[tuple[int, np.ndarray | jax.Array]]:
        """Yield consecutive whole-view blocks, at most `size` views at a time."""
        if size < 1:
            raise ValueError("the view batch size must be positive")
        if len(self):
            yield from self._batches(min(size, self.batch))

    def _batches(self, size: int) -> Iterator[tuple[int, np.ndarray | jax.Array]]:
        for start in range(0, len(self), size):
            yield start, self.views(slice(start, start + size))

    def held(self, *, device_bytes: int | None = None) -> np.ndarray | jax.Array:
        """Hold once for repeated passes, reserving the consumer's estimated working set."""
        from tomojax.core.host_volume import discard_failed_outputs, mapped, store

        starts = range(0, len(self), self.batch)
        workspace = 3 * self.batch * self.shape[1] * self.shape[2] * self.itemsize
        with progress.task("correction", "hold corrected projections", len(starts), "held batches"):
            if device_bytes is not None:
                from tomojax.core.devices import block_fits, current_device

                device = current_device()
                stats = device.memory_stats() if device.platform == "gpu" else None
                if (
                    stats
                    and device_bytes + workspace <= stats["bytes_limit"] - stats["bytes_in_use"]
                    and block_fits(self.nbytes, stats)
                ):
                    from tomojax.core.host_transfer import allocate_device, update_device_views

                    held = allocate_device(self.shape, dtype=self.dtype, device=device)
                    for start in starts:
                        pixels = self.views(slice(start, start + self.batch))
                        held = update_device_views(held, pixels, start).block_until_ready()
                        progress.step("held batches")
                    return held
            with discard_failed_outputs() as owned:
                result = owned.stack(self.shape, workspace=workspace)
                for start in starts:
                    progress.check_canceled()
                    part = slice(start, min(len(self), start + self.batch))
                    store(result[part], self.views(part))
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

        return ProjectionSource(shape, bounded, batch=self.batch)

    def subset(self, indices: np.ndarray | slice, rows: slice, cols: slice) -> ProjectionSource:
        """A logical selection that retains its upstream fits and reads only its window."""
        ids = np.arange(len(self))[indices]
        window = range(self.shape[1])[rows]
        width = len(range(self.shape[2])[cols])

        def read(selected: np.ndarray, lower: int, upper: int) -> np.ndarray:
            section = window[lower:upper]
            if section.step == 1:
                return self.read(ids[selected], section.start, section.stop)[:, :, cols]
            return self[ids[selected], slice(section.start, section.stop, section.step), cols]

        return self.transformed((len(ids), len(window), width), read)

    def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
        raise TypeError("corrected projections are read on demand; call scan.held() for an array")

    def __getitem__(self, key: AxisIndex | tuple[AxisIndex, ...]) -> np.ndarray:
        """Read a batch, row window or broadcast view/row sample without coercing the stack."""
        parts = key if isinstance(key, tuple) else (key,)
        views, rows, cols = (*parts, slice(None), slice(None))[:3]
        if isinstance(rows, slice):
            indices = np.arange(len(self))[views]
            interval = range(self.shape[1])[rows]
            if abs(interval.step) != 1 and len(interval):
                return np.stack([self[views, row, :] for row in interval], axis=-2)[..., cols]
            if not len(interval):
                data = np.empty((*np.shape(indices), 0, self.shape[2]), self.dtype)
            else:
                lo, hi = min(interval[0], interval[-1]), max(interval[0], interval[-1]) + 1
                block = self.read(np.asarray(indices).ravel(), lo, hi)
                data = block.reshape((*np.shape(indices), hi - lo, self.shape[2]))
                if interval.step != 1:
                    data = data[..., np.asarray(interval) - lo, :]
            return data[..., cols]

        # Advanced indices occur in focus/turn estimators, Fourier interpolation and
        # joint noise samples. Group by native row to avoid reading the gaps between them.
        vi: NDArray[np.int64] = np.asarray(np.arange(len(self))[views], dtype=np.int64)
        ri: NDArray[np.int64] = np.asarray(np.arange(self.shape[1])[rows], dtype=np.int64)
        if isinstance(views, slice):
            vi = vi.reshape(
                (-1,) + (1,) * max(ri.ndim, 0 if isinstance(cols, slice) else np.ndim(cols))
            )
        vi, ri = np.broadcast_arrays(vi, ri)
        if isinstance(cols, slice):
            width = len(range(self.shape[2])[cols])
            samples = np.empty((vi.size, width), self.dtype)
            for row in np.unique(ri).astype(np.int64):
                at = np.flatnonzero(ri.ravel() == row)
                samples[at] = self.read(vi.ravel()[at], int(row), int(row) + 1)[:, 0, cols]
            return samples.reshape((*vi.shape, width))
        vi, ri, ci = np.broadcast_arrays(vi, ri, np.arange(self.shape[2])[cols])
        samples = np.empty(vi.size, self.dtype)
        for row in np.unique(ri).astype(np.int64):
            at = np.flatnonzero(ri.ravel() == row)
            ids, inverse = np.unique(vi.ravel()[at], return_inverse=True)
            data = self.read(ids, int(row), int(row) + 1)
            samples[at] = data[inverse, 0, ci.ravel()[at]]
        return samples.reshape(vi.shape)
