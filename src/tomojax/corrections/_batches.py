"""Calling-thread progress for groups of corrections and bounded frame reads."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
import math
from typing import TYPE_CHECKING, Protocol, TypeGuard

import numpy as np

from tomojax import progress
from tomojax.core.devices import announce
from tomojax.core.host_volume import HostStack, store

from ._steps import step_name

# Raw views read per request: enough frames for a positional reader to keep its 32
# reads in flight. With 22 frames of 11 MB a request, the next request waited on
# the slowest read and a parallel file system delivered half its read rate.
_READ_BYTES = 2**30
# Host-memory work (copies, calibration sums) runs in bands on this many threads,
# with copies of at least _COPY_BYTES a band.
HOST_THREADS = 8
_COPY_BYTES = 4 * 2**20

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence
    from types import TracebackType

    import jax
    from numpy.typing import ArrayLike

    from tomojax._data import FrameStack
    from tomojax._typed_arrays import Device
    from tomojax.wire.progress import CorrectionName

    from ._fields import CalibrationFrames
    from ._steps import Step


class _Shaped(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...
    def __getitem__(self, key: slice, /) -> ArrayLike: ...


def _shaped(value: object) -> TypeGuard[_Shaped]:
    # hasattr, unlike a runtime Protocol check, sees attributes a proxy delegates.
    return hasattr(value, "shape")


class HostCopies(AbstractContextManager["HostCopies"]):
    """Copy device batches into host targets in bands on several threads.

    Filling a new host stack is bound by first-touch page faults, which one core
    takes in turn. Bands are of whole views where there are enough views, so
    that each band of a stack in a file is one write. The download itself runs
    on the calling thread without holding Python's interpreter lock, so callers
    copy from several threads; an asynchronous start held the lock for the whole
    transfer and stalled every other reader and writer.
    """

    def __init__(self) -> None:
        self.pool = ThreadPoolExecutor(HOST_THREADS, thread_name_prefix="tomojax-copy")

    def into(self, target: HostStack, batch: jax.Array) -> None:
        """Copy ``batch`` into ``target``, a host array of its shape."""
        host: np.ndarray = np.asarray(batch)
        parts = min(HOST_THREADS, host.nbytes // _COPY_BYTES)
        axis = int(len(target) < min(parts, len(target[0])))

        def copy(band: slice) -> None:
            key = (slice(None),) * axis + (band,)
            store(target[key], host[key])

        for done in [self.pool.submit(copy, b) for b in bands(target.shape[axis], parts)]:
            done.result()

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.pool.shutdown()


def bands(extent: int, parts: int) -> list[slice[int, int, None]]:
    """Up to ``parts`` nonempty, nearly equal slices that together cover ``range(extent)``."""
    parts = max(1, min(parts, extent))
    return [slice(extent * i // parts, extent * (i + 1) // parts) for i in range(parts)]


@contextmanager
def correction_group(
    name: CorrectionName,
    parts: Sequence[str | Step],
    batches: range,
    unit: str,
    devices: Sequence[Device] | None = None,
) -> Generator[None]:
    """Count one write or statistic per batch in a fused correction group on ``devices``.

    ``devices`` defaults to the current device.
    """
    label = ", ".join(p if isinstance(p, str) else step_name(p) for p in parts)
    with progress.task(name, label, len(batches), unit):
        announce(devices)
        yield


def views_per_read(frames: CalibrationFrames, batch: int = 1) -> int:
    """Whole views in a positional read block, rounded to a multiple of the batch."""
    if not hasattr(frames, "dtype"):
        return batch  # a custom reader can report only its shape
    view_bytes = math.prod(frames.shape[1:]) * np.dtype(frames.dtype).itemsize
    return max(1, _READ_BYTES // max(1, view_bytes * batch)) * batch


def view_workspace_bytes(counts: CalibrationFrames, batch: int, steps: Sequence[Step]) -> int:
    """Budget the current and prefetched raw blocks and two in-flight corrected batches."""
    views, rows, cols = counts.shape
    raw_bytes = rows * cols * np.dtype(counts.dtype).itemsize
    raw_views = min(views, 2 * views_per_read(counts, batch))
    work = max((step.workspace_pixels(rows, cols) for step in steps), default=0)
    return raw_views * raw_bytes + 4 * min(views, 2 * batch) * (rows * cols + work)


def view_batches(
    counts: CalibrationFrames, views: int, batch: int, indices: np.ndarray | range | None = None
) -> Generator[tuple[int, int, np.ndarray]]:
    """``(start, stop, frames)`` for each batch of views, the next read while one is used.

    Views are read in blocks of whole batches of at least ``_READ_BYTES``, so a
    source that reads many frames at once (positional HDF5 reads) has them to read.
    With ``indices``, batch ``start:stop`` holds frames ``indices[start:stop]``.
    """
    block = views_per_read(counts, batch)
    starts = list(range(0, views, block))

    def read(start: int) -> np.ndarray:
        which = slice(start, min(start + block, views))
        selection = which if indices is None else indices[which]
        if isinstance(selection, range):
            selection = slice(selection.start, selection.stop, selection.step)
        frames = np.asarray(counts[selection])
        # Device arrays use native byte order; leave ordinary batches as views.
        return frames.astype(frames.dtype.newbyteorder("="), copy=False)

    with ThreadPoolExecutor(max_workers=1) as reader:
        pending = reader.submit(read, starts[0]) if starts else None
        for k, start in enumerate(starts):
            progress.check_canceled()
            assert pending is not None
            frames = pending.result()
            if k + 1 < len(starts):
                pending = reader.submit(read, starts[k + 1])
            for first in range(0, len(frames), batch):
                yield (
                    start + first,
                    start + min(first + batch, len(frames)),
                    frames[first : first + batch],
                )


def copy_projections(
    projections: ArrayLike | FrameStack | jax.Array, steps: Sequence[Step]
) -> HostStack:
    """Own the line-integral input before applying ``steps`` in place.

    A stack larger than the host's memory is copied into a temporary file that
    is filled and read by position; :func:`tomojax.core.host_volume.mapped`
    returns it as an array.
    """
    from tomojax.core.host_volume import host_array, release_planes

    del steps  # every step corrects the copy in place
    if not _shaped(projections):
        return np.array(projections, np.float32, copy=True)
    out = host_array(tuple(projections.shape), mapped=False)
    depth = max(1, (32 << 20) // (4 * math.prod(out.shape[1:])))
    for first in range(0, out.shape[0], depth):
        progress.check_canceled()
        store(
            out[first : first + depth], np.asarray(projections[first : first + depth], np.float32)
        )
        if isinstance(projections, np.ndarray):  # a mapped input need not stay resident
            release_planes(projections, first, first + depth)
    return out
