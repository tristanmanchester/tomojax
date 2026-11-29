"""Every view of a band of detector rows, corrected in device slabs on all of the run's devices.

A step that needs every view of a row at once (``Rings``) works on row slabs, but
a stack is stored view by view: a slab of rows is one short run in each view.
Blocks of rows are read with a megabyte or more per view, one read at a time
while the previous block is corrected; each block is cut into slabs a device holds
comfortably, and the slabs run on every device of the run, two at a time on each
so that one transfers while the other computes.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import count
import threading
from typing import TYPE_CHECKING

import jax
import numpy as np

from tomojax import progress
from tomojax.core.devices import announce, local_devices, pool_stats, shared_devices
from tomojax.core.host_volume import host_available_memory_bytes

from ._batches import HOST_THREADS, HostCopies, bands
from ._steps import step_name

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from tomojax._typed_arrays import Device

    from ._steps import Step

# Each view's rows of a block are one read. File systems serve reads of a megabyte two
# to five times faster than the 130 KiB reads of 1 GiB blocks of an 8,000-view scan
# 2,560 pixels wide; a parallel file system shows the most difference.
RUN_BYTES = 1 << 20
BLOCK_BYTES = 1 << 30
# Float32 bytes of one device slab, at most a sixteenth of the device's pool: two
# slabs are in flight on each device, each with a few slab-sized intermediates.
SLAB_BYTES = 1 << 30


def block_rows(shape: tuple[int, int, int], itemsize: int) -> int:
    """Rows per block: a megabyte per view, at least 1 GiB, within the host's room.

    The block being corrected, the next one and the one being read take up to an
    eighth of available host memory, or 1 GiB each on smaller hosts.
    """
    views, rows, cols = shape
    row = views * cols * itemsize
    size = max(BLOCK_BYTES, views * RUN_BYTES)
    room = host_available_memory_bytes()
    if room is not None:
        size = min(size, max(BLOCK_BYTES, room // 24))
    return max(1, min(rows, size // row))


def run_devices() -> tuple[Device, ...]:
    """The devices a run shares (:func:`tomojax.core.devices.sharing`), else its local devices."""
    return shared_devices() or local_devices()


def slab_rows(views: int, rows: int, cols: int, factor: int) -> int:
    """Rows per device slab, a multiple of ``factor``: :data:`SLAB_BYTES` within the pool."""
    budget = SLAB_BYTES
    stats = pool_stats()
    if stats and "bytes_limit" in stats:
        budget = min(budget, stats["bytes_limit"] // 16)
    slab = min(rows, budget // (4 * views * cols)) // factor * factor
    return max(factor, slab)


def host_rows(stack: np.ndarray, first: int, stop: int) -> np.ndarray:
    """Rows ``first:stop`` of every view of ``stack``, copied in bands on several threads.

    A stack mapped from a file is paged in by every thread at once.
    """
    views = stack.shape[0]
    block = np.empty((views, stop - first, *stack.shape[2:]), stack.dtype)
    parts = bands(views, min(HOST_THREADS, max(1, block.nbytes >> 22)))
    with ThreadPoolExecutor(len(parts), thread_name_prefix="tomojax-rows-read") as pool:
        for done in [
            pool.submit(np.copyto, block[part], stack[part, first:stop]) for part in parts
        ]:
            done.result()
    return block


def correct_row_slabs(
    out: np.ndarray,
    source: tuple[int, int, int, int],
    read: Callable[[int, int], np.ndarray],
    run: Callable[[int, int, np.ndarray], tuple[jax.Array, ...]],
    *,
    parts: Sequence[str | Step],
    factor: int = 1,
    found: int = 0,
    progressed: Callable[[int], None] | None = None,
) -> np.ndarray:
    """Correct a stack slab by slab on the run's devices into ``out``; sum what the slabs found.

    ``source`` is the views, rows and columns that ``read`` returns and their
    itemsize; rows up to the last multiple of ``factor`` are corrected.
    ``read(first, stop)`` returns rows ``first:stop`` of every view as a host
    array; it is called on one thread, one block at a time. ``run(first, stop,
    raw)`` corrects that slab on the calling thread's default device and returns
    the corrected slab, binned by ``factor``, followed by ``found`` device scalars
    to sum. ``progressed(stop)`` is called on the caller once rows up to ``stop``
    have been read. ``parts`` name the corrections for progress.
    """
    views, rows, cols, itemsize = source
    rows -= rows % factor
    slab = slab_rows(views, rows, cols, factor)
    block = max(slab, block_rows((views, rows, cols), itemsize) // slab * slab)
    devices = run_devices()
    workers = 2 * len(devices)
    starts = range(0, rows, slab)
    tally = np.zeros(found, np.int64)
    place = threading.local()
    order = count()

    def bind() -> None:
        place.device = devices[next(order) % len(devices)]

    def work(first: int, stop: int, raw: np.ndarray) -> list[int]:
        # JAX's placement context is thread-local; each worker keeps to its device.
        with jax.default_device(place.device):
            done = run(first, stop, raw)
        copies.start(done[0])
        sums = [int(value) for value in done[1:]]
        copies.into(out[:, first // factor : stop // factor], done[0])
        return sums

    def collect(done: Future[list[int]]) -> None:
        tally[:] += np.asarray(done.result(), np.int64)
        progress.check_canceled()
        progress.step("row batches")

    label = ", ".join(p if isinstance(p, str) else step_name(p) for p in parts)
    with (
        progress.task("correction", label, len(starts), "row batches"),
        HostCopies() as copies,
        ThreadPoolExecutor(1, thread_name_prefix="tomojax-rows-read") as reader,
        ThreadPoolExecutor(workers, initializer=bind, thread_name_prefix="tomojax-rows") as pool,
    ):
        announce(devices)
        pending: deque[Future[list[int]]] = deque()
        try:
            ahead = reader.submit(read, 0, min(block, rows))
            for first in range(0, rows, block):
                stop = min(first + block, rows)
                raw = ahead.result()
                if stop < rows:  # the next block is read while this one is corrected
                    ahead = reader.submit(read, stop, min(stop + block, rows))
                if progressed is not None:
                    progressed(stop)
                for at in range(first, stop, slab):
                    progress.check_canceled()
                    end = min(at + slab, stop)
                    pending.append(pool.submit(work, at, end, raw[:, at - first : end - first]))
                    if len(pending) >= workers:
                        collect(pending.popleft())
                del raw
            while pending:
                collect(pending.popleft())
        finally:
            for waiting in pending:
                waiting.cancel()
            ahead.cancel()
    return tally
