"""Correction batches spread over the run's devices, and whole-row fits on slabs of rows.

:func:`spread` runs batches on every GPU of the run, four at a time on each so
that transfers and file writes overlap the computation. A step that needs every view of a
row at once (``Rings``) is fitted on slabs of rows, but a stack is stored view
by view: a slab of rows is one short run in each view. :func:`fit_row_slabs`
reads blocks of rows a megabyte or more of each view at a time, one block
ahead, and cuts them into slabs a device holds comfortably;
:func:`correct_host_views` then corrects a host stack whole views at a time.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, nullcontext
from itertools import count
import threading
from typing import TYPE_CHECKING

import jax
import numpy as np

from tomojax import progress
from tomojax.core.devices import local_devices, pool_stats, shared_devices
from tomojax.core.host_volume import fetch, host_available_memory_bytes

if TYPE_CHECKING:
    from tomojax.core.host_volume import HostStack

from ._batches import HOST_THREADS, HostCopies, bands, correction_group

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Sequence

    from tomojax._typed_arrays import Device

    from ._steps import Fit, Step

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
    """The devices a run shares (:func:`tomojax.core.devices.sharing`), else its local devices.

    CPU devices share the host's cores, and XLA runs each CPU program on all of
    them: one is used.
    """
    devices = shared_devices() or local_devices()
    return devices[:1] if devices[0].platform == "cpu" else devices


def slab_rows(views: int, rows: int, cols: int, factor: int) -> int:
    """Rows per device slab, a multiple of ``factor``: :data:`SLAB_BYTES` within the pool."""
    budget = SLAB_BYTES
    stats = pool_stats()
    if stats and "bytes_limit" in stats:
        budget = min(budget, stats["bytes_limit"] // 16)
    slab = min(rows, budget // (4 * views * cols)) // factor * factor
    return max(factor, slab)


def host_rows(stack: HostStack, first: int, stop: int) -> np.ndarray:
    """Rows ``first:stop`` of every view of ``stack``, copied in bands on several threads."""
    views = stack.shape[0]
    block = np.empty((views, stop - first, *stack.shape[2:]), stack.dtype)
    parts = bands(views, min(HOST_THREADS, max(1, block.nbytes >> 22)))
    with ThreadPoolExecutor(len(parts), thread_name_prefix="tomojax-rows-read") as pool:
        for done in [pool.submit(fetch, stack[part, first:stop], block[part]) for part in parts]:
            _ = done.result()
    return block


def read_ahead(
    read: Callable[[int, int], np.ndarray], extent: int, block: int
) -> Generator[tuple[int, int, np.ndarray]]:
    """``(first, stop, read(first, stop))`` for blocks covering ``range(extent)``, one read ahead.

    Reads run one at a time on a thread of their own while the caller uses the last block.
    """
    with ThreadPoolExecutor(1, thread_name_prefix="tomojax-read") as reader:
        ahead = reader.submit(read, 0, min(block, extent))
        try:
            for first in range(0, extent, block):
                stop = min(first + block, extent)
                done = ahead.result()
                if stop < extent:
                    ahead = reader.submit(read, stop, min(stop + block, extent))
                yield first, stop, done
                del done
        finally:
            _ = ahead.cancel()


def correct_host_views(
    stack: HostStack,
    target: HostStack,
    batch: int,
    run: Callable[[np.ndarray], tuple[jax.Array, ...]],
    *,
    parts: Sequence[str | Step],
    found: int = 0,
) -> np.ndarray:
    """Correct a host ``stack`` a batch of views at a time on the run's devices into ``target``.

    ``target`` may be ``stack`` itself. ``run(batch)`` corrects a host batch on the
    calling thread's default device and returns the result followed by ``found``
    device scalars, whose sums are returned.
    """
    views = stack.shape[0]
    # Read in blocks of whole batches of at least 256 MiB, one block ahead.
    per_view = max(1, stack[0].nbytes)
    block = max(1, (256 << 20) // (per_view * batch)) * batch

    def read(first: int, stop: int) -> np.ndarray:
        return fetch(stack[first:stop], np.empty((stop - first, *stack.shape[1:]), stack.dtype))

    def batches() -> Generator[tuple[int, int, np.ndarray]]:
        with closing(read_ahead(read, views, block)) as blocks:
            for first, stop, values in blocks:
                for at in range(first, stop, batch):
                    yield at, min(at + batch, stop), values[at - first : at - first + batch]

    def work(first: int, stop: int, values: np.ndarray) -> list[int]:
        done = run(values)
        sums = [int(value) for value in done[1:]]
        copies.into(target[first:stop], done[0])
        return sums

    with (
        correction_group(parts, range(0, views, batch), "view batches", run_devices()),
        HostCopies() as copies,
        closing(batches()) as each,
    ):
        return spread(each, work, found=found, unit="view batches", preparing="correct view batch")


def spread(
    batches: Iterable[tuple[int, int, np.ndarray]],
    work: Callable[[int, int, np.ndarray], Sequence[int]],
    *,
    found: int,
    unit: str,
    preparing: str,
) -> np.ndarray:
    """Run ``work`` on each batch on the run's devices, four at a time on a GPU; sum its counts.

    ``batches`` is consumed on the caller and ``work(first, stop, batch)`` runs on
    a worker thread whose default device is one of :func:`run_devices`, returning
    ``found`` counts. The caller counts each finished batch as a ``unit`` of the
    active progress task, in order; the wait for the first, which compiles, is
    reported as ``preparing``.
    """
    devices = run_devices()
    # Four batches on each accelerator: a batch's upload, download and file write
    # take longer than its computation, so several overlap on each device.
    # On the CPU, one at a time: an FFT in XLA's CPU runtime waits for parallel
    # work from the thread pool that runs the programs, so as many concurrent FFT
    # programs as the pool has threads (Paganin batches) wait on each other forever.
    workers = 1 if devices[0].platform == "cpu" else 4 * len(devices)
    tally = np.zeros(found, np.int64)
    place = threading.local()
    order = count()

    def bind() -> None:
        place.device = devices[next(order) % len(devices)]

    def placed(first: int, stop: int, batch: np.ndarray) -> Sequence[int]:
        # JAX's placement context is thread-local; each worker keeps to its device.
        with jax.default_device(place.device):
            return work(first, stop, batch)

    def collect(done: Future[Sequence[int]], *, first: bool) -> None:
        with progress.preparing(preparing) if first else nullcontext():
            found = done.result()
        tally[:] += np.asarray(found, np.int64)
        progress.check_canceled()
        progress.step(unit)

    pending: deque[Future[Sequence[int]]] = deque()
    collected = 0
    with ThreadPoolExecutor(
        workers, initializer=bind, thread_name_prefix="tomojax-correct"
    ) as pool:
        try:
            for first, stop, batch in batches:
                progress.check_canceled()
                pending.append(pool.submit(placed, first, stop, batch))
                if len(pending) >= workers:
                    collect(pending.popleft(), first=not collected)
                    collected += 1
            while pending:
                collect(pending.popleft(), first=not collected)
                collected += 1
        finally:
            for waiting in pending:
                _ = waiting.cancel()
    return tally


def fit_row_slabs[F: Fit](
    source: tuple[int, int, int, int],
    read: Callable[[int, int], np.ndarray],
    fit: Callable[[int, int, np.ndarray], F],
    *,
    parts: Sequence[str | Step],
    progressed: Callable[[int], None] | None = None,
) -> F:
    """Fit every slab of rows of a stack on the run's devices; the fits joined along rows.

    ``source`` is the views, rows and columns that ``read`` returns and their
    itemsize. ``read(first, stop)`` returns rows ``first:stop`` of every view as
    a host array; it is called on one thread, one block at a time. ``fit(first,
    stop, raw)`` fits that slab on the calling thread's default device and
    returns arrays with the slab's rows first. ``progressed(stop)`` is called on
    the caller once rows up to ``stop`` have been read. ``parts`` name the fits
    for progress. The joined fits are host arrays.
    """
    views, rows, cols, itemsize = source
    slab = slab_rows(views, rows, cols, 1)
    block = max(slab, block_rows((views, rows, cols), itemsize) // slab * slab)
    fitted: dict[int, F] = {}

    def work(first: int, stop: int, raw: np.ndarray) -> list[int]:
        fitted[first] = jax.device_get(fit(first, stop, raw))
        return []

    def slabs() -> Generator[tuple[int, int, np.ndarray]]:
        with closing(read_ahead(read, rows, block)) as blocks:
            for first, stop, raw in blocks:
                if progressed is not None:
                    progressed(stop)
                for at in range(first, stop, slab):
                    end = min(at + slab, stop)
                    yield at, end, raw[:, at - first : end - first]

    with (
        correction_group(parts, range(0, rows, slab), "row batches", run_devices()),
        closing(slabs()) as batches,
    ):
        _ = spread(batches, work, found=0, unit="row batches", preparing="fit detector rows")
    joined = [fitted[first] for first in sorted(fitted)]
    return jax.tree.map(lambda *each: np.concatenate(each, axis=0), *joined)
