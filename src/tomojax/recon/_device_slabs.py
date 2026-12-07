"""Output slabs shared out to one worker thread per device."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import Context
from queue import SimpleQueue
from threading import Event, Lock
from typing import TYPE_CHECKING

from tomojax import progress

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from tomojax._typed_arrays import Device
    from tomojax.core import checkpoint

type Landed = Callable[[int, int, int | None], None]


def stream_slabs[T](
    devices: tuple[Device, ...],
    pending: Iterator[T],
    solve: Callable[[Device, Callable[[], T | None], Landed], None],
    finished: checkpoint.Slabs,
    binding: Context | None,
) -> None:
    """Run ``solve`` on every device and record each slab as its write lands.

    Each worker takes the next pending slab when it is ready for one, so a
    faster device does more of them. ``landed(start, stop, fingerprint)``
    records planes ``[start, stop)`` on the caller's thread, which alone
    reports progress and checks for a stop. Workers run in a copy of the
    prefetch ``binding`` (an empty context without one), so they never
    deliver events. A failure or stop ends the other workers after their
    current slab.
    """
    lock = Lock()
    stopped = Event()
    landed: SimpleQueue[tuple[int, int, int | None] | None] = SimpleQueue()

    def take() -> T | None:
        with lock:
            return None if stopped.is_set() else next(pending, None)

    def work(device: Device) -> None:
        try:
            solve(device, take, lambda *slab: landed.put(slab))
        except BaseException:
            stopped.set()
            raise
        finally:
            landed.put(None)

    with ThreadPoolExecutor(len(devices), thread_name_prefix="tomojax-slabs") as pool:
        workers = [
            pool.submit((binding or Context()).copy().run, work, device) for device in devices
        ]
        try:
            running = len(workers)
            while running:
                item = landed.get()
                if item is None:
                    running -= 1
                    continue
                start, stop, fingerprint = item
                finished.add(start, stop, fingerprint=fingerprint)
                progress.step("slabs")
                progress.check_canceled()
        finally:
            stopped.set()
    for worker in workers:
        worker.result()
