"""Dispatch independent output slabs in z order, keeping each GPU's plan on one thread."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from contextvars import copy_context
from functools import partial
from typing import TYPE_CHECKING

import jax

from tomojax import progress
from tomojax.backends.api import is_oom_error
from tomojax.core import checkpoint
from tomojax.core.devices import announce, shared_devices

if TYPE_CHECKING:
    from tomojax._typed_arrays import Device

from .types import ReconstructionSlab


def _distributed[T](
    devices: tuple[Device, ...],
    run: Callable[[int, range], Generator[ReconstructionSlab[T]]],
    depth: int,
    starts: range,
) -> Generator[ReconstructionSlab[T]]:
    import cupy

    def on_device(device: Device, assigned: range) -> Generator[ReconstructionSlab[T]]:
        with jax.default_device(device), cupy.cuda.Device(device.local_hardware_id):
            yield from run(depth, assigned)

    # Each generator owns CUDA streams and a JAX default-device context across yields.
    # Close it on its owning thread after any outstanding next(), even on early exit.
    with ExitStack() as stack:
        pending = deque()
        for index, device in enumerate(devices):
            assigned = starts[index :: len(devices)]
            pool = stack.enter_context(ThreadPoolExecutor(1))
            context = copy_context()
            slabs = on_device(device, assigned)
            advance = partial(pool.submit, partial(context.run, slabs.__next__))
            close = partial(context.run, slabs.close)
            stack.callback(lambda owner=pool, finish=close: owner.submit(finish).result())
            pending.append((advance, len(assigned), advance()))

        while pending:
            advance, remaining, ready = pending.popleft()
            slab = ready.result()
            if remaining > 1:
                pending.append((advance, remaining - 1, advance()))
            yield slab


def dispatch_slabs[T](
    nz: int,
    depth: int,
    run: Callable[[int, range], Generator[ReconstructionSlab[T]]],
    *,
    cuda: bool,
) -> Generator[ReconstructionSlab[T]]:
    """Yield globally indexed slabs, retrying uncommitted output at smaller depth on OOM."""
    devices = shared_devices() if cuda else None
    with checkpoint.slabs() as finished:
        start = finished.prefix
        while start < nz:
            starts = range(start, nz, depth)
            active = devices[: len(starts)] if devices else ()
            try:
                announce(active or None)
                work = (
                    _distributed(active, run, depth, starts)
                    if active and len(starts) > 1
                    else run(depth, starts)
                )
                with closing(work):
                    for slab in work:
                        start = slab.stop
                        yield slab
                        finished.add(slab.start, slab.stop)
            except Exception as error:
                if not cuda or depth == 1 or not is_oom_error(error):
                    raise
                progress.retried("slab depth")
                depth = max(1, depth // 2)
