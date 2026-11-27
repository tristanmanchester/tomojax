"""Dispatch independent output slabs in z order, keeping each GPU's plan on one thread."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, ExitStack, closing, contextmanager, nullcontext
from contextvars import copy_context
from functools import partial
from typing import TYPE_CHECKING

import jax

from tomojax import progress
from tomojax.backends.api import is_oom_error
from tomojax.core import checkpoint
from tomojax.core.devices import announce, shared_devices

if TYPE_CHECKING:
    from concurrent.futures import Future

    from tomojax._typed_arrays import Device

from .types import ReconstructionSlab


def cuda_device(device: Device | None) -> AbstractContextManager[object]:
    """Use the same CUDA ordinal for CuPy planning and execution as for JAX rows."""
    if device is None or device.platform != "gpu":
        return nullcontext()
    from cupy.cuda import Device as CudaDevice

    return CudaDevice(device.local_hardware_id)


def _distributed[T](
    devices: tuple[Device, ...],
    run: Callable[[int, range], Generator[ReconstructionSlab[T]]],
    depth: int,
    starts: range,
) -> Generator[ReconstructionSlab[T]]:
    # A plan owns CUDA streams and a JAX default-device context across yields.
    # Drain and close it on its own thread on early exit, OOM and normal completion.
    @contextmanager
    def worker(
        device: Device, assigned: range
    ) -> Generator[Callable[[], Future[ReconstructionSlab[T]]]]:
        def slabs() -> Generator[ReconstructionSlab[T]]:
            with jax.default_device(device), cuda_device(device):
                yield from run(depth, assigned)

        context = copy_context()
        generator = slabs()
        with ThreadPoolExecutor(1) as pool:
            try:
                yield partial(pool.submit, partial(context.run, generator.__next__))
            finally:
                pool.submit(partial(context.run, generator.close)).result()

    with ExitStack() as stack:
        pending: deque[
            tuple[Callable[[], Future[ReconstructionSlab[T]]], int, Future[ReconstructionSlab[T]]]
        ] = deque()
        for index, device in enumerate(devices):
            assigned = starts[index :: len(devices)]
            advance = stack.enter_context(worker(device, assigned))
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
                work = _distributed(active, run, depth, starts) if active else run(depth, starts)
                with closing(work):
                    for slab in work:
                        start = slab.stop
                        yield slab
                        finished.add(slab.start, slab.stop)
            except Exception as error:
                if depth == 1 or not is_oom_error(error):
                    raise
                progress.retried("slab depth")
                depth = max(1, depth // 2)
