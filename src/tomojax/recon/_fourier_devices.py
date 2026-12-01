"""One CUDA Fourier plan per device over successive output planes of a scan."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext
from contextvars import Context
from functools import partial
from typing import TYPE_CHECKING

import jax
import numpy as np

from tomojax import progress
from tomojax._typed_arrays import max_float, min_float
from tomojax.backends.api import is_oom_error
from tomojax.core import checkpoint
from tomojax.core.devices import announce
from tomojax.core.host_volume import store
from tomojax.core.projections import ProjectionSource
from tomojax.core.registration import SlabPlanes

from ._fourier_backend import fourier_slab_depth
from ._host_arrays import validate_host_arrays
from .fourier import sampling_coordinates
from .planning import cuda_device

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from concurrent.futures import Future

    from tomojax._typed_arrays import Device
    from tomojax.geometry import Detector, Grid, ScanGeometry

    from ._fourier_backend import PendingSlab
    from .fourier import FourierConfig, FourierSampling

type Completed = tuple[int, int, int | None]


def device_volume(
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    data: ProjectionSource,
    cfg: FourierConfig,
    out: np.ndarray | None,
    devices: tuple[Device, ...],
    planes: range | None,
) -> np.ndarray:
    """Read corrected rows onto the device owning their FFT, checkpointing finished writes."""
    sample = sampling_coordinates(geometry, grid, detector, cfg.exterior)
    output = validate_host_arrays(data, out, grid.shape)
    with cuda_device(devices[0]):
        depth = fourier_slab_depth(grid, sample.detector, cfg.slices_per_batch, "cupy")
    if planes and planes.step > 1:
        depth = 1
    vertical = sample.vertical
    lo, hi = sample.bounds(
        min_float(sample.rows) + (min_float(vertical) if vertical is not None else 0),
        max_float(sample.rows) + (max_float(vertical) if vertical is not None else 0),
    )
    dense = sample.layout is None and (planes is None or planes.step == 1)
    durable = checkpoint.active()

    with (
        progress.task("reconstruct", "fourier", None, "slabs"),
        checkpoint.slabs(output) as finished,
        data.prefetch(lo, hi) if dense else nullcontext() as binding,
    ):
        previews = SlabPlanes(grid) if progress.previewing() else None
        if previews is not None:
            for start, stop in finished.done:
                previews.add(start, stop, output[start:stop])
        while True:
            pending = [
                i
                for i in range(0, grid.nz, depth)
                if not finished.finished(i, min(grid.nz, i + depth))
            ]
            progress.remaining("slabs", len(pending))
            try:
                solve = partial(
                    _solve,
                    depth=depth,
                    grid=grid,
                    cfg=cfg,
                    sample=sample,
                    data=data,
                    output=output,
                    durable=durable,
                    previews=previews,
                )
                with closing(_distribute(devices, pending, solve, binding)) as done:
                    for first, stop, fingerprint in done:
                        finished.add(first, stop, fingerprint=fingerprint)
                        progress.step("slabs")
                        progress.check_canceled()
                if previews is not None:
                    progress.preview(previews.images, final=True)
                return output
            except (MemoryError, RuntimeError) as error:
                if depth == 1 or not is_oom_error(error):
                    raise
            progress.retried("slab depth")
            depth = max(1, depth // 2)


def _solve(
    device: Device,
    starts: list[int],
    depth: int,
    *,
    grid: Grid,
    cfg: FourierConfig,
    sample: FourierSampling,
    data: ProjectionSource,
    output: np.ndarray,
    durable: bool,
    previews: SlabPlanes | None,
) -> Generator[Completed]:
    pending: deque[tuple[int, PendingSlab]] = deque()
    with jax.default_device(device), cuda_device(device):
        plan = sample.plan(grid, cfg, depth, "cupy", overlap=True)

        def write() -> Completed:
            first, job = pending.popleft()
            stop = min(first + depth, grid.nz)
            volume = job.wait()[: stop - first]
            if previews is not None:
                previews.add(first, stop, volume)
            store(output[first:stop], volume)
            return first, stop, checkpoint.slab_fingerprint(volume) if durable else None

        try:
            for start in starts:
                try:
                    section = slice(start, start + depth)
                    if data.device_rows is not None and sample.layout is None:
                        positions = sample.coordinates(section)
                        first, stop = sample.bounds(min_float(positions), max_float(positions))
                        pixels = data.device_rows(first, stop)
                        job = plan.enqueue_rows(pixels, sample.order, positions - first)
                    else:
                        staged = sample.sample(data, section, slice(None), depth, "cupy")
                        job = plan.enqueue(staged, count=min(depth, grid.nz - start))
                except (ValueError, MemoryError, RuntimeError):
                    while pending:
                        yield write()
                    raise
                pending.append((start, job))
                if len(pending) == 2:
                    yield write()
            while pending:
                yield write()
        finally:
            plan.synchronize()


def _distribute(
    devices: tuple[Device, ...],
    pending: list[int],
    solve: Callable[[Device, list[int]], Generator[Completed]],
    binding: Context | None,
) -> Generator[Completed]:
    """Keep each plan and its CUDA streams on one thread until outstanding copies drain."""

    @contextmanager
    def worker(device: Device, assigned: list[int]) -> Generator[Callable[[], Future[Completed]]]:
        context = binding.copy() if binding is not None else Context()
        iterator = solve(device, assigned)
        with ThreadPoolExecutor(1) as pool:
            try:
                yield partial(pool.submit, partial(context.run, iterator.__next__))
            finally:
                pool.submit(partial(context.run, iterator.close)).result()

    with ExitStack() as stack:
        workers = devices[: len(pending)]
        if workers:
            announce(workers)
        queue: deque[tuple[Callable[[], Future[Completed]], int, Future[Completed]]] = deque()
        for i, device in enumerate(workers):
            assigned = pending[i :: len(workers)]
            advance = stack.enter_context(worker(device, assigned))
            queue.append((advance, len(assigned), advance()))
        while queue:
            advance, count, ready = queue.popleft()
            slab = ready.result()
            if count > 1:
                queue.append((advance, count - 1, advance()))
            yield slab
