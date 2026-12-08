"""One CUDA Fourier plan per device over successive output planes of a scan."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from tomojax import progress
from tomojax._typed_arrays import max_float, min_float
from tomojax.backends.api import is_oom_error
from tomojax.core import checkpoint
from tomojax.core.devices import announce
from tomojax.core.host_volume import store
from tomojax.core.projections import ProjectionSource
from tomojax.core.registration import SlabPlanes

from ._device_slabs import stream_slabs
from ._fourier_backend import fourier_slab_depth
from ._host_arrays import validate_host_arrays
from .fourier import sampling_coordinates
from .planning import cuda_device

if TYPE_CHECKING:
    from collections.abc import Callable
    from concurrent.futures import Future

    from tomojax._typed_arrays import Device
    from tomojax.core.host_volume import HostStack
    from tomojax.geometry import Detector, Grid, ScanGeometry

    from ._device_slabs import Landed
    from ._fourier_backend import FourierPlan, PendingSlab
    from .fourier import FourierConfig, FourierSampling

type Completed = tuple[int, int, int | None]

_COMPILED: set[Device] = set()  # devices whose workers have compiled the slab kernels


def device_volume(
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    data: ProjectionSource,
    cfg: FourierConfig,
    out: HostStack | None,
    devices: tuple[Device, ...],
    planes: range | None,
) -> HostStack:
    """Read corrected rows onto the device owning their FFT, checkpointing finished writes."""
    sample = sampling_coordinates(geometry, grid, detector, cfg.exterior)
    output = validate_host_arrays(data, out, grid.shape)
    with cuda_device(devices[0]):
        depth = fourier_slab_depth(grid, sample.detector, cfg.slices_per_batch, "cupy")
    if planes and planes.step > 1:
        depth = 1
    lo, hi = sample.measured_rows()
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
            if not pending:
                break
            workers = devices[: len(pending)]
            announce(workers)
            solve = _solver(
                depth,
                grid,
                cfg,
                sample,
                data,
                output,
                first=workers[0],
                durable=durable,
                previews=previews,
            )
            try:
                stream_slabs(workers, iter(pending), solve, finished, binding)
                break
            except (MemoryError, RuntimeError) as error:
                # A device out of memory retries thinner slabs; the observer's error ends the run.
                if depth == 1 or not is_oom_error(error) or progress.handler_failed(error):
                    raise
            progress.retried("slab depth")
            depth = max(1, depth // 2)
        if previews is not None:
            progress.preview(previews.images, final=True)
        return output


def _solver(
    depth: int,
    grid: Grid,
    cfg: FourierConfig,
    sample: FourierSampling,
    data: ProjectionSource,
    output: HostStack,
    *,
    first: Device,
    durable: bool,
    previews: SlabPlanes | None,
) -> Callable[[Device, Callable[[], int | None], Landed], None]:
    """A device worker: read and correct its next slab's rows while the previous slab computes.

    The first time a process uses a device, its worker runs a slab of zeros, so CuPy
    compiles the kernels while the first rows are still being read. The first device
    compiles alone; the others then load the compiled kernels from CuPy's cache
    instead of compiling them again.
    """
    compiled = Event()
    zeros = _zeros(data)

    def solve(device: Device, take: Callable[[], int | None], landed: Landed) -> None:
        with (
            jax.default_device(device),
            cuda_device(device),
            ThreadPoolExecutor(1, thread_name_prefix="tomojax-fourier-writes") as writer,
        ):
            # Claim a first slab before compiling, so a device that waits for the first
            # device's compile still gets its share of a short run.
            start = take()
            try:
                plan = sample.plan(grid, cfg, depth, "cupy", overlap=True)
                if device not in _COMPILED:
                    if device != first:
                        _ = compiled.wait()
                    _ = _enqueue(plan, sample, zeros, slice(0, depth), min(depth, grid.nz)).wait()
                    _COMPILED.add(device)
            finally:
                compiled.set()
            pending: deque[Future[Completed]] = deque()
            try:
                while start is not None:
                    count = min(depth, grid.nz - start)
                    job = _enqueue(plan, sample, data, slice(start, start + depth), count)
                    pending.append(
                        writer.submit(_write, device, output, start, job, previews, durable=durable)
                    )
                    # One slab computes or downloads while the next one's rows are read.
                    if len(pending) == 2:
                        landed(*pending.popleft().result())
                    start = take()
                while pending:
                    landed(*pending.popleft().result())
            except BaseException:
                # Record the slabs already computed before the failure ends this worker.
                for future in pending:
                    if future.exception() is None:
                        landed(*future.result())
                raise
            finally:
                plan.synchronize()

    return solve


def _zeros(data: ProjectionSource) -> ProjectionSource:
    """A source of zeros with the same shape and the same kind of rows as ``data``."""
    views, _, columns = data.shape
    zeros = ProjectionSource(
        data.shape, lambda ids, first, stop: np.zeros((len(ids), stop - first, columns), np.float32)
    )
    if data.device_rows is not None:
        zeros.device_rows = lambda first, stop: jnp.zeros(
            (views, stop - first, columns), np.float32
        )
    return zeros


def _enqueue(
    plan: FourierPlan,
    sample: FourierSampling,
    data: ProjectionSource,
    section: slice[int, int, None],
    count: int,
) -> PendingSlab:
    """Gather the contributing detector rows on the plan's device and queue its FFT."""
    if data.device_rows is not None and sample.layout is None:
        positions = sample.coordinates(section)
        first, stop = sample.bounds(min_float(positions), max_float(positions))
        pixels = data.device_rows(first, stop)
        return plan.enqueue_rows(pixels, sample.order, positions - first)
    staged = sample.sample(data, section, slice(None), plan.depth, "cupy")
    return plan.enqueue(staged, count=count)


def _write(
    device: Device,
    output: HostStack,
    first: int,
    job: PendingSlab,
    previews: SlabPlanes | None,
    *,
    durable: bool,
) -> Completed:
    """Finish the download and store one output slab before publishing its checkpoint."""
    with cuda_device(device):
        volume = job.wait()[: len(output) - first]
    stop = first + len(volume)
    if previews is not None:
        previews.add(first, stop, volume)
    store(output[first:stop], volume)
    return first, stop, checkpoint.slab_fingerprint(volume) if durable else None
