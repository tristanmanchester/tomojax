"""One CUDA Fourier plan per device over successive output planes of a scan."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from typing import TYPE_CHECKING

import jax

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
    from collections.abc import Generator
    from concurrent.futures import Future

    from tomojax._typed_arrays import Device
    from tomojax.core.host_volume import HostStack
    from tomojax.geometry import Detector, Grid, ScanGeometry

    from ._fourier_backend import FourierPlan, PendingSlab
    from .fourier import FourierConfig, FourierSampling

type Completed = tuple[int, int, int | None]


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
        data.prefetch(lo, hi) if dense else nullcontext(),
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
                slabs = _solve(
                    devices,
                    pending,
                    depth,
                    grid,
                    cfg,
                    sample,
                    data,
                    output,
                    durable=durable,
                    previews=previews,
                )
                with closing(slabs) as done:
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
    devices: tuple[Device, ...],
    starts: list[int],
    depth: int,
    grid: Grid,
    cfg: FourierConfig,
    sample: FourierSampling,
    data: ProjectionSource,
    output: HostStack,
    *,
    durable: bool,
    previews: SlabPlanes | None,
) -> Generator[Completed]:
    """Read on the caller, queue the FFTs on their devices and overlap independent writes."""
    if not starts:
        return
    workers = devices[: len(starts)]
    announce(workers)
    plans: dict[Device, FourierPlan] = {}
    pending: deque[Future[Completed]] = deque()

    with ThreadPoolExecutor(len(workers)) as writers:
        try:
            for index, start in enumerate(starts):
                device = workers[index % len(workers)]
                section = slice(start, start + depth)
                try:
                    with jax.default_device(device), cuda_device(device):
                        if device not in plans:
                            plans[device] = sample.plan(grid, cfg, depth, "cupy", overlap=True)
                        plan = plans[device]
                        job = _enqueue(plan, sample, data, section, min(depth, grid.nz - start))
                    pending.append(
                        writers.submit(
                            _write, device, output, start, job, previews, durable=durable
                        )
                    )
                except (ValueError, MemoryError, RuntimeError) as error:
                    if not progress.handler_failed(error):
                        yield from (future.result() for future in pending)
                    raise
                if len(pending) == 2 * len(workers):
                    yield pending.popleft().result()
            yield from (future.result() for future in pending)
        finally:
            for device, plan in plans.items():
                with cuda_device(device):
                    plan.synchronize()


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
