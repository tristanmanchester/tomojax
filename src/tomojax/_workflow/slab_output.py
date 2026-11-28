"""Consume owned reconstruction slabs into disjoint regions of a volume."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import os
from typing import TYPE_CHECKING, Protocol

import numpy as np

from tomojax import progress
from tomojax.core.host_volume import write_at

if TYPE_CHECKING:
    from tomojax._scan.model import Reconstruction


class SlabTarget(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...

    def __setitem__(self, index: slice, volume: np.ndarray, /) -> None: ...


@contextmanager
def _disjoint_writes(target: SlabTarget) -> Iterator[Callable[[slice, np.ndarray], None]]:
    import h5py

    if isinstance(target, h5py.Dataset):
        file = target.file
        offset = target.id.get_offset()
        if (
            hasattr(os, "pwrite")
            and file.driver == "sec2"
            and file.mode == "r+"
            and target.dtype == np.dtype(np.float32)
            and file.id.get_access_plist().get_sieve_buf_size() == 0
            and offset is not None
            and not target.id.get_create_plist().get_external_count()
        ):
            # sec2 retains its file position. A nonzero HDF5 data sieve can
            # return stale pixels even after a dataset refresh.
            file.flush()
            fd = file.id.get_vfd_handle()
            depth, ny, nx = target.shape
            plane_bytes = 4 * ny * nx

            def put(region: slice, volume: np.ndarray) -> None:
                write_at(
                    fd,
                    np.ascontiguousarray(volume),
                    offset + region.indices(depth)[0] * plane_bytes,
                )

            yield put
            return
    yield target.__setitem__


class ReconstructionSlabs(Iterator[tuple[slice, "Reconstruction"]]):
    """Ordered, independently owned output slabs of one raw reconstruction."""

    def __init__(
        self, source: Iterator[tuple[slice, Reconstruction]], shape: tuple[int, ...]
    ) -> None:
        self._source = source
        self._shape = shape

    def __next__(self) -> tuple[slice, Reconstruction]:
        return next(self._source)

    def write_to(self, target: SlabTarget) -> None:
        """Write the remaining slabs at their global z indices and wait for all writes.

        Parameters
        ----------
        target : writable array-like
            Output of the requested grid shape ``(z, y, x)`` supporting slice
            assignment. On multiple GPUs the target must accept concurrent writes
            to disjoint z intervals. A contiguous float32 NeXus dataset uses
            positional file writes. A checkpointed target must persist each
            assignment; memory maps are flushed before the checkpoint advances.

        Raises
        ------
        ValueError
            If the destination shape differs from the requested output grid or
            its backing file is a live input.
        """
        import h5py

        from tomojax.core import checkpoint
        from tomojax.core.devices import shared_devices
        from tomojax.core.files import dataset_storage
        from tomojax.core.host_volume import output_mapping
        from tomojax.core.input_files import check_output

        if tuple(target.shape) != self._shape:
            raise ValueError(f"slab output needs shape {self._shape}, got {target.shape}")
        mapped = output_mapping(target, field="target")
        if isinstance(target, h5py.Dataset):
            for path in dataset_storage(target):
                check_output(path, field="target")
        devices = shared_devices() or ()
        durable = checkpoint.active()
        if len(devices) < 2 or durable:
            for region, slab in self:
                target[region] = np.asarray(slab.volume)
                if durable and mapped is not None:
                    mapped.flush()
                progress.check_canceled()
            return

        pending: deque[Future[None]] = deque()
        with _disjoint_writes(target) as put, ThreadPoolExecutor(len(devices)) as pool:
            for region, slab in self:
                if len(pending) == len(devices):
                    pending.popleft().result()
                pending.append(pool.submit(put, region, np.asarray(slab.volume)))
                progress.check_canceled()
            for write in pending:
                write.result()
