"""Consume owned reconstruction slabs into disjoint regions of a volume."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import os
from typing import TYPE_CHECKING, Protocol

import numpy as np

from tomojax import progress
from tomojax.core.host_volume import mapped_file_offset, write_at

if TYPE_CHECKING:
    import mmap

    from tomojax._scan.model import Reconstruction


class SlabTarget(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...

    def __setitem__(self, index: slice, volume: np.ndarray, /) -> None: ...


def _positioned_writer(
    fd: int, offset: int, shape: tuple[int, ...]
) -> Callable[[slice, np.ndarray], None]:
    depth, ny, nx = shape
    plane_bytes = 4 * ny * nx

    def put(region: slice, volume: np.ndarray) -> None:
        write_at(fd, np.ascontiguousarray(volume), offset + region.indices(depth)[0] * plane_bytes)

    return put


@contextmanager
def _disjoint_writes(
    target: SlabTarget, mapped: np.memmap | mmap.mmap | None
) -> Iterator[Callable[[slice, np.ndarray], None]]:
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
            yield _positioned_writer(file.id.get_vfd_handle(), offset, target.shape)
            return
    elif isinstance(mapped, np.memmap) and type(target) in (np.ndarray, np.memmap):
        # NumPy subclasses can give slice assignment additional semantics.
        array = np.asarray(target)
        if (
            hasattr(os, "pwrite")
            and mapped.mode in ("w+", "r+")
            and mapped.filename is not None
            and array.flags.c_contiguous
            and array.flags.writeable
            and array.dtype == np.float32
        ):
            try:
                fd = os.open(mapped.filename, os.O_RDWR)
            except OSError:
                pass  # An unlinked mapping is still writable through NumPy.
            else:
                try:
                    offset = mapped_file_offset(array.ctypes.data, os.fstat(fd))
                    if offset is not None:
                        mapped.flush()
                        yield _positioned_writer(fd, offset, array.shape)
                        return
                finally:
                    os.close(fd)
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
            positional file writes. On Linux, contiguous writable float32 NumPy
            memory maps also use positional writes when the file matches the mapping.
            A checkpointed target must persist each
            assignment; memory maps are flushed before the checkpoint advances.

        Raises
        ------
        ValueError
            If the destination shape differs from the requested output grid,
            its backing file is a live input, or the mapping's backing file
            cannot be identified while input files are live.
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
            for path, identity in dataset_storage(target):
                check_output(path, field="target", identity=identity)
        devices = shared_devices() or ()
        durable = checkpoint.active()
        flush = (
            mapped.flush
            if mapped is not None
            else target.file.flush
            if isinstance(target, h5py.Dataset)
            else None
        )
        pending: deque[Future[None]] = deque()
        with ExitStack() as stack:
            put = target.__setitem__
            if not durable and (mapped is not None or len(devices) >= 2):
                put = stack.enter_context(_disjoint_writes(target, mapped))
            pool = (
                stack.enter_context(ThreadPoolExecutor(len(devices)))
                if len(devices) >= 2 and not durable
                else None
            )
            for region, slab in self:
                volume = np.asarray(slab.volume)
                if pool is None:
                    put(region, volume)
                    if durable and flush is not None:
                        flush()
                else:
                    if len(pending) == len(devices):
                        pending.popleft().result()
                    pending.append(pool.submit(put, region, volume))
                progress.check_canceled()
            for write in pending:
                write.result()
