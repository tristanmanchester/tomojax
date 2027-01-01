"""Host volumes larger than the device, and larger than memory, accessed a z slab at a time.

Volumes are C-ordered ``(nz, ny, nx)`` FP32 arrays, so a slab of whole
z planes is one contiguous block; work volumes can be anonymous files beside
a memory-mapped output. Pages of mapped volumes are released after each slab,
so a volume larger than memory never stays resident.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from contextvars import ContextVar
import math
import mmap
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import TYPE_CHECKING, Literal, overload
import weakref

import numpy as np

from tomojax import progress
from tomojax.core._mapped_file import MappedRegion, mapped_region as _mapped_region, mapped_writer
from tomojax.core.projections import ProjectionSource

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator, Sequence
    from typing import BinaryIO, Protocol

    import jax
    from numpy.typing import ArrayLike, DTypeLike

    from tomojax.core.cuda_types import CuPyValue

    class _ViewSource(Protocol):
        @property
        def shape(self) -> tuple[int, ...]: ...
        @property
        def dtype(self) -> np.dtype: ...
        def __getitem__(self, key: int | np.ndarray, /) -> ArrayLike: ...


_DESCRIPTORS: dict[int, int] = {}  # open files of the work volumes alive, by id


_OWN_CGROUP, _CGROUP_MOUNTS = Path("/proc/self/cgroup"), Path("/proc/self/mountinfo")


def _cgroup_room_bytes() -> int | None:
    """Conservative no-reclaim room under visible memory cgroup limits.

    ``memory.high`` is a throttle boundary, not a hard allocation limit. Current
    usage includes reclaimable page cache, so this can underestimate capacity.
    Hidden ancestors cannot be measured from inside a cgroup namespace.
    """
    try:
        groups: dict[str, Path] = {}
        for line in _OWN_CGROUP.read_text().splitlines():
            _, controllers, path = line.split(":", 2)
            groups.update(dict.fromkeys(controllers.split(","), Path(path)))
        mounts = _CGROUP_MOUNTS.read_text().splitlines()
    except (OSError, ValueError):
        return None
    rooms: list[int] = []
    for group, root, used_file, limits in _memory_hierarchies(groups, mounts):
        for level in (group, *group.parents[: len(group.relative_to(root).parts)]):
            try:
                used = int((level / used_file).read_text())
            except (OSError, ValueError):
                continue
            for limit in limits:
                # Absent limits and cgroup v2's "max" leave this group unbounded.
                with suppress(OSError, ValueError):
                    rooms.append(max(0, int((level / limit).read_text()) - used))
    return min(rooms, default=None)


def _memory_hierarchies(
    groups: dict[str, Path], mounts: list[str]
) -> Iterator[tuple[Path, Path, str, tuple[str, ...]]]:
    """Visible memory-controller directories from procfs, with their usage and limit files."""
    for entry in mounts:
        header, separator, filesystem = entry.partition(" - ")
        fields = header.split()
        fs = filesystem.split()
        if not separator or len(fs) != 3 or len(fields) < 5:
            continue
        if fs[0] == "cgroup2":
            own, used_file, limits = groups.get(""), "memory.current", ("memory.high", "memory.max")
        elif fs[0] == "cgroup" and "memory" in fs[2].split(","):
            own, used_file, limits = (
                groups.get("memory"),
                "memory.usage_in_bytes",
                ("memory.limit_in_bytes",),
            )
        else:
            continue
        root, mount = [
            Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), text)) for text in fields[3:5]
        ]
        if (
            own is None
            or ".." in own.parts
            or not own.is_relative_to(root)
            or not mount.is_absolute()
        ):
            continue
        yield mount / own.relative_to(root), mount, used_file, limits


def _system_available_bytes() -> int | None:
    """The machine's available memory, including Linux's reclaimable page cache."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    try:
        names = getattr(os, "sysconf_names", {})
        if "SC_AVPHYS_PAGES" not in names or "SC_PAGE_SIZE" not in names:
            return None
        avail_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        if avail_pages <= 0 or page_size <= 0:
            return None
        return avail_pages * page_size
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def _process_room_bytes() -> int | None:
    """Room left under this process's data and address-space limits, when either is set."""
    import resource

    limits = [
        (resource.getrlimit(kind)[0], field)
        for kind, field in ((resource.RLIMIT_DATA, "VmData:"), (resource.RLIMIT_AS, "VmSize:"))
    ]
    limits = [(limit, field) for limit, field in limits if limit != resource.RLIM_INFINITY]
    if not limits:
        return None
    try:
        status = Path("/proc/self/status").read_text().splitlines()
    except OSError:
        return None
    used = {
        line.split()[0]: int(line.split()[1]) * 1024 for line in status if line.startswith("Vm")
    }
    return max(0, min(limit - used.get(field, 0) for limit, field in limits))


def host_available_memory_bytes() -> int | None:
    """Return available host bytes, bounded by any Linux cgroup memory limit.

    Returns
    -------
    int or None
        Available host memory, including reclaimable page cache, or None when
        neither the operating system nor a cgroup reports capacity.
    """
    rooms = (_system_available_bytes(), _cgroup_room_bytes(), _process_room_bytes())
    known = [n for n in rooms if n is not None]
    return min(known, default=None)


def usable_cores() -> int:
    """Count the processor cores this process may run on.

    Returns
    -------
    int
        Cores in the process's affinity set where the system reports one, otherwise
        every core of the machine.
    """
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


class _AnonymousPages(mmap.mmap):
    """Resident host storage with no backing file, on any operating system."""


def _buffer_owner(array: object) -> np.memmap | mmap.mmap | None:
    current: object = array
    while isinstance(current, np.ndarray | memoryview):
        # Casting an ordinary ndarray view back to memmap sets mode to None.
        # The original mapping still owns the buffer farther down the base chain.
        if isinstance(current, np.memmap) and current.mode is not None:
            return current
        current = current.obj if isinstance(current, memoryview) else current.base
    return (
        current
        if isinstance(current, mmap.mmap) and not isinstance(current, _AnonymousPages)
        else None
    )


def mapped_storage(array: object) -> np.memmap | None:
    """Find a NumPy file mapping through array and buffer views without reading pixels."""
    owner = _buffer_owner(array)
    return owner if isinstance(owner, np.memmap) else None


def mapping_owner(array: object) -> np.memmap | mmap.mmap | None:
    """Find the file behind a NumPy or raw buffer view. Anonymous pages have no file."""
    owner = _buffer_owner(array)
    if isinstance(owner, mmap.mmap):
        region = _buffer_region(owner)
        if region is not None and not region.file_backed:
            return None
    return owner


class FileMapping(np.memmap):
    """A NumPy mapping whose filesystem identity comes from the descriptor used to map it."""

    def __init__(self, stream: BinaryIO, *_args: object, **_kwargs: object) -> None:
        # NumPy creates the mapping in __new__ from this same descriptor.
        self.opened = os.fstat(stream.fileno())
        if self.mode == "r+" and hasattr(os, "pwrite") and hasattr(os, "preadv"):
            _DESCRIPTORS[id(self)] = os.dup(stream.fileno())
            _ = weakref.finalize(self, _close_descriptor, id(self))


def output_mapping(array: object, *, field: str) -> np.memmap | mmap.mmap | None:
    """Return a writable target's mapping after checking its file against live inputs."""
    from tomojax.core.input_files import check_output

    mapping = _buffer_owner(array)
    if isinstance(mapping, mmap.mmap):
        region = _buffer_region(mapping)
        if region is not None and not region.file_backed:
            return None
        if region is None or region.shared:
            check_output(None, field=field, identity=region.identity if region else None)
    elif mapping is not None and mapping.mode != "c":
        identity = file_identity(mapping)
        name = (
            Path(mapping.filename)
            if mapping.filename is not None and identity is not None
            else None
        )
        check_output(name, field=field, identity=identity)
    return mapping


def scratch_directory(array: object) -> Path | None:
    """The directory of a file-backed array, where work volumes beside it belong; else None."""
    name = getattr(array, "filename", None)
    return None if name is None else Path(name).parent


# A consumer retaining multiple intermediate stacks may set a smaller resident limit.
resident_limit = ContextVar[int | None]("host_array_resident_limit", default=None)


class HostOutputs:
    """File-backed arrays owned by a producer until it returns them."""

    def __init__(self) -> None:
        self.files: list[weakref.ReferenceType[np.memmap | WorkArray]] = []

    def own(self, array: object) -> None:
        """Register a file-backed output made by this producer."""
        if isinstance(array, WorkArray) or (
            isinstance(array, np.memmap) and id(array) in _DESCRIPTORS
        ):
            self.files.append(weakref.ref(array))

    def allocate(self, shape: tuple[int, ...], *, workspace: int | None = None) -> np.ndarray:
        """Allocate and register an output before filling it."""
        progress.check_canceled()
        array = host_array(shape, workspace=workspace)
        self.own(array)
        return array

    def stack(
        self, shape: tuple[int, ...], *, workspace: int | None = None
    ) -> np.ndarray | WorkArray:
        """Allocate and register an output to fill with :func:`store`; :func:`mapped` returns it."""
        progress.check_canceled()
        array = host_array(shape, workspace=workspace, mapped=False)
        self.own(array)
        return array


@contextmanager
def discard_failed_outputs() -> Generator[HostOutputs]:
    """Release the producer's temporary file mappings on error, even with a live traceback."""
    outputs = HostOutputs()
    try:
        yield outputs
    except BaseException:
        for ref in outputs.files:
            close_work_file(ref())
        raise


@overload
def host_array(
    shape: tuple[int, ...],
    *,
    dtype: DTypeLike = ...,
    copies: float = ...,
    workspace: int | None = ...,
    mapped: Literal[True] = ...,
) -> np.ndarray: ...


@overload
def host_array(
    shape: tuple[int, ...],
    *,
    dtype: DTypeLike = ...,
    copies: float = ...,
    workspace: int | None = ...,
    mapped: Literal[False],
) -> np.ndarray | WorkArray: ...


def host_array(
    shape: tuple[int, ...],
    *,
    dtype: DTypeLike = np.float32,
    copies: float = 1,
    workspace: int | None = None,
    mapped: bool = True,
) -> np.ndarray | WorkArray:
    """A zeroed C-ordered array: in memory, or a temporary file when it is large.

    The default reserves half the available host or job memory. A producer
    with bounded batches can supply its estimated workspace in bytes instead.
    At least one eighth stays free for runtime and subsequent work. If the
    allocation would exceed that budget, it uses an unlinked file in the
    standard temporary directory (``TMPDIR``): a mapped ``np.memmap``, or with
    ``mapped=False`` a :class:`WorkArray` to fill before mapping it.
    """
    available = host_available_memory_bytes()
    need = copies * math.prod(shape) * np.dtype(dtype).itemsize
    limit = resident_limit.get()
    large = limit is not None and need > limit
    if available is not None:
        reserve = available // 2 if workspace is None else max(available // 8, workspace)
        large |= need > available - reserve
    if large and not mapped:
        return WorkArray.create(shape, Path(tempfile.gettempdir()), dtype)
    return host_volume(shape, Path(tempfile.gettempdir()) if large else None, dtype=dtype)


# A host stack being filled: in memory, or a temporary file not yet mapped.
type HostStack = np.ndarray | WorkArray


def mapped(array: HostStack) -> np.ndarray:
    """``array`` as a NumPy array: a work array is mapped from its file."""
    return array.mapped() if isinstance(array, WorkArray) else array


def selected_stack(
    source: _ViewSource,
    ids: np.ndarray[tuple[int, ...], np.dtype[np.int64]],
    *,
    batch_bytes: int = 32 << 20,
) -> np.ndarray:
    """Copy selected frames in acquisition order, bounding resident and temporary memory."""
    target = host_array((len(ids), *source.shape[1:]), dtype=source.dtype)
    batch = max(1, batch_bytes // (math.prod(source.shape[1:]) * source.dtype.itemsize))
    for first in range(0, len(ids), batch):
        progress.check_canceled()
        group = ids[first : first + batch]
        if hasattr(source, "frames_at"):
            target[first : first + len(group)] = source[group]
        else:
            for row, view in enumerate(group, first):
                target[row] = source[int(view)]
        if isinstance(source, np.ndarray):
            release_planes(source, int(group[0]), int(group[-1]) + 1)
        release_planes(target, first, first + len(group))
    return target


def host_volume(
    shape: tuple[int, ...], directory: Path | None = None, *, dtype: DTypeLike = np.float32
) -> np.ndarray:
    """A zeroed C-ordered array (FP32 by default): in memory, or a temporary file in ``directory``.

    The temporary file is unlinked immediately. An open descriptor keeps it
    available for slab I/O until the array is released.
    A file is made only when ``directory`` has room for all of it: a mapped page
    written past a full disk would end the process with a bus error.

    Raises
    ------
    MemoryError
        If ``directory`` has less free space than the array needs.
    """
    if directory is None:
        # Anonymous pages, zero and populated as they are written: no NumPy arena and no
        # eager huge-page advice (712cab8e: host FBP 16.1 s against 22.1 s on I12).
        size = max(1, math.prod(shape) * np.dtype(dtype).itemsize)
        storage = _AnonymousPages(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        return np.ndarray(shape, dtype, buffer=storage, order="C")
    _require_room(shape, directory, dtype)
    with tempfile.NamedTemporaryFile(dir=directory) as handle:
        array = np.memmap(handle.name, dtype, "w+", shape=shape, order="C")
        descriptor = os.open(handle.name, os.O_RDWR)
    _DESCRIPTORS[id(array)] = descriptor
    _ = weakref.finalize(array, _close_descriptor, id(array))
    return array


class _WorkFile:
    """The open file and allocated byte range of a host array."""

    def __init__(self, descriptor: int, path: str, offset: int, shape: tuple[int, ...]) -> None:
        self.descriptor, self.path, self.offset, self.shape = descriptor, path, offset, shape
        self.close = weakref.finalize(self, os.close, descriptor)


class WorkArray:
    """A C-ordered file allocation, or a window of it, accessed by byte position.

    A producer fills the file with :func:`store` and reads it with :func:`fetch`.
    Mapping the file while writes are in progress can more than double write time
    on a parallel filesystem. :meth:`mapped` opens the NumPy view at handoff.
    """

    def __init__(self, file: _WorkFile, layout: np.ndarray, origin: int) -> None:
        self.file, self.layout, self.origin = file, layout, origin

    @classmethod
    def from_file(
        cls, descriptor: int, path: str, offset: int, shape: tuple[int, ...], dtype: DTypeLike
    ) -> WorkArray:
        """Take ownership of an open descriptor for an already allocated contiguous array."""
        file = _WorkFile(descriptor, path, offset, shape)
        dtype = np.dtype(dtype)
        strides = tuple(dtype.itemsize * math.prod(shape[i + 1 :]) for i in range(len(shape)))
        # Only the shape, strides and addresses describe the allocation. Never read this view.
        layout = np.lib.stride_tricks.as_strided(
            np.zeros(1, dtype), shape, strides, writeable=False
        )
        return cls(file, layout, layout.ctypes.data)

    @classmethod
    def create(cls, shape: tuple[int, ...], directory: Path, dtype: DTypeLike) -> WorkArray:
        """A zeroed array of ``shape`` in a new unlinked file in ``directory``, which has room."""
        dtype = np.dtype(dtype)
        _require_room(shape, directory, dtype)
        with tempfile.NamedTemporaryFile(dir=directory, prefix="tomojax-") as stream:
            os.ftruncate(stream.fileno(), max(1, math.prod(shape) * dtype.itemsize))
            return cls.from_file(os.dup(stream.fileno()), stream.name, 0, shape, dtype)

    @property
    def shape(self) -> tuple[int, ...]:
        """The window's shape."""
        return self.layout.shape

    @property
    def dtype(self) -> np.dtype:
        """The element type."""
        return self.layout.dtype

    @property
    def size(self) -> int:
        """The number of elements in the window."""
        return int(self.layout.size)

    @property
    def nbytes(self) -> int:
        """The bytes in the window."""
        return int(self.layout.nbytes)

    def __len__(self) -> int:
        return len(self.layout)

    def __getitem__(self, key: int | slice | tuple[int | slice, ...]) -> WorkArray:
        window = self.layout[key]
        if not isinstance(window, np.ndarray) or not window.ndim:
            raise TypeError("a window of a work array keeps at least one axis")
        return WorkArray(self.file, window, self.origin)

    @property
    def offset(self) -> int:
        """The file byte of the window's first element."""
        return self.file.offset + self.layout.ctypes.data - self.origin

    def check_destination(self, source: object) -> None:
        """Verify the open file is distinct from live scan inputs and mapped projection data."""
        from tomojax.core.input_files import check_output

        stat = os.fstat(self.file.descriptor)
        identity = stat.st_dev, stat.st_ino
        check_output(None, field="out", identity=identity)
        backing = mapping_owner(source)
        if backing is not None and file_identity(backing) in (None, identity):
            raise ValueError("memory-mapped input and output require separate files")

    def blocks(self) -> Iterator[tuple[int, np.ndarray]]:
        """Read consecutive planes into bounded host buffers, with their starting indices."""
        depth = max(1, (64 << 20) // max(1, math.prod(self.shape[1:]) * self.dtype.itemsize))
        for first in range(0, len(self), depth):
            window = self[first : first + depth]
            yield first, fetch(window, np.empty(window.shape, self.dtype))

    def mapped(self) -> np.memmap:
        """Map the whole allocation when a consumer needs a NumPy view."""
        if self.offset != self.file.offset or self.shape != self.file.shape:
            raise ValueError("only a whole work array is mapped")
        with os.fdopen(os.dup(self.file.descriptor), "r+b") as handle:
            array = FileMapping(handle, self.dtype, "r+", offset=self.offset, shape=self.shape)
        array.filename = self.file.path
        return array


def _close_descriptor(key: int) -> None:
    descriptor = _DESCRIPTORS.pop(key, None)
    if descriptor is not None:
        os.close(descriptor)


def close_work_file(array: object) -> None:
    """Close a discarded private mapped volume even if an exception retains its frame."""
    if isinstance(array, WorkArray):
        _ = array.file.close()
        return
    if isinstance(array, np.memmap) and id(array) in _DESCRIPTORS:
        _close_descriptor(id(array))
        mapping = array.base
        assert isinstance(mapping, mmap.mmap)
        mapping.close()


def _require_room(shape: tuple[int, ...], directory: Path, dtype: DTypeLike = np.float32) -> None:
    """Raise a plain error when ``directory`` cannot hold an array of ``shape`` and ``dtype``."""
    need = math.prod(shape) * np.dtype(dtype).itemsize
    free = shutil.disk_usage(directory).free
    if need <= free:
        return
    available = host_available_memory_bytes()
    memory = "an unknown amount" if available is None else f"{available / 2**30:.1f} GiB"
    raise MemoryError(
        f"a {' x '.join(map(str, shape))} {np.dtype(dtype).name} array needs "
        f"{need / 2**30:.1f} GiB; "
        f"host memory has {memory} available, so it is held in a temporary file in "
        f"{directory}, which has {free / 2**30:.1f} GiB free. Set TMPDIR to a directory "
        "on a disk with room (a RAM disk such as /tmp on some systems is memory, not "
        "disk), or make the array smaller: binning=, fewer views "
        "(tj.load_frames(path).selected(...)), or a smaller grid."
    )


def _owned_descriptor(array: np.ndarray) -> int | None:
    """Find owned file storage through mapped and ordinary NumPy views."""
    current: object = array
    while isinstance(current, np.ndarray):
        descriptor = _DESCRIPTORS.get(id(current))
        if descriptor is not None:
            return descriptor
        current = current.base
    return None


def mapped_file_offset(address: int, file: os.stat_result) -> int | None:
    """Byte offset of a mapped address in the same open file."""
    region = _mapped_region(address)
    return region.offset if region and region.identity == (file.st_dev, file.st_ino) else None


def _buffer_region(backing: mmap.mmap) -> MappedRegion | None:
    return _mapped_region(np.frombuffer(backing, np.uint8).ctypes.data, backing=backing)


def file_identity(array: np.memmap | mmap.mmap) -> tuple[int, int] | None:
    """Identify the open file behind a mapping, independently of its current name.

    On Linux, pins matching ``/proc/self/fd`` entries with ``O_PATH`` before
    checking link target and inode so concurrent slab verification stays
    reliable after renames without disturbing POSIX record locks.
    """
    if isinstance(array, mmap.mmap):
        region = _buffer_region(array)
        return region.identity if region else None
    root = array
    while isinstance(root.base, np.memmap):
        root = root.base
    if isinstance(root, FileMapping):
        stat = root.opened
    elif (descriptor := _owned_descriptor(array)) is not None:
        stat = os.fstat(descriptor)
    else:
        region = _mapped_region(array.ctypes.data)
        return region.identity if region else None
    return stat.st_dev, stat.st_ino


def slab_file(array: np.ndarray) -> tuple[int, int] | None:
    """A new descriptor for a C-ordered memmap's file, and the offset of its first byte.

    The caller closes the descriptor. Return None if the file cannot be verified.
    """
    owner = mapped_storage(array)
    if owner is None or owner.mode == "c" or not array.flags.c_contiguous:
        return None
    mapping = getattr(owner, "_mmap", None)
    if not isinstance(mapping, mmap.mmap):
        return None
    # Hand dirty shared pages to the file before the fd starts its slab reads.
    # A network filesystem may otherwise return the previous contents to preadv.
    mapping.flush()
    if (kept := _owned_descriptor(array)) is not None:
        descriptor = os.dup(kept)
    elif owner.filename is not None:
        try:
            descriptor = os.open(owner.filename, os.O_RDWR)
        except FileNotFoundError:
            return None  # The mapping still addresses its original file.
        stat = os.fstat(descriptor)
        if file_identity(owner) != (stat.st_dev, stat.st_ino):
            os.close(descriptor)
            return None
    else:
        return None
    start = owner.offset - owner.offset % mmap.ALLOCATIONGRANULARITY
    return descriptor, start + array.ctypes.data - np.frombuffer(mapping, np.uint8).ctypes.data


def read_at(descriptor: int, out: np.ndarray, position: int, *, drop: bool = False) -> None:
    """Fill the contiguous ``out`` from the file at byte ``position``.

    With ``drop``, advise the OS to discard cached pages where supported.
    """
    view, done = memoryview(out).cast("B"), 0
    while done < len(view):
        count = os.preadv(descriptor, [view[done:]], position + done)
        if count == 0:
            raise EOFError(f"volume file ends before byte {position + len(view)}")
        done += count
    if drop and hasattr(os, "posix_fadvise"):
        os.posix_fadvise(descriptor, position, len(view), os.POSIX_FADV_DONTNEED)


def write_at(descriptor: int, block: np.ndarray, position: int, *, drop: bool = False) -> None:
    """Write the contiguous ``block`` to the file at byte ``position``.

    A large block is written in pieces at once, each through its own opening of
    the file: a parallel file system can stream each open file at a fraction of
    its bandwidth (GPFS, once its cache holds the data just read: 1.3 GB/s for
    one, 4 GB/s for eight). With ``drop``, sync the writes before returning and
    advise the OS to discard cached pages where supported.
    """
    view = memoryview(block).cast("B")
    pieces = range(0, len(view), _WRITE_PIECE)
    if len(pieces) == 1 or not _PROC_FD.is_dir():
        _write_all(descriptor, view, position)
    else:
        path = _PROC_FD / str(descriptor)

        def piece(start: int) -> None:
            opened = os.open(path, os.O_WRONLY)
            try:
                _write_all(opened, view[start : start + _WRITE_PIECE], position + start)
            finally:
                os.close(opened)

        for done in [_PIECE_WRITERS.submit(piece, start) for start in pieces]:
            done.result()
    if drop:
        (os.fdatasync if hasattr(os, "fdatasync") else os.fsync)(descriptor)
    if drop and hasattr(os, "posix_fadvise"):
        os.posix_fadvise(descriptor, position, len(view), os.POSIX_FADV_DONTNEED)


_PROC_FD = Path("/proc/self/fd")
_WRITE_PIECE = 16 << 20
_PIECE_WRITERS = ThreadPoolExecutor(8, thread_name_prefix="tomojax-pwrite")


def _write_all(descriptor: int, view: memoryview, position: int) -> None:
    done = 0
    while done < len(view):
        done += os.pwrite(descriptor, view[done:], position + done)


def _work_file(array: np.ndarray) -> tuple[int, int] | None:
    """The descriptor of the work file under ``array``, and the file byte of its first element."""
    current: object = array
    while isinstance(current, np.ndarray):
        descriptor = _DESCRIPTORS.get(id(current))
        if descriptor is not None:
            offset = int(getattr(current, "offset", 0))
            return descriptor, offset + array.ctypes.data - current.ctypes.data
        current = current.base
    return None


def contiguous_output(array: np.ndarray) -> tuple[int, int] | None:
    """File descriptor and byte position for a contiguous writable slab, if available."""
    if not array.flags.c_contiguous or not array.flags.writeable or not array.size:
        return None
    if (owned := _work_file(array)) is not None:
        return owned
    owner = mapped_storage(array)
    if owner is None or owner.mode not in {"w+", "r+"} or owner.filename is None:
        return None
    return mapped_writer(owner, array)


def _runs(array: np.ndarray) -> tuple[int, list[int]]:
    """The bytes of each contiguous run of ``array`` and where each run starts, relative to it."""
    shape, strides, size = array.shape, array.strides, array.itemsize
    lead = len(shape)
    # An axis of one element has no stride to keep.
    while lead and (strides[lead - 1] == size or shape[lead - 1] == 1):
        size *= shape[lead - 1]
        lead -= 1
    starts = [
        sum(i * stride for i, stride in zip(index, strides[:lead], strict=True))
        for index in np.ndindex(*shape[:lead])
    ]
    return size, starts


def store(target: np.ndarray | WorkArray, values: np.ndarray) -> None:
    """``target[...] = values``; a work volume's file is written directly, not through its mapping.

    Writing through a shared mapping faults every page in and leaves the kernel to
    write it back, which on a parallel file system is many times slower than
    writing the file. Readers of the mapping see the written values.
    """
    if isinstance(target, WorkArray):
        found = (target.file.descriptor, target.offset)
        layout = target.layout
    else:
        if not target.flags.writeable or np.may_share_memory(target, values):
            target[...] = values
            return
        found = contiguous_output(target) or _work_file(target)
        if found is None:
            target[...] = values
            return
        layout = target
    # Validate broadcasting before the first write can reach a neighboring slab.
    values = np.broadcast_to(values, target.shape)
    if not values.size:
        return
    descriptor, first = found
    _, starts = _runs(layout)
    flat = np.ascontiguousarray(values, target.dtype).reshape(len(starts), -1)
    for run, start in zip(flat, starts, strict=True):
        write_at(descriptor, run, first + start)


def fetch(source: np.ndarray | WorkArray, out: np.ndarray) -> np.ndarray:
    """Copy ``source`` into the C-ordered ``out``; a work volume's file is read directly.

    Values written through the work volume's mapping are handed to the file
    first. Returns ``out``.
    """
    if isinstance(source, WorkArray):
        found = (source.file.descriptor, source.offset) if source.size else None
        layout = source.layout
    else:
        found, layout = _work_file(source) if source.size else None, source
    if found is None:
        assert isinstance(source, np.ndarray)
        np.copyto(out, source)
        return out
    descriptor, first = found
    size, starts = _runs(layout)
    mapping = getattr(mapped_storage(source), "_mmap", None)
    if mapping is not None:
        relative = layout.ctypes.data - np.frombuffer(mapping, np.uint8).ctypes.data
        low = relative + min(starts)
        low -= low % mmap.PAGESIZE
        mapping.flush(low, relative + max(starts) + size - low)
    for run, start in zip(out.reshape(len(starts), -1), starts, strict=True):
        read_at(descriptor, run, first + start)
    return out


# Bytes a task, and bytes kept in flight, for gathering views of a host stack.
_GATHER_BYTES = 16 << 20
_GATHER_IN_FLIGHT = 256 << 20


def gather_views(
    stack: np.ndarray | ProjectionSource,
    views: Sequence[int] | np.ndarray,
    rows: slice | None = None,
) -> np.ndarray:
    """``stack[views, rows]`` (every row when ``rows`` is None) as a new array.

    Each view is a read of its own, except that runs of consecutive whole views are
    read together, in pieces of about 16 MiB. A stack in a work file is read by
    position (:func:`fetch`): reading it through its mapping a few rows at a time
    stalls on a parallel file system.
    """
    rows = slice(None) if rows is None else rows
    if isinstance(stack, ProjectionSource):
        return stack[np.asarray(views, np.int64), rows]
    ids = list(map(int, np.asarray(views, np.int64)))
    nv = np.size(stack, 1)
    window = rows.indices(nv)
    out = np.empty((len(ids), len(range(*window)), *stack.shape[2:]), stack.dtype)
    if not out.size:
        return out
    # Only whole views follow one another in storage.
    step = max(1, _GATHER_BYTES * len(ids) // out.nbytes) if window == (0, nv, 1) else 1
    pieces: list[tuple[int, int, int]] = []
    at = 0
    while at < len(ids):
        count = 1
        while count < step and at + count < len(ids) and ids[at + count] == ids[at] + count:
            count += 1
        pieces.append((ids[at], at, count))
        at += count

    def copy(first: int, at: int, count: int) -> None:
        _ = fetch(stack[first : first + count, rows], out[at : at + count])

    # A parallel file system answers each read after milliseconds, so pieces of a few
    # hundred KiB need a hundred or more reads at once to near its bandwidth: keep
    # about 256 MiB in flight. At most a thread per MiB read and four per core, and
    # no more stacks than the memory this process may still allocate holds.
    import resource
    import threading

    wanted = -(-_GATHER_IN_FLIGHT * len(pieces) // out.nbytes)
    room = host_available_memory_bytes()
    soft = resource.getrlimit(resource.RLIMIT_STACK)[0]
    stack_bytes = threading.stack_size() or (2 << 20 if soft == resource.RLIM_INFINITY else soft)
    threads = min(
        len(pieces),
        wanted,
        -(-out.nbytes // (1 << 20)),
        4 * usable_cores(),
        len(pieces) if room is None else room // (4 * stack_bytes),
    )
    if threads <= 1:
        for piece in pieces:
            copy(*piece)
        return out
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(threads) as pool:
        for done in [pool.submit(copy, *piece) for piece in pieces]:
            done.result()
    return out


def release(array: object, start: int = 0, stop: int | None = None) -> None:
    """Unmap the pages of bytes ``[start, stop)`` of a memmap's mapping from this process.

    The page cache keeps their contents; this only stops them counting as this
    process's resident memory. Other arrays are left alone.
    """
    mapping = getattr(array, "_mmap", None)
    # Dropping private dirty pages of a copy-on-write input would undo its edits.
    if mapping is None or getattr(array, "mode", None) == "c":
        return
    first = start - start % mmap.PAGESIZE
    mapping.madvise(mmap.MADV_DONTNEED, first, min(len(mapping), stop or len(mapping)) - first)


def release_planes(array: np.ndarray, z0: int, z1: int) -> None:
    """:func:`release` consecutive mapped planes, including a cropped detector window."""
    owner = mapped_storage(array)
    if owner is None:
        return
    mapping = getattr(owner, "_mmap", None)
    if mapping is None or not hasattr(mapping, "madvise"):
        return
    planes = array[z0:z1, :, :]
    if not planes.size:
        return
    # A crop can leave gaps between rows and planes. Evict their address range
    # only when the planes are stored one after another in the file.
    plane_start, plane_stop = np.lib.array_utils.byte_bounds(planes[0])
    if abs(planes.strides[0]) < plane_stop - plane_start:
        return
    start, stop = np.lib.array_utils.byte_bounds(planes)
    base = np.frombuffer(mapping, np.uint8).ctypes.data
    release(owner, start - base, stop - base)


def fill[T: (np.ndarray, CuPyValue)](
    target: T, initial: float | np.ndarray | jax.Array | None, *, depth: int = 32
) -> T:
    """Copy ``initial`` (a volume, a constant, or zero for None) into ``target`` by slabs.

    Memory-mapped pages of both are released after each slab, so a volume
    larger than memory can be initialized. Shared storage is left as it is.
    Returns ``target``.
    """
    if isinstance(initial, np.ndarray) and np.shares_memory(initial, target):
        return target
    if isinstance(target, np.ndarray) and mapped_storage(target) is not None:
        plane_bytes = math.prod(target.shape[1:]) * target.itemsize
        depth = min(depth, max(1, (64 << 20) // max(1, plane_bytes)))
    if initial is None:
        initial = 0.0
    for z0 in range(0, target.shape[0], depth):
        z1 = min(target.shape[0], z0 + depth)
        values = (
            initial if isinstance(initial, float | int) or initial.ndim == 0 else initial[z0:z1]
        )
        if isinstance(target, np.ndarray):
            store(target[z0:z1], np.asarray(values))
        else:
            target[z0:z1] = values
        if isinstance(initial, np.ndarray) and initial.ndim:
            release_planes(initial, z0, z1)
        if isinstance(target, np.ndarray):
            release_planes(target, z0, z1)
    return target


def check_rows(
    data: np.ndarray | ProjectionSource, context: str, *, nonnegative: bool = False
) -> None:
    """Raise unless every measurement is finite in FP32 (and nonnegative), a few views at a time.

    A memory-mapped stack's pages are released as they are checked.
    """
    from tomojax.errors import InvalidParameter

    for first in range(0, data.shape[0], 16):
        progress.check_canceled()
        block = np.asarray(data[first : first + 16], np.float32)
        if not np.isfinite(block).all() or (nonnegative and block.min() < 0):
            kind = "finite and nonnegative" if nonnegative else "finite in FP32"
            raise InvalidParameter("source", f"{context}: projections must be {kind}")
        release(data)
