"""Locate an open file and its byte offset from a Linux virtual memory mapping."""

from __future__ import annotations

from contextlib import suppress
import mmap
import os
from pathlib import Path
from threading import Lock
from typing import NamedTuple
import weakref

import numpy as np


def _mapped_file_stat(bounds: str, backing: mmap.mmap | None) -> os.stat_result | None:
    """Stat the mapping's open file, including when its directory entry was replaced."""
    mapped = Path("/proc/self/map_files") / bounds
    try:
        return mapped.stat()
    except PermissionError:
        # Unprivileged Linux permits readlink on our mapping but can deny stat.
        # NumPy's mmap retains an open descriptor for the same directory entry.
        name = mapped.readlink()
        if backing is not None:
            # Python's mmap also supports trackfd=False. size() requires its
            # retained descriptor, so an unrelated open file cannot stand in.
            _ = backing.size()
    found = None
    for fd in Path("/proc/self/fd").iterdir():
        try:
            if fd.readlink() != name:
                continue
            # Recheck the name after pinning the slot: another thread can reuse
            # it. Closing an O_PATH handle preserves the process's record locks.
            pinned = os.open(fd, os.O_PATH)
        except FileNotFoundError:
            continue
        try:
            if Path(f"/proc/self/fd/{pinned}").readlink() != name:
                continue
            stat = os.fstat(pinned)
        finally:
            os.close(pinned)
        if found is not None and not os.path.samestat(found, stat):
            return None  # Distinct open generations can have the same deleted name.
        found = stat
    return found if mapped.readlink() == name else None


class MappedRegion(NamedTuple):
    identity: tuple[int, int] | None
    offset: int
    file_backed: bool
    shared: bool


def mapped_region(address: int, *, backing: mmap.mmap | None = None) -> MappedRegion | None:
    """Backing file, byte offset and write-through status of a virtual address."""
    try:
        with Path("/proc/self/maps").open() as regions:
            for line in regions:
                bounds, permissions, offset, _, inode, *_ = line.split(maxsplit=5)
                low, high = (int(value, 16) for value in bounds.split("-"))
                if low <= address < high:
                    # The device in maps is the superblock device. On Btrfs it
                    # differs from the subvolume device returned by stat/fstat.
                    identity = None
                    with suppress(OSError):
                        stat = _mapped_file_stat(bounds, backing)
                        if stat is not None:
                            identity = stat.st_dev, stat.st_ino
                    return MappedRegion(
                        identity,
                        int(offset, 16) + address - low,
                        inode != "0",
                        permissions.endswith("s"),
                    )
    except OSError:
        pass
    return None


# Borrowed NumPy mappings keep their own descriptor private. Retain one write
# descriptor until the mmap dies, including across simultaneous slab writers.
_WRITERS: weakref.WeakKeyDictionary[mmap.mmap, tuple[int, int]] = weakref.WeakKeyDictionary()
_writer_lock = Lock()


def mapped_writer(owner: np.memmap, array: np.ndarray) -> tuple[int, int] | None:
    """Locate a shared output byte in a verified file held for the mapping's lifetime."""
    mapping = getattr(owner, "_mmap", None)
    if not isinstance(mapping, mmap.mmap) or not hasattr(os, "O_PATH") or owner.filename is None:
        return None
    base = np.frombuffer(mapping, np.uint8).ctypes.data
    relative = array.ctypes.data - base
    if relative < 0 or relative + array.nbytes > len(mapping):
        return None
    with _writer_lock:
        writer = _WRITERS.get(mapping)
        if writer is None:
            region = mapped_region(base, backing=mapping)
            if region is None or not region.shared or region.identity is None:
                return None
            # Pin the name before checking its identity. Closing an O_PATH
            # handle on a replaced file cannot release the caller's record locks.
            try:
                pinned = os.open(owner.filename, os.O_PATH)
                try:
                    stat = os.fstat(pinned)
                    if region.identity != (stat.st_dev, stat.st_ino):
                        return None
                    descriptor = os.open(f"/proc/self/fd/{pinned}", os.O_WRONLY)
                finally:
                    os.close(pinned)
            except OSError:
                return None
            _ = weakref.finalize(mapping, os.close, descriptor)
            writer = descriptor, region.offset
            _WRITERS[mapping] = writer
    return writer[0], writer[1] + relative
