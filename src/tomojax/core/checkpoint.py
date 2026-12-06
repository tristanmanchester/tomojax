"""Saved state that lets a long run stop and resume where it stopped.

A run's checkpoint is a directory. ``checkpoint.json`` names the run (digests of
its operation, settings and input) and lists the saved entries; each entry is a
``state-NNNNNN`` directory of ``.npy`` arrays and a record of scalars in the
manifest. A save writes a new entry directory, replaces ``checkpoint.json`` in
one step and only then deletes the entry it superseded, so a kill at any moment
leaves the previous state usable.

A checkpointed loop saves at a boundary (an iteration, a slab, an alignment step)
once :data:`INTERVAL` seconds, and :data:`SAVE_SHARE` times the last save's
duration, have passed since the last save. After SIGTERM, or a cancel through the
watching :class:`~tomojax.progress.Control`, it saves at its next boundary and
raises :class:`~tomojax.errors.Canceled` naming the checkpoint. SIGTERM outside a
checkpointed loop ends the process as it would without a checkpoint. A finished
slab is saved when it finishes. The owner of a checkpoint removes it when the run
completes.

``checkpoint.json`` also describes the run for a reader: its operation, method,
input file and version, how it was requested (a command line, or a worker
operation and its inputs' provenance), and when it was created and last saved.
:func:`describe` reports it.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass
from datetime import UTC, datetime
import fcntl
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import re
import shutil
import signal
import threading
from time import monotonic
from typing import TYPE_CHECKING, NamedTuple, Protocol, Required, TypedDict, runtime_checkable
import zlib

import numpy as np

from tomojax import progress
from tomojax.core.files import replaced_when_complete
from tomojax.core.host_volume import HostStack, WorkArray, mapped_storage, store
from tomojax.core.input_files import check_checkpoint, publishing
from tomojax.core.projections import ProjectionSource
from tomojax.errors import Canceled, InvalidParameter

if TYPE_CHECKING:
    from types import FrameType

    from tomojax.core.json_values import JsonValue

INTERVAL = 600.0
"""Least seconds between two periodic saves."""
SAVE_SHARE = 20.0
"""Least multiple of the last save's duration between two periodic saves (5% overhead)."""

_FORMAT = 1
_MANIFEST = "checkpoint.json"
_LOCK = "checkpoint.lock"
_ENTRY = "state-"
_MAPPED = 2**20  # arrays larger than this many bytes are memory-mapped when loaded
_SAMPLE = 2**20  # elements of each sampled array slice in a digest


class _Entry(TypedDict):
    directory: str
    arrays: int
    record: dict[str, JsonValue]


class _Manifest(TypedDict, total=False):
    format: Required[int]
    identity: Required[dict[str, str] | None]
    entries: Required[dict[str, _Entry]]
    next: Required[int]
    run: dict[str, JsonValue]
    request: JsonValue
    created: str
    saved: str


@dataclass(frozen=True)
class Saved:
    """A saved entry: its arrays (read-only, large ones memory-mapped) and its scalars."""

    arrays: tuple[np.ndarray, ...]
    record: dict[str, JsonValue]

    def scalars[T](self, kind: Callable[..., T]) -> T:
        """The saved scalars as ``kind``, the named tuple they were saved from."""
        return kind(**self.record)


def _host(value: object) -> np.ndarray:
    """A host array for a NumPy, JAX or CuPy array or scalar."""
    if isinstance(value, np.ndarray):
        return value
    get = getattr(value, "get", None) if type(value).__module__.startswith("cupy") else None
    array: np.ndarray = np.asarray(value if get is None else get())
    return array


def _scalar(value: object) -> object:
    """A NumPy or JAX scalar in a record as the Python number it holds."""
    item = getattr(value, "item", None)
    if item is None:
        raise TypeError(f"a checkpoint record cannot hold {type(value).__name__}")
    return item()


def _read(manifest: Path) -> _Manifest:
    record: _Manifest = json.loads(manifest.read_text())
    return record


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _remove_directory(path: Path) -> None:
    with publishing(path, field="checkpoint"):
        shutil.rmtree(path, ignore_errors=True)


class Session:
    """One checkpoint directory, locked by this process while the run is open."""

    def __init__(self, path: Path, request: JsonValue = None) -> None:
        check_checkpoint(path)
        manifest = path / _MANIFEST
        if path.is_dir() and not manifest.exists() and any(p.name != _LOCK for p in path.iterdir()):
            raise InvalidParameter(
                "checkpoint",
                f"{path} holds files but no TomoJAX checkpoint: choose a new or empty directory",
            )
        path.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = os.open(path / _LOCK, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(self._lock)
            raise InvalidParameter("checkpoint", f"{path} is in use by another process") from None
        self.manifest: _Manifest = (
            _read(manifest)
            if manifest.exists()
            else {"format": _FORMAT, "identity": None, "entries": {}, "next": 0}
        )
        if self.manifest.get("format") != _FORMAT:
            os.close(self._lock)
            raise InvalidParameter("checkpoint", f"{path} holds a checkpoint of another format")
        referenced = {entry["directory"] for entry in self.manifest["entries"].values()}
        for entry in path.glob(_ENTRY + "*"):
            if entry.name not in referenced:  # written by a save a kill interrupted
                _remove_directory(entry)
        self.guard = threading.RLock()
        self.work_files: set[Path] = set()
        self.kept = False
        self.loops = 0
        self.stop: int | None = None
        self.saved_at, self.save_seconds = monotonic(), 0.0
        self.counters: dict[str, int] = {}
        self.request = request
        # A cancel through the watch saves at the next boundary, as SIGTERM does.
        self.control = progress.active_control()

    def bind(self, identity: Mapping[str, str], run: Mapping[str, JsonValue]) -> None:
        """Adopt ``identity`` for a new checkpoint, or check that it is the saved run's.

        A new checkpoint also records ``run``, its readable description, and the
        request that started it.
        """
        with self.guard:
            known = self.manifest["identity"]
            if known is None:
                self.manifest.update(
                    identity=dict(identity), run=dict(run), request=self.request, created=_now()
                )
                self._write_manifest()
            elif known != dict(identity):
                differ = [
                    k
                    for k in sorted(known.keys() | identity.keys())
                    if known.get(k) != identity.get(k)
                ]
                raise InvalidParameter(
                    "checkpoint",
                    f"{self.path} holds the checkpoint of another run (its {', '.join(differ)} "
                    "differ): remove it, or choose another directory",
                )

    def claim(self, kind: str) -> str:
        """The next key of this kind: the same sequence in every run of the same work."""
        with self.guard:
            count = self.counters.get(kind, 0)
            self.counters[kind] = count + 1
        return f"{kind}-{count}"

    def keys(self, prefix: str) -> list[str]:
        """Saved keys starting with ``prefix``."""
        return [key for key in self.manifest["entries"] if key.startswith(prefix)]

    def load(self, key: str) -> Saved | None:
        """The entry saved under ``key``, if any."""
        entry = self.manifest["entries"].get(key)
        if entry is None:
            return None
        directory = self.path / entry["directory"]
        arrays: list[np.ndarray] = []
        for index in range(entry["arrays"]):
            file = directory / f"{index}.npy"
            mapped = file.stat().st_size > _MAPPED
            arrays.append(np.load(file, mmap_mode="r" if mapped else None, allow_pickle=False))
        return Saved(tuple(arrays), entry["record"])

    def save(self, key: str, arrays: Iterable[object], record: Mapping[str, JsonValue]) -> None:
        """Replace the entry ``key``: new files first, then the manifest, then the old files."""
        start = monotonic()
        with self.guard:
            name = f"{_ENTRY}{self.manifest['next']:06d}"
            self.manifest["next"] += 1
            directory = self.path / name
            directory.mkdir()
            previous = self.manifest["entries"].get(key)
            try:
                count = 0
                for count, value in enumerate(arrays, start=1):
                    host = _host(value)
                    file = directory / f"{count - 1}.npy"
                    with (
                        replaced_when_complete(file, "a checkpoint") as part,
                        part.open("wb") as stream,
                    ):
                        np.lib.format.write_array(stream, host, allow_pickle=False)
                    del host
                _fsync_directory(directory)
                entry: _Entry = {"directory": name, "arrays": count, "record": dict(record)}
                self.manifest["entries"][key] = entry
                self.manifest["saved"] = _now()
                self._write_manifest()
            except BaseException:
                if previous is None:
                    _ = self.manifest["entries"].pop(key, None)
                else:
                    self.manifest["entries"][key] = previous
                _remove_directory(directory)
                raise
            if previous is not None:
                _remove_directory(self.path / previous["directory"])
        self.saved_at = monotonic()
        self.save_seconds = self.saved_at - start

    def discard(self, key: str) -> None:
        """Remove the entry ``key``."""
        with self.guard:
            entry = self.manifest["entries"].pop(key)
            self._write_manifest()
            _remove_directory(self.path / entry["directory"])

    def _write_manifest(self) -> None:
        with replaced_when_complete(self.path / _MANIFEST, "a checkpoint record") as part:
            _ = part.write_text(json.dumps(self.manifest, default=_scalar))
        _fsync_directory(self.path)

    def canceled(self) -> bool:
        """Whether the run's watch asked it to stop."""
        return self.control is not None and self.control.canceled

    def due(self) -> bool:
        """Whether a loop at a boundary should save now."""
        wait = max(INTERVAL, SAVE_SHARE * self.save_seconds)
        stopping = self.stop is not None or self.canceled()
        return stopping or monotonic() - self.saved_at >= wait

    def stopped(self, reason: str) -> Canceled:
        """The error that ends a stopped run, naming this checkpoint."""
        message = f"{reason}: run again with checkpoint {self.path} to resume"
        return Canceled(message, checkpoint=str(self.path))

    def stop_if_requested(self) -> None:
        """Raise :class:`Canceled` once the state is saved after SIGTERM or a cancel."""
        if self.stop is not None:
            raise self.stopped(f"stopped by {signal.Signals(self.stop).name}")
        if self.canceled():
            raise self.stopped("canceled after saving its state")

    @contextmanager
    def looping(self) -> Generator[None]:
        """Within the block, SIGTERM and a cancel wait for the loop's next boundary."""
        with self.guard:
            self.loops += 1
        try:
            with self.control.deferring() if self.control is not None else nullcontext():
                yield
        finally:
            with self.guard:
                self.loops -= 1

    def close(self) -> None:
        """Release the directory, leaving the checkpoint for a later run."""
        os.close(self._lock)

    def remove(self) -> None:
        """Delete the checkpoint's files and, when nothing else is in it, the directory."""
        try:
            with publishing(self.path, field="checkpoint"):
                for entry in self.manifest["entries"].values():
                    _remove_directory(self.path / entry["directory"])
                (self.path / _MANIFEST).unlink(missing_ok=True)
                for path in self.work_files:
                    path.unlink(missing_ok=True)
                (self.path / _LOCK).unlink(missing_ok=True)
                with suppress(OSError):
                    self.path.rmdir()
        finally:
            self.close()


@dataclass(frozen=True)
class _Place:
    session: Session
    prefix: str


_place = ContextVar[_Place | None]("tomojax_checkpoint", default=None)
type _Handler = Callable[[int, FrameType | None], object] | int | signal.Handlers | None


def active() -> bool:
    """Whether the calling context is in a checkpointed run."""
    return _place.get() is not None


def work_file(name: str, *, require_on_resume: bool = False) -> Path | None:
    """A file owned by the active checkpoint until its output is published."""
    place = _place.get()
    if place is None:
        return None
    path = place.session.path / name
    if require_on_resume and not path.is_file() and place.session.keys(""):
        raise InvalidParameter(
            "checkpoint", f"{path} is missing from the saved run; start a new checkpoint."
        )
    place.session.work_files.add(path)
    return path


def _deliver(handler: _Handler, signum: int, frame: FrameType | None) -> None:
    """Act on ``signum`` as ``handler``, the one installed before the checkpoint's, would."""
    if callable(handler):
        _ = handler(signum, frame)
    elif handler != signal.SIG_IGN:
        signal.raise_signal(signum)


@contextmanager
def opened(path: str | os.PathLike[str], *, request: JsonValue = None) -> Generator[Session]:
    """Own the checkpoint at ``path`` for the block, and remove it when the block completes.

    In the main thread, SIGTERM inside a checkpointed loop is held for the loop's
    next boundary, which saves and stops; elsewhere it acts as before. A SIGTERM no
    loop acted on is delivered when the block ends. The checkpoint is kept when
    the block fails, is stopped or calls :func:`keep_checkpoint`; a cancel that
    stops it names the checkpoint. ``request`` records how the run was started (a
    command line, a worker operation) in a new checkpoint.
    """
    session = Session(Path(path).resolve(), request)
    main = threading.current_thread() is threading.main_thread()
    previous: _Handler = signal.getsignal(signal.SIGTERM) if main else None
    handling = main and previous != signal.SIG_IGN

    def terminate(signum: int, frame: FrameType | None) -> None:
        if session.loops:
            session.stop = signum
            return
        _ = signal.signal(signum, previous)
        _deliver(previous, signum, frame)

    if handling:
        _ = signal.signal(signal.SIGTERM, terminate)
    token = _place.set(_Place(session, ""))
    completed = False
    try:
        yield session
        completed = True
    except Canceled as exc:  # canceled outside a loop: the saved state still resumes
        if exc.checkpoint is None and session.manifest["identity"] is not None:
            raise session.stopped("canceled") from exc
        raise
    finally:
        _place.reset(token)
        if handling:
            _ = signal.signal(signal.SIGTERM, previous)
        unused = session.manifest["identity"] is None  # failed before its run began
        if unused or (completed and session.stop is None and not session.kept):
            session.remove()
        else:
            session.close()
    if session.stop is not None and handling:
        _deliver(previous, session.stop, None)


@contextmanager
def checkpointing(
    path: str | os.PathLike[str] | None,
    *,
    described: Mapping[str, object],
    **run: object,
) -> Generator[None]:
    """Run the block in the checkpoint at ``path`` (None: none) of the run ``run`` describes.

    ``run`` holds the parts of the run's :func:`identity`; ``described`` is what a
    reader is told about it (method, settings, input file), arrays by their shape. A
    checkpoint already open at ``path`` (as the command line opens one around
    loading and saving) is joined; otherwise this block owns it.
    """
    if path is None:
        yield
        return
    from tomojax._version import __version__

    operation = run.get("operation")
    summary: dict[str, object] = {"operation": operation, "version": __version__, **described}
    readable = {
        key: _canonical(value, lambda a: {"shape": list(a.shape), "dtype": np.dtype(a.dtype).name})
        for key, value in summary.items()
    }
    place = _place.get()
    if place is not None and place.session.path == Path(path).resolve():
        place.session.bind(identity(**run), readable)
        yield
        return
    with opened(path) as session:
        session.bind(identity(**run), readable)
        yield


def keep_checkpoint() -> None:
    """Keep the open checkpoint when its run ends: the work it records is not complete."""
    place = _place.get()
    if place is not None:
        place.session.kept = True


@contextmanager
def scope(name: str) -> Generator[None]:
    """Keys claimed in the block belong to ``name``, so they do not depend on what ran before."""
    place = _place.get()
    if place is None:
        yield
        return
    token = _place.set(_Place(place.session, f"{place.prefix}{name}/"))
    try:
        yield
    finally:
        _place.reset(token)


@contextmanager
def suspended() -> Generator[None]:
    """Loops in the block do not checkpoint: their caller saves what they make."""
    token = _place.set(None)
    try:
        yield
    finally:
        _place.reset(token)


class Loop:
    """A checkpointed loop: the state saved by an earlier run, and saves at its boundaries.

    At each boundary the loop asks :meth:`due` and, when it is, calls :meth:`save`
    with its arrays and a named tuple of its scalars, which :meth:`Saved.scalars`
    gives back.
    """

    def __init__(self, session: Session | None, key: str) -> None:
        self.session, self.key = session, key
        self.saved = None if session is None else session.load(key)

    def slab_depth(self, proposed: int) -> int:
        """Keep the partition of independent statistical solves across interruptions."""
        if self.saved is not None:
            return self.saved.scalars(Completed).steps
        self.save((), Completed(proposed))
        return proposed

    def due(self) -> bool:
        """Whether the loop should save its state at this boundary."""
        return self.session is not None and self.session.due()

    def save(self, arrays: Iterable[object], scalars: NamedTuple | None = None) -> None:
        """Save the loop's state (without a checkpoint, nothing), then stop if SIGTERM arrived."""
        if self.session is None:
            return
        record: dict[str, JsonValue] = {} if scalars is None else scalars._asdict()
        self.session.save(self.key, arrays, record)
        self.session.stop_if_requested()


class Completed(NamedTuple):
    """The scalars of a loop whose state is its arrays and how many steps they hold."""

    steps: int


IDLE = Loop(None, "")
"""The loop of a run without a checkpoint: nothing saved, nothing to save."""


@contextmanager
def loop(kind: str = "solve") -> Generator[Loop]:
    """The checkpointed loop of this kind at this place in the run (idle without a checkpoint)."""
    place = _place.get()
    if place is None:
        yield IDLE
        return
    session = place.session
    with session.looping():
        yield Loop(session, session.claim(place.prefix + kind))


def slab_fingerprint(block: HostStack) -> int:
    """Checksum of the sampled output values used to verify a resumed slab."""
    stride = max(1, block.size // _SAMPLE)
    if isinstance(block, WorkArray):
        checksum = offset = 0
        for _, part in block.blocks():
            sample = part.reshape(-1)[(-offset) % stride :: stride]
            checksum = zlib.crc32(np.ascontiguousarray(sample), checksum)
            offset += part.size
        return checksum
    return zlib.crc32(np.ascontiguousarray(block.reshape(-1)[::stride]).tobytes())


def _flush(block: HostStack) -> None:
    """Make the pages containing the finished slab durable before recording its fingerprint."""
    if not block.size:
        return
    if isinstance(block, WorkArray):
        # A file-wide fsync also waits for concurrent writes to other slabs.
        # Map just this byte range for msync. No output pixels are read or copied.
        low, high = np.lib.array_utils.byte_bounds(block.layout)
        start = block.offset + low - block.layout.ctypes.data
        page = start - start % mmap.ALLOCATIONGRANULARITY
        try:
            window = mmap.mmap(block.file.descriptor, start - page + high - low, offset=page)
        except (OSError, OverflowError):
            # A file can support positional writes but not a mapping of this size.
            os.fsync(block.file.descriptor)
            return
        with window:
            window.flush()
        return
    owner = mapped_storage(block)
    mapping: mmap.mmap | None = getattr(owner, "_mmap", None)
    if mapping is not None:
        low, high = np.lib.array_utils.byte_bounds(block)
        base = np.frombuffer(mapping, np.uint8).ctypes.data
        page = low - base - (low - base) % mmap.ALLOCATIONGRANULARITY
        mapping.flush(page, high - base - page)


class Slabs:
    """The finished z ranges of one slab loop, kept in the checkpoint.

    With an ``output`` volume the planes are restored into it when the tracker
    opens; a named file mapping keeps its own planes, and the checkpoint keeps a
    fingerprint to check them by. Without one the caller keeps what it made of
    each finished slab.
    """

    def __init__(self, session: Session | None, key: str, output: HostStack | None) -> None:
        self.session, self.key, self.output = session, key, output
        self.done: list[tuple[int, int]] = []
        self.reports: dict[tuple[int, int], dict[str, JsonValue]] = {}
        if session is None:
            return
        for name in session.keys(f"{key}/"):
            start, stop = map(int, re.findall(r"\d+", name.rsplit("/", 1)[1]))
            saved = session.load(name)
            assert saved is not None
            if output is not None:
                planes = output[start:stop]
                if "fingerprint" not in saved.record:
                    store(planes, saved.arrays[0])
                elif slab_fingerprint(planes) != saved.record["fingerprint"]:
                    session.discard(name)  # the file no longer holds these planes
                    continue
            self.done.append((start, stop))
            report = saved.record.get("info")
            if isinstance(report, dict):
                self.reports[start, stop] = report

    @property
    def prefix(self) -> int:
        """The end of the finished planes ``[0, prefix)``: where a z-ordered loop resumes."""
        end = 0
        for low, high in sorted(self.done):
            if low > end:
                break
            end = max(end, high)
        return end

    def finished(self, start: int, stop: int) -> bool:
        """Whether planes ``[start, stop)`` all belong to finished slabs."""
        for low, high in sorted(self.done):
            if low <= start < high:
                start = high
            if start >= stop:
                return True
        return False

    def add(
        self,
        start: int,
        stop: int,
        *,
        info: dict[str, object] | None = None,
        fingerprint: int | None = None,
    ) -> None:
        """Record planes ``[start, stop)`` as finished, then stop if SIGTERM arrived."""
        record: dict[str, JsonValue] = {}
        if info is not None:
            # A solve can include its configuration and volume-sized support.
            # Only scalar diagnostics belong to a finished-slab record.
            report: dict[str, JsonValue] = {
                key: value
                for key, value in info.items()
                if value is None or isinstance(value, bool | int | float | str)
            }
            self.reports[start, stop] = report
            record["info"] = report
        session = self.session
        if session is None:
            return
        arrays: tuple[np.ndarray, ...] = ()
        if self.output is not None:
            planes = self.output[start:stop]
            if not isinstance(planes, WorkArray):
                owner = mapped_storage(planes)
                name = None if owner is None or not owner.flags.writeable else owner.filename
                if name is None or not Path(name).exists():
                    arrays = (planes,)
            if not arrays:
                _flush(planes)
                record["fingerprint"] = (
                    slab_fingerprint(planes) if fingerprint is None else fingerprint
                )
        session.save(f"{self.key}/z{start}-{stop}", arrays, record)
        self.done.append((start, stop))
        session.stop_if_requested()


@contextmanager
def slabs(output: HostStack | None = None) -> Generator[Slabs]:
    """The finished slabs of the slab loop at this place in the run (none without a checkpoint)."""
    place = _place.get()
    if place is None:
        yield Slabs(None, "", None)
        return
    session = place.session
    with session.looping():
        yield Slabs(session, session.claim(place.prefix + "slabs"), output)


@runtime_checkable
class _Array(Protocol):
    """NumPy, JAX and CuPy arrays, and arrays read lazily from files."""

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def dtype(self) -> np.dtype[np.generic]: ...

    def __getitem__(self, index: int, /) -> object: ...


def _array_digest(value: _Array) -> str:
    """The shape, type and contents of an array, large ones by a sample of eight slices."""
    shape = tuple(value.shape)
    digest = hashlib.sha256(f"{shape}{np.dtype(value.dtype).str}".encode())
    if isinstance(value, ProjectionSource) and value.size <= 4 * _SAMPLE:
        # Match the stride of the flattened array even when a view ends mid-stride.
        stride = max(1, value.size // _SAMPLE)
        frame = math.prod(shape[1:])
        for i in range(len(value)):
            sampled = value[i].reshape(-1)[(-i * frame) % stride :: stride]
            digest.update(np.ascontiguousarray(sampled).tobytes())
        return digest.hexdigest()
    if not shape or math.prod(shape) <= 4 * _SAMPLE:
        rows: Iterable[object] = (value,)
    else:
        count = min(shape[0], 8)
        indices = np.linspace(0, shape[0] - 1, count, dtype=np.intp)
        rows = (value[i] for i in indices.tolist())
    for row in rows:
        flat = _host(row).reshape(-1)
        digest.update(np.ascontiguousarray(flat[:: max(1, flat.size // _SAMPLE)]).tobytes())
    return digest.hexdigest()


def _canonical(
    value: object,
    array: Callable[[_Array], JsonValue] = lambda a: {"array": _array_digest(a)},
) -> JsonValue:
    """A JSON value standing for ``value``: its fields, items, and arrays as ``array`` gives."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, ProjectionSource) and value.checkpoint_input is not None:
        value = value.checkpoint_input
    if isinstance(value, _Array):
        return array(value)
    if is_dataclass(value) and not isinstance(value, type):
        named = {item.name: _canonical(getattr(value, item.name), array) for item in fields(value)}
        return {"type": type(value).__name__, "fields": named}
    if isinstance(value, Mapping):
        mapping: Mapping[object, object] = value
        return {str(key): _canonical(item, array) for key, item in mapping.items()}
    if isinstance(value, list | tuple | set | frozenset):
        collection: Iterable[object] = value
        items = [_canonical(item, array) for item in collection]
        return sorted(items, key=json.dumps) if isinstance(value, set | frozenset) else items
    text = str(value) if isinstance(value, os.PathLike) else repr(value)
    return re.sub(r" at 0x[0-9a-fA-F]+", "", text)  # devices and the like


def identity(**parts: object) -> dict[str, str]:
    """Digests naming a run, one for each part: settings exactly, large arrays by a sample.

    Arrays of more than four million elements are sampled: eight evenly spaced
    slices along the first axis, each at most a million evenly spaced elements.
    A raw or corrected projection source with a recorded checkpoint input is
    digested from its input acquisition and correction recipe without fitting
    corrected detector rows first.
    """
    from tomojax._version import __version__

    named: dict[str, object] = {"version": __version__, **parts}
    canonical = {
        name: json.dumps(_canonical(value), sort_keys=True) for name, value in named.items()
    }
    return {
        name: hashlib.sha256(text.encode()).hexdigest()[:32] for name, text in canonical.items()
    }


def describe(path: str | os.PathLike[str]) -> dict[str, JsonValue] | None:
    """What the checkpoint at ``path`` holds, or None when ``path`` holds no checkpoint.

    The report names the run (operation, method and settings, input file, version),
    how it was requested, when it was created and last saved, each saved entry's
    scalars (such as a loop's completed steps), its size on disk, and whether a
    running process holds it.
    """
    directory = Path(path)
    manifest_file = directory / _MANIFEST
    if not manifest_file.is_file():
        return None
    manifest = _read(manifest_file)
    in_use = False
    lock = directory / _LOCK
    if lock.exists():
        descriptor = os.open(lock, os.O_RDONLY)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            in_use = True
        finally:
            os.close(descriptor)
    entries = manifest["entries"]
    saved: dict[str, JsonValue] = {
        key: {
            name: item
            for name, item in entry["record"].items()
            if item is None or isinstance(item, bool | int | float | str)
        }
        for key, entry in sorted(entries.items())
    }
    size = sum(f.stat().st_size for f in directory.rglob("*") if f.is_file())
    return {
        "path": str(directory.resolve()),
        "run": manifest.get("run"),
        "request": manifest.get("request"),
        "created": manifest.get("created"),
        "saved": manifest.get("saved"),
        "entries": saved,
        "bytes": size,
        "in_use": in_use,
        "resume": f"Run the same operation, on the same input and settings, with checkpoint "
        f"{directory.resolve()}; it continues from the saved state and removes the "
        "directory when it completes.",
    }


__all__ = [
    "IDLE",
    "INTERVAL",
    "SAVE_SHARE",
    "Completed",
    "Loop",
    "Saved",
    "Session",
    "Slabs",
    "active",
    "checkpointing",
    "describe",
    "identity",
    "keep_checkpoint",
    "loop",
    "opened",
    "scope",
    "slabs",
    "suspended",
]
