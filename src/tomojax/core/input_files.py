"""Physical input files retained by live acquisitions and their derived results."""

from __future__ import annotations

from collections import Counter
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
import gc
from itertools import chain
import os
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Literal
from weakref import WeakSet

from tomojax.errors import InvalidParameter

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    import h5py

_opened: ContextVar[dict[Path, h5py.File] | None] = ContextVar("tomojax_open_hdf5", default=None)
_lock = RLock()
_pins: Counter[InputFiles] = Counter()
_python_results: WeakSet[InputFiles] = WeakSet()
_owns_results = ContextVar("tomojax_owns_load_results", default=False)
_current: ContextVar[InputFiles | None] = ContextVar("tomojax_input_files", default=None)


class InputFiles:
    """Keep the names and filesystem identities discovered during one read."""

    def __init__(self, parents: Iterable[InputFiles] = ()) -> None:
        self.parents = tuple(parents)
        self.paths: dict[Path, Path] = {}
        self.revisions: dict[Path, tuple[int, int, int] | None] = {}
        self.identities: dict[tuple[int, int], Path] = {}
        self.containers: set[tuple[Path, Path, int, int]] = set()
        self.ancestors: dict[Path, Path] = {}

    def lineage(self) -> set[InputFiles]:
        """Include parents that may still discover more files after issuing a preview."""
        groups: set[InputFiles] = set()
        pending: list[InputFiles] = [self]
        while pending:
            group = pending.pop()
            if group not in groups:
                groups.add(group)
                pending.extend(group.parents)
        return groups

    @contextmanager
    def pinned(self) -> Generator[None]:
        """Hold the input and its ancestry until this operation or resource ends."""
        groups = self.lineage()
        with _lock:
            _pins.update(groups)
        try:
            yield
        finally:
            with _lock:
                for group in groups:
                    _pins[group] -= 1
                    if not _pins[group]:
                        del _pins[group]

    def include(self, child: InputFiles) -> None:
        """Keep files a Python request opens for the handles and arrays it publishes."""
        with _lock:
            self.paths.update(child.paths)
            self.identities.update(child.identities)
            self.revisions.update(child.revisions)
            self.ancestors.update(child.ancestors)

    def add(self, path: Path, owner: Path, *, stat: os.stat_result | None = None) -> None:
        """Snapshot both names and identity before consuming this file."""
        path = path.absolute()
        with _lock:
            if stat is not None:
                self.identities[stat.st_dev, stat.st_ino] = path
            if path in self.paths:
                return
            resolved = path.resolve()
            self.paths[path] = self.paths[resolved] = owner
            for parent in chain(path.parents, resolved.parents):
                _ = self.ancestors.setdefault(parent, path)
            try:
                stat = stat or path.stat()
            except FileNotFoundError:
                self.revisions[path] = (
                    None  # A VDS can supply fill values until its source appears.
                )
            else:
                self.identities[stat.st_dev, stat.st_ino] = path
                # Mount device numbers are local to the node, including on shared storage.
                self.revisions[path] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)

    def read(self, path: Path, *, master: h5py.File | None = None) -> None:
        """Resolve a container once, retaining the spelling used for relative links."""
        import h5py

        from tomojax.core.files import hdf5_sources

        path = path.absolute()
        pending = [path]
        while pending:
            here = pending.pop()
            held = master if here == path else None
            if held is None and not here.exists():
                # A missing primary may be restored by directory recovery. Missing VDS
                # sources are named inputs even while their pixels are fill values.
                if here != path:
                    self.add(here, path)
                continue
            if held is None and not (here.is_file() and h5py.is_hdf5(here)):
                self.add(here, path)
                continue
            with nullcontext(held) if held is not None else h5py.File(here, "r") as file:
                stat = os.fstat(file.id.get_vfd_handle()) if file.driver == "sec2" else here.stat()
                self.add(here, path, stat=stat)
                identity = here.resolve(), here.parent.resolve(), stat.st_dev, stat.st_ino
                if identity in self.containers:
                    continue
                self.containers.add(identity)
                linked, raw = hdf5_sources(file)
            for storage in raw:
                self.add(storage, path)
            pending.extend(linked)


def current_inputs() -> tuple[InputFiles, ...]:
    """Input lifetimes inherited by a result constructed inside a reader."""
    group = _current.get()
    return () if group is None else (group,)


@contextmanager
def reading(
    *paths: Path,
    group: InputFiles | None = None,
    owner: Literal["operation", "request", "result"] = "operation",
) -> Generator[None]:
    """Pin a read scope and transfer ownership only for a successful public Python load."""
    import h5py

    outer = _current.get()
    public_result = owner == "result" and not _owns_results.get()
    inputs = InputFiles() if public_result else group or outer or InputFiles()
    token = _current.set(inputs)
    ownership = _owns_results.set(owner != "operation" or _owns_results.get())
    opened = dict(_opened.get() or {})
    descriptors = _opened.set(opened)
    try:
        with inputs.pinned(), ExitStack() as held:
            with _lock:
                for path in paths:
                    name = path.absolute()
                    if name not in opened and name.is_file() and h5py.is_hdf5(name):
                        opened[name] = held.enter_context(h5py.File(name, "r"))
                    inputs.read(name, master=opened.get(name))
            yield
            if public_result:
                with _lock:
                    _python_results.add(inputs)
                    if outer is not None:
                        outer.include(inputs)
    finally:
        _opened.reset(descriptors)
        _owns_results.reset(ownership)
        _current.reset(token)


def open_input_hdf5(path: Path) -> AbstractContextManager[h5py.File]:
    """Read from the master descriptor used to register this generation's dependencies."""
    import h5py

    file = (_opened.get() or {}).get(path.absolute())
    return nullcontext(file) if file is not None else h5py.File(path, "r")


def input_hdf5(file: h5py.File) -> None:
    """Retain the actual external generation reached through a selected HDF5 link."""
    if (inputs := _current.get()) is not None:
        with _lock:
            inputs.read(Path(file.filename), master=file)


@contextmanager
def python_workspace() -> Generator[None]:
    """Let user Python own its load results while recording dependencies for the job."""
    token = _owns_results.set(False)
    try:
        yield
    finally:
        _owns_results.reset(token)


def expose_to_python(groups: Iterable[InputFiles]) -> None:
    """Retain a worker value exposed to user Python for as long as it stays reachable."""
    with _lock:
        for group in groups:
            _python_results.update(group.lineage())


def input_path(path: Path, *, container: bool = False) -> Path:
    """Retain a file selected by a reader, including vendor frame and metadata files."""
    if (inputs := _current.get()) is not None:
        if container:
            with _lock:
                inputs.read(path)
        else:
            inputs.add(path, path)
    return path


def check_output(
    path: Path | None, *, field: str = "path", identity: tuple[int, int] | None = None
) -> None:
    """Refuse replacement of a live input, any alias of it, or a directory containing it."""
    with publishing((path, identity), field=field):
        pass


def _storage_collision(
    path: Path | None, identity: tuple[int, int] | None, field: str, groups: tuple[InputFiles, ...]
) -> InvalidParameter | None:
    if identity is None:
        return InvalidParameter(field, "cannot verify the mapped output file against live inputs")
    for group in groups:
        if source := group.identities.get(identity):
            return _conflict(path or source, source, group.paths[source], field)
    return None


def _collision(
    path: Path | None, identity: tuple[int, int] | None, field: str, groups: tuple[InputFiles, ...]
) -> InvalidParameter | None:
    if not any(group.paths for group in groups):
        return None
    if path is None:
        return _storage_collision(None, identity, field, groups)
    resolved = path.resolve()
    lexical = path.absolute()
    for group in groups:
        for name in (resolved, lexical):
            source = group.ancestors.get(name, name)
            if owner := group.paths.get(source):
                return _conflict(path, source, owner, field)
    # A destination directory can contain a hard link under a different name.
    entries = path.walk() if path.is_dir() else ()
    members = (root / name for root, dirs, files in entries for name in dirs + files)
    for entry in chain((path,), members):
        key = identity if entry == path else None
        if key is None:
            try:
                stat = entry.stat()
            except FileNotFoundError:
                continue
            key = stat.st_dev, stat.st_ino
        if error := _storage_collision(path, key, field, groups):
            return error
    return None


def check_checkpoint(path: str | Path | None) -> None:
    """Check the whole directory before opening or resuming a checkpoint."""
    if path is not None:
        check_output(Path(path), field="checkpoint")


@contextmanager
def publishing(
    *paths: Path | tuple[Path | None, tuple[int, int] | None], field: str = "path"
) -> Generator[None]:
    """Hold the input registry stable from the last destination check through publication."""
    # Only a returned Python value needs a reachability decision. The collector may
    # run arbitrary finalizers, so do that before taking the publication lock.
    targets = [item if isinstance(item, tuple) else (item, None) for item in paths]
    with _lock:
        python_conflict = any(
            _collision(*target, field, tuple(_python_results)) for target in targets
        )
    if python_conflict:
        _ = gc.collect()
    with _lock:
        for target in targets:
            if error := _collision(*target, field, (*_pins, *_python_results)):
                raise error
        yield


def _conflict(path: Path, source: Path, owner: Path, field: str) -> InvalidParameter:
    dependency = str(source) if source == owner else f"{source} (used by {owner})"
    return InvalidParameter(
        field,
        f"output path must differ from input path: {path} would replace input {dependency}. "
        "Files stay protected while a running operation, open handle, unreleased artifact or "
        "reachable Python result depends on them. Choose a different destination.",
    )
