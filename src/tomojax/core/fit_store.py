"""Versioned numerical fits on the data machine, independent of session handles."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, closing, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
import hashlib
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING

import msgspec
import numpy as np

from tomojax.core.input_files import publishing

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    from tomojax.core.input_files import InputFiles


def _array(value: object) -> msgspec.msgpack.Ext:
    array = np.asarray(value)
    if array.dtype.hasobject:
        raise TypeError(f"unsupported fit value {type(value).__name__}")
    encoded = msgspec.msgpack.encode((array.dtype.str, array.shape, array.tobytes()))
    return msgspec.msgpack.Ext(1, encoded)


_connect = ContextVar[Callable[[Path], sqlite3.Connection] | None](
    "tomojax_fit_connection", default=None
)


@contextmanager
def connections() -> Generator[None]:
    """Reuse open databases during a request, committing each fitted batch independently."""
    with ExitStack() as opened:

        @cache
        def connect(path: Path) -> sqlite3.Connection:
            db = opened.enter_context(
                closing(sqlite3.connect(path, timeout=60, check_same_thread=False))
            )
            # Keep the rollback journal between row batches on shared storage. The
            # database still commits synchronously and recovers interrupted writes.
            _ = db.execute("PRAGMA journal_mode=PERSIST")
            return db

        token = _connect.set(connect)
        try:
            yield
        finally:
            _connect.reset(token)


@dataclass(frozen=True)
class FitStore:
    """One numerical prefix, with one complete value or a growing set of native rows."""

    directory: Path
    key: str

    def step(self, settings: object) -> FitStore:
        """Extend this prefix by one ordered operation."""
        data = msgspec.msgpack.encode([self.key, settings], enc_hook=_array, order="sorted")
        return FitStore(self.directory, hashlib.sha256(data).hexdigest())

    def acquisition(self, groups: Iterable[InputFiles]) -> FitStore:
        """Include physical file revisions captured by the input reader."""
        revisions = {
            (str(path), revision or ())
            for group in groups
            for ancestor in group.lineage()
            for path, revision in ancestor.revisions.copy().items()
        }
        return self.step(sorted(revisions))

    @property
    def path(self) -> Path:
        """File containing the committed values for this prefix."""
        return self.directory / f"{self.key}.sqlite3"

    @contextmanager
    def connection(self) -> Generator[sqlite3.Connection]:
        """Protect the database and SQLite's recovery files throughout a transaction."""
        connect = _connect.get()
        with (
            publishing(
                self.path, *(Path(f"{self.path}-{suffix}") for suffix in ("journal", "wal", "shm"))
            ),
            (
                nullcontext(connect(self.path))
                if connect
                else closing(sqlite3.connect(self.path, timeout=60))
            ) as db,
            db,
        ):
            yield db

    def read(self, first: int, stop: int) -> dict[int, bytes]:
        """Read only the values in the requested interval."""
        if not self.path.is_file():
            return {}
        with self.connection() as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='fits'").fetchone():
                return {}
            return dict(
                db.execute("SELECT row, value FROM fits WHERE row>=? AND row<?", (first, stop))
            )

    def save(self, values: Iterable[tuple[int, bytes]]) -> dict[int, bytes]:
        """Commit a complete batch atomically, retaining earlier committed rows."""
        self.directory.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            _ = db.execute(
                "CREATE TABLE IF NOT EXISTS fits(row INTEGER PRIMARY KEY, value BLOB NOT NULL)"
            )
            earlier: dict[int, bytes] = {}
            for row, value in values:
                written = db.execute("INSERT OR IGNORE INTO fits VALUES(?, ?)", (row, value))
                if written.rowcount == 0:
                    earlier[row] = db.execute(
                        "SELECT value FROM fits WHERE row=?", (row,)
                    ).fetchone()[0]
            return earlier

    def fitted[T](
        self, compute: Callable[[], T], encode: Callable[[T], bytes], decode: Callable[[bytes], T]
    ) -> T:
        """Reuse the completed fit independently of the order in which jobs finish."""
        if found := self.read(0, 1):
            return decode(found[0])
        value = compute()
        previous = self.save([(0, encode(value))])
        return decode(previous[0]) if previous else value


def pack(value: object) -> bytes:
    """Encode fitted arrays without executable object serialization."""
    return msgspec.msgpack.encode(value, enc_hook=_array)


def unpack[T](value: bytes, kind: type[T]) -> T:
    """Decode a versioned fit record, checking its container shape."""

    def array(code: int, data: memoryview) -> np.ndarray:
        if code != 1:
            raise ValueError(f"unknown fit array encoding {code}")
        dtype, shape, raw = msgspec.msgpack.decode(data, type=tuple[str, tuple[int, ...], bytes])
        return np.frombuffer(raw, np.dtype(dtype)).reshape(shape)

    return msgspec.msgpack.decode(value, type=kind, ext_hook=array)


_active = ContextVar[FitStore | None]("tomojax_fits", default=None)


def current() -> FitStore | None:
    """The open acquisition's upstream key during construction of a numerical operation."""
    return _active.get()


@contextmanager
def using(store: FitStore | None) -> Generator[None]:
    """Capture a fit prefix while constructing lazy correction readers."""
    token = _active.set(store)
    try:
        yield
    finally:
        _active.reset(token)
