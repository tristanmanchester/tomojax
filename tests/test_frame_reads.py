"""Worker reads and bounded copies accept stacks that delegate to a lazy source."""

from pathlib import Path
from typing import Any

import numpy as np

# check-public-imports: allow-private
from tomojax.cli._browse import pixels

# check-public-imports: allow-private
from tomojax.corrections import _batches
from tomojax.io.api import locate_frames

from ._helpers import write_raw_nxtomo


class Delegating:
    """A wrapper that forwards attribute access, as a proxy or lazy loader does."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    @property
    def shape(self) -> tuple[int, ...]:
        return self._inner.shape

    @property
    def dtype(self) -> np.dtype:
        return self._inner.dtype

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)

    def __getitem__(self, key: object) -> object:
        return self._inner[key]


def test_a_strided_worker_read_reaches_a_delegated_lazy_stack(tmp_path: Path) -> None:
    path = tmp_path / "raw.nxs"
    write_raw_nxtomo(path)
    located = locate_frames(str(path), data_path="/entry/instrument/detector/data")
    stack = located.stack
    ranges = (range(0, 4, 2), range(0, 2, 1), range(0, 2, 1))
    expected = np.asarray(stack)[0:4:2]
    np.testing.assert_array_equal(pixels(Delegating(stack), ranges), expected)


def test_a_delegated_shape_keeps_the_bounded_copy() -> None:
    values = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    read: list[object] = []

    class Recording(Delegating):
        def __getitem__(self, key: object) -> object:
            read.append(key)
            return super().__getitem__(key)

    copied = _batches.copy_projections(Recording(values), [])  # ty: ignore[invalid-argument-type]
    np.testing.assert_array_equal(copied, values)
    # Copied by ranges of views into a host-owned output, not read whole by np.array.
    assert read and all(isinstance(key, slice) for key in read)
