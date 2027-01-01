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


def test_lazy_array_reads_include_the_requested_detector_window():
    from tomojax.core.registration import correction_images
    from tomojax.corrections.calibration import row_window

    data = np.arange(120, dtype=np.float32).reshape(4, 5, 6)

    class Lazy:
        shape = data.shape
        dtype = data.dtype

        def __len__(self):
            return len(data)

        def __getitem__(self, key):
            assert isinstance(key, tuple) and len(key) == 3
            assert key[1] != slice(None)
            return data[key]

    source = Lazy()
    np.testing.assert_array_equal(row_window(source, slice(1, 3)), data[:, 1:3])
    images = correction_images(source, data, np.arange(4), 1, "counts")
    np.testing.assert_array_equal(images["before"].data, data[:, 2])
    np.testing.assert_array_equal(
        pixels(source, (range(4), range(1, 2), range(1, 5))), data[:, 1:2, 1:5]
    )


def test_registered_preview_accepts_host_array_like_planes():
    import tomojax as tj
    from tomojax.core.registration import planes

    grid = tj.Grid(4, 3, 2, 1, 1, 1)
    data = np.arange(24, dtype=np.float32).reshape(grid.shape)

    class Volume:
        def __getitem__(self, key):
            return memoryview(data[key])

    result = planes(Volume(), grid)
    np.testing.assert_array_equal(result["z"].data, data[1])
