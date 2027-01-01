"""Automatic raw-frame batches account for padded FFT arrays before the device sees data."""

from __future__ import annotations

import numpy as np
import pytest

import tomojax as tj
from tomojax import progress
from tomojax.corrections import Paganin


class ConstantViews:
    """Lazy per-view constant fields, logging how many views each read asks for."""

    dtype = np.dtype(np.float32)

    def __init__(self, rows: int, cols: int) -> None:
        self.shape = (65, rows, cols)
        self.levels = np.linspace(400.0, 800.0, self.shape[0], dtype=np.float32)
        self.requests: list[int] = []

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, views: slice | int | np.ndarray | tuple[int | slice, ...]) -> np.ndarray:
        if isinstance(views, tuple):
            self.requests.append(int(np.size(self.levels[views[0]])))
            return np.broadcast_to(self.levels[:, None, None], self.shape)[views]
        levels = self.levels[views]
        if np.isscalar(levels):
            return np.full(self.shape[1:], levels, self.dtype)
        self.requests.append(len(levels))
        return np.broadcast_to(levels[:, None, None], (len(levels), *self.shape[1:]))


@pytest.mark.parametrize("shape", [(256, 256), (192, 512)])
@pytest.mark.parametrize("phase", [False, True])
@pytest.mark.parametrize("batch", [None, 11])
def test_phase_retrieval_limits_automatic_batches_and_preserves_explicit_ones(
    shape: tuple[int, int], phase: bool, batch: int | None
) -> None:
    rows, cols = shape
    counts = ConstantViews(rows, cols)
    geometry = tj.ParallelGeometry(
        tj.Grid(8, 8, 2, 1.0, 1.0, 1.0), tj.Detector(cols, rows, 1.0, 1.0), np.arange(65)
    )
    steps = [Paganin(300.0, 0.001, 20.0, 1e-6)] if phase else []
    events: list[progress.Event] = []
    with progress.watch(events.append):
        actual = (
            tj.Frames(counts, geometry, white_level=1000.0)
            .corrected(*steps, views_per_batch=batch)
            .held()
        )

    # Reads come in blocks of whole batches, so the batches show in the reported work.
    batches = next(
        e.total for e in events if isinstance(e, progress.Started) and e.unit == "held batches"
    )
    if batch is not None:
        assert batches == -(-counts.shape[0] // batch)
    elif phase:
        # The small unpadded input fits one batch; its padded FFT arrays do not.
        assert batches is not None and batches > 1
    else:
        assert batches == 1
    assert sum(counts.requests) == counts.shape[0]
    expected = -np.log(counts.levels / 1000.0)[:, None, None]
    np.testing.assert_allclose(
        actual.projections, np.broadcast_to(expected, counts.shape), rtol=2e-6, atol=2e-7
    )
    np.testing.assert_array_equal(actual.angles, np.arange(65))
    assert next(record for record in actual.corrections if record.name == "log").found == {
        "nonpositive_transmission": 0,
    }


def test_cpu_corrections_run_one_batch_program_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    # XLA's CPU FFTs wait for work from the pool that runs them: Paganin batches running
    # concurrently on every thread of that pool never finished.
    import importlib
    import threading
    import time

    import jax

    from tomojax.corrections import correct_frames

    engine = importlib.import_module(correct_frames.__module__)
    original = engine.first_pass
    running, peak, lock = [0], [0], threading.Lock()

    def first_pass(*args, **kwargs):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        try:
            result = jax.block_until_ready(original(*args, **kwargs))
            time.sleep(0.05)  # another worker, if there were one, would start meanwhile
            return result
        finally:
            with lock:
                running[0] -= 1

    monkeypatch.setattr(engine, "first_pass", first_pass)
    with jax.default_device(jax.devices("cpu")[0]):
        done = correct_frames(
            np.full((6, 4, 5), 50.0),
            flats=None,
            flat_positions=None,
            darks=None,
            white_level=100.0,
            steps=(),
            epsilon=1e-6,
            views_per_batch=1,
        )
    np.testing.assert_allclose(done.projections, np.log(2), rtol=1e-6)
    assert peak[0] == 1
