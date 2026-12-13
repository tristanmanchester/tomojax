"""Whole-view transmission corrections run before log in every streaming path."""

from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tomojax.corrections import Step, correct_frames
from tomojax.corrections.api import corrected_row_source, slab_steps
from tomojax.errors import InvalidParameter


def test_whole_row_fits_cover_every_row_and_keep_cpu_placement(monkeypatch):
    from tomojax.corrections import _engine, _row_slabs  # check-public-imports: allow-private

    @dataclass(frozen=True)
    class Centered(Step):
        domain: ClassVar = "line integrals"
        whole_rows: ClassVar = True

        def fit(self, rows):
            assert rows.device.platform == "cpu"
            return rows.mean(0)

        def apply_fit(self, batch, fit):
            assert batch.device.platform == "cpu"
            return batch - fit

    monkeypatch.setattr(_row_slabs, "SLAB_BYTES", 4 * 3 * 4 * 2)  # two of the five rows
    out = np.random.default_rng(3).random((3, 5, 4), dtype=np.float32)
    expected = out - out.mean(0)
    with jax.default_device(jax.devices("cpu")[0]):
        _engine._whole_rows(out, Centered(), views_per_batch=2)
    np.testing.assert_allclose(out, expected, atol=1e-6)


def test_fused_row_reads_one_block_at_a_time_and_preserve_tail(monkeypatch):
    from threading import Lock

    from tomojax.corrections import _row_slabs  # check-public-imports: allow-private

    reading = Lock()

    class SerialCounts(np.ndarray):
        def __getitem__(self, key):
            # Lazy sources may share caches: one read at a time.
            assert reading.acquire(blocking=False)
            try:
                return super().__getitem__(key)
            finally:
                reading.release()

    raw, t, calibration = inputs()
    # Blocks of two rows, one slab each: the fifth row is a block of its own.
    monkeypatch.setattr(_row_slabs, "SLAB_BYTES", 4 * 5 * 7 * 2)
    monkeypatch.setattr(_row_slabs, "BLOCK_BYTES", 4 * 5 * 7 * 2)
    with jax.default_device(jax.devices("cpu")[0]):
        done = correct_frames(raw.view(SerialCounts), **calibration, steps=(PhaseRows(),))
    np.testing.assert_allclose(done.projections, -2 * np.log(t), atol=1e-6)


@dataclass(frozen=True)
class NormalizeRows(Step):
    domain: ClassVar = "transmission"
    whole_rows: ClassVar = True

    def fit(self, rows):
        return jnp.mean(rows, axis=0)

    def apply_fit(self, batch, fit):
        return batch / fit


@dataclass(frozen=True)
class Offset(Step):
    domain: ClassVar = "transmission"
    amount: float

    def apply(self, batch):
        return batch + self.amount


@dataclass(frozen=True)
class CountsOffset(Offset):
    domain: ClassVar = "counts"


@dataclass(frozen=True)
class PhaseRows(Step):
    domain: ClassVar = "line integrals"
    whole_rows: ClassVar = True

    def fit(self, rows):
        return jnp.full(rows.shape[1], 2.0)

    def apply_fit(self, batch, fit):
        return fit[:, None] * batch


def test_slab_steps_validate_the_member_type_and_report_its_original_position():
    with pytest.raises(TypeError, match="corrections.*object"):
        slab_steps([object()])  # ty: ignore[invalid-argument-type]
    with pytest.raises(InvalidParameter, match="row-local") as exc:
        slab_steps([PhaseRows(), CountsOffset(2)])
    assert exc.value.path == "corrections[1]"


def inputs():
    t = np.random.default_rng(2026).uniform(0.2, 0.8, (5, 5, 7)).astype(np.float32)
    light = 100 + 20 * (np.arange(5) + 0.5)
    raw = (5 + light[:, None, None] * t).astype(np.float32)
    t = (raw.astype(np.float64) - 5) / light[:, None, None]
    calibration = dict(
        flats=np.stack([np.full((5, 7), 105), np.full((5, 7), 205)]),
        flat_positions=np.array([0, 5]),
        darks=np.full((1, 5, 7), 5),
        white_level=None,
        epsilon=1e-6,
    )
    return raw, t, calibration


@pytest.mark.parametrize("batch", [None, 2])
def test_transmission_row_stage_preserves_domain_and_within_domain_order(batch):
    raw, t, calibration = inputs()
    steps = (PhaseRows(), Offset(0.03), NormalizeRows(), CountsOffset(2), Offset(0.07))
    done = correct_frames(raw - 2, **calibration, steps=steps, views_per_batch=batch)
    expected = -2 * np.log((t + 0.03) / (t + 0.03).mean(0) + 0.07)
    np.testing.assert_allclose(done.projections, expected, atol=1e-6)
    assert [r.name for r in done.records] == [
        "counts_offset",
        "flat_dark",
        "offset",
        "normalize_rows",
        "offset",
        "log",
        "phase_rows",
    ]
    assert done.records[-2].found == {"nonpositive_transmission": 0}


@pytest.mark.parametrize("factor", [1, 2])
@pytest.mark.parametrize("batch", [None, 2])
def test_row_transmission_and_phase_are_binned_after_log(factor, batch):
    raw, t, calibration = inputs()
    done = correct_frames(
        raw,
        **calibration,
        steps=(PhaseRows(), NormalizeRows()),
        views_per_batch=batch,
        binning=factor,
    )
    expected = -2 * np.log(t / t.mean(0))
    expected = expected[:, : 5 // factor * factor, : 7 // factor * factor]
    expected = expected.reshape(5, 5 // factor, factor, 7 // factor, factor).mean((2, 4))
    np.testing.assert_allclose(done.projections, expected, atol=1e-6)
    np.testing.assert_array_equal(done.kept, np.arange(5))


@pytest.mark.parametrize("host", [False, True])
def test_owned_row_source_preserves_transmission_phase_order_and_records(host):
    raw, t, calibration = inputs()
    with corrected_row_source(
        raw, **calibration, steps=(PhaseRows(), NormalizeRows()), host=host
    ) as read:
        done = read(1, 4)
        read(0, 2)
    np.testing.assert_allclose(
        done.projections, -2 * np.log(t[:, 1:4] / t[:, 1:4].mean(0)), atol=1e-6
    )
    assert [r.name for r in done.records] == ["flat_dark", "normalize_rows", "log", "phase_rows"]


@pytest.mark.parametrize("host", [False, True])
def test_finite_reach_steps_match_whole_detector_through_a_band_boundary(host):
    from tomojax.corrections import BeamHardening, Zingers

    raw, _, calibration = inputs()
    raw[:, 2, 3] = 900
    steps = (Zingers(), NormalizeRows(), BeamHardening((0.6, 1.4), (0.5, 0.5)))
    expected = correct_frames(raw, **calibration, steps=steps)
    with corrected_row_source(raw, **calibration, steps=steps, host=host) as read:
        for lo, hi in ((0, 2), (2, 3), (3, 5)):
            result = read(lo, hi)
            np.testing.assert_allclose(
                result.projections, expected.projections[:, lo:hi], atol=1e-6
            )
