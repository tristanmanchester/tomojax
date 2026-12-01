"""Flat and dark averaging retain FP64 accumulation for every calibration layout."""

from __future__ import annotations

import numpy as np
import pytest

import tomojax as tj

pytestmark = pytest.mark.surface


@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("layout", ["C", "F", "strided"])
@pytest.mark.parametrize("several_sets", [False, True])
def test_calibration_means_match_independent_host_interpolation(
    dtype: type, layout: str, several_sets: bool
) -> None:
    rng = np.random.default_rng(8504)
    flats = rng.uniform(900.0, 1100.0, (9, 5, 7)).astype(dtype)
    darks = rng.uniform(5.0, 15.0, (7, 5, 7)).astype(dtype)
    counts = rng.uniform(300.0, 800.0, (5, 5, 7)).astype(np.float32)
    # A known unlit column exercises the calibration record and neutral fill.
    flats[:, :, 0], darks[:, :, 0], counts[:, :, 0] = 5, 15, 10
    if layout == "F":
        flats, darks = np.asfortranarray(flats), np.asfortranarray(darks)
    elif layout == "strided":
        flats = np.repeat(flats, 2, axis=2)[:, :, ::2]
        darks = np.repeat(darks, 2, axis=2)[:, :, ::2]
    originals = [values.copy() for values in (counts, flats, darks)]
    where = np.resize([10.0, 0.0], 9) if several_sets else np.zeros(9)
    positions = np.unique(where)
    reference_flats = np.stack(
        [np.asarray(flats[where == position], np.float64).mean(axis=0) for position in positions]
    )
    reference_dark = np.asarray(darks, np.float64).mean(axis=0)
    interpolated = np.empty(counts.shape, np.float64)
    for row in range(5):
        for col in range(7):
            interpolated[:, row, col] = np.interp(
                np.arange(5) + 0.5, positions, reference_flats[:, row, col]
            )
    transmission = (counts - reference_dark) / np.maximum(interpolated - reference_dark, 1e-6)
    transmission[:, :, 0] = 1.0  # the unlit column measures no absorption
    expected = -np.log(np.maximum(transmission, 1e-6))
    geometry = tj.ParallelGeometry(
        tj.Grid(4, 4, 2, 1.0, 1.0, 1.0), tj.Detector(7, 5, 1.0, 1.0), np.arange(5) * 36.0
    )
    actual = tj.Frames(
        counts, geometry, flats=flats, darks=darks, flat_positions=where if several_sets else None
    ).corrected(views_per_batch=3)
    np.testing.assert_allclose(actual.held().projections, expected, rtol=2e-6, atol=2e-7)
    assert actual.corrections[0].settings["flat_sets"] == len(positions)
    # Sets that differ by noise leave the views nothing to weigh them by.
    weighed = {"flat_weights_from_views": 0.0} if several_sets else {}
    assert actual.corrections[0].found == {"pixels_without_light": 5} | weighed
    assert actual.corrections[-1].found == {"nonpositive_transmission": 0}
    for values, original in zip((counts, flats, darks), originals, strict=True):
        np.testing.assert_array_equal(values, original)


def test_float32_calibration_accumulates_small_frames_in_float64() -> None:
    # A float32 running sum loses small frames after the large ones. Sixteen
    # large frames also keep the calibration mean resolved at three SEs; a
    # single outlier would correctly be treated as an unreliable flat field.
    flats = np.ones((4112, 2, 3), np.float32)
    flats[:16] = 1e8
    mean = (16e8 + 4096.0) / 4112.0
    counts = np.full((2, 2, 3), 0.9 * mean, np.float32)
    geometry = tj.ParallelGeometry(
        tj.Grid(4, 4, 2, 1.0, 1.0, 1.0), tj.Detector(3, 2, 1.0, 1.0), [0.0, 90.0]
    )
    actual = tj.Frames(counts, geometry, flats=flats).corrected()
    np.testing.assert_allclose(
        actual.held().projections, -np.log(float(counts[0, 0, 0]) / mean), rtol=2e-6
    )
    assert actual.corrections[-1].found == {"nonpositive_transmission": 0}


@pytest.mark.parametrize("views_per_batch", [None, 1])
def test_nonfinite_counts_are_rejected_not_read_as_zero_absorption(views_per_batch) -> None:
    counts = np.full((3, 2, 3), 50.0, np.float32)
    counts[2, 1, 1] = np.nan
    geometry = tj.ParallelGeometry(
        tj.Grid(4, 4, 2, 1.0, 1.0, 1.0), tj.Detector(3, 2, 1.0, 1.0), [0.0, 60.0, 120.0]
    )
    frames = tj.Frames(
        counts,
        geometry,
        flats=np.full((1, 2, 3), 100.0, np.float32),
        darks=np.zeros((1, 2, 3), np.float32),
    )
    with pytest.raises(ValueError, match="not finite"):
        frames.corrected(views_per_batch=views_per_batch).held()


@pytest.mark.parametrize("views_per_batch", [1, 3])
def test_each_view_divides_by_the_flat_sets_either_side_of_it(views_per_batch: int) -> None:
    # Three flat sets of distinct levels: a batch given the sets of the batch
    # before it divides by the wrong flat field.
    levels = np.array([1000.0, 2000.0, 4000.0])
    flats = np.repeat(levels, 2)[:, None, None] * np.ones((6, 2, 3))
    counts = np.full((8, 2, 3), 500.0, np.float32)
    flat_at = np.interp(np.arange(8) + 0.5, [0.0, 4.0, 8.0], levels)
    geometry = tj.ParallelGeometry(
        tj.Grid(4, 4, 2, 1.0, 1.0, 1.0), tj.Detector(3, 2, 1.0, 1.0), np.arange(8) * 22.5
    )
    actual = tj.Frames(
        counts, geometry, flats=flats, flat_positions=np.repeat([0.0, 4.0, 8.0], 2)
    ).corrected(views_per_batch=views_per_batch)
    expected = -np.log(500.0 / flat_at)[:, None, None]
    np.testing.assert_allclose(
        actual.held().projections, np.broadcast_to(expected, counts.shape), rtol=2e-6, atol=2e-7
    )


def test_calibration_moments_across_read_blocks_and_row_tiles(monkeypatch):
    from tomojax.corrections import correct_frames

    rng = np.random.default_rng(183)
    shape = (512, 1280)
    raw = rng.integers(800, 1200, size=(7, *shape), dtype=np.uint16)
    dark = rng.integers(0, 12, size=(1, *shape), dtype=np.uint16)
    raw[:-1, :, -1] = dark[:, :, -1]  # The noisy last column has no resolved illumination.
    scales = np.linspace(0.9, 1.1, len(raw))
    monkeypatch.setattr("tomojax.corrections._batches._READ_BYTES", 3 * raw[0].nbytes)
    result = correct_frames(
        dark + 500,
        flats=raw,
        darks=dark,
        flat_positions=None,
        white_level=None,
        exposure_times=1.0,
        flat_exposure_times=1 / scales,
        epsilon=1e-6,
        steps=(),
    )

    corrected = (raw.astype(np.float64) - dark[0]) * scales[:, None, None]
    mean = corrected.mean(axis=0)
    usable = mean > 3 * corrected.std(axis=0, ddof=1) / np.sqrt(len(raw))
    expected = np.where(usable, -np.log(500 / mean), 0)
    assert result.records[0].found["pixels_without_light"] == shape[0]
    np.testing.assert_allclose(result.projections[0], expected, atol=2e-7)
