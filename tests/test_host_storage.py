"""Large host arrays follow one rule: in memory, or a temporary file with room checked first."""

from collections import namedtuple
import logging
import tempfile

import h5py
import numpy as np
import pytest

import tomojax as tj
from tomojax.core import host_volume


def _raw_nxtomo(path, views=7, rows=6, cols=9):
    """Raw counts with flats and a dark, every pixel different."""
    rng = np.random.default_rng(31)
    dark = rng.uniform(90, 110, (1, rows, cols))
    flats = rng.uniform(900, 1100, (2, rows, cols))
    samples = rng.uniform(200, 800, (views, rows, cols))
    frames = np.concatenate([dark, flats, samples]).astype(np.float32)
    key = np.r_[2, 1, 1, np.zeros(views)].astype(np.int32)
    angles = np.r_[0, 0, 0, np.linspace(0, 180, views, endpoint=False)].astype(np.float32)
    with h5py.File(path, "w") as handle:
        entry = handle.create_group("entry")
        entry.attrs["definition"] = "NXtomo"
        entry.create_group("geometry").attrs["type"] = "parallel"
        group = entry.create_group("instrument").create_group("detector")
        group.create_dataset("data", data=frames)
        group.create_dataset("image_key", data=key)
        for pitch in ("x_pixel_size", "y_pixel_size"):
            group.create_dataset(pitch, data=1.0).attrs["units"] = "mm"
        sample = entry.create_group("sample").create_group("transformations")
        sample.create_dataset("rotation_angle", data=angles).attrs["units"] = "degree"


def test_a_corrected_stack_too_large_for_memory_is_held_in_a_temporary_file(
    tmp_path, monkeypatch, caplog
):
    # I13 159815 (3301 frames of 2560 x 2160, 73 GB corrected) on a 30 GB machine: tj.load
    # filled an in-memory stack and the kernel killed the process with no message.
    path = tmp_path / "raw.nxs"
    _raw_nxtomo(path)
    expected = tj.load(path).held()
    assert host_volume.scratch_directory(expected.projections) is None  # small: in memory
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    monkeypatch.setattr(host_volume, "host_available_memory_bytes", lambda: 1024)
    with caplog.at_level(logging.INFO, logger="tomojax"):
        actual = tj.load(path).held()
    assert host_volume.scratch_directory(actual.projections) == scratch
    assert not list(scratch.iterdir())  # unlinked: removed when released
    np.testing.assert_array_equal(np.asarray(actual.projections), expected.projections)
    assert f"held in a temporary file in {scratch}" in caplog.text


def test_corrected_output_shares_job_memory_with_its_batches(tmp_path, monkeypatch):
    views, rows, cols = 64, 6, 9
    counts = np.random.default_rng(27).integers(30, 180, (views, rows, cols), np.uint8)
    geometry = tj.ParallelGeometry(
        tj.Grid(cols, cols, rows, 1, 1, 1), tj.Detector(cols, rows, 1, 1), np.arange(views)
    )
    frames = tj.Frames(counts, geometry, white_level=200)
    frame_bytes = rows * cols * 4
    monkeypatch.setattr(host_volume, "host_available_memory_bytes", lambda: 96 * frame_bytes)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    # The FP32 output takes 64 frames' worth of memory and the uint8 read block
    # takes another 16. The remaining 16 fit two batches of 2 and cannot fit two of 12.
    resident = frames.corrected(views_per_batch=2).held()
    spilled = frames.corrected(views_per_batch=12).held()
    assert host_volume.scratch_directory(resident.projections) is None
    assert host_volume.scratch_directory(spilled.projections) == tmp_path
    np.testing.assert_array_equal(resident.projections, spilled.projections)


def test_a_temporary_file_is_refused_with_a_plain_error_when_its_directory_has_no_room(
    tmp_path, monkeypatch
):
    # A mapped page written past a full disk (a small RAM disk as TMPDIR) ended the process
    # with a bus error: the corrected stack and the solvers' work volumes alike.
    path = tmp_path / "raw.nxs"
    _raw_nxtomo(path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(host_volume, "host_available_memory_bytes", lambda: 1024)
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(host_volume.shutil, "disk_usage", lambda _: usage(1000, 900, 100))
    with pytest.raises(MemoryError, match=r"needs 0\.0 GiB.*TMPDIR.*binning=.*selected"):
        tj.load(path).held()
    with pytest.raises(MemoryError, match=str(tmp_path)):
        host_volume.host_volume((4, 4, 4), tmp_path)


@pytest.mark.parametrize(
    "window",
    [
        (slice(2, 5), slice(None), slice(None)),  # views: one run
        (slice(None), slice(1, 4), slice(None)),  # rows of every view: a run per view
        (slice(None), slice(1, 4), slice(2, 7)),  # a detector block: a run per row
        (slice(None), slice(3, 3), slice(None)),  # nothing
    ],
)
def test_work_files_are_written_and_read_directly_and_seen_through_their_mapping(tmp_path, window):
    rng = np.random.default_rng(5)
    work = host_volume.host_volume((6, 5, 8), tmp_path)
    work[...] = rng.random(work.shape, np.float32)  # some pages already mapped and dirty
    expected = np.array(work)
    values = rng.random(expected[window].shape, np.float32)
    host_volume.store(work[window], values)
    expected[window] = values
    np.testing.assert_array_equal(np.asarray(work), expected)
    got = host_volume.fetch(work[window], np.empty(expected[window].shape, np.float32))
    np.testing.assert_array_equal(got, expected[window])
    # Values written through the mapping reach the file before a direct read.
    work[window] = 7.0
    got = host_volume.fetch(work[window], np.empty(expected[window].shape, np.float32))
    np.testing.assert_array_equal(got, 7.0)


def test_large_blocks_are_written_in_pieces_through_their_own_openings(tmp_path, monkeypatch):
    monkeypatch.setattr(host_volume, "_WRITE_PIECE", 64)  # bytes: a 4 x 5 x 8 slab is ten pieces
    rng = np.random.default_rng(6)
    named = np.lib.format.open_memmap(tmp_path / "v.npy", "w+", np.float32, (6, 5, 8))
    work = host_volume.host_volume((6, 5, 8), tmp_path)
    for volume in (named, work):
        volume[...] = 1.0
        values = rng.random((4, 5, 8), np.float32)
        host_volume.store(volume[1:5], values)
        np.testing.assert_array_equal(np.asarray(volume[1:5]), values)
        np.testing.assert_array_equal(np.asarray(volume[[0, 5]]), 1.0)


@pytest.mark.parametrize("piece", [1, 1 << 20])  # a read per view, or runs read together
def test_views_of_a_work_file_are_gathered_in_any_order(tmp_path, monkeypatch, piece):
    monkeypatch.setattr(host_volume, "_GATHER_BYTES", piece)
    rng = np.random.default_rng(7)
    work = host_volume.host_volume((9, 5, 8), tmp_path)
    work[...] = rng.random(work.shape, np.float32)  # dirty pages reach the file first
    expected = np.array(work)
    views = np.array([7, 2, 3, 4, 4, 0])
    for stack in (work, expected):
        np.testing.assert_array_equal(host_volume.gather_views(stack, views), expected[views])
        for rows in (slice(1, 4), slice(3, 3)):
            got = host_volume.gather_views(stack, views, rows)
            np.testing.assert_array_equal(got, expected[views, rows])


def test_a_work_array_is_filled_by_position_and_mapped_once_complete(tmp_path):
    rng = np.random.default_rng(6)
    expected = np.zeros((6, 5, 8), np.float32)
    work = host_volume.WorkArray.create(expected.shape, tmp_path, np.float32)
    assert not list(tmp_path.iterdir())  # unlinked from the start
    for window in (np.s_[1:3], np.s_[:, 2:4], np.s_[4:, 1:5, 2:7]):
        values = rng.random(expected[window].shape, np.float32)
        host_volume.store(work[window], values)
        expected[window] = values
        got = host_volume.fetch(work[window], np.empty(values.shape, np.float32))
        np.testing.assert_array_equal(got, values)
    with pytest.raises(ValueError, match="whole work array"):
        work[1:].mapped()
    array = host_volume.mapped(work)
    np.testing.assert_array_equal(array, expected)
    assert host_volume.scratch_directory(array) == tmp_path


def test_usable_cores_counts_every_core_where_the_system_reports_no_affinity(monkeypatch):
    monkeypatch.setattr(host_volume.os, "sched_getaffinity", lambda _: {0, 1, 2}, raising=False)
    assert host_volume.usable_cores() == 3
    # macOS has no affinity call.
    monkeypatch.delattr(host_volume.os, "sched_getaffinity")
    monkeypatch.setattr(host_volume.os, "cpu_count", lambda: 5)
    assert host_volume.usable_cores() == 5
