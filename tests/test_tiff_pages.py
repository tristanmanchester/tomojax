from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

import tomojax as tj
from tomojax.io import load_tiff_stack
from tomojax.io.api import read_tiff_frames


@pytest.mark.parametrize("bigtiff", [False, True])
@pytest.mark.parametrize("columns", [3, 4, 7])
def test_grayscale_pages_are_views_not_color_channels(
    tmp_path: Path, *, bigtiff: bool, columns: int
) -> None:
    expected = np.arange(3 * 5 * columns, dtype=np.uint16).reshape(3, 5, columns)
    path = tmp_path / "views.tif"
    tifffile.imwrite(path, expected, photometric="minisblack", bigtiff=bigtiff)

    actual = read_tiff_frames(path)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    dataset = load_tiff_stack(path, angles=[0.0, 60.0, 120.0])
    assert dataset.projections is not None
    assert dataset.projections.shape == expected.shape
    assert dataset.projections.dtype == np.float32
    np.testing.assert_array_equal(dataset.projections, expected)


def test_every_series_is_read_in_file_and_page_order(tmp_path: Path) -> None:
    # Separate writes create separate series; imread's default selects only the first.
    with tifffile.TiffWriter(tmp_path / "view2.tif") as writer:
        for value in (2, 3):
            writer.write(np.full((5, 7), value, np.uint16), compression="deflate")
    tifffile.imwrite(tmp_path / "view10.tiff", np.full((5, 7), 10, np.uint16))
    tifffile.imwrite(tmp_path / "view1.TIF", np.full((5, 7), 1, np.uint16))

    actual = read_tiff_frames(tmp_path)
    np.testing.assert_array_equal(actual[:, 0, 0], [1, 2, 3, 10])
    dataset = load_tiff_stack(tmp_path, angles=[0.0, 30.0, 60.0, 90.0])
    np.testing.assert_array_equal(dataset.projections, actual)
    with pytest.raises(ValueError, match="does not match projection count 4"):
        load_tiff_stack(tmp_path, angles=[0.0, 30.0, 60.0])


@pytest.mark.parametrize("channels", [3, 4])
def test_color_pages_are_not_detector_views(tmp_path: Path, channels: int) -> None:
    path = tmp_path / "color.tif"
    tifffile.imwrite(path, np.ones((5, 7, channels), np.uint8), photometric="rgb")

    for reader in (read_tiff_frames, lambda p: load_tiff_stack(p, angles=[0.0])):
        with pytest.raises(ValueError, match="2-D images of one size"):
            reader(path)


@pytest.mark.parametrize("separate_files", [False, True])
def test_mismatched_page_sizes_fail_at_ingestion(tmp_path: Path, *, separate_files: bool) -> None:
    if separate_files:
        tifffile.imwrite(tmp_path / "1.tif", np.zeros((5, 7), np.uint16))
        tifffile.imwrite(tmp_path / "2.tif", np.zeros((6, 7), np.uint16))
        path = tmp_path
    else:
        path = tmp_path / "mismatch.tif"
        with tifffile.TiffWriter(path) as writer:
            writer.write(np.zeros((5, 7), np.uint16))
            writer.write(np.zeros((6, 7), np.uint16))
    for reader in (read_tiff_frames, lambda p: load_tiff_stack(p, angles=[0.0, 90.0])):
        with pytest.raises(ValueError, match="2-D images of one size"):
            reader(path)


def test_raw_multipage_calibration_matches_in_memory_frames(tmp_path: Path) -> None:
    counts = np.full((3, 5, 7), 50, np.uint16)
    flats = np.full((2, 5, 7), 100, np.uint16)
    darks = np.full((2, 5, 7), 10, np.uint16)
    for name, values in (("views", counts), ("flats", flats), ("darks", darks)):
        tifffile.imwrite(tmp_path / f"{name}.tif", values, photometric="minisblack")
    frames = tj.load_frames(
        tmp_path / "views.tif",
        angles=[0.0, 60.0, 120.0],
        flats=tmp_path / "flats.tif",
        darks=tmp_path / "darks.tif",
        detector=tj.Detector(7, 5, 1, 1),
    )
    reference = tj.Frames(counts, frames.geometry, flats=flats, darks=darks).corrected().held()

    actual = frames.corrected().held()
    np.testing.assert_array_equal(actual.projections, reference.projections)
    np.testing.assert_allclose(actual.projections, -np.log(40.0 / 90.0), rtol=1e-6)
    assert actual.corrections == reference.corrections


@pytest.mark.parametrize("angle", [np.nan, np.inf, -np.inf])
def test_explicit_nonfinite_angles_do_not_make_invalid_datasets(
    tmp_path: Path, angle: float
) -> None:
    path = tmp_path / "views.tif"
    tifffile.imwrite(path, np.zeros((2, 5, 7), np.float32), photometric="minisblack")
    with pytest.raises(ValueError, match="angles.*finite"):
        load_tiff_stack(path, angles=[0.0, angle])


@pytest.mark.parametrize("angles", [[0.0, np.nan], [np.inf], [[0.0, 90.0]]])
def test_bad_explicit_angles_are_checked_before_reading_frames(tmp_path: Path, angles) -> None:
    # Invalid metadata must fail before decoding a potentially large stack.
    with pytest.raises(ValueError, match="angles"):
        load_tiff_stack(tmp_path / "not_read.tif", angles=angles)


@pytest.mark.parametrize("dtype", [np.int16, np.float32, np.float64])
def test_finite_explicit_angles_keep_their_original_representation_and_order(
    tmp_path: Path, dtype
) -> None:
    projections = np.arange(3 * 5 * 7, dtype=np.float32).reshape(3, 5, 7)
    path = tmp_path / "views.tif"
    tifffile.imwrite(path, projections, photometric="minisblack")
    angles = np.asarray([135, 0, 45], dtype=dtype)
    actual = load_tiff_stack(path, angles=angles)
    assert actual.angles.dtype == np.float32
    np.testing.assert_array_equal(actual.angles, angles.astype(np.float32))
    np.testing.assert_array_equal(actual.projections, projections)


@pytest.mark.parametrize("color", [False, True])
def test_invalid_detector_page_metadata_is_checked_before_decoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, color: bool
) -> None:
    path = tmp_path / "invalid.tif"
    if color:
        tifffile.imwrite(path, np.ones((5, 7, 3), np.uint8), photometric="rgb")
    else:
        with tifffile.TiffWriter(path) as writer:
            writer.write(np.zeros((5, 7), np.uint16))
            writer.write(np.zeros((6, 7), np.uint16))

    def fail_decode(*args, **kwargs):
        raise AssertionError("invalid detector metadata must fail before decoding pixels")

    monkeypatch.setattr(tifffile.TiffPage, "asarray", fail_decode)
    with pytest.raises(ValueError, match="2-D images of one size"):
        read_tiff_frames(path)


@pytest.mark.parametrize("compression", [None, "deflate", "lzw"])
def test_tiled_detector_tails_decode_into_the_same_view_pixels(tmp_path: Path, compression) -> None:
    expected = np.arange(3 * 17 * 33, dtype=np.uint16).reshape(3, 17, 33)
    path = tmp_path / "tiled.tif"
    tifffile.imwrite(
        path, expected, tile=(16, 16), photometric="minisblack", compression=compression
    )
    actual = read_tiff_frames(path)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def test_an_empty_color_map_on_a_grayscale_frame_is_read_quietly(tmp_path: Path, caplog) -> None:
    # FleX-ray projections carry a color map tag whose value offset is 0.
    expected = np.arange(4 * 6, dtype=np.uint16).reshape(4, 6)
    path = tmp_path / "scan_000000.tif"
    colormap = np.zeros(3 * 2**16, np.uint16)
    tifffile.imwrite(
        path,
        expected,
        photometric="minisblack",
        extratags=[(320, 3, colormap.size, colormap, False)],
    )
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        assert isinstance(page, tifffile.TiffPage)
        entry = page.tags[320].offset
    with path.open("r+b") as stream:
        stream.seek(entry + 8)  # code, type and count precede the classic TIFF value offset
        stream.write(b"\0\0\0\0")
    caplog.set_level("WARNING")
    np.testing.assert_array_equal(read_tiff_frames(path), expected[None])
    assert caplog.records == []
