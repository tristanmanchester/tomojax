"""FleX-ray portrait TIFFs, calibration fields and cone vectors share one view axis."""

from pathlib import Path

import numpy as np
import pytest
import tifffile

from tests._checks import required
import tomojax as tj
from tomojax.geometry import ConeSegments
from tomojax.geometry.api import view_frames


def write_orbit(folder: Path, height: int) -> np.ndarray:
    folder.mkdir(parents=True)
    # Four distinct views and a closing exposure. Detector u is tangential, v is up.
    vectors = []
    for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 0)):
        vectors.append([10 * s, -10 * c, height, -5 * s, 5 * c, 0, c, s, 0, 0, 0, 1])
    table = np.array(vectors, float)
    np.savetxt(folder / "scan_geom_corrected.geom", table)
    original = table.copy()
    original[:, [2, 5]] += 1
    np.savetxt(folder / "scan_geom_original.geom", original)
    dark = 5 * height + np.array([[0, 3, 5], [2, 4, 6]], dtype=np.uint16)
    tifffile.imwrite(folder / "di000000.tif", dark)
    for i, incident in enumerate((98, 102)):
        tifffile.imwrite(folder / f"io{i:06d}.tif", dark + incident * height)
    for i in range(5):
        tifffile.imwrite(
            folder / f"scan_{i:06d}.tif",
            dark + height * (10 * i + np.arange(6, dtype=np.uint16).reshape(2, 3)),
        )
    return table


def test_load_orbits_with_their_own_calibration_and_recorded_vectors(tmp_path):
    root = tmp_path / "sample"
    tables = [write_orbit(root / f"Projections/tubeV{i}", i) for i in (2, 10)]
    scan = tj.load(root)
    assert isinstance(scan.geometry, ConeSegments)
    assert scan.geometry.trajectory_lengths == (4, 4)
    np.testing.assert_allclose(
        view_frames(scan.geometry), np.concatenate([t[:-1] for t in tables]), atol=1e-5
    )
    expected = -np.log(np.array([[43, 40], [44, 41], [45, 42]]) / 100)
    np.testing.assert_allclose(
        scan.projections[np.array([0, 4])], np.stack([expected, expected]), atol=1e-6
    )
    frames = tj.load_frames(root).selected([1, 5]).cropped(slice(1, 3), slice(0, 1))
    np.testing.assert_allclose(
        frames.corrected().projections[:], -np.log([[[0.34], [0.35]]] * 2), atol=1e-6
    )
    report = tj.inspect(root)
    assert report["valid"] and report["projection"]["shape"] == [8, 3, 2]
    assert report["flats_darks"]["flat_count"] == 4 and report["flats_darks"]["dark_count"] == 2
    assert required(report["loading"])["length_unit"] == "mm"
    assert required(report["loading"])["repeated_endpoints"] == 2
    assert required(report["loading"])["geometry_files"] == [
        str(root / f"Projections/tubeV{i}/scan_geom_corrected.geom") for i in (2, 10)
    ]


def test_explicit_original_geometry_and_an_open_arc(tmp_path):
    folder = tmp_path / "orbit"
    table = write_orbit(folder, 3)
    path = folder / "scan_geom_original.geom"
    (folder / "scan_geom_corrected.geom").unlink()
    (folder / "scan_000004.tif").unlink()
    table[:, [2, 5]] += 1
    np.savetxt(path, table[:-1])
    for source in (path, folder):
        scan = tj.load(source)
        np.testing.assert_allclose(view_frames(scan.geometry), table[:-1], atol=1e-5)
        np.testing.assert_allclose(scan.projections[0, 0], -np.log([0.33, 0.30]), atol=1e-6)
    (folder / "scan_000002.tif").unlink()
    with pytest.raises(ValueError, match=r"4 geometry rows.* lacks scan_000002\.tif$"):
        tj.load(folder)
    (folder / "scan_000003.tif").rename(folder / "scan_000002.tif")
    with pytest.raises(ValueError, match=r"lacks scan_000003\.tif$"):
        tj.load(folder)
    tifffile.imwrite(folder / "scan_000003.tif", np.zeros((2, 3), np.uint16))
    tifffile.imwrite(folder / "scan_000004.tif", np.zeros((2, 3), np.uint16))
    tifffile.imwrite(folder / "scan_000005.tif", np.zeros((2, 3), np.uint16))
    with pytest.raises(ValueError, match=r"also holds scan_000004\.tif and 1 more$"):
        tj.load(folder)


def test_missing_orbit_calibration_is_reported_and_can_be_supplied(tmp_path):
    for i in (1, 2):
        write_orbit(tmp_path / f"tubeV{i}", i)
    (tmp_path / "tubeV2/di000000.tif").unlink()
    report = tj.inspect(tmp_path)
    assert not report["valid"] and report["flats_darks"]["dark_count"] == 1
    assert "darks=" in report["issues"][0]
    with pytest.raises(ValueError, match="darks="):
        tj.load(tmp_path)
    dark = 10 + np.array([[2, 0], [4, 3], [6, 5]])
    scan = tj.load(tmp_path, darks=dark)
    np.testing.assert_allclose(scan.projections[4, 0], -np.log([0.43, 0.40]), atol=1e-6)


def test_save_keeps_orbit_placement_and_pixels(tmp_path):
    for i in (1, 2):
        write_orbit(tmp_path / f"tubeV{i}", i)
    scan = tj.load(tmp_path)
    path = tmp_path / "saved.nxs"
    tj.save(path, scan)
    saved = tj.load(path)
    assert isinstance(saved.geometry, ConeSegments)
    assert saved.geometry.trajectory_lengths == (4, 4)
    np.testing.assert_allclose(view_frames(saved.geometry), view_frames(scan.geometry))
    np.testing.assert_allclose(saved.projections, scan.projections[:])


def test_recorded_view_motion_survives_the_orbit_fit(tmp_path):
    folder = tmp_path / "moving"
    vectors = write_orbit(folder, 1)
    vectors[2, [0, 3]] += 0.25
    np.savetxt(folder / "scan_geom_corrected.geom", vectors)
    scan = tj.load(folder)
    assert scan.poses is not None
    np.testing.assert_allclose(view_frames(scan.geometry), vectors[:-1], atol=1e-5)
