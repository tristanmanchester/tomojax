"""Walnut quality comparisons use matching physical voxel centers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


@pytest.fixture
def walnut():
    path = Path(__file__).resolve().parents[1] / "bench" / "walnut.py"
    spec = importlib.util.spec_from_file_location("walnut_benchmark_test", path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("posed", [False, True])
def test_alignment_scores_calibrated_heights_and_fixes_one_global_gauge(walnut, monkeypatch, posed):
    import tomojax as tj
    from tomojax.geometry import stack_view_poses
    from tomojax.geometry.api import view_frames

    monkeypatch.setitem(sys.modules, "walnut", walnut)
    path = Path(__file__).resolve().parents[1] / "bench" / "walnut_alignment.py"
    spec = importlib.util.spec_from_file_location("walnut_alignment_test", path)
    assert spec is not None
    alignment = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(alignment)
    grid, detector = tj.Grid(3, 4, 3, 1, 1, 1), tj.Detector(5, 4, 1, 1)

    def scan(offsets, tilt=0):
        parts = []
        for height, offset in zip((-3, 0, 3), offsets, strict=True):
            beam = tj.ConeBeam(80, 120, source_height=height + offset)
            geometry = tj.ConeGeometry(grid, detector, [0, 41, 133], beam, tilt=tilt)
            parts.append(tj.Scan(np.zeros((3, 4, 5), np.float32), geometry))
        return tj.Scan.combine(parts)

    original, corrected = scan((0, 0, 0)), scan((0, 0.4, 0.8))
    assert original.poses is None and corrected.poses is None
    motion = alignment.object_motion(corrected, original)
    np.testing.assert_allclose(motion[:, 2, 3], np.repeat([0, -0.4, -0.8], 3), atol=1e-6)
    original = scan((0, 0, 0), tilt=23)
    params = np.zeros((9, 6), np.float32)
    if posed:
        params[:, :3] = [0.013, -0.019, 0.031]
        original = original.with_poses(params)
    world = np.asarray(stack_view_poses(original.geometry, 9))
    params[:, [3, 5, 4]] = np.einsum("nij,j->ni", world[:, :3, :3], [0.13, 0.31, -0.23])
    moved = original.with_poses(params)
    fixed = alignment._orbit_one_fixed(moved, original)
    np.testing.assert_allclose(
        view_frames(fixed.geometry), view_frames(original.geometry), atol=2e-5
    )


def _linear_field(shape):
    coordinates = np.meshgrid(*(np.linspace(-25, 25, n) for n in shape), indexing="ij")
    return 2 + 0.01 * coordinates[0] + 0.02 * coordinates[1] - 0.03 * coordinates[2]


@pytest.mark.parametrize("shape", [(6, 6, 6), (7, 5, 3)])
def test_quality_samples_the_same_voxel_centers_at_integer_and_fractional_densities(walnut, shape):
    reference = _linear_field((11, 11, 11))
    actual = _linear_field(shape)
    with np.errstate(divide="ignore"):
        metrics = walnut.compare(actual, reference)
    assert metrics["relative_l2"] < 1e-15
    assert metrics["relative_l2_in_walnut"] < 1e-15


def test_quality_keeps_amplitude_errors_instead_of_renormalizing_coarse_images(walnut):
    reference = np.ones((11, 11, 11))
    actual = np.full((6, 6, 6), 2.0)
    metrics = walnut.compare(actual, reference)
    assert metrics["relative_l2"] == 1.0
    assert metrics["relative_l2_in_walnut"] == 1.0
    assert metrics["psnr_db"] == 0.0


def test_quality_preserves_the_matching_resolution_path_exactly(walnut):
    reference = _linear_field((7, 7, 7))
    actual = reference + 0.1
    expected = np.linalg.norm(actual - reference) / np.linalg.norm(reference)
    metrics = walnut.compare(actual, reference)
    assert metrics["relative_l2"] == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize("density", [1, 3, 10])
def test_volume_geometries_share_the_published_reference_voxel_center_extent(walnut, density):
    geometry = walnut.volume_geometry(density)
    for axis, count_name in [("X", "GridColCount"), ("Y", "GridRowCount"), ("Z", "GridSliceCount")]:
        lower = geometry["option"][f"WindowMin{axis}"]
        upper = geometry["option"][f"WindowMax{axis}"]
        spacing = (upper - lower) / geometry[count_name]
        assert lower + 0.5 * spacing == pytest.approx(-25.0)
        assert upper - 0.5 * spacing == pytest.approx(25.0)


def test_matching_projection_cache_reuses_the_decoded_request(walnut, tmp_path):
    from .test_flexray import write_orbit

    folder = tmp_path / "Projections/tubeV2"
    write_orbit(folder, 2)
    cache = tmp_path / "projections.npz"
    expected = walnut.load_orbits(tmp_path, [2], 2, cache=cache)
    folder.rename(tmp_path / "archived")
    actual = walnut.load_orbits(tmp_path, [2], 2, cache=cache)
    for found, wanted in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(found, wanted)
    for source, orbits, every, binning in (
        (tmp_path / "another", [2], 2, 1),
        (tmp_path, [1, 2], 2, 1),
        (tmp_path, [2], 1, 1),
        (tmp_path, [2], 2, 2),
    ):
        with pytest.raises(ValueError, match="projection cache does not match"):
            walnut.load_orbits(source, orbits, every, cache=cache, binning=binning)
    np.savez(cache, data=expected[0], vectors=expected[1])
    with pytest.raises(ValueError, match="projection cache does not match"):
        walnut.load_orbits(tmp_path, [2], 2, cache=cache)


def test_large_fp32_image_scores_do_not_depend_on_c_or_fortran_storage(walnut):
    rng = np.random.default_rng(8)
    reference = rng.lognormal(-3, 2, (81, 81, 81)).astype(np.float32)
    actual = reference * 0.93 + rng.normal(0, 0.002, reference.shape).astype(np.float32)
    expected = np.linalg.norm((actual - reference).astype(np.float64)) / np.linalg.norm(
        reference.astype(np.float64)
    )
    first = walnut.compare(actual, reference)
    second = walnut.compare(np.asfortranarray(actual), np.asfortranarray(reference))
    assert first["relative_l2"] == pytest.approx(expected, rel=1e-13)
    assert second == pytest.approx(first, rel=1e-13)


@pytest.mark.parametrize(
    ("module", "function"), [("walnut_alignment", "_central"), ("walnut_collection", "_slices")]
)
def test_preview_planes_preserve_physical_axes(monkeypatch, module, function):
    import importlib

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    volume = np.arange(105).reshape(3, 5, 7)
    planes = getattr(importlib.import_module(module), function)(volume)
    for name, expected in {"xy": volume[1], "xz": volume[:, 2], "yz": volume[:, :, 3]}.items():
        np.testing.assert_array_equal(planes[name], expected)


def test_registered_volume_reports_physical_xyz_translation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    from walnut_collection import _registered

    volume = np.zeros((7, 9, 11))
    volume[2, 4, 4] = 1
    target = np.roll(volume, (1, -1, 2), axis=(0, 1, 2))
    shift, moved = _registered(volume, target)
    np.testing.assert_allclose(shift, [2, -1, 1], atol=1e-14)
    np.testing.assert_allclose(moved, target, atol=1e-14)


def test_remote_subset_preserves_each_selected_ray_and_exposure(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import tomojax as tj
    from tomojax.geometry.api import view_frames

    from .test_flexray import write_orbit

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    import walnut_collection

    for orbit in (1, 2, 3):
        write_orbit(tmp_path / f"Walnut1/Projections/tubeV{orbit}", orbit)
    archive = SimpleNamespace(read=lambda name: (tmp_path / name).read_bytes())
    monkeypatch.setattr(walnut_collection, "RemoteZip", lambda url: archive)
    fetched = walnut_collection.fetch(1, "fixture", tmp_path / "subset", every=2, reference=False)
    subset = tj.load(fetched["folder"])
    full = tj.load(tmp_path / "Walnut1").selected(slice(None, None, 2))
    np.testing.assert_allclose(subset.projections[:], full.projections[:])
    np.testing.assert_allclose(view_frames(subset.geometry), view_frames(full.geometry), atol=1e-5)
