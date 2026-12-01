"""Axial output extents preserve the ray model, selected coordinates and corrections."""

from dataclasses import replace

import numpy as np
import pytest

import tomojax as tj
from tomojax.core.projections import ProjectionSource
from tomojax.geometry import grid_volume_origin
from tomojax.recon import FBPConfig, FISTAConfig, FourierConfig


@pytest.mark.parametrize("kind", ["fourier", "fbp", "fdk", "fista"])
@pytest.mark.parametrize("fitted", [False, True])
def test_twenty_selected_planes_match_the_whole_volume(kind, fitted):
    grid = tj.Grid(9, 8, 41, 1, 1, 0.8, vol_center=(0.2, -0.5, 0.7))
    detector = tj.Detector(15, 55, 1, 0.8, (0.25, 0.3))
    angles = np.arange(19) * (360 if kind == "fdk" else 180) / 19
    geometry = (
        tj.ConeGeometry(grid, detector, angles, tj.ConeBeam(60, 75))
        if kind == "fdk"
        else tj.ParallelGeometry(grid, detector, angles)
    )
    rng = np.random.default_rng(16)
    pixels = rng.uniform(0.1, 1, (len(angles), detector.nv, detector.nu)).astype(np.float32)
    config = {
        "fourier": FourierConfig(backend="numpy"),
        "fbp": FBPConfig(backend="jax"),
        "fdk": FBPConfig(backend="jax"),
        "fista": FISTAConfig(backend="jax", tv_weight=0.0007, iterations=2, tv_prox_iterations=2),
    }[kind]
    scan = tj.Scan(pixels, geometry)
    if fitted:
        poses = np.zeros((len(angles), 6))
        poses[:, 3:5] = rng.uniform(-1.3, 1.3, (len(angles), 2))
        scan = scan.with_poses(poses)
    full = tj.reconstruct(scan, config.method, config=config).volume
    touched = set()

    def read(ids, first, stop):
        touched.update(range(first, stop))
        return pixels[ids, first:stop]

    scan = replace(scan, projections=ProjectionSource(pixels.shape, read))
    for selection in (range(10, 30), range(1, 41, 2)):
        touched.clear()
        part = tj.reconstruct(scan, config.method, config=config, slices=selection)
        np.testing.assert_allclose(
            part.volume, np.asarray(full)[list(selection)], atol=np.ptp(full) * 0.001, rtol=0
        )
        if kind == "fista":
            # Two outer steps, each with a two-plane ray reach and two TV updates.
            assert part.info["solved_planes"] == [
                max(0, selection[0] - 8),
                min(grid.nz, selection[-1] + 9),
            ]
        origin = grid_volume_origin(part.grid)
        assert origin[2] == pytest.approx(grid_volume_origin(grid)[2] + selection.start * grid.vz)
        assert part.grid.vz == grid.vz * selection.step
        if kind in {"fourier", "fbp"}:
            assert min(touched) > 0 and max(touched) < detector.nv - 1


@pytest.mark.parametrize("extent", [0, -1, slice(1, 1), range(1, 9), slice(-1, 4)])
def test_bad_extent_fails_without_reading_measurements(extent):
    grid = tj.Grid(5, 5, 7, 1, 1, 1)
    geometry = tj.ParallelGeometry(grid, tj.Detector(5, 7, 1, 1), [0, 60, 120])

    def refused(*args):
        pytest.fail("invalid extent read detector rows")

    scan = tj.Scan(ProjectionSource((3, 7, 5), refused), geometry)
    with pytest.raises(tj.InvalidParameter) as error:
        tj.reconstruct(scan, "fourier", slices=extent)
    assert error.value.path == "slices"


def test_stride_reads_disjoint_native_rows():
    grid = tj.Grid(7, 7, 33, 1, 1, 1)
    geometry = tj.ParallelGeometry(grid, tj.Detector(7, 33, 1, 1), np.arange(12) * 15)
    rows = set()

    def read(ids, first, stop):
        rows.update(range(first, stop))
        return np.ones((len(ids), stop - first, 7), np.float32)

    scan = tj.Scan(ProjectionSource((12, 33, 7), read), geometry)
    tj.reconstruct(scan, "fourier", slices=8)
    assert rows == set(range(0, 33, 8))
