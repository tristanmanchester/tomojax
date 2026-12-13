"""tj.align fits at a bounded working scale; the scan it returns keeps the user's grid."""

import numpy as np
import pytest

import tomojax as tj

# Exercise the default working resolution of 320 pixels.
NU, NV, VIEWS = 336, 4, 16
ANGLES = np.linspace(0, 360, VIEWS, endpoint=False)
GRID = tj.Grid(NU, NU, NV, 1, 1, 1)
GEOMETRIES = {
    "parallel": lambda: tj.ParallelGeometry(GRID, tj.Detector(NU, NV, 1, 1), ANGLES),
    "cone": lambda: tj.ConeGeometry(
        GRID, tj.Detector(NU, NV, 1.5, 1.5), ANGLES, tj.ConeBeam(4 * NU, 6 * NU)
    ),
    "laminography": lambda: tj.LaminographyGeometry(
        GRID, tj.Detector(NU, NV, 1, 1), ANGLES, tilt=30
    ),
}


def _scan(kind: str) -> tj.Scan:
    geometry = GEOMETRIES[kind]()
    _, y, x = np.mgrid[:NV, :NU, :NU].astype(np.float32)
    center = (NU - 1) / 2
    volume = np.exp(-((x - center - 20) ** 2 + (y - center) ** 2) / 5e3).astype(np.float32)
    return tj.Scan(np.asarray(tj.project(geometry, volume)), geometry)


@pytest.mark.parametrize("kind", GEOMETRIES)
@pytest.mark.slow
def test_reconstructing_an_aligned_scan_keeps_the_scan_grid(kind):
    scan = _scan(kind)
    result = tj.align(scan, iterations=1, image_iterations=2)
    assert result.grid != scan.grid  # the fit worked at a binned scale
    assert result.image is not None
    assert result.grid is not None
    assert result.image.shape == result.grid.shape
    assert result.scan.grid == scan.grid
    assert tj.reconstruct(result.scan).volume.shape == scan.grid.shape


@pytest.mark.slow
def test_a_saved_alignment_reloads_on_the_scan_grid(tmp_path):
    scan = _scan("parallel")
    result = tj.align(scan, fit=("translations", "roll"), iterations=1, image_iterations=2)
    assert result.grid != scan.grid
    path = tmp_path / "aligned.nxs"
    tj.save(path, result)
    loaded = tj.load(path)
    assert loaded.grid == scan.grid
    np.testing.assert_array_equal(loaded.poses, result.poses)
    assert tj.reconstruct(loaded).volume.shape == scan.grid.shape
    # The saved alignment image comes back with the grid it is on.
    image = tj.load_reconstruction(path)
    assert image.grid == result.grid
    np.testing.assert_array_equal(image.volume, result.image)
