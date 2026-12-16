"""Physical oracles for the truth and motion scores printed on gallery figures."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib.pyplot")


@pytest.fixture(autouse=True)
def gallery_imports(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples" / "gallery"))


def test_downsample_averages_partial_voxels_on_all_three_axes():
    from _common import downsample

    volume = np.zeros((3, 3, 3), dtype=np.float32)
    volume[1, 0, 2] = 1
    # This voxel straddles the z midplane. Each half fills 4/27 of a coarse voxel.
    expected = np.zeros((2, 2, 2))
    expected[:, 0, 1] = 4 / 27
    np.testing.assert_allclose(downsample(volume, 2), expected, atol=1e-8, rtol=1e-7)


def test_lattice_scoring_cylinder_follows_the_build_axis():
    from lattice_cone import scoring_cylinder

    # Integer-mm centers from -6 to 6. The top has the same disk as the midplane.
    mask = scoring_cylinder(13, 13.0)
    np.testing.assert_array_equal(mask[11], mask[6])
    assert mask[11, 9, 10]  # z=5, x=4, y=3 lies in the disk at radius 5 mm
    assert not mask[12].any()
    assert not mask[6, 10, 10]  # x=y=4 lies outside the disk
