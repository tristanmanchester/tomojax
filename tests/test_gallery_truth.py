"""Physical oracles for the truth and motion scores printed on gallery figures."""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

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


def test_chip_shift_comparison_retains_observable_once_per_turn_motion():
    from chip_laminography import matched_shifts

    angles = np.arange(4) * 90
    poses = np.tile(np.eye(4), (4, 1, 1))
    turn = Rotation.from_euler("z", angles[:, None], degrees=True)
    tilt = Rotation.from_euler("x", -30, degrees=True)
    poses[:, :3, :3] = (tilt * turn).as_matrix()
    truth = poses.copy()
    truth[:, 0, 3] = [0, 1, 0, -1]

    # Moving the object origin gives the same shifts once the one rigid offset is fitted.
    offset = np.eye(4)
    offset[:3, 3] = [0.7, -0.5, 0.3]
    recovered, simulated = matched_shifts(truth @ offset, truth)
    np.testing.assert_allclose(simulated, [[0, 0], [1, 0], [0, 0], [-1, 0]], atol=1e-12)
    np.testing.assert_allclose(recovered, simulated, atol=1e-12)

    # Dropping the wobble costs error. A y shift fits sin(theta) in x only by
    # adding half its amplitude in z, so the least-squares amplitude is 1/(1+0.5²).
    recovered, simulated = matched_shifts(poses, truth)
    np.testing.assert_allclose(
        recovered - simulated, [[0, 0.4], [-0.2, 0], [0, -0.4], [0.2, 0]], atol=1e-12
    )
