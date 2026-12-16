"""Motion and void measurements on the wire-bonded chip phantom."""

from bench.phantoms.bga100.verify import _cavities, matched_shifts
import numpy as np
from scipy.spatial.transform import Rotation


def test_chip_shift_comparison_retains_observable_once_per_turn_motion():
    angles = np.arange(4) * 90
    poses = np.tile(np.eye(4), (4, 1, 1))
    turn = Rotation.from_euler("z", angles[:, None], degrees=True)
    tilt = Rotation.from_euler("x", -30, degrees=True)
    poses[:, :3, :3] = (tilt * turn).as_matrix()
    truth = poses.copy()
    pitch = 0.00625
    simulated = np.array([[0, 0], [1, 0], [0, 0], [-1, 0]])
    truth[:, 0, 3] = simulated[:, 0] * pitch

    # Moving the object origin gives the same shifts once the one rigid offset is fitted.
    offset = np.eye(4)
    offset[:3, 3] = [0.7, -0.5, 0.3]
    recovered = matched_shifts(truth @ offset, simulated, pitch)
    np.testing.assert_allclose(recovered, simulated, atol=1e-12)

    # Dropping the wobble costs error. A y shift fits sin(theta) in x only by
    # adding half its amplitude in z, so the least-squares amplitude is 1/(1+0.5²).
    recovered = matched_shifts(poses, simulated, pitch)
    np.testing.assert_allclose(
        recovered - simulated, [[0, 0.4], [-0.2, 0], [0, -0.4], [0.2, 0]], atol=1e-12
    )


def test_only_enclosed_pockets_count_and_rows_skip_i():
    # Build ten rows from the die side, then restore the reconstruction's y axis.
    # A thin wall in J3 vanishes above 2.25, opening one cavity to the exterior.
    tile = np.zeros((24, 26, 26), dtype=np.float32)
    tile[:, 1:25, 1:25] = 4
    top = np.tile(tile, (1, 10, 10))
    ball = top[:, 8 * 26 : 9 * 26, 2 * 26 : 3 * 26]
    ball[1:5, 6:10, 6:10] = 0
    ball[0, 6:10, 6:10] = 2.25
    ball[10:13, 14:17, 14:17] = 0
    volume = top[:, ::-1, :]
    counts = _cavities(volume, 2.0)
    assert {key: values for key, values in counts.items() if values} == {"J3": [64, 27]}
    assert _cavities(volume, 2.5)["J3"] == [27]
