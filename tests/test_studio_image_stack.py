"""Studio keeps image order, values and coordinates when a stack is classified."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import tifffile


@pytest.mark.parametrize(
    ("settings", "kind", "member", "order"),
    [
        ({"sample": True}, "image_stack", "counts", [3]),
        ({"volume": True, "reverse": True, "pitch": 0.04}, "array", "volume", [12, 3, 2]),
        ({"volume": False}, "frames", "counts", [2, 3, 12]),
    ],
)
def test_stack_registration(tmp_path, settings, kind, member, order):
    source = tmp_path / "images"
    source.mkdir()
    for n in [12, 2, 3]:
        tifffile.imwrite(source / f"slice{n}.tif", np.full((3, 4), n, np.uint16))
    angles = tmp_path / "angles.npy"
    np.save(angles, [0, 20, 40])
    dest = tmp_path / "registered.npy"
    helper = (
        Path(__file__).resolve().parents[1] / "studio/crates/tomojax-worker/src/read_image_stack.py"
    )
    reply = subprocess.run(
        [sys.executable, helper, source, dest, json.dumps(dict(settings, angles=str(angles)))],
        capture_output=True,
        text=True,
        check=True,
    )
    stored = json.loads(reply.stdout)
    assert stored["kind"] == kind
    assert stored["report"]["image_count"] == 3
    values = np.load(dest)
    np.testing.assert_array_equal(values[:, 0, 0], order)
    assert values.dtype == np.uint16
    axes = stored["arrays"][member]["axes"]
    if kind == "array":
        assert [axis["name"] for axis in axes] == ["z", "y", "x"]
        assert all(axis["coordinates"]["spacing"] == 0.04 for axis in axes)
    elif kind == "frames":
        assert axes[0]["coordinates"]["values"] == {"type": "npy", "path": str(angles)}
