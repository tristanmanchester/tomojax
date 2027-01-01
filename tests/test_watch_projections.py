"""Projection caching and the motion estimate used in the watch tutorial."""

from pathlib import Path
import sys

from examples import _watch
import numpy as np


def test_transmission_cache_tracks_mesh_contents(tmp_path, monkeypatch):
    monkeypatch.setattr(_watch, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(_watch, "PHANTOMS", tmp_path)
    # Stand in for the external gVXR process. One number represents a ray length.
    (tmp_path / "gvxr_transmission.py").write_text(
        """from pathlib import Path
import sys
import numpy as np

with np.load(sys.argv[1]) as plan:
    mesh = Path(str(plan["meshes"])) / "brass.stl"
    length = float(mesh.read_text())
    np.savez(sys.argv[2], transmission=np.exp(-length * plan["mu_mm"]))
"""
    )
    mesh = tmp_path / "brass.stl"
    for length in (1, 2):
        mesh.write_text(str(length))
        light = _watch.transmission(
            tmp_path,
            np.eye(4)[None],
            (1, 1),
            1.0,
            gvxr_python=Path(sys.executable),
            mu={"brass": 0.5},
        )
        np.testing.assert_allclose(light, [np.exp(-0.5 * length)])


def test_centroid_shifts_separate_motion_from_an_off_center_object():
    # A point two pixels off axis traces [2, 0, -2, 0] at the cardinal angles.
    # An alternating one-pixel shift is independent of that choice of origin.
    profiles = np.zeros((4, 9))
    profiles[np.arange(4), [7, 3, 3, 3]] = [3, 4, 2, 1]
    shifts = _watch.centroid_shifts(np.arange(4) * 90, profiles)
    np.testing.assert_allclose(shifts, [1, -1, 1, -1])
