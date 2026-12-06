"""The public walnut example reads the selected exposures with the original geometry."""

import importlib
from pathlib import Path

import numpy as np

from tomojax.geometry.api import view_frames

from .test_flexray import write_orbit


def test_walnut_reader_matches_the_authors_view_and_image_order(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    reader = importlib.import_module("_walnut")
    vectors = write_orbit(tmp_path / "Projections/tubeV2", height=2)
    scan = reader.load_scan(tmp_path, orbits=(2,), every=2, binning=1, size=6)

    # The scanner table places both source and panel 1 mm above the corrected table.
    vectors[:, [2, 5]] += 1
    np.testing.assert_allclose(view_frames(scan.geometry), vectors[[0, 2]], atol=1e-6)
    expected = np.array([[[43, 40], [44, 41], [45, 42]], [[23, 20], [24, 21], [25, 22]]])
    np.testing.assert_allclose(scan.projections[:], -np.log(expected / 100), rtol=1e-6)
    assert scan.grid.nx == 6 and scan.grid.vx == 50.1 / 6
