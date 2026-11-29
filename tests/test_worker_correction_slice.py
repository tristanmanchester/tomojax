"""Exercise Studio's correction slice comparison through the production worker."""

import numpy as np
import pytest

import tomojax as tj

from . import test_worker_adapters
from .test_worker_adapters import output

worker = test_worker_adapters.worker

pytestmark = pytest.mark.surface


def test_correction_slice_compares_reconstructed_line_integrals(worker, tmp_path):
    from tomojax.corrections import Rings

    grid = tj.Grid(24, 24, 6, 1, 1, 1)
    geometry = tj.ParallelGeometry(grid, tj.Detector(24, 6, 1, 1), np.arange(24) * 7.5)
    data = np.random.default_rng(8).uniform(0, 1, (24, 6, 24)).astype("f")
    data[:, :, 8] += 2
    path = tmp_path / "rings.nxs"
    tj.save(path, tj.Scan(data, geometry))
    result = output(
        worker(
            "correction_preview",
            source=dict(type="path", path=str(path)),
            rows=[1, 2],
            binning=2,
            corrections=[dict(type="Rings")],
            reconstruct_slice=True,
        )
    )["value"]
    scan = tj.load(path)
    planes = []
    for key, item in (("before", scan), ("after", scan.corrected(Rings()))):
        descriptor = result[key]
        assert [axis["name"] for axis in descriptor["axes"]] == ["y", "x"]
        binned = item.binned(2)
        index = binned.grid.nz // 2
        assert descriptor["fixed"][0]["index"] == index
        plane = np.load(descriptor["storage"]["path"])
        np.testing.assert_allclose(
            plane,
            tj.reconstruct(binned, grid=binned.grid).volume[index],
            atol=1e-5,
        )
        planes.append(plane)
    assert not np.allclose(*planes)


def test_raw_slice_before_correction_uses_flat_and_dark_fields(worker, tmp_path):
    import h5py

    angles = np.arange(18) * 10.0
    counts = np.random.default_rng(15).integers(60, 120, (18, 5, 12), dtype=np.uint16)
    path = tmp_path / "raw.h5"
    with h5py.File(path, "w") as file:
        file["exchange/data"] = counts
        file["exchange/theta"] = angles
    detector = tj.Detector(12, 5, 1, 1)
    geometry = tj.ParallelGeometry(tj.Grid(12, 12, 5, 1, 1, 1), detector, angles)
    handle = output(
        worker(
            "open",
            kind="frames",
            path=str(path),
            flats=160,
            darks=12,
            geometry=dict(kind="parallel"),
            detector=dict(nu=12, nv=5, du=1, dv=1),
        )
    )["value"]["handle"]
    result = output(
        worker(
            "correction_preview",
            source=dict(type="member", handle=handle, member="self"),
            rows=[2, 3],
            reconstruct_slice=True,
        )
    )["value"]
    reference = tj.Scan(-np.log((counts.astype("f") - 12) / (160 - 12)), geometry)
    expected = tj.reconstruct(reference, grid=reference.grid).volume[2]
    for side in ["before", "after"]:
        np.testing.assert_allclose(np.load(result[side]["storage"]["path"]), expected, atol=1e-5)
