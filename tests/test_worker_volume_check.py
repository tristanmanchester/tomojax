"""Exercise Studio's projection check through the production worker."""

import numpy as np
import pytest

import tomojax as tj

from . import test_worker_adapters
from .test_worker_adapters import output

worker = test_worker_adapters.worker

pytestmark = pytest.mark.surface


def test_volume_check_compares_saved_voxels_with_their_scan(worker, tmp_path):
    scan = tj.simulate("shepp", size=16, n_views=12, seed=3).scan
    recon = tj.reconstruct(scan, method="fbp")
    path = tmp_path / "reconstruction.nxs"
    tj.save(path, recon, include_scan=True)
    opened = output(worker("open", kind="reconstruction", path=str(path)))["value"]
    check = output(
        worker("check_volume", source=dict(type="member", handle=opened["handle"], member="self"))
    )["value"]
    predicted = np.asarray(tj.project(scan.geometry, recon.volume, grid=recon.grid)).reshape(
        scan.projections.shape
    )
    measured = np.asarray(scan.projections)
    delta = measured - predicted
    for key, expected in (("measured", measured), ("predicted", predicted), ("difference", delta)):
        np.testing.assert_allclose(np.load(check[key]["storage"]["path"]), expected, atol=1e-5)
    np.testing.assert_allclose(check["angles"], scan.angles)
    np.testing.assert_allclose(check["rms"], np.mean(delta**2, axis=(1, 2)) ** 0.5, atol=1e-5)


def test_score_omitted_projects_saved_volume_on_excluded_views(worker, tmp_path):
    scan = tj.simulate("shepp", size=16, n_views=12, seed=3).scan
    kept = [k for k in range(12) if k not in (3, 7)]
    volume = tj.reconstruct(scan.selected(kept), method="fbp")
    path = tmp_path / "variant.nxs"
    tj.save(path, volume, include_scan=True)
    acquisition = tmp_path / "scan.nxs"
    tj.save(acquisition, scan)
    handle = output(worker("open", path=str(acquisition), kind="scan"))["value"]["handle"]
    result = output(
        worker(
            "score_omitted",
            volume=dict(type="path", path=str(path)),
            kept=kept,
            source=dict(type="member", handle=handle, member="self"),
        )
    )["value"]
    held = scan.selected([3, 7])
    predicted = np.asarray(tj.project(held.geometry, volume.volume, grid=volume.grid)).reshape(
        held.projections.shape
    )
    diff = predicted - held.projections
    assert result["views"] == 2
    np.testing.assert_allclose(result["rms"], np.sqrt(np.mean(diff**2)), rtol=1e-5)


def test_volume_check_can_use_the_recorded_acquisition(worker, tmp_path):
    scan = tj.simulate("shepp", size=16, n_views=12).scan
    volume = tmp_path / "volume.nxs"
    tj.save(volume, tj.reconstruct(scan), include_scan=False)
    acquisition = tmp_path / "original.nxs"
    tj.save(acquisition, scan)
    handle = output(worker("open", path=str(volume), kind="reconstruction"))["value"]["handle"]
    source = dict(type="member", handle=handle, member="self")
    original = dict(type="open", path=str(acquisition), kind="scan")
    check = output(worker("check_volume", source=source, acquisition=original))["value"]
    np.testing.assert_allclose(np.load(check["measured"]["storage"]["path"]), scan.projections)
