"""Rolled raw detectors measured against the complete calibrated public reconstruction."""

import numpy as np
import pytest

import tomojax as tj
from tomojax import recon


@pytest.mark.parametrize("method", ["fbp", "fourier", "sirt", "mlem"])
def test_rolled_raw_slabs_match_full_calibrated_reconstruction(method):
    grid = tj.Grid(12, 14, 17, 1, 1, 1)
    detector = tj.Detector(15, 17, 0.9, 1, (0.25, 0))
    geometry = tj.ParallelGeometry(
        grid, detector, np.linspace(0, 180, 19, endpoint=False), detector_roll=18
    )
    truth = np.zeros(grid.shape, np.float32)
    truth[2:6, 1:5, 7:10] = 0.18
    truth[11:14, 8:12, 2:5] = 0.09
    projections = np.maximum(np.asarray(tj.project(geometry, truth)), 0)
    frames = tj.Frames(1000 * np.exp(-projections), geometry, white_level=1000)
    config = {
        "fbp": recon.FBPConfig(),
        "fourier": recon.FourierConfig(slices_per_batch=3),
        "sirt": recon.SIRTConfig(iterations=3, backend="jax"),
        "mlem": recon.MLEMConfig(iterations=3, backend="jax"),
    }[method]
    full = np.asarray(tj.reconstruct(frames.corrected(), method, config=config).volume)
    actual = tj.reconstruct(frames.corrected(), method, slices=slice(1, 16, 3), config=config)
    assert np.linalg.norm(full - truth) < np.linalg.norm(truth)
    np.testing.assert_allclose(actual.volume, full[1:16:3], atol=8e-7, rtol=1e-5)


@pytest.mark.parametrize(("roll", "arc"), [(0.25, 180), (23, 360), (90, 180)])
def test_rolled_fbp_reads_each_native_view_once_per_filter_fit_slab_and_record(roll, arc):
    from tomojax import progress
    from tomojax.core.projections import ProjectionSource

    grid = tj.Grid(19, 17, 11, 1, 1, 1)
    detector = tj.Detector(31, 21, 1.1, 0.85, (1.1, 0))
    angles = np.linspace(0, arc, 90, endpoint=False)
    geometry = tj.LaminographyGeometry(grid, detector, angles, tilt=17, detector_roll=roll)
    truth = np.zeros(grid.shape, np.float32)
    truth[2:7, 3:10, 4:13] = 0.2
    truth[6:9, 10:14, 11:15] = 0.08
    native = np.asarray(tj.project(geometry, truth))
    reads = np.zeros(native.shape[:2], np.int32)

    def read(ids, first, stop):
        reads[ids, first:stop] += 1
        return native[ids, first:stop]

    import jax

    config = recon.FBPConfig(devices=jax.local_devices()[:2])
    expected = tj.reconstruct(tj.Scan(native, geometry), "fbp", config=config)
    scan = tj.Scan(ProjectionSource(native.shape, read), geometry)
    events = []
    with progress.watch(events.append):
        trial = tj.reconstruct(scan, "fbp", config=config, slices=slice(2, 8, 2))
    np.testing.assert_allclose(trial.volume, expected.volume[2:8:2], atol=2e-6, rtol=2e-5)
    assert trial.info["truncation"] == pytest.approx(expected.info["truncation"])
    assert np.linalg.norm(expected.volume - truth) < np.linalg.norm(truth)
    # A cylinder calibration pass, a filtered view pass and up to 64 record views per slab.
    assert reads.max() <= 3
    batches = {event.task for event in events if getattr(event, "unit", None) == "batches"}
    assert any(event.task in batches and getattr(event, "done", 0) > 0 for event in events)


def test_rolled_cylinder_uses_every_exposure_and_preserves_filter_batch_boundaries():
    from tomojax.core.projections import ProjectionSource

    grid = tj.Grid(17, 15, 5, 1, 1, 1)
    detector = tj.Detector(38, 17, 1, 0.9, (1.3, 0))
    angles = np.linspace(0, 180, 193, endpoint=False)
    y, x = np.mgrid[-8:9, -19:19]
    # The measured edges alternate between two slopes over the turn.
    radius = 23 + 4 * (np.arange(len(angles))[:, None, None] % 2)
    data = np.sqrt(radius**2 - (x + 2 * np.cos(np.deg2rad(angles[:, None, None]))) ** 2)
    data = (data * (1 + y / 30)).astype(np.float32)

    def image(angles, stack):
        geometry = tj.LaminographyGeometry(grid, detector, angles, tilt=17, detector_roll=-19)
        return recon.fbp_host(
            geometry,
            grid,
            detector,
            stack,
            config=recon.FBPHostConfig(
                fbp=recon.FBPConfig(backend="jax", scale=np.pi / len(angles)),
                views_per_batch=7,
            ),
        )

    expected = image(angles, data)
    repeated = np.repeat(data, 3, axis=0)
    calls = np.zeros(len(repeated), int)

    def read(ids, first, stop):
        calls[ids] += 1
        return repeated[ids, first:stop]

    actual = image(np.repeat(angles, 3), ProjectionSource(repeated.shape, read, batch=3))
    # Repeating every measurement with one-third its weight preserves both the
    # edge fit and the backprojection, across unequal correction and FFT batches.
    np.testing.assert_array_equal(calls, np.full(len(repeated), 2))
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)
