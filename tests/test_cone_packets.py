"""View-packet scheduling preserves every ray and gives each output one owner."""

import numpy as np
import pytest

from tests._checks import required
import tomojax as tj
from tomojax.core import cone
from tomojax.geometry import stack_view_poses


@pytest.mark.gpu
@pytest.mark.parametrize("views", [1, 2, 3, 4, 5, 6, 7, 17, 33])
@pytest.mark.parametrize("suffix", ["", "64"])
@pytest.mark.parametrize("rolled", [False, True])
def test_packet_paths_partition_pixels_and_match_individual_views(views, suffix, rolled):
    import cupy as cp

    grid = tj.Grid(32, 29, 35, 0.9, 1.1, 1.0)
    detector = tj.Detector(43, 37, 1.2, 1.3, (0.4, -0.3))
    # Dense, nonmonotone sparse, repeated dense, and partial final packets.
    angles = np.concatenate(
        [np.arange(8) * 0.2, [0, 90, 180, 270, 0, 270, 180, 90], np.zeros(8), np.arange(9) * 0.2]
    )[:views]
    geometry = tj.ConeGeometry(grid, detector, angles, tj.ConeBeam(201, 301.5))
    frames = required(cone.cone_model(geometry)).frames(views).copy()
    if rolled:
        horizontal, vertical = frames[:, 1, :].copy(), frames[:, 2, :].copy()
        frames[1::2, 1, :], frames[1::2, 2, :] = vertical[1::2], -horizontal[1::2]
    # DLPack waits for JAX to finish the coefficients; cp.asarray would read them early.
    coeff = cp.from_dlpack(
        cone.frame_coefficients(stack_view_poses(geometry, views), frames, grid, detector)
    )
    volume = cp.asarray(
        np.random.default_rng(55).uniform(-1, 1, (grid.nz, grid.ny, grid.nx)).astype(np.float32)
    )
    saved_coeff, saved_volume = coeff.copy(), volume.copy()
    expected = cp.empty((views, detector.nv, detector.nu), cp.float32)
    for view in range(views):
        cone.forward_into(
            expected[view : view + 1], coeff[view : view + 1], volume, grid=grid, det=detector
        )
    args = (
        *(np.int32(v) for v in (grid.nx, grid.ny, grid.nz, detector.nu, detector.nv)),
        *(np.float32(v) for v in (grid.vx, grid.vy, grid.vz)),
        np.int32(views),
        np.int32(detector.nv),
        np.int32(-1),
    )
    outputs = []
    for name, gu, gv, group in [("dense", 8, 4, 8), ("sparse", 16, 16, 1)]:
        output = cp.full_like(expected, cp.nan)
        cone.cuda_module().get_function("cone_forward_" + name + suffix)(
            (-(-views // group), -(-detector.nu // gu), -(-detector.nv // gv)),
            (256,),
            (coeff, volume, output, *args),
        )
        outputs.append(output)
    dense, sparse = outputs
    dense_mask, sparse_mask = cp.isfinite(dense), cp.isfinite(sparse)
    assert bool(cp.all(dense_mask ^ sparse_mask))
    if views >= 17:
        assert bool(cp.any(dense_mask))
        assert bool(cp.any(sparse_mask))
    combined = cp.where(dense_mask, dense, sparse)
    np.testing.assert_array_equal(combined.view(cp.uint32).get(), expected.view(cp.uint32).get())
    assert bool(cp.array_equal(coeff, saved_coeff))
    assert bool(cp.array_equal(volume, saved_volume))

    # Every ray adds once to a circular destination; untouched rows stay exact.
    ring, start = detector.nv + 5, detector.nv + 2
    target = cp.asarray(
        np.random.default_rng(56).uniform(-1, 1, (views, ring, detector.nu)).astype(np.float32)
    )
    reference = target.copy()
    for row in range(detector.nv):
        reference[:, (start + row) % ring] += expected[:, row]
    ring_args = (*args[:-2], np.int32(ring), np.int32(start))
    for name, gu, gv, group in [("dense", 8, 4, 8), ("sparse", 16, 16, 1)]:
        cone.cuda_module().get_function("cone_forward_" + name + suffix)(
            (-(-views // group), -(-detector.nu // gu), -(-detector.nv // gv)),
            (256,),
            (coeff, volume, target, *ring_args),
        )
    np.testing.assert_array_equal(target.view(cp.uint32).get(), reference.view(cp.uint32).get())


@pytest.mark.gpu
def test_box_forward_covers_detectors_beyond_the_cuda_grid_y_limit():
    import cupy as cp

    # 4100 x 2100 pixels need 67266 blocks of 128: more than grid y's 65535.
    grid = tj.Grid(8, 8, 8, 1.0, 1.0, 1.0)
    detector = tj.Detector(4100, 2100, 0.01, 0.01)
    geometry = tj.ConeGeometry(grid, detector, [30.0], tj.ConeBeam(50.0, 75.0))
    frames = required(cone.cone_model(geometry)).frames(1)
    coeff = cp.from_dlpack(
        cone.frame_coefficients(stack_view_poses(geometry, 1), frames, grid, detector)
    )
    boxes = cp.full((1, detector.nv, detector.nu), cp.nan, cp.float32)
    cone.box_forward_into(boxes, coeff, grid=grid, det=detector)
    ones = cp.ones((grid.nz, grid.ny, grid.nx), cp.float32)
    expected = cp.empty_like(boxes)
    cone.forward_into(expected, coeff, ones, grid=grid, det=detector)
    # The last rows lie in blocks past the limit; every pixel must be written.
    assert bool(cp.isfinite(boxes).all())
    cp.testing.assert_allclose(boxes[:, -50:], expected[:, -50:], rtol=1e-5, atol=1e-6)
