"""Independent finite matrices and physical rays for the Lean operator results."""

import numpy as np

from tomojax.corrections import Rings
from tomojax.geometry import ConeBeam, Detector, Grid, ParallelGeometry
from tomojax.recon import CGLSConfig, cgls

from .test_cgls import small_problem


def test_matched_cgls_descent_on_fitted_views():
    grid, detector, geometry, A = small_problem()
    data = np.random.default_rng(174).normal(size=(5, 4, 5)).astype("f")
    r = data.ravel().astype(float)
    p = A.T @ r
    previous = np.linalg.norm(r)
    for count in range(1, 4):
        q = A @ p
        gamma = np.linalg.norm(A.T @ r) ** 2
        step = gamma / (q @ q)
        assert np.linalg.norm(r - 3 * step * q) > previous
        r -= step * q
        p = A.T @ r + (np.linalg.norm(A.T @ r) ** 2 / gamma) * p
        x, _ = cgls(
            geometry,
            grid,
            detector,
            data,
            config=CGLSConfig(iterations=count, tolerance=0.0, views_per_batch=2, backend="jax"),
        )
        actual = data.ravel() - A @ np.ravel(x)
        np.testing.assert_allclose(actual, r, atol=3e-5)
        assert np.linalg.norm(actual) < previous
        previous = np.linalg.norm(actual)


def test_opposed_ray_geometry():
    det = Detector(9, 3, 0.8, 1.0, (0.4, 0.2))
    grid = Grid(5, 5, 5, 1.0, 1.0, 1.0)
    angles = np.arange(0.0, 360.0, 30.0)

    def line(g, view, column):
        o, d = g.rays_for_view(view)
        rot = np.array(g.pose_matrix(view))[:3, :3].T
        a, b = rot @ o(column, 2), rot @ d(column, 2)
        return a - (a @ b) * b, b

    g = ParallelGeometry(grid, det, angles)
    axis = Rings(g).mirror_axis
    assert axis is not None and axis == 3.5
    for i in range(6):
        a, b = line(g, i, 1)
        c, d = line(g, i + 6, int(2 * axis - 1))
        np.testing.assert_allclose(a, c, atol=1e-14)
        np.testing.assert_allclose(b, -d, atol=1e-14)
    rolled = ParallelGeometry(grid, det, angles, detector_roll=17)
    assert line(rolled, 0, 1)[0][2] != line(rolled, 6, 6)[0][2]
    assert Rings(rolled).mirror_axis is None

    # Mirror.cone at y = 1. A central column at height 1 misses its opposite.
    beam = ConeBeam(2.0, 4.0)
    center, _, dv = beam.detector_frame(Detector(3, 3, 1.0, 1.0))
    heights = []
    for view in (0, 6):
        rot = np.array(g.pose_matrix(view))[:3, :3].T
        a = rot @ beam.source()
        b = rot @ (center + dv) - a
        heights.append(a[2] + (1 - a[1]) * b[2] / b[1])
    np.testing.assert_allclose(heights, [0.75, 0.25])
