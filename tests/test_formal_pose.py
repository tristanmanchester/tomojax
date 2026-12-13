"""Differentiate a physical ray sum independently of both coefficient kernels."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tomojax.core import cone
from tomojax.core.joseph import plane_coefficients, plane_pose_columns
from tomojax.geometry import ConeBeam, Detector, Grid


def _kernel(distance, cubic):
    d = np.abs(distance)
    if not cubic:
        return np.maximum(1 - d, 0)
    return np.where(
        d < 1, 1 + d**2 * (1.5 * d - 2.5), np.where(d < 2, -0.5 * (d - 1) * (2 - d) ** 2, 0)
    )


def _projection(x, spacing, pose, start, direction, cubic):
    # Sum over voxels. A voxel chooses one plane and all its transverse
    # neighbours are included by distance, without indexing outside x.
    rot = pose[:3, :3]
    o = ((start - pose[:3, 3]) @ rot) / spacing + (np.array(x.shape[::-1]) - 1) / 2
    d = direction @ rot / spacing
    a = int(np.argmax(abs(d)))
    b, c = np.delete(np.arange(3), a)
    indices = np.indices(x.shape)[::-1]
    t = (indices[a] - o[a]) / d[a]
    qb, qc = o[b] + t * d[b], o[c] + t * d[c]
    assert min(np.min(abs(q - np.rint(q))) for q in (qb, qc)) > 1e-4
    path = np.linalg.norm(direction) / abs(d[a])
    return path * np.sum(x * _kernel(qb - indices[b], cubic) * _kernel(qc - indices[c], cubic))


@pytest.mark.parametrize("kind", ["linear", "cubic", "cone"])
def test_pose_columns_against_world_rays(kind):
    spacing = np.array([0.71, 1.17, 0.87])
    grid = Grid(5, 6, 4, *spacing)
    det = Detector(5, 4, 1.07, 1.18, (0.25, -0.14))
    beam = ConeBeam(13.0, 28.0, detector_roll=9.0)
    x = np.random.default_rng(59).normal(size=(4, 6, 5)).astype("f")
    directions = np.eye(6)
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec([0.32, -0.21, 0.46]).as_matrix()
    pose[:3, 3] = [0.13, -0.31, 0.29]

    def moved(delta):
        p = pose.copy()
        p[:3, :3] = Rotation.from_rotvec(delta[:3]).as_matrix() @ pose[:3, :3]
        p[:3, 3] += delta[3:]
        return p

    def reference(p):
        values = np.empty((det.nv, det.nu))
        for v, u in np.ndindex(values.shape):
            du = (u - (det.nu - 1) / 2) * det.du
            dv = (v - (det.nv - 1) / 2) * det.dv
            if kind == "cone":
                center, e, f = beam.detector_frame(det)
                start = beam.source()
                ray = center + du * e + dv * f - start
            else:
                start = np.array([du + det.center[0], 0, dv + det.center[1]])
                ray = np.array([0.0, 1.0, 0.0])
            values[v, u] = _projection(x, spacing, p, start, ray, kind == "cubic")
        return values

    h = 1e-6
    tangents = np.stack([(moved(h * d) - moved(-h * d)) / (2 * h) for d in directions])
    expected = np.stack(
        [(reference(moved(h * d)) - reference(moved(-h * d))) / (2 * h) for d in directions]
    )
    p, dx = jnp.asarray(pose, jnp.float32), jnp.asarray(tangents, jnp.float32)
    volume = jnp.asarray(x)
    for backend in ("jax", "cuda") if cone.use_cuda_cone() else ("jax",):
        if kind == "cone":

            def evaluate(q, backend=backend):
                coeff = cone.cone_coefficients(q[None], grid, det, beam)
                return cone.cone_project(volume, coeff, grid, det, backend=backend)[0]

            values, derivative = jax.linearize(evaluate, p)
            columns = jnp.stack([derivative(d) for d in dx])
        else:

            def coefficients(q):
                return plane_coefficients(q[None], grid, det)[0]

            coeff, derivative = jax.linearize(coefficients, p)
            images = plane_pose_columns(
                coeff[None],
                volume,
                jax.vmap(derivative)(dx)[None],
                grid,
                det,
                backend=backend,
                interpolation=kind,
            )[0]
            values, columns = images[0], images[1:]
        np.testing.assert_allclose(values, reference(pose), atol=3e-5, rtol=2e-5)
        np.testing.assert_allclose(columns, expected, atol=1e-4, rtol=5e-5)


def test_separability_keeps_last_row_at_a_rounded_axis_tie():
    grid = Grid(17, 17, 64, 1.0, 1.0, 1.0, vol_origin=(-8.0, -8.0, 0.0))
    det = Detector(3, 8, 1.0, 9.135)
    frame = cone.beam_frame(ConeBeam(16.0, 32.0), det)
    frame[0, 2], frame[3, 2] = 1.165596, 1.1380973
    coeff = cone.frame_coefficients(jnp.eye(4)[None], frame, grid, det)
    # The original shortcut subtracts S before adding the last row. CUDA
    # uses two FMAs followed by subtraction. Replay both on the saved input.
    s, d, dv = np.array([1.1380973, -30.806904, 9.135], np.float32)
    assert (d - s) + 7 * dv < 32 < np.float32(float(d) + 7 * float(dv)) - s
    assert float(coeff[0, 12]) == 0
    x = jnp.ones((64, 17, 17), jnp.float32)
    y = jnp.zeros((1, 8, 3), jnp.float32).at[0, -1, 1].set(1.0)
    for backend in ("jax", "cuda") if cone.use_cuda_cone() else ("jax",):
        value = cone.cone_project(x, coeff, grid, det, backend=backend)[0, -1, 1]
        assert float(value) > 1
        back = cone.cone_backproject(y, coeff, grid, det, backend=backend)
        np.testing.assert_allclose(back.sum(), value, rtol=2e-5)


def test_axis_switch_has_distinct_one_sided_derivatives():
    grid = Grid(3, 3, 3, 1.0, 1.0, 1.0)
    det = Detector(1, 1, 1.0, 1.0)
    x = jnp.zeros((3, 3, 3)).at[1, 1, 1].set(1.0)
    # Origin (0,1/4,1), direction (1,1+t,0). For t <= 0 the
    # nonzero tap has weight 3/4-t. For t > 0 its weight is 3/4/(1+t)
    # and the path length also divides by 1+t.
    c = jnp.array([[0, 0.25, 1, 1, 1.25, 1, 0, 1, 0, 0, 0, 1] + [0] * 13], jnp.float32)

    def value(t):
        return cone.cone_project(x, c.at[0, 4].add(t), grid, det, backend="jax").sum()

    h = 2**-10
    left, right = (value(0.0) - value(-h)) / h, (value(h) - value(0.0)) / h
    np.testing.assert_allclose([left, right], np.sqrt(2) * np.array([-0.625, -1.125]), atol=0.004)
    np.testing.assert_allclose(jax.grad(value)(0.0), -0.625 * np.sqrt(2), atol=2e-6)
