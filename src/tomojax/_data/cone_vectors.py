"""Fit recorded source, detector centre and pixel vectors to rigid cone trajectories."""

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from tomojax.geometry import ConeBeam, ConeGeometry, ConeSegments, Detector, Grid, ScanGeometry

# The source and detector may move relative to each other by this fraction of
# a detector pixel over the scan; TomoJAX models them as one rigid assembly.
_RIGID_TOLERANCE = 1e-2


def _detector_axes(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Unit detector u, v and beam direction per view, and whether to reverse input columns."""
    source, center, u, v = (vectors[:, 3 * k : 3 * k + 3] for k in range(4))
    e_u = u / np.linalg.norm(u, axis=1, keepdims=True)
    e_v = v / np.linalg.norm(v, axis=1, keepdims=True)
    if np.max(np.abs(np.sum(e_u * e_v, axis=1))) > 1e-6:
        raise ValueError("cone vectors need rectangular detector pixels (u perpendicular to v)")
    beam = np.cross(e_v, e_u)
    if np.median(np.sum((center - source) * beam, axis=1)) < 0:
        # ASTRA's columns run the other way to TomoJAX's u for this detector.
        return -e_u, e_v, -beam, True
    return e_u, e_v, beam, False


def _arrangement(
    vectors: np.ndarray, e_u: np.ndarray, e_v: np.ndarray, beam: np.ndarray
) -> np.ndarray:
    """Each view's source-detector arrangement: distance, detector offset and pixel size."""
    offset = vectors[:, 3:6] - vectors[:, :3]
    return np.column_stack(
        [
            np.sum(offset * beam, axis=1),
            np.sum(offset * e_u, axis=1),
            np.sum(offset * e_v, axis=1),
            np.linalg.norm(vectors[:, 6:9], axis=1),
            np.linalg.norm(vectors[:, 9:12], axis=1),
        ]
    )


def _runs(arrangement: np.ndarray) -> list[slice]:
    """Runs of consecutive views sharing an arrangement (to a hundredth of a pixel)."""
    tolerance = _RIGID_TOLERANCE * float(np.mean(arrangement[:, 3]))
    runs, start = [], 0
    for view in range(1, len(arrangement) + 1):
        if (
            view == len(arrangement)
            or np.max(np.abs(arrangement[view] - arrangement[start])) > tolerance
        ):
            runs.append(slice(start, view))
            start = view
    if any(run.stop - run.start < 2 for run in runs):
        raise ValueError(
            "the source and detector move relative to each other from view to view; "
            "TomoJAX models a rigid source and detector, or runs of views with one "
            "arrangement each"
        )
    return runs


def _orbit(rotation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lab axis and turn angles of the circle best fitting object-to-lab rotations.

    Fits ``rotation[i] ~ turn @ R_z(theta[i])``; returns ``turn`` and ``theta``.
    """
    theta = np.zeros(len(rotation))
    turn = np.eye(3)
    for _ in range(3):
        rz = Rotation.from_euler("z", theta[:, None]).as_matrix()
        w, _, vt = np.linalg.svd(np.einsum("nij,nkj->ik", rotation, rz))
        turn = w @ np.diag([1.0, 1.0, np.linalg.det(w @ vt)]) @ vt
        relative = np.einsum("ji,njk->nik", turn, rotation)
        theta = np.arctan2(relative[:, 1, 0], relative[:, 0, 0])
    return turn, theta


def _segment(
    vectors: np.ndarray,
    axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    arrangement: np.ndarray,
    grid: Grid,
    shape: tuple[int, int],
) -> tuple[ConeGeometry, np.ndarray]:
    """Fit a circle in the caller's frame, preserving its axial calibration.

    The mean source height belongs to the calibrated beam, not to the grid
    or to editable per-view corrections. Independently imported orbits then
    combine in one object frame, even after replacing their corrections.
    """
    e_u, e_v, beam = axes
    sdd, cu, cv, du, dv = (float(v) for v in np.mean(arrangement, axis=0))
    rows, cols = shape
    detector = Detector(cols, rows, du, dv, (cu, cv))
    sod = float(np.mean(np.sum(-vectors[:, :3] * beam, axis=1)))
    # Object (ASTRA world) to lab: rows e_u, beam, e_v; the source lands at (0, -sod, 0).
    rotation = np.stack([e_u, beam, e_v], axis=1)
    translation = -np.einsum("nij,nj->ni", rotation, vectors[:, :3] + sod * beam)
    turn, theta = _orbit(rotation)
    axis = turn[:, 2]
    # Shift the canonical source and detector together to the mean height;
    # only departures from that calibrated orbit remain pose corrections.
    height = -float(np.mean(translation[:, 2]))
    translation[:, 2] += height
    cone = ConeBeam(sod, sdd, axis_offset=float(np.mean(translation[:, 0])), source_height=height)
    axis_unit = (float(axis[0]), float(axis[1]), float(axis[2]))
    # ConeGeometry aligns +z to the axis, then turns by theta about it.
    aligned = ConeGeometry(grid, detector, [0.0], cone, axis_unit=axis_unit).pose_matrices()[0]
    offset_turn = aligned[:3, :3].T @ turn
    gamma = float(np.arctan2(offset_turn[1, 0], offset_turn[0, 0]))
    angles = [float(t) for t in np.rad2deg(theta + gamma)]
    geometry = ConeGeometry(grid, detector, angles, cone, axis_unit=axis_unit)
    # What the circle leaves, as detector-frame corrections: rotation N^T R,
    # translation t - n. Pose angles compose R_y(beta) R_x(alpha) R_z(phi).
    nominal = geometry.pose_matrices()
    residual = np.einsum("nji,njk->nik", nominal[:, :3, :3], rotation)
    beta, alpha, phi = Rotation.from_matrix(residual).as_euler("YXZ").T
    shifts = translation - nominal[:, :3, 3]
    poses = np.column_stack([alpha, beta, phi, shifts[:, 0], shifts[:, 2], shifts[:, 1]])
    return geometry, poses.astype(np.float32)


def _with_corrections(geometry: ConeGeometry, poses: np.ndarray) -> ScanGeometry:
    """``geometry`` with per-view pose corrections, unless they move nothing.

    Corrections moving no voxel a hundredth of a detector pixel are rounding noise.
    """
    grid, detector, beam = geometry.grid, geometry.detector, geometry.beam
    reach = float(np.linalg.norm([grid.nx * grid.vx, grid.ny * grid.vy, grid.nz * grid.vz]))
    largest = np.max(np.abs(poses[:, :3])) * reach / 2 + np.max(np.abs(poses[:, 3:]))
    magnification = beam.source_to_detector / beam.source_to_axis
    if largest * magnification <= 0.01 * min(detector.du, detector.dv):
        return geometry
    from tomojax._data.geometry_meta import AugmentedGeometry

    return AugmentedGeometry(geometry, poses, translation_frame="detector")


def geometry_from_vectors(
    vectors: np.ndarray, shape: tuple[int, int], grid: Grid, *, trajectories: tuple[int, ...] = ()
) -> tuple[ScanGeometry, bool]:
    """Fit the recorded trajectories and return whether detector columns need reversing."""
    e_u, e_v, beam, reverse = _detector_axes(vectors)
    arrangement = _arrangement(vectors, e_u, e_v, beam)
    runs = []
    start = 0
    for length in trajectories or (len(vectors),):
        runs.extend(
            slice(start + r.start, start + r.stop)
            for r in _runs(arrangement[start : start + length])
        )
        start += length
    segments = [
        _segment(
            vectors[run],
            (e_u[run], e_v[run], beam[run]),
            arrangement[run],
            grid,
            shape,
        )
        for run in runs
    ]
    # Pixel-vector norms differ between runs by roundoff, but segments share one pitch.
    pitches = arrangement[:, 3:5]
    shared = pitches.mean(axis=0)
    if np.all(np.abs(pitches - shared) <= 8 * np.finfo(np.float32).eps * shared):
        detector = {"du": float(shared[0]), "dv": float(shared[1])}
        segments = [
            (replace(g, detector=replace(g.detector, **detector)), poses) for g, poses in segments
        ]
    posed = tuple(_with_corrections(g, poses) for g, poses in segments)
    geometry = posed[0] if len(posed) == 1 else ConeSegments(posed, trajectory_lengths=trajectories)
    return geometry, reverse
