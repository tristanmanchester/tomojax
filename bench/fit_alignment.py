"""Small independent recovery checks for the named alignment parameters.

Projections are closed-form line integrals of an asymmetric Gaussian mixture
(rendered by ``synthetic_scan.py``), not output from TomoJAX's projector. Each
invocation runs exactly one alignment. The default is 60 views of a 48-square
detector and a 24-cubed working image. Truth is used only to render
observations and to score the completed fit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.spatial.transform import Rotation
from synthetic_scan import (
    Primitives,
    Rays,
    Renderer,
    lab_rays,
    pose_table,
    scan_rays,
    score as landmark_score,
)

import tomojax as tj
from tomojax.geometry import grid_volume_origin

if TYPE_CHECKING:
    from collections.abc import Sequence


type Fit = Literal["translations", "rotations", "tilt", "center", "roll"]

CASES = ("clean", "center", "translations", "background", "tilt", "roll", "rotations", "setup")


def phantom() -> Primitives:
    """Fixed smooth asymmetric Gaussians, each the peak attenuation of its own covariance."""
    rng = np.random.default_rng(9361)
    centers = rng.uniform(-12, 12, (12, 3))
    radii = rng.uniform(2.0, 4.0, (12, 3))
    orientation = Rotation.random(12, random_state=rng).as_matrix()
    amplitudes = rng.uniform(0.02, 0.06, 12)
    return Primitives.of("gaussian", centers, orientation * radii[:, None, :], amplitudes)


def density(points: np.ndarray) -> np.ndarray:
    """Evaluate the continuous phantom in physical xyz coordinates."""
    gaussians = phantom()
    output = np.zeros(points.shape[:-1], np.float64)
    for center, axes, amplitude in zip(
        gaussians.center, gaussians.axes, gaussians.density, strict=True
    ):
        local = (points - center) @ np.linalg.inv(axes).T
        output += amplitude * np.exp(-0.5 * (local * local).sum(-1))
    return output


def solid_phantom() -> Primitives:
    """Sharp-edged uniform ellipsoids."""
    rng = np.random.default_rng(4417)
    centers = rng.uniform(-11, 11, (10, 3))
    radii = rng.uniform(2.0, 4.5, (10, 3))
    orientation = Rotation.random(10, random_state=rng).as_matrix()
    values = rng.uniform(0.02, 0.06, 10)
    return Primitives.of("ellipsoid", centers, orientation * radii[:, None, :], values)


def physical_rays(
    poses: np.ndarray, detector: tj.Detector, *, roll: float = 0, cone: bool = False
) -> Rays:
    """Build rays directly from physical lab transforms, independently of fit columns.

    A cone's source is 192 upstream of the axis and its detector 96 downstream.
    """
    return lab_rays(
        poses,
        detector.center,
        (detector.du, detector.dv),
        roll=roll,
        cone=(192.0, 288.0) if cone else None,
    )


def _drift(views: int, seed: int | None) -> np.ndarray:
    """Per-view (x, y, z) object shifts in 48-pixel units: drift with steps.

    Without a seed, the fixed development motion; with one, random phases and
    a random step per axis.
    """
    t = np.linspace(0, 1, views)
    if seed is None:
        return np.stack(
            [
                0.8 * np.sin(2 * np.pi * t) + 0.7 * (t > 0.41) - 0.4 * (t > 0.73),
                0.35 * np.sin(3 * np.pi * t),
                0.5 * np.cos(2 * np.pi * t),
            ],
            axis=-1,
        )
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0, 2 * np.pi, (3, 2))
    return np.stack(
        [
            0.6 * np.sin(2 * np.pi * t + phases[k, 0])
            + 0.3 * np.sin(4 * np.pi * t + phases[k, 1])
            + rng.choice([-1, 1]) * 0.5 * (t > rng.uniform(0.2, 0.8))
            for k in range(3)
        ],
        axis=-1,
    )


def make_case(
    case: str,
    *,
    geometry: str = "parallel",
    size: int = 48,
    views: int = 60,
    grid_size: int = 24,
    solid: bool = False,
    seed: int | None = None,
    aspect: float = 1.0,
) -> tuple[tj.Scan, Rays, tuple[Fit, ...], dict]:
    """Return observations, separate truth, and the parameter names matching the error.

    ``solid`` renders sharp-edged uniform ellipsoids instead of smooth Gaussians;
    ``seed`` draws new motion and nuisance instead of the fixed development
    motion; ``aspect`` stretches the voxels along z.
    """
    pitch_xy = 48 / grid_size
    grid = tj.Grid(grid_size, grid_size, grid_size, pitch_xy, pitch_xy, pitch_xy * aspect)
    pitch = (72 if geometry == "cone" else 48) / size
    detector = tj.Detector(size, size, pitch, pitch)
    angles = np.linspace(0, 360, views, endpoint=False)
    tilt = 25.0 if geometry == "lamino" else 0.0
    if geometry == "cone":
        declared = tj.ConeGeometry(grid, detector, angles, tj.ConeBeam(192, 288))
    elif geometry == "lamino":
        declared = tj.LaminographyGeometry(grid, detector, angles, tilt=tilt)
    else:
        declared = tj.ParallelGeometry(grid, detector, angles)
    poses = np.tile(np.eye(4), (views, 1, 1))
    extra_tilt = 0.75 if case in {"tilt", "setup"} else 0.0
    poses[:, :3, :3] = Rotation.from_euler("x", -tilt - extra_tilt, degrees=True).as_matrix() @ (
        Rotation.from_euler("z", angles[:, None], degrees=True).as_matrix()
    )
    roll = 0.75 if case in {"roll", "setup"} else 0.0
    center = (2 * pitch, -pitch if geometry == "cone" else 0) if case == "center" else (0, 0)
    true_detector = tj.Detector(size, size, pitch, pitch, center)
    if case in {"translations", "background", "setup"}:
        shifts = _drift(views, seed)
        shifts[:, 1] *= geometry == "cone"
        poses[:, :3, 3] = (shifts - shifts.mean(0)) * 48 / size
    if case == "rotations":
        # The axis wobbles about object x and y; each view's angle about the axis is the
        # encoder's, as a real stage gives it.
        rng = np.random.default_rng(618 if seed is None else seed + 1)
        perturbations = rng.normal(0, 0.37, (views, 3))
        perturbations -= perturbations.mean(0)
        perturbations[:, 2] = 0.0
        poses[:, :3, :3] = (
            poses[:, :3, :3]
            @ Rotation.from_euler("YXZ", perturbations[:, [1, 0, 2]], degrees=True).as_matrix()
        )
    truth = physical_rays(poses, true_detector, roll=roll, cone=geometry == "cone")
    fits: dict[str, tuple[Fit, ...]] = {
        "clean": ("translations",),
        "center": ("center",),
        "translations": ("translations",),
        "background": ("translations",),
        "tilt": ("tilt",),
        "roll": ("roll",),
        "rotations": ("translations", "rotations"),
        "setup": ("translations", "tilt", "roll"),
    }
    fit = fits[case]
    scene = solid_phantom() if solid else phantom()
    projections = Renderer(scene, {0: truth}, size, size).integrals(np.arange(views))
    background = np.zeros((views, 2))
    if case == "background":
        # A per-view offset and row ramp (flux, flat drift) the line integrals do not
        # describe, independent from view to view.
        rng = np.random.default_rng(1729 if seed is None else seed + 2)
        background = rng.normal(0, 1, (views, 2)) * [0.15, 0.1] * projections.std()
        rows = np.linspace(-1, 1, size)[None, :, None]
        projections = projections + background[:, :1, None] + background[:, 1:, None] * rows
    # The same observations declared with the true geometry, the true detector center and
    # roll on the detector and every pose difference as per-view corrections: a fit
    # started there must stay.
    if geometry == "cone":
        beam = tj.ConeBeam(192, 288, detector_roll=roll)
        exact = tj.ConeGeometry(grid, true_detector, angles, beam)
    else:
        exact = (
            tj.LaminographyGeometry(grid, true_detector, angles, tilt=tilt, detector_roll=roll)
            if geometry == "lamino"
            else tj.ParallelGeometry(grid, true_detector, angles, detector_roll=roll)
        )
    true_scan = tj.Scan(projections, exact, name=f"analytic {case}, true geometry")
    start = np.asarray([true_scan.geometry.pose_matrix(i) for i in range(views)])
    table = pose_table(start, poses)
    metadata = {
        "center_physical": center,
        "tilt_correction_deg": extra_tilt,
        "roll_deg": roll,
        "true_scan": true_scan.with_poses(table),
        "background": background,
    }
    return tj.Scan(projections, declared, name=f"analytic {case}"), truth, fit, metadata


def score(estimated: Rays, truth: Rays) -> tuple[float, float, np.ndarray]:
    """Score 27 physical landmarks after one rigid gauge, retaining center offsets."""
    points = np.stack(np.meshgrid(*[np.linspace(-14.4, 14.4, 3)] * 3, indexing="ij"), -1)
    return landmark_score(estimated, truth, points.reshape(-1, 3))


def run_case(
    case: str,
    *,
    geometry: str,
    size: int,
    views: int,
    grid_size: int,
    fit: tuple[Fit, ...] | None = None,
) -> dict[str, object]:
    """Run and score one public alignment; truth is never passed to the fit."""
    scan, truth, matching, metadata = make_case(
        case, geometry=geometry, size=size, views=views, grid_size=grid_size
    )
    before, _, _ = score(scan_rays(scan), truth)
    start = time.perf_counter()
    result = tj.align(scan, fit=matching if fit is None else fit, method="joint", grid=scan.grid)
    volume = np.asarray(result.image)
    elapsed = time.perf_counter() - start
    after, worst, gauge = score(scan_rays(result.scan), truth)
    grid = result.grid
    assert grid is not None
    z, y, x = np.indices(volume.shape)
    positions = np.stack([x, y, z], axis=-1) * [grid.vx, grid.vy, grid.vz] + grid_volume_origin(
        grid
    )
    positions = (positions - gauge[3:]) @ Rotation.from_rotvec(gauge[:3]).as_matrix()
    reference = density(positions)
    return {
        "case": case,
        "geometry": geometry,
        "detector": [size, size],
        "views": views,
        "grid": list(volume.shape),
        "fit": list(matching if fit is None else fit),
        "cold_seconds": elapsed,
        "nominal_pose_px": before,
        "fitted_pose_px": after,
        "worst_view_px": worst,
        "image_relative_error": float(
            np.linalg.norm(volume - reference) / np.linalg.norm(reference)
        ),
        "calibration": result.info.get("calibration", {}),
        "truth": {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in metadata.items()
            if key != "true_scan"
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run one bounded default case and print its complete accuracy/timing record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--geometry", choices=("parallel", "lamino", "cone"), default="parallel")
    parser.add_argument("--size", type=int, default=48)
    parser.add_argument("--views", type=int, default=60)
    parser.add_argument("--grid-size", type=int, default=24)
    parser.add_argument(
        "--fit", nargs="+", choices=("center", "translations", "tilt", "roll", "rotations")
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output is not None and args.output.exists():
        parser.error(f"output already exists: {args.output}")
    record = run_case(
        args.case,
        geometry=args.geometry,
        size=args.size,
        views=args.views,
        grid_size=args.grid_size,
        fit=None if args.fit is None else tuple(args.fit),
    )
    rendered = json.dumps(record, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
