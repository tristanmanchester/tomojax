"""Deterministic synthetic raw scans with known motion, for timing and scoring the pipeline.

A scene is a list of analytic primitives (uniform ellipsoids, Gaussians, capped
cylinders and boxes, with signed densities so pores and tubes are differences).
Each pixel's line integral is evaluated in closed form along the true ray, so
the data never pass through TomoJAX's projector and per-view motion is real
motion of the object. Primitives ride in one of three frames: the sample (the
stage rotation and the injected per-view motion), the stage (its rotation
only, like the poles of a load rig) or the lab (fixed, or moving along a
straight line during the scan).

The result is written as Diamond K11 (DIAD) writes a scan: uint16 counts with
flats and darks before and after the views, one chunk per frame, in an
``-imaging.h5`` file linked from a NeXus ``.nxs``. ``truth.json`` and
``truth.npz`` beside it hold the true global geometry, the per-view pose
matrices and the settings. Everything is a function of the settings and seed.

    python bench/synthetic_scan.py OUT --size full --scene beads+rig --motion mixed
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import tomojax as tj

VERSION = 1
BAND = 64  # detector rows per rendered band; noise keys depend on it

# Detector columns, rows and views; "full" is a DIAD scan.
SIZES = {
    "xs": (160, 135, 500),
    "s": (320, 270, 1000),
    "m": (640, 540, 2000),
    "l": (1280, 1080, 4000),
    "full": (2560, 2160, 8000),
}
KINDS = ("ellipsoid", "gaussian", "cylinder", "box")
FRAMES = ("sample", "stage", "lab")
PER_VIEW = ("x", "y", "z", "alpha", "beta")  # lab translations (px), axis wobble (deg)
GLOBAL = ("center_u", "center_v", "tilt", "roll")  # detector center (px), angles (deg)


# ---------------------------------------------------------------------------------- scenes


@dataclass(frozen=True)
class Primitives:
    """Analytic objects as arrays; object k occupies ``axes[k] @ unit_shape + center[k]``.

    ``axes`` columns are the semi-axis vectors (standard deviations for a
    Gaussian, radius, radius and half-length for a cylinder along its third
    axis). ``density`` is attenuation per pixel (the peak for a Gaussian).
    ``velocity`` moves lab-frame objects by that many pixels over the scan.
    """

    kind: np.ndarray
    frame: np.ndarray
    center: np.ndarray
    axes: np.ndarray
    density: np.ndarray
    velocity: np.ndarray

    def __len__(self) -> int:
        return len(self.kind)

    @staticmethod
    def concat(parts: Sequence[Primitives]) -> Primitives:
        """Join primitive lists in order."""
        return Primitives(
            *(np.concatenate([getattr(p, f) for p in parts]) for f in Primitives.__annotations__)
        )

    @staticmethod
    def of(
        kind: str,
        center: np.ndarray | list[float],
        axes: np.ndarray,
        density: np.ndarray | float,
        *,
        frame: str = "sample",
        velocity: np.ndarray | list[float] | None = None,
    ) -> Primitives:
        """Build ``len(center)`` objects of one kind and frame."""
        center = np.atleast_2d(np.asarray(center, np.float64))
        n = len(center)
        return Primitives(
            np.full(n, KINDS.index(kind)),
            np.full(n, FRAMES.index(frame)),
            center,
            np.broadcast_to(axes, (n, 3, 3)).astype(np.float64),
            np.broadcast_to(np.asarray(density, np.float64), (n,)).copy(),
            np.zeros((n, 3)) if velocity is None else np.broadcast_to(velocity, (n, 3)).copy(),
        )


def _axes(radii: np.ndarray, rng: np.random.Generator | None) -> np.ndarray:
    """Semi-axis matrices from radii (n, 3), randomly oriented when ``rng`` is given."""
    radii = np.atleast_2d(radii)
    if rng is None:
        return np.einsum("ij,nj->nij", np.eye(3), radii)
    rotation = Rotation.random(len(radii), random_state=rng).as_matrix()
    return rotation * radii[:, None, :]


def _in_cylinder(rng: np.random.Generator, n: int, radius: float, half: float) -> np.ndarray:
    """Uniform points in an upright cylinder about the rotation axis."""
    r = radius * np.sqrt(rng.uniform(0, 1, n))
    a = rng.uniform(0, 2 * np.pi, n)
    return np.stack([r * np.cos(a), r * np.sin(a), rng.uniform(-half, half, n)], -1)


def _packed(
    rng: np.random.Generator, radius: float, half: float, sizes: tuple[float, float], fill: float
) -> tuple[np.ndarray, np.ndarray]:
    """Non-overlapping spheres in an upright cylinder, by random sequential addition."""
    volume = np.pi * radius**2 * 2 * half
    mean = np.mean(np.asarray(sizes) ** 3)
    target = int(fill * volume / (4 / 3 * np.pi * mean))
    centers = np.zeros((0, 3))
    radii = np.zeros(0)
    for _ in range(40):
        need = target - len(radii)
        if need <= 0:
            break
        r = rng.uniform(*sizes, 4 * need)
        c = _in_cylinder(rng, 4 * need, 1.0, 1.0) * [radius, radius, half]
        c[:, :2] *= np.maximum(0, radius - r)[:, None] / radius
        c[:, 2] = np.clip(c[:, 2], -half + r, half - r)
        for ci, ri in zip(c, r, strict=True):
            if len(radii) >= target:
                break
            if len(radii) and np.any(np.linalg.norm(centers - ci, axis=1) < radii + ri):
                continue
            centers = np.vstack([centers, ci])
            radii = np.append(radii, ri)
    return centers, radii


def _tube(radius: float, wall: float, half: float, density: float) -> Primitives:
    """An upright tube: an outer cylinder less an inner one."""
    return Primitives.concat(
        [
            Primitives.of("cylinder", [0, 0, 0], np.diag([radius, radius, half]), density),
            Primitives.of(
                "cylinder", [0, 0, 0], np.diag([radius - wall, radius - wall, half]), -density
            ),
        ]
    )


def scene_beads(rng: np.random.Generator, w: float, h: float) -> Primitives:
    """Dense packing of sharp glass beads in a tube: high contrast, many edges."""
    radius, half = 0.42 * w, 0.55 * h
    centers, radii = _packed(rng, radius - 0.02 * w, half, (w / 70, w / 30), 0.35)
    beads = Primitives.of("ellipsoid", centers, _axes(radii[:, None] * [1, 1, 1], None), 1.2e-3)
    return Primitives.concat([_tube(radius, 0.015 * w, half, 1.5e-3), beads])


def scene_blobs(rng: np.random.Generator, w: float, h: float) -> Primitives:
    """Sparse smooth Gaussians of low contrast: no sharp edge anywhere."""
    n = 60
    centers = _in_cylinder(rng, n, 0.3 * w, 0.4 * h)
    radii = rng.uniform(w / 30, w / 10, (n, 3))
    return Primitives.of("gaussian", centers, _axes(radii, rng), rng.uniform(1e-4, 4e-4, n))


def scene_foam(rng: np.random.Generator, w: float, h: float) -> Primitives:
    """A solid wider than the field of view full of sharp pores: truncated, low contrast."""
    radius, half = 0.75 * w, 0.7 * h
    body = Primitives.of("cylinder", [0, 0, 0], np.diag([radius, radius, half]), 3e-4)
    centers, radii = _packed(rng, 0.5 * w, 0.55 * h, (w / 90, w / 25), 0.3)
    shapes = radii[:, None] * rng.uniform(0.7, 1.0, (len(radii), 3))
    pores = Primitives.of("ellipsoid", centers, _axes(shapes, rng), -3e-4)
    return Primitives.concat([body, pores])


def scene_fibres(rng: np.random.Generator, w: float, h: float) -> Primitives:
    """Thin dense fibres at random angles in a weak matrix: fine sharp detail."""
    radius, half = 0.4 * w, 0.5 * h
    matrix = Primitives.of("cylinder", [0, 0, 0], np.diag([radius, radius, half]), 2e-4)
    n = 300
    lengths = rng.uniform(0.1, 0.3, n) * w
    thick = rng.uniform(w / 400, w / 150, n)
    centers = _in_cylinder(rng, n, 0.7 * radius, 0.8 * half)
    axes = _axes(np.stack([thick, thick, lengths], -1), rng)
    return Primitives.concat([matrix, Primitives.of("cylinder", centers, axes, 4e-3)])


def scene_particles(rng: np.random.Generator, w: float, h: float) -> Primitives:
    """A few small dense particles in a smooth weak matrix: sparse, high contrast."""
    matrix = Primitives.of("gaussian", [0, 0, 0], np.diag([0.25 * w, 0.25 * w, 0.4 * h]), 2e-4)
    n = 24
    centers = _in_cylinder(rng, n, 0.35 * w, 0.4 * h)
    shapes = rng.uniform(w / 120, w / 50, (n, 3))
    boxes = n // 3
    return Primitives.concat(
        [
            matrix,
            Primitives.of("ellipsoid", centers[boxes:], _axes(shapes[boxes:], rng), 8e-3),
            Primitives.of("box", centers[:boxes], _axes(shapes[:boxes], rng), 6e-3),
        ]
    )


def scene_haze(rng: np.random.Generator, w: float, h: float) -> Primitives:
    """Broad low-contrast Gaussians reaching past the field of view, the weakest signal."""
    n = 20
    centers = _in_cylinder(rng, n, 0.6 * w, 0.5 * h)
    radii = rng.uniform(w / 8, w / 3, (n, 3))
    return Primitives.of("gaussian", centers, _axes(radii, rng), rng.uniform(5e-5, 1.5e-4, n))


def extra_rig(rng: np.random.Generator, w: float, h: float) -> Primitives:
    """Two dense poles of a load rig on the stage, far off axis, crossing the beam briefly.

    They are placed to cross the detector near 80 and 100 degrees, as on DIAD
    scan k11-52544, and run the full height of the detector.
    """
    del rng
    distance = 2.5 * w
    poles = []
    for crossing in (80.0, 100.0):
        # A point at azimuth a reaches lab x = 0 after a stage turn of 90 - a degrees.
        azimuth = np.deg2rad(90.0 - crossing)
        center = distance * np.array([np.cos(azimuth), np.sin(azimuth), 0])
        poles.append(center)
    axes = np.diag([w / 25, w / 25, 2 * h])
    return Primitives.of("cylinder", np.array(poles), axes, 2e-2, frame="stage")


def extra_passing(rng: np.random.Generator, w: float, h: float) -> Primitives:
    """A dense sphere crossing the beam once in the lab frame, upstream of the sample."""
    del rng
    start = np.array([-1.5 * w, -0.9 * w, 0.1 * h])
    axes = np.diag([w / 12] * 3)
    return Primitives.of("ellipsoid", start, axes, 5e-3, frame="lab", velocity=[3 * w, 0, 0])


SCENES: dict[str, Callable[[np.random.Generator, float, float], Primitives]] = {
    "beads": scene_beads,
    "blobs": scene_blobs,
    "foam": scene_foam,
    "fibres": scene_fibres,
    "particles": scene_particles,
    "haze": scene_haze,
    "rig": extra_rig,
    "passing": extra_passing,
}


def build_scene(spec: str, seed: int, w: float, h: float) -> Primitives:
    """Join the named scene parts (``beads+rig``), each drawn from its own seeded stream.

    Scene densities are written for a 2,560-pixel detector; they scale inversely
    with the width so every size sees the same transmission.
    """
    parts = []
    for index, name in enumerate(spec.split("+")):
        if name not in SCENES:
            raise ValueError(f"unknown scene {name!r}; choose from {', '.join(SCENES)}")
        rng = np.random.default_rng([seed, index, VERSION])
        parts.append(SCENES[name](rng, w, h))
    joined = Primitives.concat(parts)
    return Primitives(
        joined.kind,
        joined.frame,
        joined.center,
        joined.axes,
        joined.density * (2560 / w),
        joined.velocity,
    )


# ---------------------------------------------------------------------------------- motion

# Each preset maps an axis to terms. Translations are in pixels of a 2560-column
# detector and scale with the detector; angles are in degrees.
MOTIONS: dict[str, dict[str, list[dict[str, Any]]]] = {
    "none": {},
    "jumps": {
        "x": [{"type": "slips", "count": 3, "size": 8.0}],
        "z": [{"type": "slips", "count": 2, "size": 6.0}],
    },
    "drift": {
        "x": [{"type": "drift", "amplitude": 24.0}],
        "z": [{"type": "drift", "amplitude": 12.0}],
    },
    "sync-sine": {
        axis: [{"type": "sine", "amplitude": a, "cycles": 2.0, "phase": 0.0}]
        for axis, a in (("x", 8.0), ("z", 4.0), ("alpha", 0.15), ("beta", 0.15))
    },
    "async-sine": {
        "x": [{"type": "sine", "amplitude": 8.0, "cycles": 2.0, "phase": 0.0}],
        "z": [{"type": "sine", "amplitude": 4.0, "cycles": 3.0, "phase": 70.0}],
        "alpha": [{"type": "sine", "amplitude": 0.15, "cycles": 1.5, "phase": 140.0}],
        "beta": [{"type": "sine", "amplitude": 0.15, "cycles": 2.5, "phase": 250.0}],
    },
    "jitter": {
        "x": [{"type": "jitter", "sigma": 1.5}],
        "z": [{"type": "jitter", "sigma": 1.0}],
        "alpha": [{"type": "jitter", "sigma": 0.05}],
        "beta": [{"type": "jitter", "sigma": 0.05}],
    },
    "setup": {
        "center_u": [{"type": "offset", "value": 12.5}],
        "tilt": [{"type": "offset", "value": 0.3}],
        "roll": [{"type": "offset", "value": 0.25}],
    },
}
MOTIONS["mixed"] = {
    axis: [
        term
        for preset in ("drift", "jumps", "async-sine", "jitter", "setup")
        for term in MOTIONS[preset].get(axis, [])
    ]
    for axis in PER_VIEW + GLOBAL
}
MOTIONS["mixed"] = {k: v for k, v in MOTIONS["mixed"].items() if v}


def motion_spec(spec: str) -> dict[str, list[dict[str, Any]]]:
    """Join presets (``drift+setup``) or read a JSON mapping of axis to terms."""
    if spec.lstrip().startswith("{"):
        terms = json.loads(spec)
    else:
        terms = {}
        for name in spec.split("+"):
            if name not in MOTIONS:
                raise ValueError(f"unknown motion {name!r}; choose from {', '.join(MOTIONS)}")
            for axis, items in MOTIONS[name].items():
                terms.setdefault(axis, []).extend(items)
    unknown = set(terms) - set(PER_VIEW + GLOBAL)
    if unknown:
        raise ValueError(f"unknown motion axes {sorted(unknown)}")
    return terms


def motion_tracks(
    terms: dict[str, list[dict[str, Any]]], views: int, scale: float, seed: int
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Evaluate the motion: zero-mean per-view tracks and global offsets.

    Translations and the center are multiplied by ``scale`` (detector columns
    over 2560). Per-view tracks have their mean removed, since a constant
    translation is the center and a constant wobble is the tilt or roll.
    """
    t = np.arange(views) / max(views - 1, 1)
    tracks = {axis: np.zeros(views) for axis in PER_VIEW}
    offsets = dict.fromkeys(GLOBAL, 0.0)
    for index, axis in enumerate(PER_VIEW + GLOBAL):
        unit = scale if axis in ("x", "y", "z", "center_u", "center_v") else 1.0
        rng = np.random.default_rng([seed, 1000 + index, VERSION])
        for term in terms.get(axis, []):
            kind = term["type"]
            if axis in GLOBAL:
                if kind != "offset":
                    raise ValueError(f"{axis} takes only an offset term, not {kind!r}")
                offsets[axis] += unit * float(term["value"])
                continue
            if kind == "sine":
                phase = np.deg2rad(term.get("phase", 0.0))
                value = term["amplitude"] * np.sin(2 * np.pi * term["cycles"] * t + phase)
            elif kind == "drift":
                value = term["amplitude"] * t
            elif kind == "jump":
                value = term["size"] * (t >= term["at"])
            elif kind == "slips":
                at = rng.uniform(0.1, 0.9, term["count"])
                signs = rng.choice([-1.0, 1.0], term["count"])
                value = sum(s * term["size"] * (t >= a) for a, s in zip(at, signs, strict=True))
            elif kind == "jitter":
                value = rng.normal(0, term["sigma"], views)
            else:
                raise ValueError(f"unknown motion term {kind!r}")
            tracks[axis] += unit * np.asarray(value, np.float64)
    for axis in PER_VIEW:
        tracks[axis] -= tracks[axis].mean()
    return tracks, offsets


# ---------------------------------------------------------------------------------- geometry


@dataclass(frozen=True)
class Acquisition:
    """Declared (nominal) acquisition: what a user would tell the loader."""

    nu: int
    nv: int
    views: int
    turn: float = 180.0
    geometry: str = "parallel"  # parallel, lamino or cone
    tilt: float = 0.0  # nominal laminography tilt, degrees
    source_to_axis: float = 0.0  # cone distances, pixels
    source_to_detector: float = 0.0

    @property
    def angles(self) -> np.ndarray:
        """Stage angles in degrees, as the encoder records them."""
        return np.linspace(0.0, self.turn, self.views, endpoint=False)

    @property
    def cone(self) -> tuple[float, float] | None:
        """Source-to-axis and source-to-detector distances, or None for parallel rays."""
        return (self.source_to_axis, self.source_to_detector) if self.geometry == "cone" else None


@dataclass(frozen=True)
class Rays:
    """Per-view detector center, pixel steps and beam direction or source, in one object frame."""

    center: np.ndarray
    u: np.ndarray
    v: np.ndarray
    beam: np.ndarray
    cone: bool

    def pixels(self, points: np.ndarray) -> np.ndarray:
        """Project points (k, 3), or (views, k, 3) per view, to (views, k, 2) pixel offsets."""
        if points.ndim == 2:
            points = np.broadcast_to(points, (len(self.center), *points.shape))
        if self.cone:
            normal = np.cross(self.u, self.v)
            direction = points - self.beam[:, None]
            distance = np.einsum("ni,ni->n", normal, self.center - self.beam)
            scale = distance[:, None] / np.einsum("ni,nki->nk", normal, direction)
            points = self.beam[:, None] + scale[..., None] * direction
        difference = points - self.center[:, None]
        return np.stack(
            [
                np.einsum("nki,ni->nk", difference, step) / (step * step).sum(1)[:, None]
                for step in (self.u, self.v)
            ],
            axis=-1,
        )

    def take(self, index: np.ndarray | slice) -> Rays:
        """The rays of a subset of views."""
        return Rays(self.center[index], self.u[index], self.v[index], self.beam[index], self.cone)


def lab_rays(
    poses: np.ndarray,
    center: tuple[float, float],
    pitch: tuple[float, float] = (1.0, 1.0),
    *,
    roll: float = 0.0,
    cone: tuple[float, float] | None = None,
) -> Rays:
    """Rays in the frame that ``poses`` (views, 4, 4, frame to lab) carry into the lab.

    The beam runs along lab +y; the detector center sits at lab ``(cu, 0, cv)``,
    or ``source_to_detector - source_to_axis`` downstream of the axis for a cone,
    with the source ``source_to_axis`` upstream. Positive ``roll`` (degrees)
    turns detector u towards v.
    """
    radians = np.deg2rad(roll)
    u = pitch[0] * np.array([np.cos(radians), 0, np.sin(radians)])
    v = pitch[1] * np.array([-np.sin(radians), 0, np.cos(radians)])
    depth = 0.0 if cone is None else cone[1] - cone[0]
    detector = np.array([center[0], depth, center[1]])
    rotation, shift = poses[:, :3, :3], poses[:, :3, 3]
    inverse = np.swapaxes(rotation, 1, 2)
    centers = np.einsum("nij,nj->ni", inverse, detector - shift)
    us, vs = (np.einsum("nij,j->ni", inverse, step) for step in (u, v))
    if cone is None:
        beam = inverse[:, :, 1]
    else:
        beam = np.einsum("nij,nj->ni", inverse, np.array([0, -cone[0], 0]) - shift)
    return Rays(centers, us, vs, beam, cone is not None)


def stage_poses(angles: np.ndarray, tilt: float) -> np.ndarray:
    """Stage-to-lab poses: rotation by the angle about an axis inclined by ``tilt`` degrees."""
    poses = np.tile(np.eye(4), (len(angles), 1, 1))
    poses[:, :3, :3] = Rotation.from_euler("x", -tilt, degrees=True).as_matrix() @ (
        Rotation.from_euler("z", angles[:, None], degrees=True).as_matrix()
    )
    return poses


def sample_poses(stage: np.ndarray, tracks: dict[str, np.ndarray]) -> np.ndarray:
    """Sample-to-lab poses: axis wobble composed in the object frame, then lab translations."""
    poses = stage.copy()
    wobble = Rotation.from_euler(
        "YXZ", np.stack([tracks["beta"], tracks["alpha"], 0 * tracks["x"]], -1), degrees=True
    ).as_matrix()
    poses[:, :3, :3] = poses[:, :3, :3] @ wobble
    poses[:, :3, 3] += np.stack([tracks["x"], tracks["y"], tracks["z"]], -1)
    return poses


def pose_table(nominal: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Per-view corrections (alpha, beta, phi in degrees; x, z, y) taking nominal to true poses.

    The order and convention of :attr:`tomojax.Scan.poses`: rotations
    right-composed in the object frame, translations in the lab.
    """
    local = np.einsum("nji,njk->nik", nominal[:, :3, :3], true[:, :3, :3])
    table = np.zeros((len(true), 6))
    table[:, [1, 0, 2]] = Rotation.from_matrix(local).as_euler("YXZ", degrees=True)
    table[:, [3, 5, 4]] = true[:, :3, 3] - nominal[:, :3, 3]
    return table


# ---------------------------------------------------------------------------------- truth


@dataclass(frozen=True)
class Truth:
    """Everything needed to rebuild the scan's rays and score a fit against them."""

    acquisition: Acquisition
    scene: str
    motion: dict[str, list[dict[str, Any]]]
    detector: str
    seed: int
    offsets: dict[str, float]
    tracks: dict[str, np.ndarray] = field(repr=False)

    @property
    def scale(self) -> float:
        """Detector columns over a DIAD detector's 2,560."""
        return self.acquisition.nu / 2560

    def poses(self, frame: str = "sample") -> np.ndarray:
        """True frame-to-lab poses for every view."""
        a = self.acquisition
        stage = stage_poses(a.angles, a.tilt + self.offsets["tilt"])
        if frame == "stage":
            return stage
        if frame == "lab":
            return np.tile(np.eye(4), (a.views, 1, 1))
        return sample_poses(stage, self.tracks)

    def rays(self, frame: str = "sample") -> Rays:
        """True rays in the given object frame."""
        return lab_rays(
            self.poses(frame),
            (self.offsets["center_u"], self.offsets["center_v"]),
            roll=self.offsets["roll"],
            cone=self.acquisition.cone,
        )

    def primitives(self) -> Primitives:
        """The scene's analytic objects."""
        a = self.acquisition
        return build_scene(self.scene, self.seed, a.nu, a.nv)

    def table(self, tilt: float | None = None) -> np.ndarray:
        """True per-view pose table from a stage inclined by ``tilt`` (default the true tilt)."""
        a = self.acquisition
        tilt = a.tilt + self.offsets["tilt"] if tilt is None else tilt
        return pose_table(stage_poses(a.angles, tilt), self.poses())

    def landmarks(self, extent: float = 0.3) -> np.ndarray:
        """27 object points over the central +-extent of the sample's box."""
        a = self.acquisition
        unit = np.stack(np.meshgrid(*[np.linspace(-extent, extent, 3)] * 3, indexing="ij"), -1)
        return unit.reshape(-1, 3) * [a.nu, a.nu, a.nv]

    def save(self, directory: Path) -> None:
        """Write truth.json and truth.npz."""
        record = {
            "version": VERSION,
            "acquisition": asdict(self.acquisition),
            "scene": self.scene,
            "motion": self.motion,
            "detector": self.detector,
            "seed": self.seed,
            "offsets": self.offsets,
        }
        (directory / "truth.json").write_text(json.dumps(record, indent=2) + "\n")
        np.savez(
            directory / "truth.npz",
            angles=self.acquisition.angles,
            poses=self.poses(),
            table=self.table(),
            allow_pickle=False,
            **{f"track_{k}": v for k, v in self.tracks.items()},
        )

    @staticmethod
    def load(directory: str | os.PathLike[str]) -> Truth:
        """Read a dataset's truth back."""
        directory = Path(directory)
        record = json.loads((directory / "truth.json").read_text())
        stored = np.load(directory / "truth.npz")
        return Truth(
            Acquisition(**record["acquisition"]),
            record["scene"],
            record["motion"],
            record["detector"],
            record["seed"],
            record["offsets"],
            {axis: stored[f"track_{axis}"] for axis in PER_VIEW},
        )


def make_truth(
    acquisition: Acquisition, scene: str, motion: str, detector: str, seed: int
) -> Truth:
    """Resolve the settings into the true geometry and motion."""
    terms = motion_spec(motion)
    tracks, offsets = motion_tracks(terms, acquisition.views, acquisition.nu / 2560, seed)
    if acquisition.geometry != "cone":
        tracks["y"][:] = 0.0  # along parallel rays a translation is invisible
        offsets["center_v"] = 0.0 if acquisition.geometry == "parallel" else offsets["center_v"]
    if detector not in DETECTORS:
        raise ValueError(f"unknown detector {detector!r}; choose from {', '.join(DETECTORS)}")
    build_scene(scene, seed, acquisition.nu, acquisition.nv)  # validate the name early
    return Truth(acquisition, scene, terms, detector, seed, offsets, tracks)


# ---------------------------------------------------------------------------------- scoring


def score(estimated: Rays, truth: Rays, points: np.ndarray) -> tuple[float, float, np.ndarray]:
    """RMS and worst-view landmark error in detector pixels after one rigid gauge.

    The gauge is the one rigid motion of the object that no scan can observe;
    the detector-space error keeps center offsets and roll.
    """
    target = truth.pixels(points)

    def residual(gauge: np.ndarray) -> np.ndarray:
        moved = points @ Rotation.from_rotvec(gauge[:3]).as_matrix().T + gauge[3:]
        return (estimated.pixels(moved) - target).ravel()

    gauge = least_squares(residual, np.zeros(6), xtol=1e-11, ftol=1e-11, gtol=1e-11).x
    errors = residual(gauge).reshape(-1, len(points), 2)
    per_view = np.sqrt((errors * errors).sum(-1).mean(1))
    return float(np.sqrt((per_view * per_view).mean())), float(per_view.max()), gauge


def scan_rays(scan: tj.Scan) -> Rays:
    """A TomoJAX scan's rays in its object frame, read from its geometry without its projector."""
    from tomojax.geometry.api import is_cone_beam, view_frames

    if is_cone_beam(scan.geometry):
        frames = view_frames(scan.geometry).reshape(-1, 4, 3)
        return Rays(frames[:, 1], frames[:, 2], frames[:, 3], frames[:, 0], True)
    poses = np.asarray([scan.geometry.pose_matrix(i) for i in range(len(scan.angles))])
    return lab_rays(
        poses,
        scan.detector.center,
        (scan.detector.du, scan.detector.dv),
        roll=float(getattr(scan.geometry, "detector_roll", 0.0)),
    )


# ---------------------------------------------------------------------------------- rendering


def _local_rays(
    prims: Primitives, rays: dict[int, Rays], views: np.ndarray, time: np.ndarray
) -> np.ndarray:
    """Per (view, primitive) rays in the primitive's unit frame: origin, u, v, beam or source.

    Returns (views, primitives, 4, 3) in float64.
    """
    inverse = np.linalg.inv(prims.axes)
    out = np.empty((len(views), len(prims), 4, 3))
    for frame, r in rays.items():
        mask = prims.frame == frame
        if not mask.any():
            continue
        sub = r.take(views)
        centers = prims.center[mask][None] + time[:, None, None] * prims.velocity[mask][None]
        a = inverse[mask]
        out[:, mask, 0] = np.einsum("pij,vpj->vpi", a, sub.center[:, None] - centers)
        out[:, mask, 1] = np.einsum("pij,vj->vpi", a, sub.u)
        out[:, mask, 2] = np.einsum("pij,vj->vpi", a, sub.v)
        beam = (
            sub.beam[:, None] - centers
            if sub.cone
            else np.broadcast_to(sub.beam[:, None], centers.shape)
        )
        out[:, mask, 3] = np.einsum("pij,vpj->vpi", a, beam)
    return out


def _extent(
    prims: Primitives, rays: dict[int, Rays], views: np.ndarray, time: np.ndarray
) -> np.ndarray:
    """Detector box (u low, u high, v low, v high) each primitive can touch over these views."""
    reach = np.linalg.norm(prims.axes, axis=1).max(1)
    reach = np.where(prims.kind == KINDS.index("gaussian"), 5 * reach, reach)
    box = np.empty((4, len(prims)))
    for frame, r in rays.items():
        mask = prims.frame == frame
        if not mask.any():
            continue
        sub = r.take(views)
        centers = prims.center[mask][None] + time[:, None, None] * prims.velocity[mask][None]
        pixels = sub.pixels(np.broadcast_to(centers, (len(views), int(mask.sum()), 3)))
        magnify = 1.0
        if sub.cone:
            depth = np.linalg.norm(sub.center - sub.beam, axis=1)[:, None]
            along = np.linalg.norm(centers - sub.beam[:, None], axis=-1)
            magnify = depth / np.maximum(along - reach[mask][None], 1e-3 * depth)
        for axis, step in enumerate((sub.u, sub.v)):
            spread = reach[mask][None] * magnify / np.linalg.norm(step, axis=1)[:, None]
            box[2 * axis, mask] = (pixels[..., axis] - spread).min(0)
            box[2 * axis + 1, mask] = (pixels[..., axis] + spread).max(0)
    return box


CHUNK = 8  # primitives evaluated together in one fused pass
TILE = 128  # detector columns per tile; primitives are culled per band and tile


class Renderer:
    """Closed-form line integrals of a scene through per-view rays, a band of rows at a time.

    For each block of views, a primitive is evaluated only on the tiles of
    ``BAND`` rows by ``TILE`` columns that its bounding box reaches.
    """

    def __init__(self, prims: Primitives, rays: dict[int, Rays], nu: int, nv: int) -> None:
        self.prims = prims
        self.rays = rays
        self.cone = rays[0].cone
        self.nu = nu
        self.width = min(TILE, nu)
        self.tiles = -(-nu // self.width)
        u = np.arange(self.tiles * self.width) - (nu - 1) / 2
        self.u = u.reshape(self.tiles, self.width).astype(np.float32)
        self.rows = (np.arange(nv) - (nv - 1) / 2).astype(np.float32)
        self.bands = [(b, min(b + BAND, nv)) for b in range(0, nv, BAND)]
        self.density = np.append(prims.density, 0.0).astype(np.float32)

    def prepare(self, views: np.ndarray, time: np.ndarray) -> dict[str, Any]:
        """Host work shared by every band of a block of views."""
        local = np.empty((len(views), len(self.prims) + 1, 4, 3), np.float32)
        local[:, :-1] = _local_rays(self.prims, self.rays, views, time)
        local[:, -1] = [[0.0, 1e3, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        lab = np.zeros((len(views), 6), np.float32)
        if self.cone:
            # |C + uU + vV - S|^2 from the detector center C, steps U, V and source S;
            # rotations preserve it, so any object frame serves.
            r = self.rays[0].take(views)
            axis = r.center - r.beam
            pairs = ((axis, axis), (r.u, r.u), (r.v, r.v), (r.u, r.v), (r.u, axis), (r.v, axis))
            lab = np.stack([(x * y).sum(1) for x, y in pairs], -1).astype(np.float32)
        box = _extent(self.prims, self.rays, views, time)
        edges = self.u[:, 0] - 1, self.u[:, -1] + 1
        columns = (box[1][None] >= edges[0][:, None]) & (box[0][None] <= edges[1][:, None])
        return {"local": local, "lab": lab, "box": box, "columns": columns}

    def band(self, block: dict[str, Any], index: int) -> list[tuple[int, np.ndarray, int]]:
        """Per kind, the (tiles, slots) primitives that can reach each tile of one band.

        Unused slots name the empty primitive at the end of ``block["local"]``.
        """
        r0, r1 = self.bands[index]
        box = block["box"]
        rows = (box[3] >= self.rows[r0] - 1) & (box[2] <= self.rows[r1 - 1] + 1)
        reach = block["columns"] & rows[None]
        out = []
        for kind in range(len(KINDS)):
            members = [np.flatnonzero(t & (self.prims.kind == kind)) for t in reach]
            most = max(len(m) for m in members)
            if most == 0:
                continue
            slots = CHUNK << max(0, math.ceil(math.log2(-(-most // CHUNK))))
            index_ = np.full((self.tiles, slots), len(self.prims), np.int32)
            for t, m in enumerate(members):
                index_[t, : len(m)] = m
            out.append((kind, index_, -(-most // CHUNK)))
        return out

    def integrals(self, views: np.ndarray, time: np.ndarray | None = None) -> np.ndarray:
        """Line integrals (views, nv, nu) on the default device, without detector effects."""
        time = np.zeros(len(views)) if time is None else time
        block = self.prepare(views, time)
        out = np.empty((len(views), len(self.rows), self.nu), np.float32)
        for index, (r0, r1) in enumerate(self.bands):
            total = self.band_integrals(block, index, block["local"], self.density, self.u)
            out[:, r0:r1] = np.asarray(total)
        return out

    def band_integrals(
        self, block: dict[str, Any], index: int, local: Any, density: Any, u: Any
    ) -> Any:
        """One band's line integrals (views, rows, nu) as a device array."""
        r0, r1 = self.bands[index]
        total = jnp.zeros((len(block["lab"]), self.tiles, r1 - r0, self.width), jnp.float32)
        for kind, members, chunks in self.band(block, index):
            total = ACCUMULATE(
                total,
                local,
                density,
                members,
                np.int32(chunks),
                u,
                self.rows[r0:r1],
                block["lab"],
                kind=kind,
                cone=self.cone,
            )
        return UNFOLD(total, self.nu)


_BIG = np.float32(1e30)


def _slab(o: jax.Array, d: jax.Array) -> tuple[jax.Array, jax.Array]:
    flat = jnp.abs(d) < 1e-12
    safe = jnp.where(flat, 1.0, d)
    t1, t2 = (-1 - o) / safe, (1 - o) / safe
    inside = jnp.abs(o) <= 1
    low = jnp.where(flat, jnp.where(inside, -_BIG, _BIG), jnp.minimum(t1, t2))
    high = jnp.where(flat, jnp.where(inside, _BIG, -_BIG), jnp.maximum(t1, t2))
    return low, high


def _chord(kind: int, o: list[jax.Array], d: list[jax.Array]) -> jax.Array:
    """Length of a ray inside the unit primitive (the integral for a Gaussian)."""
    dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    s = -(o[0] * d[0] + o[1] * d[1] + o[2] * d[2]) / dd
    o = [o[i] + s * d[i] for i in range(3)]  # closest point to the unit object's center
    if KINDS[kind] == "ellipsoid":
        near = o[0] * o[0] + o[1] * o[1] + o[2] * o[2]
        return 2 * jnp.sqrt(jnp.maximum(1 - near, 0) / dd)
    if KINDS[kind] == "gaussian":
        near = o[0] * o[0] + o[1] * o[1] + o[2] * o[2]
        return jnp.sqrt(2 * jnp.pi / dd) * jnp.exp(-0.5 * near)
    if KINDS[kind] == "cylinder":
        a = d[0] * d[0] + d[1] * d[1]
        b = o[0] * d[0] + o[1] * d[1]
        c = o[0] * o[0] + o[1] * o[1] - 1
        along = a < 1e-12
        safe = jnp.where(along, 1.0, a)
        disc = b * b - a * c
        root = jnp.sqrt(jnp.maximum(disc, 0))
        low = jnp.where(
            along, jnp.where(c <= 0, -_BIG, _BIG), jnp.where(disc > 0, (-b - root) / safe, _BIG)
        )
        high = jnp.where(
            along, jnp.where(c <= 0, _BIG, -_BIG), jnp.where(disc > 0, (-b + root) / safe, -_BIG)
        )
        zl, zh = _slab(o[2], d[2])
        return jnp.maximum(jnp.minimum(high, zh) - jnp.maximum(low, zl), 0)
    bounds = [_slab(o[i], d[i]) for i in range(3)]
    low = jnp.maximum(jnp.maximum(bounds[0][0], bounds[1][0]), bounds[2][0])
    high = jnp.minimum(jnp.minimum(bounds[0][1], bounds[1][1]), bounds[2][1])
    return jnp.maximum(high - low, 0)


def _accumulate(
    total: jax.Array,  # (views, tiles, rows, width)
    local: jax.Array,  # (views, primitives + 1, 4, 3) unit-frame rays
    density: jax.Array,  # (primitives + 1,)
    members: jax.Array,  # (tiles, chunks * CHUNK) primitive indices of this kind
    count: jax.Array,  # chunks to evaluate
    u: jax.Array,  # (tiles, width)
    v: jax.Array,  # (rows,)
    lab: jax.Array,  # (views, 6) source-to-pixel distance terms for cones
    *,
    kind: int,
    cone: bool,
) -> jax.Array:
    uu = u[None, :, None, :]  # (1, tiles, 1, width)
    vv = v[None, None, :, None]  # (1, 1, rows, 1)
    if cone:
        terms = lab[:, None, None, None]
        dist = jnp.sqrt(
            terms[..., 0]
            + uu * uu * terms[..., 1]
            + vv * vv * terms[..., 2]
            + 2 * (uu * vv * terms[..., 3] + uu * terms[..., 4] + vv * terms[..., 5])
        )

    def one(k: jax.Array, total: jax.Array) -> jax.Array:
        ids = jax.lax.dynamic_slice_in_dim(members, k * CHUNK, CHUNK, axis=1)
        rays = local[:, ids][..., None, None]  # (views, tiles, CHUNK, 4, 3, 1, 1)
        weights = density[ids]  # (tiles, CHUNK)
        # One primitive at a time keeps every term (views, tiles, rows, width), so the
        # chunk compiles to one elementwise pass over the band.
        for c in range(CHUNK):
            p = rays[:, :, c]
            origin = [p[:, :, 0, i] + uu * p[:, :, 1, i] + vv * p[:, :, 2, i] for i in range(3)]
            if cone:
                direction = [(origin[i] - p[:, :, 3, i]) / dist for i in range(3)]
            else:
                direction = [p[:, :, 3, i] for i in range(3)]
            total = total + _chord(kind, origin, direction) * weights[None, :, c, None, None]
        return total

    return jax.lax.fori_loop(0, count, one, total)


def _unfold(total: jax.Array, nu: int) -> jax.Array:
    views, tiles, rows, width = total.shape
    return total.transpose(0, 2, 1, 3).reshape(views, rows, tiles * width)[..., :nu]


def _counts(
    integrals_: jax.Array,  # (views, rows, nu)
    flux: jax.Array,  # (views, rows) incident counts per pixel at unit gain
    gain: jax.Array,  # (rows, nu)
    dark: jax.Array,  # (rows, nu)
    ring: jax.Array,  # (rows, nu) gain change present only in sample frames
    bad: jax.Array,  # (rows, nu) 0 good, 1 dead, 2 hot
    keys: jax.Array,  # (views,) noise keys
    *,
    sample: bool,
) -> jax.Array:
    mean = flux[:, :, None] * gain * jnp.exp(-integrals_)
    if sample:
        mean = mean * (1 + ring)
    mean = mean + dark
    noise = jax.vmap(lambda k: jax.random.normal(k, mean.shape[1:], jnp.float32))(keys)
    value = mean + jnp.sqrt(mean) * noise
    value = jnp.where(bad == 1, dark, jnp.where(bad == 2, 65535.0, value))
    return jnp.clip(jnp.round(value), 0, 65535).astype(jnp.uint16)


ACCUMULATE = jax.jit(_accumulate, static_argnames=("kind", "cone"), donate_argnums=0)
UNFOLD = jax.jit(_unfold, static_argnums=1)
COUNTS = jax.jit(_counts, static_argnames="sample")


# ---------------------------------------------------------------------------------- detector

# Mean open-beam counts, fraction of pixels with an unrecorded gain change
# (rings) and its size, fraction of dead and hot pixels, beam intensity
# fluctuation, and beam drift between the opening and closing flats.
DETECTORS: dict[str, dict[str, float]] = {
    "clean": {
        "flux": 60000,
        "rings": 0.0,
        "ring_size": 0.0,
        "bad": 0.0,
        "fluctuation": 0.0,
        "drift": 0.0,
    },
    "typical": {
        "flux": 60000,
        "rings": 0.02,
        "ring_size": 0.004,
        "bad": 1e-4,
        "fluctuation": 0.01,
        "drift": 0.02,
    },
    "harsh": {
        "flux": 30000,
        "rings": 0.08,
        "ring_size": 0.01,
        "bad": 1e-3,
        "fluctuation": 0.03,
        "drift": 0.06,
    },
}
FLATS, DARKS = 100, 100  # per set, as on DIAD; one set before and one after the views


@dataclass(frozen=True)
class DetectorMaps:
    """Fixed per-pixel response of the detector and the beam's vertical profile."""

    gain: np.ndarray
    dark: np.ndarray
    ring: np.ndarray
    bad: np.ndarray
    profile: np.ndarray  # (nv + margin) beam profile sampled every row, for drift
    margin: int

    @staticmethod
    def make(nu: int, nv: int, settings: dict[str, float], seed: int) -> DetectorMaps:
        """Draw the maps for a detector from the seed."""
        rng = np.random.default_rng([seed, 77, VERSION])
        columns = 1 + 0.03 * np.sin(np.linspace(0, 9 * np.pi, nu) + rng.uniform(0, 6))
        gain = (1 + 0.01 * rng.standard_normal((nv, nu))) * columns
        dark = 100 + 3 * rng.standard_normal((nv, nu))
        ring = np.zeros((nv, nu))
        hit = rng.uniform(0, 1, nu) < settings["rings"]
        ring[:, hit] = settings["ring_size"] * rng.standard_normal(int(hit.sum()))
        bad = np.zeros((nv, nu), np.int8)
        flagged = rng.uniform(0, 1, (nv, nu)) < settings["bad"]
        bad[flagged] = rng.choice([1, 2], int(flagged.sum()))
        margin = max(8, nv // 8)
        rows = np.arange(-margin, nv + margin) - (nv - 1) / 2
        profile = np.exp(-0.5 * (rows / (0.9 * nv)) ** 2) * (
            1 + 0.02 * np.sin(rows / max(nv / 60, 1)) + 0.01 * np.sin(rows / max(nv / 7, 1))
        )
        return DetectorMaps(
            gain.astype(np.float32),
            dark.astype(np.float32),
            ring.astype(np.float32),
            bad,
            profile,
            margin,
        )

    def flux(self, time: np.ndarray, settings: dict[str, float], seed: int) -> np.ndarray:
        """Incident counts (frames, nv) at scan time fractions in [0, 1]."""
        rng = np.random.default_rng([seed, 78, VERSION])
        phase = rng.uniform(0, 2 * np.pi, 2)
        level = settings["flux"] * (
            1
            + settings["fluctuation"] * np.sin(2 * np.pi * 7.3 * time + phase[0])
            + settings["drift"] * (time - 0.5)
        )
        # the beam moves up by settings["drift"] * nv / 4 rows over the scan
        nv = self.gain.shape[0]
        shift = settings["drift"] * nv / 4 * time
        rows = np.arange(nv)[None] + self.margin - shift[:, None]
        sampled = np.stack([np.interp(r, np.arange(len(self.profile)), self.profile) for r in rows])
        return (level[:, None] * sampled).astype(np.float32)


# ---------------------------------------------------------------------------------- writing


def frame_plan(views: int) -> tuple[np.ndarray, np.ndarray]:
    """Image keys and scan time fractions of every frame, in file order."""
    key = np.concatenate(
        [np.ones(FLATS), np.full(DARKS, 2), np.zeros(views), np.ones(FLATS), np.full(DARKS, 2)]
    ).astype(np.int32)
    time = np.concatenate(
        [np.zeros(FLATS + DARKS), np.arange(views) / max(views - 1, 1), np.ones(FLATS + DARKS)]
    )
    return key, time


def _imaging_file(path: Path, shape: tuple[int, int, int], angles: np.ndarray) -> list[int]:
    """Write the detector file with its uint16 stack allocated; return each frame's offset."""
    import h5py

    with h5py.File(path, "w") as f:
        entry = f.create_group("entry")
        entry.attrs["NX_class"] = "NXentry"
        group = entry.create_group("detector")
        group.attrs.update(
            {"NX_class": "NXdata", "signal": "detector", "axes": "gts_cs_theta_set,.,."}
        )
        group.attrs["gts_cs_theta_set_indices"] = "0"
        plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        plist.set_chunk((1, *shape[1:]))
        plist.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
        plist.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
        space = h5py.h5s.create_simple(shape)
        dataset = h5py.h5d.create(group.id, b"detector", h5py.h5t.NATIVE_UINT16, space, dcpl=plist)
        offsets = [dataset.get_chunk_info_by_coord((i, 0, 0)).byte_offset for i in range(shape[0])]
        group.create_dataset("gts_cs_theta_set", data=angles).attrs["units"] = "mm"
    return offsets


def _nexus_file(path: Path, link: str, angles: np.ndarray, key: np.ndarray) -> None:
    """Write the NeXus file that links the stack as GDA does on K11."""
    import h5py

    def group(parent: h5py.Group, name: str, nx_class: str) -> h5py.Group:
        child = parent.create_group(name)
        child.attrs["NX_class"] = nx_class
        return child

    stack = h5py.ExternalLink(link, "/entry/detector/detector")
    with h5py.File(path, "w") as f:
        entry = group(f, "entry", "NXentry")
        entry.attrs["default"] = "imaging"
        plot = group(entry, "imaging", "NXdata")
        plot.attrs["signal"] = "data"
        plot.attrs["axes"] = np.array([b"gts_cs_theta", b".", b"."])
        plot.attrs["gts_cs_theta_indices"] = np.array([0], np.int32)
        plot.attrs["gts_theta_indices"] = np.array([0], np.int32)
        plot["data"] = stack
        plot["gts_cs_theta"] = h5py.ExternalLink(link, "/entry/detector/gts_cs_theta_set")
        plot.create_dataset("gts_theta", data=angles)  # the encoder, without units
        instrument = group(entry, "instrument", "NXinstrument")
        detector = group(instrument, "imaging", "NXdetector")
        detector["data"] = stack
        detector.create_dataset("image_key", data=key)
        stage = group(instrument, "gts", "NXpositioner")
        stage.create_dataset("gts_theta", data=float(angles[0])).attrs["units"] = "deg"
        tomo = group(entry, "tomo_entry", "NXsubentry")
        tomo.create_dataset("definition", data="NXtomo")
        group(tomo, "data", "NXcollection")["data"] = stack
        tomo_detector = group(group(tomo, "instrument", "NXinstrument"), "detector", "NXdetector")
        tomo_detector["data"] = stack
        tomo_detector["image_key"] = h5py.SoftLink("/entry/instrument/imaging/image_key")
        tomo_detector.create_dataset("x_rotation_axis_pixel_position", data="NaN")
        group(tomo, "sample", "NXsample")


@dataclass
class Generated:
    """Where a dataset went and how long each part took."""

    path: Path
    seconds: float
    render_seconds: float
    write_seconds: float
    bytes: int
    primitives: int
    devices: int


class _Writer:
    """Renders blocks of frames on every local device and writes them at their offsets."""

    def __init__(self, truth: Truth, imaging: Path, offsets: list[int], batch: int) -> None:
        a = truth.acquisition
        self.shape = (a.nv, a.nu)
        self.key, self.time = frame_plan(a.views)
        settings = DETECTORS[truth.detector]
        self.maps = DetectorMaps.make(a.nu, a.nv, settings, truth.seed)
        self.flux = self.maps.flux(self.time, settings, truth.seed)
        rays = {index: truth.rays(frame) for index, frame in enumerate(FRAMES)}
        self.renderer = Renderer(truth.primitives(), rays, a.nu, a.nv)
        self.root = jax.random.key(truth.seed)
        self.offsets = offsets
        self.devices = jax.local_devices()
        sample = np.flatnonzero(self.key == 0)
        calibration = np.flatnonzero(self.key != 0)
        self.jobs = [calibration[i : i + batch] for i in range(0, len(calibration), batch)]
        self.jobs += [sample[i : i + batch] for i in range(0, len(sample), batch)]
        self.timing = {"render": 0.0, "write": 0.0}
        self.done = 0
        self.lock = threading.Lock()
        self.fd = os.open(imaging, os.O_WRONLY)

    def state(self, device: Any) -> dict[str, Any]:
        """Each band's detector maps and the fixed renderer inputs, on one device."""
        bands = [
            {
                name: jax.device_put(getattr(self.maps, name)[r0:r1], device)
                for name in ("gain", "dark", "ring", "bad")
            }
            for r0, r1 in self.renderer.bands
        ]
        return {
            "bands": bands,
            "u": jax.device_put(self.renderer.u, device),
            "density": jax.device_put(self.renderer.density, device),
        }

    def render(self, frames: np.ndarray, state: dict[str, Any], device: Any) -> np.ndarray:
        """Counts of a block of frames, all flats and darks or all sample views."""
        renderer = self.renderer
        sample = bool(self.key[frames[0]] == 0)
        block = local = None
        if sample:
            block = renderer.prepare(frames - (FLATS + DARKS), self.time[frames])
            local = jax.device_put(block["local"], device)
            block["lab"] = jax.device_put(block["lab"], device)
        lit = (self.key[frames] != 2)[:, None]  # darks see no beam
        pending = []
        for index, (r0, r1) in enumerate(renderer.bands):
            keys = jax.vmap(
                lambda f, b=index: jax.random.fold_in(jax.random.fold_in(self.root, f), b)
            )(np.asarray(frames, np.uint32))
            if block is None:
                zero = np.zeros((len(frames), r1 - r0, self.shape[1]), np.float32)
                total = jax.device_put(zero, device)
            else:
                total = renderer.band_integrals(block, index, local, state["density"], state["u"])
            maps = state["bands"][index]
            pending.append(
                COUNTS(
                    total,
                    jax.device_put(self.flux[frames, r0:r1] * lit, device),
                    maps["gain"],
                    maps["dark"],
                    maps["ring"],
                    maps["bad"],
                    jax.device_put(keys, device),
                    sample=sample,
                )
            )
        out = np.empty((len(frames), *self.shape), np.uint16)
        for (r0, r1), result in zip(renderer.bands, pending, strict=True):
            out[:, r0:r1] = np.asarray(result)
        return out

    def write(self, frames: np.ndarray, block: np.ndarray) -> None:
        """Write rendered frames into their preallocated chunks."""
        t0 = time.perf_counter()
        for i, frame in enumerate(frames):
            os.pwrite(self.fd, block[i].data, self.offsets[frame])
        with self.lock:
            self.timing["write"] += time.perf_counter() - t0

    def work(self, index: int, writers: ThreadPoolExecutor) -> None:
        """Render every ``len(devices)``-th block on one device, overlapping the writes."""
        device = self.devices[index]
        state = self.state(device)
        queued: list[Any] = []
        for frames in self.jobs[index :: len(self.devices)]:
            t0 = time.perf_counter()
            block = self.render(frames, state, device)
            with self.lock:
                self.timing["render"] += time.perf_counter() - t0
                self.done += 1
                if self.done % max(1, len(self.jobs) // 10) == 0:
                    print(f"rendered {self.done} of {len(self.jobs)} blocks", file=sys.stderr)
            queued.append(writers.submit(self.write, frames, block))
            while len(queued) > 2:  # bound the blocks waiting for the disk
                queued.pop(0).result()
        for future in queued:
            future.result()

    def run(self) -> None:
        """Render and write every frame, then flush the file."""
        count = len(self.devices)
        try:
            with ThreadPoolExecutor(2 * count) as writers, ThreadPoolExecutor(count) as pool:
                for future in [pool.submit(self.work, i, writers) for i in range(count)]:
                    future.result()
            os.fsync(self.fd)
        finally:
            os.close(self.fd)


def generate(
    directory: str | os.PathLike[str],
    acquisition: Acquisition,
    *,
    scene: str = "beads",
    motion: str = "mixed",
    detector: str = "typical",
    seed: int = 0,
    name: str | None = None,
) -> Generated:
    """Render and write one dataset as DIAD lays out a scan, with its truth beside it.

    Every local device renders a share of the frames. The result depends only
    on the settings and ``seed``.
    """
    start = time.perf_counter()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = name or directory.name
    truth = make_truth(acquisition, scene, motion, detector, seed)
    truth.save(directory)
    a = acquisition
    key, _ = frame_plan(a.views)
    angles = np.concatenate(
        [np.zeros(FLATS + DARKS), a.angles, np.full(FLATS + DARKS, a.angles[-1])]
    )
    (directory / name).mkdir(exist_ok=True)
    imaging = directory / name / f"{name}-imaging.h5"
    offsets = _imaging_file(imaging, (len(key), a.nv, a.nu), angles)
    _nexus_file(directory / f"{name}.nxs", f"{name}/{imaging.name}", angles, key)
    writer = _Writer(truth, imaging, offsets, max(1, min(64, (1 << 25) // (BAND * a.nu))))
    writer.run()
    return Generated(
        directory / f"{name}.nxs",
        time.perf_counter() - start,
        writer.timing["render"],
        writer.timing["write"],
        len(key) * a.nv * a.nu * 2,
        len(writer.renderer.prims),
        len(writer.devices),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Generate one dataset from the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("output", type=Path, help="dataset directory (created)")
    parser.add_argument("--size", choices=SIZES, default="s")
    parser.add_argument("--detector-size", type=int, nargs=2, metavar=("NU", "NV"))
    parser.add_argument("--views", type=int)
    parser.add_argument(
        "--turn", type=float, help="degrees; default 180 for parallel, 360 otherwise"
    )
    parser.add_argument("--geometry", choices=("parallel", "lamino", "cone"), default="parallel")
    parser.add_argument("--scene", default="beads", help=f"parts joined by +: {', '.join(SCENES)}")
    parser.add_argument(
        "--motion", default="mixed", help=f"presets joined by + ({', '.join(MOTIONS)}) or JSON"
    )
    parser.add_argument("--detector", choices=DETECTORS, default="typical")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    nu, nv, views = SIZES[args.size]
    if args.detector_size:
        nu, nv = args.detector_size
    views = args.views or views
    turn = args.turn or (180.0 if args.geometry == "parallel" else 360.0)
    if args.geometry == "lamino":
        acquisition = Acquisition(nu, nv, views, turn, "lamino", tilt=30.0)
    elif args.geometry == "cone":
        acquisition = Acquisition(nu, nv, views, turn, "cone", 0.0, 4.0 * nu, 6.0 * nu)
    else:
        acquisition = Acquisition(nu, nv, views, turn)
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"output directory is not empty: {args.output}")
    result = generate(
        args.output,
        acquisition,
        scene=args.scene,
        motion=args.motion,
        detector=args.detector,
        seed=args.seed,
    )
    print(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in asdict(result).items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
