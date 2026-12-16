"""Reconstruct the synthetic package, then check recovered motion and enclosed cavities."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image
from scipy import ndimage

import tomojax as tj
from tomojax.geometry import stack_view_poses

if TYPE_CHECKING:
    from tomojax import Scan


def _cavities(volume: np.ndarray, threshold: float) -> dict[str, list[int]]:
    # Only the solder layer. Top view from +z with A1 at the upper left.
    solid = volume[:52, ::-1, :] > threshold
    regions, _ = ndimage.label(solid)
    # Thin streaks can span the same bounding box as a ball. Require at
    # least the metal volume of a sphere 26 voxels across.
    volumes = np.bincount(regions.ravel())[1:]
    boxes = [
        box
        for box, size in zip(ndimage.find_objects(regions), volumes, strict=True)
        if box and size >= np.pi * 26**3 / 6
    ]
    if len(boxes) != 100:
        raise ValueError(f"Found {len(boxes)} balls")
    by_row = sorted(boxes, key=lambda b: b[1].start)
    cavities = {}
    for i, letter in enumerate("ABCDEFGHJK"):
        row = sorted(by_row[i * 10 : i * 10 + 10], key=lambda b: b[2].start)
        for j, box in enumerate(row, 1):
            metal = solid[box]
            gas = ndimage.binary_fill_holes(metal) & ~metal
            labels, _ = ndimage.label(gas)
            sizes = np.bincount(labels.ravel())[1:]
            cavities[f"{letter}{j}"] = sorted(sizes[sizes > 20].tolist(), reverse=True)
    return cavities


def _planes(dest: Path, scan: Scan, label: str) -> None:
    volume = np.asarray(tj.reconstruct(scan, "fbp", slices=range(37, 141, 103)).volume)
    for plane, limit, name in zip(volume, [6.0, 2.0], ["solder", "wires"], strict=True):
        image = np.uint8(np.clip((plane[::-1] + 0.1) / (limit + 0.1), 0, 1) * 255)
        Image.fromarray(image).save(dest / f"{name}-{label}.png")


def verify(root: Path) -> None:
    """Run the two-step inspection without the planted poses, then score it."""
    dest = root / "verification"
    dest.mkdir(exist_ok=True)
    scan = tj.load(root / "inspection" / "L0042.nxs")
    _planes(dest, scan, "initial")
    centre = tj.align(
        scan, fit="center", method="joint", resolution=208, iterations=6, image_iterations=8
    )
    _planes(dest, centre.scan, "center")
    calibrated = centre.scan.detector.center[0] / scan.detector.du
    print(f"Centre {calibrated:.4f} px", flush=True)
    result = tj.align(
        centre.scan, fit="translations", resolution=208, iterations=6, image_iterations=8
    )
    _planes(dest, result.scan, "aligned")
    poses = np.asarray(stack_view_poses(result.scan.geometry, len(scan.angles)), dtype=float)
    np.save(dest / "poses.npy", poses)
    # Keep the 8 GB demonstration GPU within memory while retaining the native voxel grid.
    subset = result.scan.selected(slice(None, None, 4))
    volume = np.asarray(tj.reconstruct(subset, "cgls", iterations=20).volume)
    np.save(dest / "reconstruction.npy", volume)
    for index, name, limit in [(37, "solder", 7.0), (90, "substrate", 2.0), (140, "wires", 2.0)]:
        image = np.uint8(np.clip((volume[index, ::-1] + 0.1) / (limit + 0.1), 0, 1) * 255)
        Image.fromarray(image).save(dest / f"{name}-cgls.png")
    _score(root, scan, calibrated, poses, volume)


def matched_shifts(poses: np.ndarray, true_px: np.ndarray, pitch: float) -> np.ndarray:
    """Match the specimen origin with one shared 3D translation, in pixel units."""
    projection = poses[:, [0, 2], :3].reshape(-1, 3)
    estimated = poses[:, [0, 2], 3] / pitch
    origin = np.linalg.lstsq(projection, (true_px - estimated).ravel(), rcond=None)[0]
    return estimated + (projection @ origin).reshape(-1, 2)


def _score(
    root: Path, scan: Scan, calibrated: float, poses: np.ndarray, volume: np.ndarray
) -> None:
    # These thresholds are calibrated on this phantom. Higher cutoffs erase
    # thin metal near the mask. Keep the missed cavities in the report.
    sizes = {str(t): _cavities(volume, t) for t in (1.75, 2.0, 2.5, 3.0, 3.5)}
    findings = {t: {key: len(v) for key, v in joints.items()} for t, joints in sizes.items()}
    grid = scan.grid
    voxel = grid.vx * grid.vy * grid.vz
    diameters = {
        t: {
            key: (1000 * np.cbrt(6 * voxel * np.asarray(v) / np.pi)).tolist()
            for key, v in joints.items()
            if v
        }
        for t, joints in sizes.items()
    }
    with (root / "truth" / "joints.csv").open() as stream:
        expected = {row["joint"]: int(row["voids"]) for row in csv.DictReader(stream)}
    with np.load(root / "truth" / "motion.npz") as truth:
        true_px = truth["shift_px"]
        bias = calibrated - float(truth["cor_px"])
    estimated = matched_shifts(poses, true_px, scan.detector.du)
    np.save(root / "verification" / "shifts_px.npy", estimated)
    rms = np.sqrt(((estimated - true_px) ** 2).mean(axis=0))
    metrics = {
        "center_px": calibrated,
        "bias_px": bias,
        "shift_rms_px": rms.tolist(),
        "cavities_by_threshold": findings,
        "equivalent_diameter_um_by_threshold": diameters,
    }
    (root / "verification" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Shift RMS (px)", rms, "cavity counts", [sum(v.values()) for v in findings.values()])
    missed = any(findings[t] != expected for t in ("1.75", "2.0"))
    extras = any(count > expected[k] for row in findings.values() for k, count in row.items())
    if abs(bias) > 0.1 or rms.max() > 0.15 or missed or extras:
        raise ValueError("Check geometry and cavity counts in metrics.json")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
