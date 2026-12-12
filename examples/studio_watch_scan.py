"""Write the raw Calibre 11.5 watch scan behind the Studio pictures in the README and docs.

The 36.4 mm cased Calibre 11.5 watch of ``_watch.py`` is traced by gVXR at
120 keV, 600 views over a half turn on 928 x 224 pixels of 58.0 µm, as uint16
detector counts with 20 flat and 10 dark fields in one NXtomo stack. It has
something for each recipe step to fix: the rotation axis projects 10.6 pixels
off the detector center; the sample wobbles by up to 0.2° about two axes and
shifts by up to 5.6 pixels across the rotation axis and 3.6 along it, smoothly
from view to view; 40 detector columns have drifted 8-25% since the flat fields
were taken, so they ring; and every view carries 150 zingers. A JSON file
beside the scan records the axis offset and the drifted columns.

    uv run --no-sync python examples/studio_watch_scan.py "Watch movement.nxs"

``tools/studio_gallery.py`` writes it, then has Studio import it and run it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

import _watch
import tomojax as tj
from tomojax.geometry import stack_view_poses

# The scan: 58.0 µm pixels across the 52.0 mm field of the cased Calibre 11.5 watch.
WIDTH, HEIGHT, FIELD, MIDDLE = 928, 224, 52.0, 1.85
VIEWS, PHOTONS, DARK = 600, 4.5e4, 100.0
FLATS, DARKS = 20, 10
CENTER_PX, ROTATION_DEG = 10.6, 0.25  # the axis offset and the largest wobble, as in align_watch
DRIFTED_COLUMNS, ZINGERS_PER_VIEW = 40, 150


def motion(angles: np.ndarray, pitch: float) -> np.ndarray:
    """Per-view poses: three rotations, then three shifts in mm.

    The wobble of ``align_watch`` and a slow drift, smooth from view to view as the Align
    step's per-view fit models motion.
    """
    theta = np.deg2rad(angles)
    drift = np.linspace(-1, 1, len(angles))
    rotation = np.deg2rad(ROTATION_DEG)
    params = np.zeros((len(angles), 6))
    params[:, 0] = rotation * 0.8 * np.sin(2 * theta + 0.4)
    params[:, 1] = rotation * 0.8 * np.cos(2 * theta)
    params[:, 3] = pitch * (1.6 * np.sin(2 * theta + 1.1) + 1.2 * drift)
    params[:, 4] = pitch * (1.0 * np.sin(4 * theta) + 0.8 * drift)
    return params


def write_scan(path: Path, blender: Path, gvxr_python: Path) -> None:
    """Trace the moving watch with gVXR and write raw counts, flats and darks as NXtomo."""
    pixel = FIELD / (WIDTH - 32)
    grid = tj.Grid(WIDTH, WIDTH, HEIGHT, pixel, pixel, pixel, vol_center=(0.0, 0.0, MIDDLE))
    panel = tj.Detector(WIDTH, HEIGHT, pixel, pixel, center=(0.0, MIDDLE))
    angles = np.linspace(0, 180, VIEWS, endpoint=False)
    nominal = np.asarray(
        stack_view_poses(tj.ParallelGeometry(grid, panel, angles), VIEWS), np.float64
    )
    # The motion of align_watch in millimetres: its pitch was 77 µm, twice this one.
    params = motion(angles, 2 * pixel)
    poses = nominal.copy()
    poses[:, :3, :3] = (
        poses[:, :3, :3] @ Rotation.from_euler("YXZ", params[:, [1, 0, 2]]).as_matrix()
    )
    poses[:, :3, 3] += params[:, [3, 5, 4]]
    light = _watch.transmission(
        _watch.case_meshes(blender),
        poses,
        (HEIGHT, WIDTH),
        pixel,
        center=(CENTER_PX * pixel, MIDDLE),
        gvxr_python=gvxr_python,
    )

    frames, columns = detector(light)
    rotation = np.concatenate([np.zeros(DARKS + FLATS), angles])
    write_nxtomo(path, frames, rotation, pixel)
    truth = {
        "axis_offset_px": CENTER_PX,
        "drifted_columns": sorted(int(c) for c in columns),
        "motion": "the wobble of examples/align_watch.py and a slow drift, smooth between views",
    }
    path.with_suffix(".json").write_text(json.dumps(truth, indent=2) + "\n")


def detector(light: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Darks, flats and counts through ``light`` as uint16 frames, and the drifted columns."""
    rng = np.random.default_rng(7)
    # Every pixel has its own gain, which the flat fields record and calibrate away.
    gain = rng.normal(1.0, 0.04, (HEIGHT, WIDTH)) * np.linspace(0.9, 1.1, WIDTH)
    flats = rng.poisson(PHOTONS * gain, (FLATS, HEIGHT, WIDTH)) + DARK
    darks = rng.poisson(DARK, (DARKS, HEIGHT, WIDTH))
    # Columns that drifted after the flats were taken: rings the flat field leaves in.
    drift = np.ones(WIDTH)
    columns = rng.choice(np.arange(40, WIDTH - 40), DRIFTED_COLUMNS, replace=False)
    drift[columns] = 1 + rng.choice([-1, 1], DRIFTED_COLUMNS) * rng.uniform(
        0.08, 0.25, DRIFTED_COLUMNS
    )
    counts = rng.poisson(PHOTONS * gain * drift * light).astype(np.float64)
    counts += rng.poisson(DARK, counts.shape)
    # Zingers: scattered photons striking single pixels and pairs.
    for view in range(len(counts)):
        rows = rng.integers(1, HEIGHT - 1, ZINGERS_PER_VIEW)
        cols = rng.integers(1, WIDTH - 1, ZINGERS_PER_VIEW)
        bright = rng.uniform(1.0, 2.0, ZINGERS_PER_VIEW) * PHOTONS
        counts[view, rows, cols] += bright
        wide = rng.random(ZINGERS_PER_VIEW) < 0.3
        counts[view, rows[wide], cols[wide] + 1] += bright[wide] / 2
    frames = np.concatenate([darks, flats, np.clip(counts, 0, 65535)]).astype(np.uint16)
    return frames, columns


def write_nxtomo(path: Path, frames: np.ndarray, angles: np.ndarray, pixel: float) -> None:
    """Write darks, flats and projections as one NXtomo stack keyed by ``image_key``."""
    keys = np.concatenate([np.full(DARKS, 2), np.full(FLATS, 1), np.zeros(VIEWS)])
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with h5py.File(partial, "w") as file:
        entry = file.create_group("entry")
        entry.attrs["NX_class"] = "NXentry"
        entry["definition"] = "NXtomo"
        entry["title"] = "Calibre 11.5 cased watch, gVXR at 120 keV"
        group = entry.create_group("instrument/detector")
        group.attrs["NX_class"] = "NXdetector"
        group.create_dataset("data", data=frames, chunks=(1, HEIGHT, WIDTH))
        group["image_key"] = keys.astype(np.int32)
        for name in ("x_pixel_size", "y_pixel_size"):
            group[name] = pixel
            group[name].attrs["units"] = "mm"
        sample = entry.create_group("sample")
        sample["name"] = "Calibre 11.5"
        angle = sample.create_dataset("transformations/rotation_angle", data=angles)
        angle.attrs["units"] = "degree"
    partial.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="The NXtomo file to write")
    parser.add_argument("--blender", type=Path, default=_watch.BLENDER)
    parser.add_argument("--gvxr-python", type=Path, default=_watch.GVXR_PYTHON)
    args = parser.parse_args()
    write_scan(args.out, args.blender, args.gvxr_python)


if __name__ == "__main__":
    main()
