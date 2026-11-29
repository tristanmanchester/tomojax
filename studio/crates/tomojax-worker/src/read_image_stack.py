"""Register TIFF pages as detector frames or volume slices for Studio's plane reader."""

import json
from pathlib import Path
import sys

import numpy as np

from tomojax.io.api import read_tiff_frames


def register(path: Path, cache: Path, settings: dict) -> dict:
    """Decode a single sample or register the chosen role one page at a time."""
    frames = read_tiff_frames(path, lazy=True)
    count = len(frames)
    sample = settings.get("sample", False)
    if sample:
        frames = frames.frames_at(slice(count // 2, count // 2 + 1))
    volume = settings.get("volume", False)
    member = "volume" if volume else "counts"
    names = ("z", "y", "x") if volume else ("view", "v", "u")
    spacing = settings.get("pitch")
    axes = [
        {
            "name": name,
            "frame": "volume" if volume else ("acquisition" if name == "view" else "detector"),
            "unit": "mm" if volume and spacing else "pixel",
            "coordinates": {"type": "uniform", "origin": 0, "spacing": spacing or 1},
        }
        for name in names
    ]
    if not volume and not sample:
        angles = np.load(settings["angles"], mmap_mode="r", allow_pickle=False)
        if angles.shape != (len(frames),) or not np.isfinite(angles).all():
            raise ValueError(f"Choose an angles file with {len(frames)} finite values in degrees")
        axes[0].update(
            unit="degree",
            coordinates={
                "type": "coordinates",
                "values": {"type": "npy", "path": settings["angles"]},
            },
        )
    image = np.lib.format.open_memmap(cache, mode="w+", dtype=frames.dtype, shape=frames.shape)
    for i in range(len(frames)):
        image[i] = frames[len(frames) - 1 - i if settings.get("reverse") and volume else i]
    image.flush()
    array = {
        "axes": axes,
        "shape": frames.shape,
        "dtype": frames.dtype.name,
        "unit": settings.get("unit", "") if volume else "counts",
        "domain": "volume" if volume else "counts",
    }
    return {
        "type": "stored",
        "kind": "image_stack" if sample else ("array" if volume else "frames"),
        "arrays": {member: array},
        "report": {"image_stack": True, "settings": settings, "image_count": count},
    }


if __name__ == "__main__":
    sys.stdout.write(
        json.dumps(register(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3])))
    )
