"""Shared pieces of the gallery figures: phantoms, measurement noise and plots.

The phantoms are the procedural generators in ``bench/phantoms``. Each figure
projects a phantom voxelized finer than the reconstruction grid, so the data
are not made by the model that inverts them.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".artifacts" / "figures" / "phantoms"


def phantom(name: str, n: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the ``name`` phantom at ``n`` voxels per side, building it once."""
    path = CACHE / f"{name}-{n}-zyx.npz"
    if path.exists():
        with np.load(path) as data:
            return data["volume"], json.loads(str(data["meta"]))
    sys.path.insert(0, str(ROOT / "bench" / "phantoms"))
    volume, meta = getattr(importlib.import_module(name), name)(n)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, volume=volume, meta=json.dumps(meta))
    return volume, meta


def counts(
    line_integrals: np.ndarray, photons: float, rng: np.random.Generator, gain: Any = 1.0
) -> np.ndarray:
    """Poisson counts of a beam of ``photons`` per pixel through ``line_integrals``."""
    mean = photons * gain * np.exp(-np.asarray(line_integrals, np.float64))
    return rng.poisson(mean).astype(np.float32)


def relative_error(volume: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    """Relative L2 error of ``volume`` against ``truth`` inside ``mask``."""
    difference = np.asarray(volume, np.float64)[mask] - truth[mask]
    return float(np.linalg.norm(difference) / np.linalg.norm(truth[mask]))


def downsample(volume: np.ndarray, n: int) -> np.ndarray:
    """Average ``volume`` onto ``n`` voxels per side (the reconstruction grid)."""
    from scipy.sparse import csr_array

    result = np.asarray(volume, dtype=np.float32)
    for axis, side in enumerate(volume.shape):
        # Both sets of cell edges are integers in units of 1/(side * n) of the field.
        source = np.arange(side + 1) * n
        target = np.arange(n + 1)[:, None] * side
        overlap = np.minimum(target[1:], source[1:]) - np.maximum(target[:-1], source[:-1])
        weights = csr_array(np.maximum(overlap, 0).astype(np.float32) / side)
        planes = np.moveaxis(result, axis, 0)
        averaged = weights @ planes.reshape(side, -1)
        result = np.moveaxis(averaged.reshape(n, *planes.shape[1:]), 0, axis)
    return result


def style() -> None:
    """Matplotlib settings shared by the figures."""
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.titlepad": 4,
            "image.cmap": "gray",
            "image.interpolation": "nearest",
        }
    )


def shrunk(image: np.ndarray, pixels: int) -> np.ndarray:
    """Average ``image`` over square blocks so that it is at most ``pixels`` across.

    A slice drawn smaller than its pixel count must be averaged, not decimated:
    keeping every n-th pixel keeps the per-pixel noise at a fraction of the size.
    The last rows and columns that do not fill a block are dropped.
    """
    image = np.asarray(image, np.float32)
    k = -(-max(image.shape) // pixels)
    if k == 1:
        return image
    rows, columns = (side // k * k for side in image.shape)
    return image[:rows, :columns].reshape(rows // k, k, columns // k, k).mean(axis=(1, 3))


def panel(
    ax: Any, image: np.ndarray, title: str, vmin: float, vmax: float, *, pixels: int = 400
) -> None:
    """Show a slice ``image`` (rows, columns) without axes, averaged to ``pixels`` across.

    Axis coordinates stay in the pixels of ``image``, so overlays need no scaling.
    """
    rows, columns = np.shape(image)
    ax.imshow(
        shrunk(image, pixels),
        origin="lower",
        vmin=vmin,
        vmax=vmax,
        extent=(-0.5, columns - 0.5, -0.5, rows - 0.5),
    )
    ax.set_title(title)
    ax.set_axis_off()


def save(fig: Any, path: Path, *, palette: bool = True) -> None:
    """Write ``fig`` to ``path`` and close it: a 256-color PNG unless ``palette`` is False."""
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    if palette:  # gray figures fit 256 colors; one with color gradients does not
        with Image.open(path) as image:
            quantized = image.convert("RGB").quantize(256)
        quantized.save(path, optimize=True)
    print(f"wrote {path}")
