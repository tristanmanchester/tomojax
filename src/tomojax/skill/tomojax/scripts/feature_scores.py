"""Score a reconstruction on an agreed feature, without ground truth.

Every score compares a volume with itself inside a feature mask and a surrounding
mask. Pass a reconstruction and its feature objects to check their physical grids,
or supply bare arrays already sampled on the same grid. Higher contrast-to-noise,
lower noise and a narrower edge are better; compare candidates on the same masks.

Run it on saved arrays::

    python feature_scores.py volume.npy feature.npy surround.npy

or call ``scores(volume, feature, surround)`` from Python, for example in the TomoJAX
MCP python tool with ``runpy.run_path(path)["scores"]``.
"""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage

if TYPE_CHECKING:
    from tomojax import Reconstruction
    from tomojax.cli.execution import Feature


def contrast_to_noise(
    volume: np.ndarray, feature: np.ndarray, surround: np.ndarray
) -> float | None:
    """Difference of the means over the pooled standard deviation, or None for zero noise."""
    pooled = np.hypot(noise(volume, feature), noise(volume, surround)) / np.sqrt(2)
    if pooled == 0:
        return None
    return float(abs(volume[feature].mean() - volume[surround].mean()) / pooled)


def noise(volume: np.ndarray, feature: np.ndarray) -> float:
    """Standard deviation inside the feature, which should be uniform."""
    values = np.asarray(volume[feature], dtype=np.float64)
    if not values.size:
        raise ValueError("the scoring masks must each contain at least one voxel")
    # Subtract a sample first so identical values have exactly zero spread, even
    # when summing their common level would round the mean away from that value.
    values -= values[0]
    return float(values.std())


def edge_width(volume: np.ndarray, feature: np.ndarray, reach: float = 6.0) -> float | None:
    """The 10-90% rise distance in voxels, or None when the profile has no contrast.

    Values within ``reach`` voxels of the boundary are averaged in half-voxel bins
    of signed distance (negative inside), giving the edge profile. A step edge
    measures under one voxel and an edge blurred by a Gaussian of sigma about 2.4
    sigma (the ideal 10-90% rise is 2.56 sigma; binning a curved boundary reads low).
    The feature must be thicker than the blur: across a thin shell both of its edges
    fall within ``reach`` and the width measures the shell's own profile.
    """
    crop = (slice(1, -1),) * feature.ndim
    inside = np.asarray(ndimage.distance_transform_edt(np.pad(feature, 1)))[crop]
    outside = np.asarray(ndimage.distance_transform_edt(~feature))
    distance = np.where(feature, 0.5 - inside, outside - 0.5)
    near = np.abs(distance) <= reach
    edges = np.arange(-reach, reach + 0.5, 0.5)
    which = np.digitize(distance[near], edges)
    values, distances = np.asarray(volume[near], dtype=np.float64), distance[near]
    values -= values[0]  # remove the common level before averaging different bin sizes
    centers: list[float] = []
    profile: list[float] = []
    for b in range(1, len(edges)):
        selected = which == b
        if selected.any():
            centers.append(distances[selected].mean())
            profile.append(values[selected].mean())
    x, y = np.asarray(centers), np.asarray(profile)
    hi, lo = y[0], y[-1]
    if hi == lo:
        return None
    level = (y - lo) / (hi - lo)  # 1 inside, 0 outside

    def crossing(fraction: float) -> float:
        # The first position, from inside outwards, where the profile falls below it.
        k = int(np.argmax(level < fraction))
        return float(np.interp(fraction, level[[k, k - 1]], x[[k, k - 1]]))

    return abs(crossing(0.1) - crossing(0.9))


def scores(
    volume: np.ndarray | Reconstruction,
    feature: np.ndarray | Feature,
    surround: np.ndarray | Feature,
    margin: int = 2,
) -> dict[str, float | None]:
    """All three scores for one candidate.

    Contrast and noise use the feature's interior, ``margin`` voxels in from its
    boundary, so blurred edges do not count as noise. Use ``margin=0`` for a feature
    too thin to have an interior.
    """
    # The copied script also runs on .npy files with only NumPy and SciPy installed.
    if (
        isinstance(volume, np.ndarray)
        and isinstance(feature, np.ndarray)
        and isinstance(surround, np.ndarray)
    ):
        samples = volume
    else:
        from tomojax import Reconstruction
        from tomojax.cli.execution import Feature
        from tomojax.core.array_grid import Grid, require_same_grid

        for name, mask in (("feature", feature), ("surround", surround)):
            if isinstance(mask, Feature):
                if not isinstance(volume, Reconstruction):
                    raise ValueError(
                        f"Pass the reconstruction with its grid to score a registered {name}."
                    )
                grid = Grid.volume(volume.grid, volume.length_unit or "scan_length")
                require_same_grid(grid, mask.registration, field=name)
        samples = volume.volume if isinstance(volume, Reconstruction) else volume
    volume = np.asarray(samples, dtype=np.float64)
    feature, surround = np.asarray(feature, dtype=bool), np.asarray(surround, dtype=bool)
    interior = ndimage.binary_erosion(feature, iterations=margin) if margin else feature
    if not interior.any():
        raise ValueError(f"the feature has no voxels {margin} in from its edge; lower margin")
    return {
        "contrast_to_noise": contrast_to_noise(volume, interior, surround),
        "noise": noise(volume, interior),
        "edge_width": edge_width(volume, feature),
    }


if __name__ == "__main__":
    volume, feature, surround = (np.load(path) for path in sys.argv[1:4])
    sys.stdout.write(json.dumps(scores(volume, feature, surround), allow_nan=False) + "\n")
