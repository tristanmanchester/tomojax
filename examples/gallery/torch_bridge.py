"""Plot the measured rc20 PyTorch and JAX loss-and-gradient timings.

    uv run python examples/gallery/torch_bridge.py speed.json torch-jax-times.png

Use results/rc20/comparisons/json/torch/speed.json from
tristanmanchester/tomojax-benchmarks at 1ac267267.
Warm medians of three five-call means on one Tesla V100S.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _common import save, style
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path, help="rc20 per-grid torch/speed.json")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    style()
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 4.7), layout="constrained")
    records = json.loads(args.measurements.read_text())
    for ax, n in zip(axes, (256, 512), strict=True):
        group = [row for row in records if row["n"] == n]
        labels = []
        for row in group:
            z, y, x = row["volume"]
            dimensions = f"{x}³" if x == y == z else f"{z} \u00d7 {y}²"
            labels.append(f"{row['geometry'].capitalize()} · {dimensions}")
        torch = [1000 * row["torch_autograd"]["seconds_per_step"] for row in group]
        jax = [1000 * row["jax_value_and_grad"]["seconds_per_step"] for row in group]
        for offset, series, name, color in (
            (-0.19, torch, "PyTorch autograd", "#14766a"),
            (0.19, jax, "JAX autodiff", "#36567a"),
        ):
            bars = ax.barh(np.arange(len(group)) + offset, series, 0.34, label=name, color=color)
            ax.bar_label(bars, fmt="%.1f", padding=3)
        ax.set_yticks(range(len(group)), labels)
        ax.invert_yaxis()
        ax.set_xlim(0, max(*torch, *jax) * 1.15)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Warm loss and gradient (ms)")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), ncols=2, frameon=False)
    save(fig, args.output)


if __name__ == "__main__":
    main()
