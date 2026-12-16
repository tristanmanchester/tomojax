"""Show how alignment affects wire bonds and how segmentation affects void counts.

Run bench/phantoms/bga100/verify.py first. The comparison uses its FBP previews
at fixed display limits, the full-grid CGLS solder slice and the scores computed
after reconstruction. If available, include the two Blender product views.

    uv run --no-sync examples/gallery/chip_laminography.py .artifacts/txj100 images/gallery
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _common import panel, save, style
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def alignment(root: Path, output: Path) -> None:
    """Compare the same detector calibration stages at two heights."""
    dest = root / "verification"
    with np.load(root / "truth" / "motion.npz") as motion:
        true = motion["shift_px"]
        angles = motion["angles"]
    estimated = np.load(dest / "shifts_px.npy")
    fig = plt.figure(figsize=(8, 6.8), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=(1, 0.63, 0.83))
    for col, (key, title) in enumerate(
        (
            ("initial", "Nominal geometry"),
            ("center", "Center corrected"),
            ("aligned", "Center and motion corrected"),
        )
    ):
        for row, (layer, crop, label) in enumerate(
            (
                ("solder", np.s_[477:669, 352:544], "Solder balls"),
                ("wires", np.s_[137:257, 288:480], "Wire bonds"),
            )
        ):
            ax = fig.add_subplot(grid[row, col])
            with Image.open(dest / f"{layer}-{key}.png") as image:
                # The saved PNGs are already displayed with row A at the top.
                panel(ax, np.asarray(image)[crop][::-1], title if row == 0 else "", 0, 255)
            if col == 0:
                ax.text(
                    -0.06, 0.5, label, transform=ax.transAxes, ha="center", va="center", rotation=90
                )

    plots = grid[2, :].subgridspec(1, 2)
    for k, name in enumerate(("Horizontal", "Vertical")):
        ax = fig.add_subplot(plots[0, k])
        rms = np.sqrt(np.mean((estimated[:, k] - true[:, k]) ** 2))
        ax.plot(angles, true[:, k], lw=1.5, color="#263b52", label="Simulated")
        ax.plot(angles, estimated[:, k], ".", ms=1.6, color="#db651e", label="Recovered")
        ax.set(
            title=f"{name} shift  ·  {rms:.3f} px RMS error",
            xlim=(0, 360),
            xticks=range(0, 361, 90),
            xlabel="Rotation angle (°)",
            ylabel="Shift (px)",
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="lower left" if k else "upper left", fontsize=8, markerscale=4)
    save(fig, output / "chip-laminography.png")


def voids(root: Path, output: Path) -> None:
    """Compare diameter estimates with the actual mesh volumes and show missed pockets."""
    dest = root / "verification"
    scores = json.loads((dest / "metrics.json").read_text())
    design = json.loads((root / "truth" / "design.json").read_text())
    diameters = scores["equivalent_diameter_um_by_threshold"]["2.0"]
    counts = scores["cavities_by_threshold"]
    fig = plt.figure(figsize=(8, 4.35), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.2, 1))
    ax = fig.add_subplot(grid[:, 0])
    with Image.open(dest / "solder-cgls.png") as image:
        ax.imshow(np.asarray(image)[96:736, 96:736], vmin=0, vmax=255, interpolation="hanning")
    centers = 31.5 + 64 * np.arange(10)
    rows = "ABCDEFGHJK"
    ax.set_xticks(centers, [str(i) for i in range(1, 11)])
    ax.set_yticks(centers, list(rows))
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.set_title("Solder layer  ·  slice 37", pad=9)
    for key in diameters:
        xy = centers[int(key[1:]) - 1], centers[rows.index(key[0])]
        ax.add_patch(plt.Circle(xy, 27, fill=False, color="#ffb143", lw=1.1))
    size_ax = fig.add_subplot(grid[0, 1])
    size_ax.plot([30, 125], [30, 125], color="0.7", lw=1)
    for key, measured in diameters.items():
        # Pair the pockets within each ball by size at a threshold recovering both.
        actual = sorted(
            [p["equivalent_diameter_um"] for p in design["voids"] if p["joint"] == key],
            reverse=True,
        )
        for x, y in zip(actual, measured, strict=True):
            size_ax.scatter(x, y, s=19, color="#136778", zorder=3)
    size_ax.set(
        xlabel="Mesh diameter (µm)",
        ylabel="Measured (µm)",
        title="Equivalent sphere diameters at 2.0 mm⁻¹",
    )
    count_ax = fig.add_subplot(grid[1, 1])
    values = [sum(balls.values()) for balls in counts.values()]
    bars = count_ax.bar(list(counts), values, color="#136778", width=0.62)
    count_ax.bar_label(bars, padding=2)
    count_ax.set(
        ylim=(0, len(design["voids"]) + 2),
        yticks=range(0, len(design["voids"]) + 1, 2),
        ylabel="Void count",
        xlabel="Threshold (mm⁻¹)",
        title="Enclosed voids across all 100 balls",
    )
    for plot in (size_ax, count_ax):
        plot.spines[["top", "right"]].set_visible(False)
    save(fig, output / "chip-voids.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "data", type=Path, help="TXJ100 directory containing truth/ and verification/"
    )
    parser.add_argument("output", type=Path, help="gallery image directory")
    args = parser.parse_args()
    style()
    alignment(args.data, args.output)
    voids(args.data, args.output)
    views = [args.data / f"{key}.png" for key in ("open", "stack")]
    if all(path.exists() for path in views):
        pair = Image.new("RGB", (1600, 600))
        for index, path in enumerate(views):
            with Image.open(path) as image:
                pair.paste(image.resize((800, 600), Image.Resampling.LANCZOS), (800 * index, 0))
        pair.save(args.output / "chip-package.webp", quality=92)


if __name__ == "__main__":
    main()
