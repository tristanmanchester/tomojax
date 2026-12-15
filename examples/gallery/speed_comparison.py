"""Full-volume reconstruction times for Diamond K11 scan 52544.

    uv run python examples/gallery/speed_comparison.py docs/images/speed-comparison.png

Each point is the median of three fresh launches with 40 CPU cores on the same
node shared with a TomoJAX configuration in its trial. Times include the final flush. Libraries
using a row-chunked copy needed 96.0 s of one-time input preparation. The
calibrated TomoJAX runs used a NumPy output memmap. The chart takes the fastest
complete configuration of each method and shows the range of its three launches.

The timings and phantom scores come from results/rc20/speed.json in
tristanmanchester/tomojax-benchmarks at 1ac267267.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import save, style
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

PANELS = (
    "1 \u00d7 Tesla V100S",
    "4 \u00d7 Tesla V100S",
    "1 \u00d7 RTX PRO 6000\nBlackwell",
    "8 \u00d7 RTX PRO 6000\nBlackwell",
)
BLUE, GRAY = "#2a78d6", "#52514e"

# (Minimum, median, maximum) seconds in panel order. The CPU has one result
# per node type.
FOURIER = {
    "TomoJAX Fourier": (
        (49.87, 50.94, 53.47), (45.25, 45.95, 50.86),
        (17.47, 17.59, 18.88), (19.24, 19.28, 19.63),
    ),
    "TomoJAX Fourier (ramp)": (
        (51.70, 52.70, 56.03), (44.61, 47.20, 49.35),
        (17.90, 18.09, 19.12), (19.21, 19.44, 19.86),
    ),
    "TomoJAX Shepp-Logan": (
        (52.38, 55.91, 57.40), (46.48, 46.66, 48.33),
        (17.99, 18.12, 18.30), (19.00, 19.44, 19.47),
    ),
    "tomocupy fourierrec": (
        (103.57, 103.87, 105.82), (49.70, 50.71, 52.44),
        (64.61, 64.94, 65.22), (39.19, 39.34, 39.35),
    ),
    "tomocupy Parzen": (
        (101.56, 101.57, 103.51), (50.22, 50.46, 50.72),
        (66.87, 66.95, 67.10), (37.99, 38.94, 39.48),
    ),
    "httomo LPRec": (
        (796.61, 799.21, 800.58), (408.29, 409.19, 410.46),
        (203.50, 205.00, 205.19), (155.91, 157.76, 160.11),
    ),
    "TomoPy gridrec (CPU)": (
        (377.84, 378.74, 383.53), None,
        (142.92, 146.90, 148.40), None,
    ),
}  # fmt: skip
FBP = {
    "TomoJAX FBP": (
        (210.89, 212.58, 212.78), (63.43, 64.42, 66.47),
        (64.30, 64.54, 64.89), (25.01, 25.10, 26.81),
    ),
    "tomocupy linerec": (
        (686.41, 686.68, 686.79), (184.10, 184.33, 184.49),
        (177.48, 177.74, 177.81), (40.36, 40.56, 40.95),
    ),
    "TIGRE FBP": (
        (529.93, 532.64, 562.62), (155.69, 161.19, 165.67),
        (170.78, 176.21, 176.35), (47.84, 49.06, 50.40),
    ),
    "Nabu FBP": (
        (502.77, 503.17, 580.15), (170.25, 178.90, 182.37),
        (182.30, 185.33, 190.32), (68.98, 70.64, 70.97),
    ),
    "Nabu HBP": (
        (301.80, 304.78, 344.85), (119.31, 119.74, 120.99),
        (131.42, 132.58, 133.39), (63.78, 63.99, 65.32),
    ),
    "ASTRA FBP": (
        (714.95, 715.36, 718.12), (195.96, 197.55, 198.37),
        (173.49, 175.38, 177.15), (42.51, 44.23, 44.57),
    ),
    "LEAP FBP": (
        (702.53, 703.54, 709.72), (188.00, 193.94, 196.16),
        (217.50, 217.70, 219.35), (48.20, 48.40, 48.69),
    ),
    "httomo FBP": (
        (1221.68, 1245.98, 1314.58), (520.50, 522.39, 524.60),
        (327.16, 329.18, 329.40), (135.90, 136.63, 137.45),
    ),
    "CIL FBP": (
        (1146.22, 1146.58, 1151.43), (308.24, 308.47, 309.08),
        (313.98, 314.03, 323.73), (77.15, 78.61, 79.21),
    ),
}  # fmt: skip

# Relative L2 error and 10-90% edge width (pixels) on the 32-row phantom.
QUALITY = {
    "TomoJAX Fourier": (0.1895, 1.25),
    "TomoJAX Fourier (ramp)": (0.1269, 1.50),
    "TomoJAX Shepp-Logan": (0.1058, 2.00),
    "TomoJAX FBP": (0.1290, 1.50),
    "tomocupy fourierrec": (0.1886, 1.25),
    "tomocupy Parzen": (0.0444, 5.75),
    "tomocupy linerec": (0.1289, 1.50),
    "TomoPy gridrec (CPU)": (0.2192, 1.25),
    "httomo LPRec": (0.1887, 1.25),
    "httomo FBP": (0.2360, 1.75),
    "ASTRA FBP": (0.1289, 1.50),
    "TIGRE FBP": (0.1289, 1.50),
    "LEAP FBP": (0.1047, 1.75),
    "CIL FBP": (0.1323, 1.50),
    "Nabu FBP": (0.1291, 1.50),
    "Nabu HBP": (0.1114, 1.75),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    style()
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 10.1), sharey=True)
    fig.subplots_adjust(left=0.46, right=0.997, bottom=0.055, top=0.83, wspace=0.14, hspace=0.29)
    fig.text(0.006, 0.98, "Diamond K11 scan 52544 · rc20", va="top", size=14, weight="bold")
    fig.text(0.006, 0.943, "Full volume · 2160 \u00d7 2560 \u00d7 2560 voxels", va="top", size=11)
    fig.text(
        0.006,
        0.913,
        "Elapsed seconds on K11 · relative L2 and edge width on a matched phantom",
        va="top",
        size=11,
    )
    fig.text(
        0.006,
        0.882,
        "Best settings per method · range of three launches · row-chunked inputs add 96 s once",
        va="top",
        color=GRAY,
    )

    for index, (title, ax) in enumerate(zip(PANELS, axes.flat, strict=True)):
        ax.set_title(title, weight="bold", fontsize=10)
        ax.set_xscale("log")
        ax.set_xlim(15, 1750)
        ax.set_xticks([30, 100, 300, 1000], ["30", "100", "300", "1000"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=3)
        ax.grid(axis="x", color="0.9", lw=0.7)
        ax.set_axisbelow(True)
        ax.set_ylim(len(FOURIER) + len(FBP) + 0.7, -1.5)
        ax.set_yticks([])
        y = -1
        for family, methods in (("Fourier-type", FOURIER), ("Filtered backprojection", FBP)):
            if index % 2 == 0:
                ax.text(
                    -0.65,
                    y,
                    family,
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    fontsize=9,
                    weight="bold",
                )
                if family == "Fourier-type":
                    for x, label in ((-0.37, "Rel. L2"), (-0.04, "Edge (px)")):
                        ax.text(
                            x,
                            y,
                            label,
                            transform=ax.get_yaxis_transform(),
                            ha="right",
                            va="center",
                            size=8,
                        )
            ax.axhline(y, color="0.77", lw=0.75)
            for method, measurements in methods.items():
                y += 1
                color = BLUE if method.startswith("TomoJAX") else GRAY
                if index % 2 == 0:
                    ax.text(
                        -0.65,
                        y,
                        method,
                        transform=ax.get_yaxis_transform(),
                        ha="right",
                        va="center",
                        fontsize=10,
                        color=color,
                    )
                    if method in QUALITY:
                        error, edge = QUALITY[method]
                        for x, label in ((-0.37, f"{error:.3f}"), (-0.04, f"{edge:.2f}")):
                            ax.text(
                                x,
                                y,
                                label,
                                transform=ax.get_yaxis_transform(),
                                ha="right",
                                va="center",
                                size=9,
                            )
                cell = measurements[index]
                if cell is None:
                    continue
                low, median, high = cell
                ax.plot([low, high], [y, y], color=color, lw=1.4, marker="|", ms=5)
                ax.plot(median, y, marker="o", ms=3.4, color=color)
                # Keep labels inside narrow panels at both ends of the time axis.
                left = median > 300
                ax.annotate(
                    f"{median:#.4g}".rstrip("."),  # four significant figures
                    (low if left else high, y),
                    xytext=(-4 if left else 4, 0),
                    textcoords="offset points",
                    ha="right" if left else "left",
                    va="center",
                    color=color,
                    fontsize=10,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.1},
                )
            y += 1.3
    fig.supxlabel("Elapsed time (s, log scale)", x=0.65, y=0.002, fontsize=10)
    save(fig, args.output, palette=False)


if __name__ == "__main__":
    main()
