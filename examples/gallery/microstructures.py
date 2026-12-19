"""Align simulated morphoGen scans and compare reconstructions with their voxel averages.

Install morphogen==1.4.0 alongside TomoJAX and Matplotlib, then run

    python examples/gallery/microstructures.py images/gallery
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from _common import panel, save, style
import matplotlib.pyplot as plt
import morphogen as mg
import numpy as np
from PIL import Image

import tomojax as tj

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _volume_render import Camera, Transfer, render

N = 192
PITCH = 0.01  # mm
MU = 1.5  # solid attenuation in 1/mm
CENTER = 3.25  # native detector pixels
PHOTONS = 100_000
VIEWS = 90
LAYER = 102
TV_WEIGHT = 2e-5


def simulate(
    model: mg.models.Model, *, periodic: bool = True, seed: int = 3
) -> tuple[tj.Scan, np.ndarray]:
    """Sample a unit cube and assign it a physical side length of N * PITCH mm."""
    specimen = model.generate(mg.Domain.cube(1.0, periodic=periodic), seed=seed)
    # morphoGen indexes x, y, z. TomoJAX indexes z, y, x.
    fine = specimen.voxelize(shape=2 * N).data.T.astype(np.float32) * MU
    truth = fine.reshape(N, 2, N, 2, N, 2).mean(axis=(1, 3, 5))
    angles = np.linspace(0, 180, VIEWS, endpoint=False)
    half = PITCH / 2
    fine_grid = tj.Grid(2 * N, 2 * N, 2 * N, half, half, half)
    # A detector 1.5 times the cube width covers its diagonal and the offset.
    detector = tj.Detector(3 * N, 2 * N, half, half, center=(CENTER * PITCH, 0))
    geometry = tj.ParallelGeometry(fine_grid, detector, angles)
    lines = np.asarray(tj.project(geometry, fine))
    # A pixel collects photons across its area before the logarithm.
    transmission = np.exp(-lines).reshape(VIEWS, N, 2, 3 * N // 2, 2).mean(axis=(2, 4))
    counts = np.random.default_rng(5).poisson(PHOTONS * transmission)
    measured = -np.log(counts.clip(1) / PHOTONS).astype(np.float32)

    grid = tj.Grid(N, N, N, PITCH, PITCH, PITCH)
    nominal = tj.Detector(3 * N // 2, N, PITCH, PITCH)
    return tj.Scan(measured, tj.ParallelGeometry(grid, nominal, angles)), truth


def volume_view(volume: np.ndarray, color: tuple[float, float, float]) -> np.ndarray:
    """Render the reconstructed attenuation with a different tint for each specimen."""
    padded = np.pad(volume, 2)
    return render(
        padded,
        PITCH,
        -0.5 * PITCH * np.array(padded.shape[::-1]),
        Camera((0, 0, 0), 8.6, -55, 24),
        Transfer((0, 0.35, 1.3, MU), (color,) * 4, (0, 0, 120, 160)),
        width=576,
        height=576,
        light=np.array([0.1, -0.5, 1.0]),
        background=(0.04, 0.055, 0.075),
        edge=36,
    )


def compare(scan: tj.Scan, truth: np.ndarray) -> dict[str, np.ndarray]:
    """Measure the center once and keep the scan and grid fixed across solvers."""
    aligned = tj.align(scan, fit="center").scan
    print(f"Fitted center: {aligned.detector.center[0] / PITCH:.4f} px")
    results = {
        "Reference": truth,
        "Nominal FBP": np.asarray(tj.reconstruct(scan, "fbp").volume),
        "FBP": np.asarray(tj.reconstruct(aligned, "fbp").volume),
        "CGLS": np.asarray(tj.reconstruct(aligned, "cgls", iterations=20).volume),
    }
    for label, weight in (("FISTA-TV", TV_WEIGHT), ("Strong TV", 1.5e-4)):
        results[label] = np.asarray(
            tj.reconstruct(
                aligned,
                "fista",
                iterations=70,
                tv_weight=weight,
                nonnegative=True,
                warm_start=True,
            ).volume
        )
    for label, volume in results.items():
        error = np.linalg.norm(volume - truth) / np.linalg.norm(truth)
        print(f"{label}: relative L2 {error:.5f}")
    return results


def alignment(volumes: dict[str, np.ndarray], output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.5))
    fig.subplots_adjust(wspace=0.025, left=0, right=1, bottom=0, top=0.9)
    for ax, key in zip(axes, ("Reference", "Nominal FBP", "FBP"), strict=True):
        panel(
            ax, volumes[key][LAYER, 48:144, 48:144], "Aligned FBP" if key == "FBP" else key, 0, MU
        )
    save(fig, output / "microstructure-center.png")


def profile(volumes: dict[str, np.ndarray], output: Path) -> None:
    """Compare two sheet crossings on the same row of the gyroid."""
    fig, (crop, plot) = plt.subplots(
        1, 2, figsize=(7.4, 2.6), width_ratios=(1, 2.1), layout="constrained"
    )
    start, stop = 56, 106
    row = N // 2
    panel(
        crop,
        volumes["Reference"][LAYER, row - 25 : row + 25, start:stop],
        "Gyroid reference",
        0,
        MU,
    )
    crop.axhline(25, color="#e88729", lw=1.5)
    distance = np.arange(stop - start) * PITCH * 1000
    for name, label, color in (
        ("Reference", "Reference", "#323944"),
        ("FISTA-TV", r"TV $2 \times 10^{-5}$", "#007c85"),
        ("Strong TV", r"TV $1.5 \times 10^{-4}$", "#bc4c14"),
    ):
        plot.plot(distance, volumes[name][LAYER, row, start:stop], label=label, color=color, lw=1.8)
    plot.set(
        xlabel="Distance along the line (µm)",
        ylabel="Attenuation (mm⁻¹)",
        ylim=(-0.05, 2.05),
        yticks=[0, 0.5, 1, 1.5],
    )
    plot.spines[["top", "right"]].set_visible(False)
    plot.legend(
        frameon=False, loc="upper center", ncols=3, fontsize=9, columnspacing=1.1, handlelength=1.5
    )
    save(fig, output / "microstructure-profile.png")


def specimens() -> tuple[tuple[str, mg.models.Model, tuple[float, float, float]], ...]:
    return (
        (
            "Gyroid",
            mg.models.TPMS(surface="gyroid", variant="sheet", cell_size=0.25, volume_fraction=0.18),
            (0.41, 0.78, 0.85),
        ),
        (
            "Foam",
            mg.models.OpenFoam(
                n_cells=180, volume_fraction=0.15, relaxation=5, anisotropy=1.6, node_ratio=1.3
            ),
            (0.92, 0.67, 0.40),
        ),
        (
            "Fibers",
            mg.models.CurvedFibers(
                radius=0.011, length=0.4, persistence=0.2, segments=12, volume_fraction=0.1
            ),
            (0.65, 0.72, 1.0),
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    samples = specimens()
    style()
    plt.rcParams.update({"axes.titlesize": 12, "font.size": 11})
    labels = ("Reference", "FBP", "CGLS", "FISTA-TV")
    fig, axes = plt.subplots(len(samples), len(labels), figsize=(9.6, 7.2))
    fig.subplots_adjust(left=0.05, right=1, top=0.95, bottom=0, wspace=0.025, hspace=0.025)
    views = []
    for index, (name, model, color) in enumerate(samples):
        row = axes[index]
        print(name)
        volumes = compare(*simulate(model))
        views.append(volume_view(volumes["FISTA-TV"], color))
        for ax, label in zip(row, labels, strict=True):
            panel(ax, volumes[label][LAYER], label if index == 0 else "", 0, MU)
        row[0].text(
            -0.06, 0.5, name, rotation=90, transform=row[0].transAxes, ha="center", va="center"
        )
        if name == "Fibers":
            alignment(volumes, args.output)
        if name == "Gyroid":
            profile(volumes, args.output)
    save(fig, args.output / "microstructure-solvers.png")
    Image.fromarray(np.uint8(255 * np.hstack(views))).save(
        args.output / "microstructures.webp", quality=95
    )


if __name__ == "__main__":
    main()
