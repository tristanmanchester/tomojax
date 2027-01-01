"""Reproduce the watch and chip figures in docs/learned-reconstruction.md."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from bench.phantoms.mesh_voxels import occupancy, read_stl
from examples import _watch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
import matplotlib.pyplot as plt
import msgspec
import numpy as np
import torch

import tomojax as tj
from tomojax.torch import Projector

if TYPE_CHECKING:
    from blurlabs.models import RAM2
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class _Pocket(TypedDict):
    joint: str
    id: int
    xyz_mm: tuple[float, float, float]


class _Design(TypedDict):
    voids: list[_Pocket]


SIZE = 384
COLUMNS = 560
NOISE_STD = 0.008
SEED = 11
# Linear attenuation in mm⁻¹ from bench/phantoms/bga100/scan.py at 54 keV.
ROUTING = {"routing": 1.8961254514015593, "resist": 0.025523684177063605}
SOLDER = 6.3847286378466634
NIGHT = "#09121f"
WHITE = "#f4f8ff"
MINT = "#57e4c3"
GOLD = "#ffb563"
STEEL = LinearSegmentedColormap.from_list("steel", ["#030811", "#7296ac", "#f7ffff"])
COPPER = LinearSegmentedColormap.from_list("copper", ["#080e17", "#b56339", "#ffdfad"])


def section(
    meshes: Path,
    mu: dict[str, float],
    width: float,
    z: float,
    angles: np.ndarray,
    shifts: np.ndarray | None = None,
) -> tuple[tj.ParallelGeometry, np.ndarray, np.ndarray]:
    """Trace intensities with gVXR and sample the solids separately for scoring."""
    h = width / SIZE
    geometry = tj.ParallelGeometry(
        tj.Grid(SIZE, SIZE, 1, h, h, h), tj.Detector(COLUMNS, 1, h, h), angles
    )
    poses = np.array([geometry.pose_matrix(i) for i in range(len(angles))])
    poses[:, 2, 3] = -z
    if shifts is not None:
        poses[:, 0, 3] = shifts * h
    light = _watch.transmission(meshes, poses, (1, COLUMNS), h, supersample=4, mu=mu)
    origin = (h / 2 - width / 2, h / 2 - width / 2, z)
    truth = np.zeros((SIZE, SIZE))
    for material, coefficient in mu.items():
        triangles = read_stl(meshes / f"{material}.stl")
        truth += coefficient * occupancy(triangles, (1, SIZE, SIZE), (h, h, h), origin)[0]
    return geometry, light[:, 0].astype(float), truth


def gaussian_scan(geometry: tj.ParallelGeometry, light: np.ndarray) -> tj.Scan:
    noise = np.random.default_rng(SEED).normal(0, NOISE_STD, light.shape)
    return tj.Scan((-np.log(light) + noise).astype("f")[:, None, :], geometry)


def watch_scan() -> tuple[tj.Scan, np.ndarray, np.ndarray]:
    """Return a moving watch scan at nominal geometry, its CAD slice and the injected shifts."""
    t = np.arange(120) / 120
    drift = 1.6 * np.sin(10 * np.pi * t) + 1.4 * (t > 0.61)
    shift = drift + np.random.default_rng(42).normal(0, 0.65, len(t))
    # The centroid fit assigns the first harmonic to the object origin.
    shift = _watch.remove_origin(180 * t, shift)
    materials = ("brass", "glucydur", "nivaflex", "steel", "titanium")
    mu = {name: _watch.MU[name] for name in materials}
    geometry, light, truth = section(_watch.meshes(), mu, 30, 3.127, 180 * t, shift)
    return gaussian_scan(geometry, light), truth, shift


@torch.no_grad()
def reconstruct(
    model: RAM2, scan: tj.Scan, scale: float, sigma: float | torch.Tensor = NOISE_STD
) -> np.ndarray:
    physics = Projector(scan.geometry).as_deepinv()
    y = torch.tensor(np.asarray(scan.projections)[:, 0, :], device="cuda", dtype=torch.float32)[
        None, None
    ]
    torch.manual_seed(SEED)
    image = model(y, physics, sigma=sigma, rescale_inputs=scale)
    return image[0, 0].cpu().numpy()


def error(image: np.ndarray, truth: np.ndarray) -> float:
    return float(np.linalg.norm(image - truth) / np.linalg.norm(truth))


def panel(ax: Axes, image: np.ndarray, label: str, top: float, *, copper: bool = False) -> None:
    ax.imshow(
        image,
        origin="lower",
        cmap=COPPER if copper else STEEL,
        vmin=0,
        vmax=top,
        interpolation="none",
    )
    ax.set_title(label, fontsize=11, color=WHITE, pad=9)
    ax.set_axis_off()


def save(fig: Figure, path: Path) -> None:
    fig.savefig(path, facecolor=NIGHT, bbox_inches="tight", pad_inches=0.16, dpi=220)
    plt.close(fig)


def watch_figure(model: RAM2, output: Path) -> None:
    scan, truth, actual = watch_scan()
    shift = _watch.centroid_shifts(scan.angles, np.asarray(scan.projections)[:, 0, :])
    poses = np.zeros((len(shift), 6))
    poses[:, 3] = shift * scan.detector.du
    before = reconstruct(model, scan, 0.34)
    after = reconstruct(model, scan.with_poses(poses), 0.34)

    fig = plt.figure(figsize=(8, 4.65))
    grid = fig.add_gridspec(
        2, 3, left=0, right=1, bottom=0, top=1, hspace=0.30, wspace=0.04, height_ratios=(2.6, 1.4)
    )
    for j, (image, label) in enumerate(
        [(truth, "CAD section"), (before, "Uncorrected"), (after, "Estimated shifts")]
    ):
        panel(fig.add_subplot(grid[0, j]), image, label, 0.34)
    ax = fig.add_subplot(grid[1, :])
    ax.set_position((0.06, 0, 0.92, 0.28))
    ax.set_facecolor(NIGHT)
    ax.plot(scan.angles, actual, color=GOLD, lw=1.6, label="Injected motion")
    ax.plot(scan.angles, shift, ".", color=MINT, ms=3.5, label="Estimate")
    ax.set(xlim=(0, 180), xticks=np.arange(0, 181, 30))
    ax.set_xlabel("View angle (°)", color=WHITE)
    ax.set_ylabel("Shift (px)", color=WHITE)
    ax.grid(color="#283649", lw=0.6)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=WHITE, length=0, pad=5, labelsize=9)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False, labelcolor=WHITE, ncol=2)
    save(fig, output / "ram2-motion.png")
    print("Watch errors", error(before, truth), error(after, truth))
    print("Shift RMS (px)", np.mean((actual - shift) ** 2) ** 0.5)


def best_tv(scan: tj.Scan, truth: np.ndarray) -> np.ndarray:
    """Choose the best of eight weights using the known CAD image."""
    candidates = (
        tj.reconstruct(scan, "fista", nonnegative=True, iterations=160, tv_weight=w)
        for w in (1e-5, 3e-5, 1e-4, 3e-4, 0.001, 0.003, 0.01, 0.03)
    )
    return min((np.asarray(r.volume)[0] for r in candidates), key=lambda v: error(v, truth))


def sparse_figure(model: RAM2, output: Path, meshes: Path, *, spring: bool) -> None:
    if spring:
        mu = _watch.present(meshes)
        width, z, top = 30.0, 2.965, 0.35
    else:
        mu = ROUTING
        width, z, top = 5.3, 0.0085, 1.9
    geometry, light, truth = section(meshes, mu, width, z, np.arange(45) * 4.0)
    scan = gaussian_scan(geometry, light)
    tv = best_tv(scan, truth)
    if spring:
        images = [("CAD", truth), ("FISTA-TV", tv)]
        images.extend(
            (f"RAM 2  ·  {scale} mm⁻¹", reconstruct(model, scan, scale))
            for scale in (mu["nivaflex"], mu["gold"])
        )
    else:
        images = [
            ("CAD", truth),
            ("FBP", np.asarray(tj.reconstruct(scan, "fbp").volume)[0]),
            ("FISTA-TV", tv),
            ("RAM 2", reconstruct(model, scan, top)),
        ]
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.4, 8.1),
        gridspec_kw={"left": 0, "right": 1, "top": 1, "bottom": 0, "wspace": 0.04, "hspace": 0.17},
    )
    for ax, (title, image) in zip(axes.flat, images, strict=True):
        label = "CAD section" if title == "CAD" else f"{title}   /   {error(image, truth):.1%}"
        print(label)
        panel(ax, image, label, top, copper=not spring)
    save(fig, output / ("ram2-spring.png" if spring else "ram2-routing.png"))


def angles_figure(model: RAM2, output: Path, chip: Path) -> None:
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(8, 5.25),
        gridspec_kw={
            "left": 0,
            "right": 1,
            "top": 1,
            "bottom": 0,
            "wspace": 0.04,
            "hspace": 0.08,
            "height_ratios": (1, 3.2),
        },
    )
    angles = np.arange(72) / 72
    for j, arc in enumerate([180, 108]):
        geometry, light, truth = section(chip, ROUTING, 5.3, 0.0085, angles * arc)
        scan = gaussian_scan(geometry, light)
        image = reconstruct(model, scan, 1.9)
        print(f"{arc}° · error {error(image, truth):.1%}")
        ax = axes[0, j]
        ax.imshow(
            -np.log(light), cmap=COPPER, vmin=0, vmax=3, aspect="auto", extent=(0, COLUMNS, arc, 0)
        )
        ax.set_ylim(180, 0)
        ax.set_facecolor("#263243")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_title(
            f"72 views over {arc}°   /   {error(image, truth):.1%}",
            color=WHITE,
            fontsize=11,
            pad=10,
        )
        if arc < 180:
            ax.text(
                COLUMNS / 2,
                144,
                "72° unmeasured",
                color=WHITE,
                ha="center",
                va="center",
                fontsize=9,
            )
        panel(axes[1, j], image, "", 1.9, copper=True)
    save(fig, output / "ram2-angles.png")


def solder_figure(model: RAM2, output: Path, chip: Path) -> None:
    design = msgspec.json.decode((chip / "design.json").read_bytes(), type=_Design)
    pocket = next(v for v in design["voids"] if v["joint"] == "H6" and v["id"] == 1)
    mu = SOLDER
    geometry, light, truth = section(
        chip, {"solder": mu, "gas": -mu}, 4.4, -0.385, np.arange(120) * 1.5
    )
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(8, 4.35),
        gridspec_kw={
            "left": 0,
            "right": 1,
            "top": 1,
            "bottom": 0,
            "hspace": 0.04,
            "wspace": 0.04,
            "height_ratios": (1.5, 1),
        },
    )
    images = [("CAD section", truth)]
    for photons in (50000, 1500):
        counts = np.random.default_rng(SEED).poisson(photons * light)
        print(f"{photons:,} photons · zero counts {np.mean(counts == 0):.1%}")
        data = -np.log(np.maximum(counts, 0.5) / photons)
        scan = tj.Scan(data.astype("f")[:, None, :], geometry)
        sigma = torch.tensor(1 / np.sqrt(np.maximum(counts, 1)), device="cuda", dtype=torch.float32)
        images.append((f"{photons:,} photons", reconstruct(model, scan, 6.385, sigma[None, None])))
    # H6 pocket center in mm from the mesh design, expressed in image coordinates.
    pitch = geometry.grid.vx
    cx, cy = np.array(pocket["xyz_mm"][:2]) / pitch + (SIZE - 1) / 2
    y, x = np.indices(truth.shape)
    radius = np.hypot(x - cx, y - cy) * pitch
    for j, (title, image) in enumerate(images):
        shell = image[(radius > 0.068) & (radius < 0.087)]
        contrast = (shell.mean() - image[radius < 0.032].mean()) / mu
        print(f"{title} · H6 contrast {contrast:.1%}")
        panel(axes[0, j], image, title, mu)
        axes[0, j].add_patch(Circle((cx, cy), 19, fill=False, color=GOLD, lw=1.25))
        panel(axes[1, j], image, "", mu)
        axes[1, j].set_xlim(cx - 35, cx + 35)
        axes[1, j].set_ylim(cy - 21, cy + 21)
        axes[1, j].plot([cx - 31, cx - 31 + 0.1 / pitch], [cy - 18] * 2, color=GOLD, lw=2)
    save(fig, output / "ram2-solder.png")


def main() -> None:
    from blurlabs.models import RAM2

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--chip", type=Path, help="TXJ100 mesh directory")
    parser.add_argument("--weights", default="download")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = RAM2(pretrained=args.weights).cuda().eval()
    watch_figure(model, args.output)
    sparse_figure(model, args.output, _watch.meshes(), spring=True)
    if args.chip:
        sparse_figure(model, args.output, args.chip, spring=False)
        angles_figure(model, args.output, args.chip)
        solder_figure(model, args.output, args.chip)


if __name__ == "__main__":
    main()
