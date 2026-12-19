"""Run pretrained RAM 2 on measured 2DeteCT fan beams with either projector."""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import time
from typing import TYPE_CHECKING

from bench.beam_hardening import detect2
import numpy as np
import torch

import tomojax as tj
from tomojax.torch import Projector

if TYPE_CHECKING:
    from collections.abc import Callable

    from deepinv.physics import LinearPhysics


def _load(index: int, size: int, views: np.ndarray) -> tuple[tj.Scan, torch.Tensor]:
    f = detect2.frames(index, 2)
    transmission = (f["counts"][views] - f["dark"]) / (f["flat"] - f["dark"])
    data = -np.log(transmission.clip(min=1e-6))
    original = detect2.geometry(index)
    factor = detect2.SIZE // size
    pitch = factor * detect2.VOXEL
    grid = tj.Grid(size, size, 1, pitch, pitch, pitch)
    # A single detector row samples the central plane regardless of row height.
    # Match the voxel depth so ASTRA's 3D backprojection has the 2D scale.
    d = original.detector
    detector = tj.Detector(d.nu, 1, d.du, pitch, d.center)
    geometry = tj.ConeGeometry(grid, detector, np.asarray(original.angles)[views], original.beam)
    reference = detect2.published(index, 2).reshape(size, factor, size, factor).mean((1, 3))
    return tj.Scan(data, geometry), torch.tensor(reference, device="cuda", dtype=torch.float32)[
        None, None
    ]


def _operator(scan: tj.Scan, backend: str) -> LinearPhysics:
    if backend == "tomojax":
        return Projector(scan.geometry).as_deepinv()
    from deepinv.physics import TomographyWithAstra

    _, pg, vg = scan.to_astra()
    return TomographyWithAstra.from_astra_geometry(vg, pg, is_2d=True, normalize=False)


def _elapsed(fn: Callable[..., torch.Tensor], *args: torch.Tensor) -> tuple[torch.Tensor, float]:
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn(*args)
    torch.cuda.synchronize()
    return result, 1000 * (time.perf_counter() - start)


@torch.no_grad()
def main() -> None:
    """Write per-slice timings, quality metrics and the paired images."""
    from blurlabs.models import RAM2

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["tomojax", "astra"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", default="download")
    parser.add_argument("--size", type=int, choices=[256, 512, 1024], default=512)
    parser.add_argument("--slices", nargs="+", type=int, default=[34, 364, 694, 5521, 5806, 6148])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    model = RAM2(pretrained=args.weights).cuda().eval()
    for name, step in [("sparse", 10), ("limited", 3)]:
        views = np.arange(360) * step
        for index in args.slices:
            scan, x = _load(index, args.size, views)
            y = torch.tensor(scan.to_astra()[0], device="cuda")[None]
            physics = _operator(scan, args.backend)

            reconstruct = partial(model, y, physics, sigma=0.008, rescale_inputs=0.025)

            # Warm the model and both projector directions before measuring.
            torch.manual_seed(index)
            image = reconstruct()
            ax = physics.A(x)
            aty = physics.A_adjoint(y)
            stats = {
                "backend": args.backend,
                "protocol": name,
                "slice": index,
                "size": args.size,
                "gpu": torch.cuda.get_device_name(),
                "views": len(views),
                "dot_ratio": ((ax * y).sum() / (x * aty).sum()).item(),
                "reference_residual": ((ax - y).norm() / y.norm()).item(),
                "forward_ms": [_elapsed(physics.A, x)[1] for _ in range(10)],
                "adjoint_ms": [_elapsed(physics.A_adjoint, y)[1] for _ in range(10)],
            }
            times: list[float] = []
            torch.cuda.reset_peak_memory_stats()
            for _ in range(args.repeats):
                torch.manual_seed(index)
                image, ms = _elapsed(reconstruct)
                times.append(ms)
            stats.update(
                ram_ms=times,
                torch_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                rel_l2=((image - x).norm() / x.norm()).item(),
                rmse=(image - x).square().mean().sqrt().item(),
                data_residual=((physics.A(image) - y).norm() / y.norm()).item(),
            )
            stem = args.output / f"{args.backend}-{name}-{index}"
            np.savez(stem, reference=x.cpu().numpy().squeeze(), image=image.cpu().numpy().squeeze())
            row = json.dumps(stats, allow_nan=False)
            stem.with_suffix(".json").write_text(row + "\n")
            print(row, flush=True)


if __name__ == "__main__":
    main()
