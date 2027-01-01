"""CUDA kernel selection, compilation and single-slice accumulation for cone operators."""

from __future__ import annotations

from functools import cache
from importlib.resources import files
from math import frexp
import os
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import cupy as cp

    from tomojax.core.cuda_types import CallbackBuffer, CallbackContext
    from tomojax.core.geometry.base import Detector, Grid

# Threads per block of the plane-tile transpose kernels (PLANE_THREADS in the source).
PLANE_THREADS = 256
# One warp scans the list of detector runs, with one lane per view.
_PLANE_VIEWS = 32
_PLANE_KERNELS = ("plane_adjoint", "plane_adjoint_wide", "pair_plane_adjoint")


def plane_kernel(name: str, views: int) -> str:
    """Select the tile that can keep all its detector footprints in one run list."""
    return f"{name}<{'true' if views <= _PLANE_VIEWS else 'false'}>"


def use_cuda_cone() -> bool:
    """Return whether cone projections run as CUDA kernels (``TOMOJAX_CUDA_KERNELS=0`` disables)."""
    if os.environ.get("TOMOJAX_CUDA_KERNELS", "auto") == "0":
        return False
    from tomojax.core._cuda_joseph import cuda_gather_available

    return cuda_gather_available()


@cache
def cuda_module(*, z_fast: bool = False) -> cp.RawModule:
    """Shared cone CUDA kernels, compiled lazily on the active device."""
    import cupy as cp

    source = files("tomojax.core").joinpath("cone_kernels.cu").read_text(encoding="utf-8")
    options = (
        f"-DVOLUME_Z_FAST={int(z_fast)}",
        f"-DPLANE_THREADS={PLANE_THREADS}",
        f"-DVMAX={_PLANE_VIEWS}",
    )
    expressions = tuple(
        f"{name}<{small}>" for name in _PLANE_KERNELS for small in ("true", "false")
    )
    expressions += tuple(
        f"{name}<{depth}>" for name in ("sep_adjoint", "sep_adjoint_cached") for depth in (32, 64)
    )
    expressions += ("weight_images_boxes<1>", "weight_images_boxes<2>")
    return cp.RawModule(code=source, options=options, name_expressions=expressions)


def fan_fits(grid: Grid, det: Detector) -> bool:
    # Bound the two 64-bit accumulator planes to 256 MiB. Larger planes
    # retain the tiled path, whose scratch does not scale with image area.
    return grid.nz == det.nv == 1 and grid.nx * grid.ny * 16 <= 256 * 1024**2


def fan_dims(grid: Grid, det: Detector) -> tuple[np.int32 | np.float32, ...]:
    return (
        np.int32(grid.nx),
        np.int32(grid.ny),
        np.int32(det.nu),
        np.float32(grid.vx),
        np.float32(grid.vy),
        np.float32(grid.vz),
    )


def separable_kernel(grid: Grid, detector: Detector) -> str:
    """Keep the wider tile for densely sampled detector-row stacks.

    The compact tile's two-cell lanes save work on ordinary row stacks, but
    cost more for wide resampling support. Use a conservative stack-size
    threshold, tighter on small volumes where geometry caching amortizes less.
    Both tiles span 64 planes; up to 32 planes use their 32-plane versions
    (one tile either way), so no lanes compute planes outside the volume.
    """
    row_ratio = 2 if grid.nx * grid.ny * grid.nz < 2**21 else 4
    name = "sep_adjoint" if detector.nv > row_ratio * grid.nz else "sep_adjoint_cached"
    return f"{name}<{32 if grid.nz <= 32 else 64}>"


def fan_adjoint(
    module: cp.RawModule,
    target: cp.ndarray,
    coeff: cp.ndarray,
    images: cp.ndarray,
    grid: Grid,
    det: Detector,
) -> None:
    """Add the single-row transpose on the current CuPy stream."""
    import cupy as cp

    views = int(coeff.shape[0])
    # The dominant index-space component gives path length at most
    # sqrt(3) times the largest pitch. Leave one extra bit for that factor.
    exponent = frexp(max(grid.vx, grid.vy, grid.vz))[1]
    budget = np.int32(61 - exponent - (views * int(det.nu)).bit_length())
    peak = cp.abs(images).max()
    sums = cp.zeros(2 * target.size, cp.int64)
    module.get_function("fan_adjoint")(
        (views, -(-det.nu // 128)),
        (128,),
        (coeff, images, sums, *fan_dims(grid, det), peak, budget),
    )
    module.get_function("fan_finish")(
        (-(-target.size // 256),),
        (256,),
        (target, sums, np.int32(grid.nx), np.int32(grid.ny), peak, budget),
    )


NC = 25


def launch_pose_columns(
    context: CallbackContext,
    out: CallbackBuffer,
    coeff: CallbackBuffer,
    tangent: CallbackBuffer,
    volume: CallbackBuffer,
    *,
    grid: Grid,
    det: Detector,
    z_fast: bool = False,
) -> None:
    """Launch a batch of cone pose derivatives on the callback stream."""
    import cupy as cp

    from tomojax.core._cuda_joseph import xla_stream

    with xla_stream(context, out):
        coeff, tangent, volume, target = (cp.asarray(x) for x in (coeff, tangent, volume, out))
        batch = np.broadcast_shapes(coeff.shape[:-2], tangent.shape[:-3], volume.shape[:-3])
        views, width = coeff.shape[-2], tangent.shape[-2]
        coeff = cp.broadcast_to(coeff, (*batch, views, NC))
        tangent = cp.broadcast_to(tangent, (*batch, views, width, 12))
        module = cuda_module(z_fast=True) if z_fast else cuda_module()
        kernel = module.get_function("cone_pose_columns")
        shape = (grid.nx, grid.ny, grid.nz) if z_fast else (grid.nz, grid.ny, grid.nx)
        dimensions = (
            np.int32(grid.nx), np.int32(grid.ny), np.int32(grid.nz),
            np.int32(det.nu), np.int32(det.nv), np.int32(width),
            np.float32(grid.vx), np.float32(grid.vy), np.float32(grid.vz),
        )  # fmt: skip

        def launch(
            c: CallbackBuffer, d: CallbackBuffer, x: CallbackBuffer, y: CallbackBuffer
        ) -> None:
            kernel(
                (c.shape[0], -(-det.nu // 16), -(-det.nv // 8)),
                (128,),
                (c, d, x, y, *dimensions),
            )

        if volume.size == grid.nx * grid.ny * grid.nz:
            # vmap over views or directions shares the volume: concatenate only
            # the tiny geometry arrays and launch all rays together.
            launch(
                coeff.reshape(-1, NC), tangent.reshape(-1, width, 12), volume.reshape(shape), target
            )
        else:
            # Independently mapped volumes must not be broadcast/materialized.
            # Their batches share a callback, retaining ordinary vmap semantics.
            volume = cp.broadcast_to(volume, (*batch, *shape))
            for index in np.ndindex(batch):
                launch(coeff[index], tangent[index], volume[index], target[index])
