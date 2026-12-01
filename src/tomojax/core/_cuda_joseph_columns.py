"""Fused CUDA value and directional derivatives of the Joseph ray model."""

from __future__ import annotations

from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING

import jax
from jax.experimental.buffer_callback import buffer_callback
import jax.numpy as jnp
import numpy as np

from ._plane_interpolation import validate_interpolation
from .cuda import launch_kernel

if TYPE_CHECKING:
    from tomojax.core.cuda_types import CallbackBuffer, CallbackContext

    from .geometry.base import Detector, Grid


@cache
def _source(directions: int, interpolation: str, *, z_fast: bool) -> str:
    root = Path(__file__).parent
    return (
        f"#define Z_FAST {int(z_fast)}\n"
        f"#define DIRECTIONS {directions}\n"
        f"#define CUBIC {int(interpolation == 'cubic')}\n"
        + (root / "joseph_sampling.cuh").read_text()
        + (root / "joseph_pose_columns.cu").read_text()
    )


def _launch(
    context: CallbackContext,
    out: CallbackBuffer,
    coeff: CallbackBuffer,
    tangent: CallbackBuffer,
    volume: CallbackBuffer,
    *,
    grid: Grid,
    detector: Detector,
    interpolation: str,
    z_fast: bool,
) -> None:
    views, directions = tangent.shape[:2]
    launch_kernel(
        _source(directions, interpolation, z_fast=z_fast),
        "pose_columns",
        options=("--fmad=false",),
        stream=context.stream,
        grid=(-(-detector.nu // 8) * -(-detector.nv // 16) * views,),
        block=(128,),
        arguments=(
            coeff,
            tangent,
            volume,
            out,
            *map(np.int32, (grid.nx, grid.ny, grid.nz, detector.nu, detector.nv, views)),
        ),
    )


def pose_columns_cuda(
    coefficients: jax.Array,
    volume: jax.Array,
    tangent: jax.Array,
    grid: Grid,
    detector: Detector,
    *,
    interpolation: str = "linear",
    z_fast: bool = False,
) -> jax.Array:
    """Return ``(views, 1 + directions, nv, nu)`` values and coefficient tangents.

    Tangents have shape ``(views, directions, 14)``. The discrete dominant
    axis is held fixed, and derivatives use the current interpolation cell.
    No ray-by-plane tape or repeated volume is materialized.
    """
    validate_interpolation(interpolation)
    call = buffer_callback(
        partial(_launch, grid=grid, detector=detector, interpolation=interpolation, z_fast=z_fast),
        jax.ShapeDtypeStruct(
            (coefficients.shape[0], 1 + tangent.shape[1], detector.nv, detector.nu), jnp.float32
        ),
        command_buffer_compatible=True,
        vmap_method="sequential",
    )

    def on_jax(c: jax.Array, t: jax.Array, v: jax.Array) -> jax.Array:
        from .joseph import plane_pose_columns

        return plane_pose_columns(
            c, v, t, grid, detector, backend="jax", interpolation=interpolation, z_fast=z_fast
        )

    return jax.lax.platform_dependent(
        coefficients.astype(jnp.float32),
        tangent.astype(jnp.float32),
        volume.astype(jnp.float32),
        cuda=call,
        default=on_jax,
    )
