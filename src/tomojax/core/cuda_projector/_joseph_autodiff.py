"""Physical rules for first-order transformations of the CUDA Joseph projector."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax

from tomojax.core.projector_autodiff import FirstOrderProjector

from ._joseph import adjoint_cuda, forward_cuda
from ._joseph_derivatives import coefficient_vjp, projection_jvp

if TYPE_CHECKING:
    from tomojax.core.geometry.base import Detector, Grid


class _PlaneProjector(FirstOrderProjector):
    interpolation: str
    z_fast: bool

    def expand(self, *operands: jax.Array) -> jax.Array:
        coeff, volume = operands
        return forward_cuda(
            coeff,
            volume,
            self.grid,
            self.detector,
            interpolation=self.interpolation,
            z_fast=self.z_fast,
        )

    def coefficient_jvp(
        self, coeff: jax.Array, volume: jax.Array, dcoeff: jax.Array, dvolume: jax.Array | None
    ) -> jax.Array:
        return projection_jvp(
            coeff,
            volume,
            dcoeff,
            dvolume,
            self.grid,
            self.detector,
            interpolation=self.interpolation,
            z_fast=self.z_fast,
        )

    def coefficient_vjp(
        self, coeff: jax.Array, volume: jax.Array, cotangent: jax.Array
    ) -> jax.Array:
        return coefficient_vjp(
            coeff,
            volume,
            cotangent,
            self.grid,
            self.detector,
            interpolation=self.interpolation,
            z_fast=self.z_fast,
        )

    def adjoint(self, coeff: jax.Array, cotangent: jax.Array) -> jax.Array:
        return adjoint_cuda(
            coeff,
            cotangent,
            self.grid,
            self.detector,
            interpolation=self.interpolation,
            z_fast=self.z_fast,
        )


def differentiable_forward(
    coeff: jax.Array,
    volume: jax.Array,
    grid: Grid,
    detector: Detector,
    *,
    interpolation: str = "linear",
    z_fast: bool = False,
) -> jax.Array:
    """Apply CUDA projection with explicit first-order derivatives and batching.

    The volume is (nz, ny, nx), or solver-private (nx, ny, nz) with ``z_fast``.
    """
    return _PlaneProjector(
        (jax.typeof(coeff), jax.typeof(volume)),
        grid=grid,
        detector=detector,
        interpolation=interpolation,
        z_fast=z_fast,
    )(coeff, volume)
