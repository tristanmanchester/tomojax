"""Optional PyTorch autograd bridge to TomoJAX's exact matched projectors.

Import this module explicitly; importing :mod:`tomojax` does not load PyTorch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import jax
import jax.dlpack
import torch
from torch.utils import dlpack

from tomojax.recon.api import Projector as _Projector

if TYPE_CHECKING:
    from collections.abc import Callable

    from deepinv.physics import LinearPhysics, NoiseModel

    from tomojax.geometry import Grid, ScanGeometry

__all__ = ["Projector"]


def _batch(
    op: Callable[[torch.Tensor], torch.Tensor], values: torch.Tensor, ndim: int
) -> torch.Tensor:
    """Apply one fixed geometry independently across batch and channel axes."""
    if values.ndim != ndim + 2 or not values.size(0) or not values.size(1):
        raise ValueError(f"Expected nonempty batch and channel axes before {ndim} spatial axes")
    flat = values.flatten(0, 1)
    if len(flat) == 1:
        return op(_aligned(flat[0]))[None, None]
    return torch.stack([op(_aligned(item)) for item in flat]).unflatten(0, values.shape[:2])


def _aligned(item: torch.Tensor) -> torch.Tensor:
    # Even a contiguous batch can have unaligned members at odd strides.
    if item.data_ptr() % 16:
        return item.clone(memory_format=torch.contiguous_format)
    return item.contiguous()


class _ProjectionContext(Protocol):
    forward: Callable[[jax.Array], jax.Array]
    transpose: Callable[[jax.Array], jax.Array]


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: _ProjectionContext,
        values: torch.Tensor,
        forward: Callable[[jax.Array], jax.Array],
        transpose: Callable[[jax.Array], jax.Array],
    ) -> torch.Tensor:
        ctx.forward = forward
        ctx.transpose = transpose
        # Detach only the DLPack view, not the operation: backward below is the
        # exact other half of the same pair. No volume is saved for backward.
        array = jax.dlpack.from_dlpack(values.detach(), copy=False)
        result = forward(array)
        # The object protocol exchanges stream dependencies in both directions.
        # Do not use a legacy capsule or a device-wide synchronization here.
        return dlpack.from_dlpack(result)

    @staticmethod
    def backward(
        ctx: _ProjectionContext, gradient: torch.Tensor
    ) -> tuple[torch.Tensor, None, None]:
        # Autograd can supply strided gradients or unaligned views of a batch.
        result = _Projection.apply(_aligned(gradient), ctx.transpose, ctx.forward)
        return result, None, None


class Projector(torch.nn.Module):
    """A fixed-geometry CUDA projector and its exact transpose, with autograd.

    ``operator(volume)`` maps ``(nz, ny, nx)`` to ``(views, v, u)``;
    ``operator.adjoint(projections)`` maps back. When ``grid.nz == detector.nv == 1``,
    2D inputs map ``(ny, nx)`` to ``(views, nu)`` and back, without copies.
    Inputs must be contiguous
    CUDA float32 tensors with 16-byte-aligned storage (standard allocations).
    Clone an unaligned offset view before passing it. The DLPack boundary
    shares storage in both directions;
    neither inputs nor outputs pass through the host. Noncontiguous gradients
    produced by PyTorch are made contiguous before applying the transpose.

    Geometry and grid are snapshotted at construction and are not trainable.
    Each direction compiles on first use, then reuses its compiled executable.
    Both directions support differentiation, including higher derivatives of
    compositions. Install PyTorch separately for your CUDA version; it is not
    required by the rest of TomoJAX.

    Parameters
    ----------
    geometry : ScanGeometry
        Fixed acquisition geometry, including detector, angles and any poses.
        All lengths use a common physical unit.
    grid : Grid or None, optional
        Reconstruction grid; None uses geometry.grid. Geometry and grid are
        copied at construction, so later caller mutations do not affect the operator.
    """

    def __init__(self, geometry: ScanGeometry, *, grid: Grid | None = None) -> None:
        super().__init__()
        self._operator = _Projector(geometry, grid=grid)
        self.geometry = self._operator.geometry
        self.grid = self._operator.grid
        self.volume_shape = self._operator.volume_shape
        self.projection_shape = self._operator.projection_shape

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        """Project a CUDA volume; its gradient uses the exact transpose.

        Parameters
        ----------
        volume : torch.Tensor
            Contiguous CUDA float32 volume of shape (nz, ny, nx), or (ny, nx)
            for a 2D operator, with
            16-byte-aligned storage, on the operator's JAX-compatible device.

        Returns
        -------
        torch.Tensor
            CUDA float32 line integrals of shape (views, detector.nv, detector.nu),
            or (views, detector.nu) for a 2D operator.

        Raises
        ------
        ValueError
            If dtype, device, shape, contiguity or storage alignment is unsupported.
        """
        self._validate(volume)
        return _Projection.apply(volume, self._operator, self._operator.adjoint)

    def adjoint(self, projections: torch.Tensor) -> torch.Tensor:
        """Backproject with the exact transpose; its gradient uses the projector.

        Parameters
        ----------
        projections : torch.Tensor
            Contiguous CUDA float32 projections of shape
            (views, detector.nv, detector.nu), or (views, detector.nu) for a 2D
            operator, with 16-byte-aligned storage,
            on the operator's JAX-compatible device.

        Returns
        -------
        torch.Tensor
            CUDA float32 adjoint volume of shape (nz, ny, nx), or (ny, nx)
            for a 2D operator.

        Raises
        ------
        ValueError
            If dtype, device, shape, contiguity or storage alignment is unsupported.
        """
        self._validate(projections)
        return _Projection.apply(projections, self._operator.adjoint, self._operator)

    def as_deepinv(
        self, *, noise_model: NoiseModel | None = None, device: torch.device | str = "cuda"
    ) -> LinearPhysics:
        """Wrap this projector as an unnormalised DeepInverse linear operator.

        For a single slice and detector row, map (B, C, y, x) to (B, C, views, u).
        Otherwise map (B, C, z, y, x) to (B, C, v, views, u), matching DeepInverse's
        ASTRA layout. Batch members and channels share the same fixed geometry.
        Both directions accept CUDA float32 tensors, including noncontiguous views.

        Parameters
        ----------
        noise_model : deepinv.physics.NoiseModel or None, optional
            Noise applied by the returned module after projection. Defaults to no noise.
        device : torch.device or str, optional
            CUDA device for DeepInverse buffers and the noise model.

        Returns
        -------
        deepinv.physics.LinearPhysics
            The noise-free projector ``A`` and its exact transpose ``A_adjoint``,
            with no change to physical units.
        """
        from deepinv.physics import LinearPhysics

        single = self.volume_shape[0] == self.projection_shape[1] == 1
        ndim = 2 if single else 3

        def forward(x: torch.Tensor, **_kwargs: object) -> torch.Tensor:
            y = _batch(self, x, ndim)
            return y if single else y.transpose(-3, -2)

        def adjoint(y: torch.Tensor, **_kwargs: object) -> torch.Tensor:
            return _batch(self.adjoint, y if single else y.transpose(-3, -2), ndim)

        return LinearPhysics(
            A=forward,
            A_adjoint=adjoint,
            img_size=(1, *self.volume_shape[-ndim:]),
            noise_model=noise_model,
            device=device,
        )

    @staticmethod
    def _validate(values: torch.Tensor) -> None:
        if not values.is_cuda or not values.is_floating_point() or values.element_size() != 4:
            raise ValueError("Projector inputs must be CUDA float32 tensors")
        if not values.is_contiguous():
            raise ValueError("Projector inputs must be contiguous; call tensor.contiguous()")
