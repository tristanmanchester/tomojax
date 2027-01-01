"""Optional PyTorch autograd bridge to TomoJAX's exact matched projectors.

Import this module explicitly; importing :mod:`tomojax` does not load PyTorch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol

import jax
import jax.dlpack
import jax.numpy as jnp
import torch
from torch.autograd.function import once_differentiable
from torch.utils import dlpack

from tomojax.core.cone import cone_model
from tomojax.core.joseph import forward_project_planes, plane_coefficients
from tomojax.core.poses import posed
from tomojax.geometry import stack_view_poses
from tomojax.geometry.api import detector_grid_from_geometry_inputs
from tomojax.recon.api import Projector as _Projector

if TYPE_CHECKING:
    from collections.abc import Callable

    from deepinv.physics import LinearPhysics, NoiseModel

    from tomojax.geometry import Grid, ScanGeometry

    class _PoseContext(torch.autograd.function.FunctionCtx):
        ops: _PoseOperators
        adjoint: bool
        needs_input_grad: tuple[bool, ...]
        saved_tensors: tuple[torch.Tensor] | tuple[torch.Tensor, torch.Tensor]


__all__ = ["Projector"]

_DLPACK_ALIGNMENT = 16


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
    if item.data_ptr() % _DLPACK_ALIGNMENT:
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
        array = _array(values)
        result = forward(array)
        # The object protocol exchanges stream dependencies in both directions.
        # Do not use a legacy capsule or a device-wide synchronization here.
        return dlpack.from_dlpack(result)

    @staticmethod
    def backward(
        ctx: _ProjectionContext, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor, None, None]:
        (gradient,) = grad_outputs
        # Autograd can supply strided gradients or unaligned views of a batch.
        result = _Projection.apply(_aligned(gradient), ctx.transpose, ctx.forward)
        return result, None, None


class _PoseOperators:
    """Compile once for a scan. Corrections stay dynamic across optimizer steps."""

    def __init__(self, operator: _Projector) -> None:
        grid, geometry = operator.grid, operator.geometry
        detector = geometry.detector
        nominal = stack_view_poses(geometry, operator.projection_shape[0])
        cone = cone_model(geometry)
        lattice = detector_grid_from_geometry_inputs(detector, geometry)

        def project(x: jax.Array, q: jax.Array) -> jax.Array:
            scales = jnp.array([jnp.pi / 180] * 3 + [1.0] * 3, dtype=q.dtype)
            matrices = posed(nominal, q, scales)
            if cone is not None:
                return cone.project(
                    x,
                    cone.coefficients(matrices, grid),
                    grid=grid,
                    detector=detector,
                    backend="cuda",
                )
            coeff = plane_coefficients(matrices, grid, detector, lattice)
            return forward_project_planes(coeff, x, grid, detector, backend="cuda")

        def adjoint(y: jax.Array, q: jax.Array) -> jax.Array:
            # The linear volume pullback uses the matched CUDA transpose.
            x = jnp.zeros(operator.volume_shape, dtype=y.dtype)
            return jax.vjp(lambda v: project(v, q), x)[1](y)[0]

        def pose_grad(x: jax.Array, y: jax.Array, q: jax.Array) -> jax.Array:
            return jax.vjp(lambda p: project(x, p), q)[1](y)[0]

        self.forward = jax.jit(project)
        self.adjoint = jax.jit(adjoint)
        self.pose_grad = jax.jit(pose_grad)


def _array(tensor: torch.Tensor) -> jax.Array:
    return jax.dlpack.from_dlpack(tensor.detach(), copy=False)


class _PosedProjection(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: _PoseContext,
        values: torch.Tensor,
        poses: torch.Tensor,
        ops: _PoseOperators,
        direction: Literal["forward", "adjoint"],
    ) -> torch.Tensor:
        ctx.ops, ctx.adjoint = ops, direction == "adjoint"
        if ctx.needs_input_grad[1]:
            ctx.save_for_backward(poses, values)
        else:
            ctx.save_for_backward(poses)
        apply = ops.adjoint if ctx.adjoint else ops.forward
        return dlpack.from_dlpack(apply(_array(values), _array(poses)))

    @staticmethod
    @once_differentiable
    def backward(
        ctx: _PoseContext, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        (gradient,) = grad_outputs
        saved = ctx.saved_tensors
        g, q = _array(_aligned(gradient)), _array(saved[0])
        dv = dq = None
        if ctx.needs_input_grad[0]:
            transpose = ctx.ops.forward if ctx.adjoint else ctx.ops.adjoint
            dv = dlpack.from_dlpack(transpose(g, q))
        if len(saved) == 2:
            # d_q <x, A(q)^T y> = d_q <A(q)x, y>.
            values = _array(saved[1])
            x, y = (g, values) if ctx.adjoint else (values, g)
            dq = dlpack.from_dlpack(ctx.ops.pose_grad(x, y, q))
        return dv, dq, None, None


class Projector(torch.nn.Module):
    """A CUDA projector and its exact transpose, with autograd.

    ``operator(volume)`` maps ``(nz, ny, nx)`` to ``(views, v, u)``;
    ``operator.adjoint(projections)`` maps back. When ``grid.nz == detector.nv == 1``,
    2D inputs map ``(ny, nx)`` to ``(views, nu)`` and back, without copies.
    Inputs must be contiguous
    CUDA float32 tensors with 16-byte-aligned storage (standard allocations).
    Clone an unaligned offset view before passing it. The DLPack boundary
    shares storage in both directions;
    neither inputs nor outputs pass through the host. Noncontiguous gradients
    produced by PyTorch are made contiguous before applying the transpose.

    Geometry and grid are snapshotted at construction. Pass a trainable
    per-view correction table with ``poses=`` for first-order gradients of
    both data and motion. The fixed path also supports higher derivatives
    of compositions. Each direction compiles on first use. Install PyTorch
    separately for your CUDA version.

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
        self._pose_ops: _PoseOperators | None = None

    def _posed(
        self, values: torch.Tensor, poses: torch.Tensor, direction: Literal["forward", "adjoint"]
    ) -> torch.Tensor:
        adjoint = direction == "adjoint"
        self._validate(poses)
        views = self.projection_shape[0]
        if poses.shape != (views, 6) or poses.device != values.device:
            raise ValueError(f"poses must have shape ({views}, 6) on the input device")
        single = self.volume_shape[0] == self.projection_shape[1] == 1
        squeeze = single and values.ndim == 2
        if squeeze:
            values = values[:, None, :] if adjoint else values[None, :, :]
        expected = self.projection_shape if adjoint else self.volume_shape
        if values.shape != expected:
            raise ValueError(f"Expected shape {expected}, got {tuple(values.shape)}")
        if self._pose_ops is None:
            self._pose_ops = _PoseOperators(self._operator)
        result = _PosedProjection.apply(values, poses, self._pose_ops, direction)
        if squeeze:
            return result[0] if adjoint else result[:, 0, :]
        return result

    def forward(self, volume: torch.Tensor, *, poses: torch.Tensor | None = None) -> torch.Tensor:
        """Project a CUDA volume; its gradient uses the exact transpose.

        Parameters
        ----------
        volume : torch.Tensor
            Contiguous CUDA float32 volume of shape (nz, ny, nx), or (ny, nx)
            for a 2D operator, with
            16-byte-aligned storage, on the operator's JAX-compatible device.
        poses : torch.Tensor or None, optional
            Contiguous CUDA float32 corrections of shape (views, 6) relative
            to the constructor geometry, including any existing poses.
            Columns are alpha, beta, phi in degrees and lab x, z, y in
            geometry length units, in the order of ``Scan.poses``.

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
        if poses is not None:
            return self._posed(volume, poses, "forward")
        return _Projection.apply(volume, self._operator, self._operator.adjoint)

    def adjoint(
        self, projections: torch.Tensor, *, poses: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Backproject with the exact transpose; its gradient uses the projector.

        Parameters
        ----------
        projections : torch.Tensor
            Contiguous CUDA float32 projections of shape
            (views, detector.nv, detector.nu), or (views, detector.nu) for a 2D
            operator, with 16-byte-aligned storage,
            on the operator's JAX-compatible device.
        poses : torch.Tensor or None, optional
            Contiguous CUDA float32 corrections of shape (views, 6) relative
            to the constructor geometry, including any existing poses.
            Columns are alpha, beta, phi in degrees and lab x, z, y in
            geometry length units, in the order of ``Scan.poses``.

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
        if poses is not None:
            return self._posed(projections, poses, "adjoint")
        return _Projection.apply(projections, self._operator.adjoint, self._operator)

    def as_deepinv(
        self,
        *,
        poses: torch.Tensor | None = None,
        noise_model: NoiseModel | None = None,
        device: torch.device | str = "cuda",
    ) -> LinearPhysics:
        """Wrap this projector as an unnormalised DeepInverse linear operator.

        For a single slice and detector row, map (B, C, y, x) to (B, C, views, u).
        Otherwise map (B, C, z, y, x) to (B, C, v, views, u), matching DeepInverse's
        ASTRA layout. Pass ``poses=`` to ``A`` and ``A_adjoint`` to share a
        correction table across batch members and channels.
        Both directions accept CUDA float32 tensors, including noncontiguous views.

        Parameters
        ----------
        poses : torch.Tensor or None, optional
            Default correction table for all calls, with the same shape and
            units as in ``forward``. An explicit table on a call takes precedence.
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

        def forward(
            x: torch.Tensor, *, poses: torch.Tensor | None = poses, **_kwargs: object
        ) -> torch.Tensor:
            y = _batch(lambda v: self(v, poses=poses), x, ndim)
            return y if single else y.transpose(-3, -2)

        def adjoint(
            y: torch.Tensor, *, poses: torch.Tensor | None = poses, **_kwargs: object
        ) -> torch.Tensor:
            return _batch(
                lambda v: self.adjoint(v, poses=poses), y if single else y.transpose(-3, -2), ndim
            )

        return LinearPhysics(
            A=forward,
            A_adjoint=adjoint,
            img_size=(1, *self.volume_shape[-ndim:]),
            noise_model=noise_model,
            device=device,
        )

    @staticmethod
    def _validate(values: torch.Tensor) -> None:
        if not values.is_cuda or values.dtype != torch.float32:
            raise ValueError("Projector inputs must be CUDA float32 tensors")
        if not values.is_contiguous():
            raise ValueError("Projector inputs must be contiguous; call tensor.contiguous()")
        if values.data_ptr() % _DLPACK_ALIGNMENT:
            raise ValueError("Projector inputs need 16-byte alignment. Call tensor.clone()")
