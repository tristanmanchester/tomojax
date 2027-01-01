"""Host-array CGLS using the same linear Joseph pair without JAX startup/tracing."""

from __future__ import annotations

import functools
import importlib.util
import os
import sys
from typing import TYPE_CHECKING, NamedTuple, TypeGuard

import numpy as np

from tomojax import progress
from tomojax.core import backend_policy, checkpoint
from tomojax.core.geometry.lamino import LaminographyGeometry
from tomojax.core.geometry.parallel import ParallelGeometry
from tomojax.core.geometry.views import host_view_poses
from tomojax.core.joseph_cuda import JosephCUDA
from tomojax.core.registration import planes
from tomojax.core.validation import (
    validate_physical_poses,
    validate_pose_stack,
    validate_projection_stack,
)
from tomojax.wire.metrics import Metric

from ._cgls_stopping import (
    HeldOut,
    cancellation_magnitude,
    held_gain,
    precision_stalled,
    stopping_record,
)
from ._data_term import project_residual
from .cgls import CGLSConfig, resident_bytes

if TYPE_CHECKING:
    from types import ModuleType

    import cupy
    import jax

    from tomojax.core.cuda_types import CuPyValue
    from tomojax.geometry import Detector, Geometry, Grid

    from .types import CGLSReport, CGLSStopping, DataTerm


def available(
    projections: object,
    geometry: Geometry,
    cfg: CGLSConfig,
    *,
    host_initial: bool,
    canonical: bool,
) -> TypeGuard[np.ndarray]:
    """Whether the native host path supports this solve and the selected device."""
    if (
        not isinstance(projections, np.ndarray)
        or not host_initial
        or cfg.backend == "jax"
        or cfg.interpolation != "linear"
        or cfg.gradient_damping
        or cfg.devices is not None
        or cfg.stream
        or not canonical
        or type(geometry) not in {ParallelGeometry, LaminographyGeometry}
    ):
        return False
    return native_platform()


def native_platform() -> bool:
    """Whether native kernels may run on the selected device without starting JAX."""
    if os.environ.get("TOMOJAX_CUDA_KERNELS") == "0":
        return False
    if "jax" not in sys.modules and os.environ.get("JAX_DEFAULT_DEVICE"):
        return False
    platforms = os.environ.get("JAX_PLATFORMS") or os.environ.get("JAX_PLATFORM_NAME")
    if "jax" in sys.modules:
        import jax

        platforms = jax.config.jax_platforms or jax.config.read("jax_platform_name")
        device = jax.config.jax_default_device
        if device is not None and (isinstance(device, str) or not backend_policy.cuda_backend()):
            return False
    if platforms and platforms.split(",")[0] not in {"cuda", "gpu"}:
        return False
    return importlib.util.find_spec("cupy") is not None


def array_module() -> ModuleType:
    """The optional native array module, loaded when a CUDA solve is selected."""
    import cupy as cp

    return cp


def native_device(cp: ModuleType) -> cupy.cuda.Device:
    """CuPy device matching the active reconstruction placement."""
    if "jax" in sys.modules:
        import jax

        device = jax.config.jax_default_device
        if device is not None and not isinstance(device, str):
            return cp.cuda.Device(device.local_hardware_id)
    return cp.cuda.Device()


def native_fits(cfg: CGLSConfig, grid: Grid, shape: tuple[int, ...], free: int | None) -> bool:
    """Whether the host-input CUDA path would run the entire resident solve."""
    return cfg.stream is False or (free is not None and resident_bytes(grid, shape) <= free)


def solve(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    projections: jax.Array | np.ndarray,
    initial: jax.Array | np.ndarray | None,
    cfg: CGLSConfig,
    *,
    held: HeldOut | None = None,
) -> tuple[np.ndarray, CGLSReport] | None:
    """Return None only when CUDA is unavailable or the resident data would not fit.

    With ``held``, fit its ``fitted`` views and stop on its ``held`` views.
    """
    cp = array_module()
    if not cp.cuda.is_available():
        return None
    with native_device(cp):
        n_all = projections.shape[0]
        fitted = np.arange(n_all) if held is None else held.fitted
        stored = len(fitted) + (0 if held is None else len(held.held))
        if not native_fits(
            cfg,
            grid,
            (stored, *projections.shape[1:]),
            backend_policy.cupy_available_bytes() if cfg.stream is None else None,
        ):
            return None
        if progress.tracking_placement():
            progress.placed((f"gpu:{cp.cuda.runtime.getDevice()}",))
        shape = grid.shape
        n, _, _ = validate_projection_stack(
            projections, detector, geometry=geometry, context="cgls"
        )
        poses = host_view_poses(geometry, n)
        assert poses is not None
        _ = validate_pose_stack(poses, n, context="cgls")
        validate_physical_poses(poses, "cgls", rigid=True)
        if initial is not None and not np.isfinite(initial).all():
            raise ValueError("cgls: projections, initial volume and poses must be finite")
        if initial is not None and initial.shape != shape:
            raise ValueError("cgls: init_x must have the volume shape")

        # The iterate stays in private z-fast storage, read contiguously by every view.
        def operators(views: np.ndarray) -> JosephCUDA:
            return JosephCUDA(
                poses[views], grid, detector, views_per_batch=cfg.views_per_batch, z_fast=True
            )

        ops = operators(fitted)
        data = cp.asarray(projections[fitted], dtype=cp.float32)
        x = (
            cp.zeros(shape[::-1], cp.float32)
            if initial is None
            else cp.array(initial.transpose(2, 1, 0), dtype=cp.float32, order="C")
        )
        prediction = None
        if held is not None:
            prediction = _Held(cp, operators(held.held), projections[held.held], cfg.data_term)
            if initial is not None:
                prediction.measure(x)
        # Each half checks the views it holds; together the halves hold every view.
        held_data = () if prediction is None else (prediction.data,)
        if not all(bool(cp.isfinite(values).all()) for values in (data, *held_data)):
            raise ValueError("cgls: projections, initial volume and poses must be finite")
        with checkpoint.loop() as saves:
            result, info = _iterate(
                cp, ops, data, x, grid, cfg, saves, zero_start=initial is None, held=prediction
            )
        del ops, data, x, prediction
        # Transposed on the device, where the data's memory is now free: a host
        # transpose of the copied volume strides through memory and is slower.
        volume = cp.asnumpy(cp.ascontiguousarray(result.transpose(2, 1, 0)))
        del result
    # The solve returns host arrays, so none of its device memory outlives it:
    # give the blocks back to the driver rather than keep them cached beside
    # JAX's allocator, where a later JAX call could not use them.
    cp.get_default_memory_pool().free_all_blocks()
    return volume, info


@functools.cache
def update_kernels(cp: ModuleType) -> dict[str, cupy.ElementwiseKernel]:
    """Fused updates and tests: no volume-sized temporaries beside the iterate.

    The solve's device memory is then the iterate, the direction and two
    gradients (the old one until the new one replaces it), within
    ``resident_bytes``, whatever memory another allocator holds. Inner
    products reduce flat views; an all-elements test clears a flag.
    """
    return {
        "axpy": cp.ElementwiseKernel("T a, T d", "T x", "x += a * d", "cgls_axpy"),
        "xpay": cp.ElementwiseKernel("T g, T b", "T d", "d = g + b * d", "cgls_xpay"),
        "negaxpy": cp.ElementwiseKernel("T c, T x", "T g", "g -= c * x", "cgls_negaxpy"),
        "absaxpy": cp.ElementwiseKernel("T c, T x", "T g", "g += c * abs(x)", "cgls_absaxpy"),
        "difference": cp.ElementwiseKernel("T u, T v", "T w", "w = u - v", "cgls_difference"),
        "tiny_step": cp.ElementwiseKernel(
            "T step, T d, T x, T e, T t",
            "raw int32 flag",
            "if (!(abs(step * d) <= e * max(abs(x), t))) flag[0] = 0",
            "cgls_tiny_step",
        ),
        "bounded": cp.ElementwiseKernel(
            "T g, T c, T e",
            "raw int32 flag",
            "if (!(abs(g) <= e * c)) flag[0] = 0",
            "cgls_bounded",
        ),
    }


class _Held:
    """The held-out views' data, operator and residual for the held-out stop.

    ``margin`` is the gain of the last step priced, infinite before any.
    """

    def __init__(
        self, cp: ModuleType, ops: JosephCUDA, data: np.ndarray | jax.Array, data_term: DataTerm
    ) -> None:
        self.cp, self.ops, self.data_term = cp, ops, data_term
        self.data = cp.asarray(data, dtype=cp.float32)
        self.residual = project_residual(self.data.copy(), data_term, xp=cp)
        self.projected: CuPyValue | None = None
        self.margin = np.inf

    def measure(self, x: CuPyValue) -> None:
        """Replace the residual by the measured one at ``x``."""
        predicted = self.ops.forward(x)
        self.residual = project_residual(self.data - predicted, self.data_term, xp=self.cp)
        self.margin = np.inf

    def project(self, direction: CuPyValue) -> CuPyValue:
        """Project ``direction`` into the held-out views; return ``<e, q>`` and ``||q||²``."""
        cp = self.cp
        self.projected = project_residual(self.ops.forward(direction), self.data_term, xp=cp)
        return cp.stack(
            (_dot(cp, self.residual, self.projected), _dot(cp, self.projected, self.projected))
        )

    def step(self, alpha: CuPyValue, host_alpha: float, terms: np.ndarray) -> bool:
        """Step the held residual by ``alpha`` if that lowers it; return whether it does.

        ``terms`` are what :meth:`project` returned for the step's direction.
        """
        self.margin = float(held_gain(host_alpha, float(terms[0]), float(terms[1])))
        if self.margin > 0:
            update_kernels(self.cp)["axpy"](self.cp.negative(alpha), self.projected, self.residual)
        self.projected = None
        return self.margin > 0


def _dot(cp: ModuleType, u: CuPyValue, v: CuPyValue) -> CuPyValue:
    """The inner product of two arrays as a device scalar, without a product array."""
    return cp.dot(u.ravel(), v.ravel())


def _all(cp: ModuleType, kernel: cupy.ElementwiseKernel, *args: object) -> CuPyValue:
    """Whether ``kernel``'s condition holds at every element, as a device boolean."""
    flag = cp.ones(1, cp.int32)
    kernel(*args, flag)
    return cp.equal(flag[0], np.int32(1))


def _initial(
    cp: ModuleType,
    ops: JosephCUDA,
    data: CuPyValue,
    x: CuPyValue,
    cfg: CGLSConfig,
    *,
    zero_start: bool,
) -> tuple[CuPyValue, CuPyValue, CuPyValue]:
    """The residual, normal gradient and its squared norm at the starting volume ``x``."""
    with progress.preparing("initialize_cgls"):
        residual = data.copy() if zero_start else data - ops.forward(x)
        residual = project_residual(residual, cfg.data_term, xp=cp)
        gradient = ops.adjoint(project_residual(residual, cfg.data_term, xp=cp))
        update_kernels(cp)["negaxpy"](np.float32(cfg.damping) ** 2, x, gradient)
        return residual, gradient, _dot(cp, gradient, gradient)


class _Scalars(NamedTuple):
    """What a checkpoint keeps of the loop besides its arrays."""

    initial_norm: float
    count: int
    recomputations: int
    roundoff: bool
    verified: bool
    restart: bool
    margin: float | None = None

    def report(
        self,
        budget: int,
        gamma: float,
        tolerance: float,
        failed: bool | np.bool_,
    ) -> CGLSStopping:
        return stopping_record(
            count=self.count,
            budget=budget,
            gamma=gamma,
            first_norm=self.initial_norm,
            tolerance=float(tolerance),
            failed=bool(failed),
            roundoff=self.roundoff,
            verified=self.verified,
            recomputations=self.recomputations,
            margin=self.margin,
        )


def _resumed(
    cp: ModuleType, x: CuPyValue, saved: checkpoint.Saved, held: _Held | None
) -> tuple[CuPyValue, CuPyValue, CuPyValue, CuPyValue, CuPyValue, _Scalars]:
    """The residual, gradient, its norm², direction, previous norm² and scalars ``saved`` kept.

    The iterate goes into ``x`` and the held residual into ``held``.
    """
    arrays = saved.arrays
    cp.copyto(x, cp.asarray(arrays[0]))
    direction, gradient, residual, gamma, previous_gamma, *rest = map(cp.asarray, arrays[1:])
    if held is not None:
        (held.residual,) = rest
    return residual, gradient, gamma, direction, previous_gamma, saved.scalars(_Scalars)


def _iterate(
    cp: ModuleType,
    ops: JosephCUDA,
    data: CuPyValue,
    x: CuPyValue,
    grid: Grid,
    cfg: CGLSConfig,
    saves: checkpoint.Loop,
    *,
    zero_start: bool,
    held: _Held | None,
) -> tuple[CuPyValue, CGLSReport]:
    k, damp2 = update_kernels(cp), np.float32(cfg.damping) ** 2
    if saves.saved is None:
        residual, gradient, gamma = _initial(cp, ops, data, x, cfg, zero_start=zero_start)
        direction, previous_gamma = cp.empty_like(gradient), gamma
        scalars = _Scalars(float(cp.sqrt(gamma)), 0, 0, False, True, True)
    else:
        residual, gradient, gamma, direction, previous_gamma, scalars = _resumed(
            cp, x, saves.saved, held
        )
    initial_norm, count, recomputations, roundoff, verified, restart, _ = scalars
    assert cfg.tolerance is not None
    assert cfg.iterations is not None
    tolerance = np.float32(cfg.absolute_tolerance + cfg.tolerance * initial_norm)
    failed = not np.isfinite(initial_norm)
    norm2, eps = float(gamma), np.finfo(np.float32).eps
    while count < cfg.iterations and norm2 > tolerance**2 and not failed and not roundoff:
        progress.check_canceled()
        if restart:
            cp.copyto(direction, gradient)
        else:
            k["xpay"](gradient, gamma / previous_gamma, direction)
        previous = norm2, verified
        gradient = None  # release the previous gradient before the transpose allocates the next
        # The update that spends the budget ends the solve: skip its normal residual.
        last = count + 1 >= cfg.iterations
        with progress.preparing("first_cgls_update", count):
            step = _step(
                cp, ops, x, direction, residual, gamma, damp2, cfg.data_term, held, final=last
            )
        if step is None:
            # A declined step stops the solve; any other missing step is a breakdown.
            failed = held is None or held.margin > 0
            break
        gradient, gamma_new, norm2, roundoff, small_update = step
        del step  # hold the gradient only through ``gradient``
        count += 1
        failed = not np.isfinite(norm2)
        candidate = bool(norm2 <= tolerance**2)
        # Confirm a restart promptly; an accurate recurrence waits for the next period.
        periodic = (count % 16 == 0 or restart) and norm2 <= eps * initial_norm**2
        # The last update keeps the previous norm and its verification.
        verified = verified if last else roundoff or small_update or candidate or periodic
        restart = False
        if verified and not last and not failed:
            residual, gradient, gamma_new, norm2, restart, roundoff = _verify(
                cp, ops, data, x, gradient, gamma_new, damp2,
                data_term=cfg.data_term, candidate=candidate, roundoff=roundoff,
                previous=previous,
            )  # fmt: skip
            failed = not np.isfinite(norm2)
            recomputations += 1
        if failed:
            norm2 = float(gamma)
        previous_gamma, gamma = gamma, gamma_new
        if (task := progress.for_unit("iterations")) is not None:
            # The stopping statistics above already wait for the updated iterate.
            norm = {} if last else {Metric.normal_residual_norm.name: float(np.sqrt(norm2))}
            task.advance(count, norm)
            progress.preview(lambda: planes(x, grid, reversed_axes=True))
        if not failed and not last and saves.due():
            flags = bool(roundoff), bool(verified), bool(restart)
            state = _Scalars(initial_norm, count, recomputations, *flags)
            arrays = (x, direction, gradient, residual, gamma, previous_gamma)
            saves.save(arrays if held is None else (*arrays, held.residual), state)
    final = _Scalars(
        initial_norm, count, recomputations, bool(roundoff), bool(verified), restart,
        None if held is None else held.margin,
    )  # fmt: skip
    info: CGLSReport = {
        **final.report(cfg.iterations, norm2, float(tolerance), failed),
        "projector_backend": "cuda",
        "execution_backend": "cupy",
        "interpolation": "linear",
        "views_per_batch": ops.batch,
        "formulation": "cgls",
        "data_term": cfg.data_term,
        "background_unresolved": cfg.data_term == "per_view_contrast",
        "damping": float(cfg.damping),
        "gradient_damping": 0.0,
    }
    if count:
        progress.preview(lambda: planes(x, grid, reversed_axes=True), final=True)
    return x, info


def _step(
    cp: ModuleType,
    ops: JosephCUDA,
    x: CuPyValue,
    direction: CuPyValue,
    residual: CuPyValue,
    gamma: CuPyValue,
    damp2: np.float32,
    data_term: DataTerm,
    held: _Held | None,
    *,
    final: bool,
) -> tuple[CuPyValue | None, CuPyValue, float, bool, bool] | None:
    """Advance ``x`` and ``residual`` along ``direction`` in place.

    Returns the device gradient and its squared norm, and the host norm and
    roundoff tests. None signals a step breakdown, or a step ``held`` declined,
    which changes nothing. A ``final`` step computes no gradient and returns the
    previous ``gamma``.
    """
    k = update_kernels(cp)
    eps, tiny = np.finfo(np.float32).eps, np.finfo(np.float32).tiny
    projected = project_residual(ops.forward(direction), data_term, xp=cp)
    direction_norm2 = _dot(cp, direction, direction)
    denominator = _dot(cp, projected, projected) + cp.multiply(damp2, direction_norm2)
    # One transfer for the step and, with held-out views, their test.
    scalars = (
        (denominator, gamma) if held is None else (denominator, gamma, *held.project(direction))
    )
    value, host_gamma, *terms = cp.asnumpy(cp.stack(scalars))
    if not np.isfinite(value) or value <= 0:
        return None
    alpha = gamma / denominator
    if held is not None and not held.step(alpha, float(host_gamma / value), np.asarray(terms)):
        return None
    k["axpy"](alpha, direction, x)
    k["axpy"](cp.negative(alpha), projected, residual)
    del projected
    gradient, gamma_new = None, gamma
    if not final:
        gradient = ops.adjoint(project_residual(residual, data_term, xp=cp))
        if damp2:  # three volume passes that change nothing without damping
            k["negaxpy"](damp2, x, gradient)
        gamma_new = _dot(cp, gradient, gradient)
    roundoff = _all(cp, k["tiny_step"], alpha, direction, x, eps, tiny)
    small_update = cp.square(alpha) * direction_norm2 <= cp.multiply(eps**2, _dot(cp, x, x))
    stats = cp.asnumpy(cp.stack((gamma_new, roundoff, small_update)))
    return gradient, gamma_new, float(stats[0]), bool(stats[1]), bool(stats[2])


def _verify(
    cp: ModuleType,
    ops: JosephCUDA,
    data: CuPyValue,
    x: CuPyValue,
    gradient: CuPyValue,
    gamma: CuPyValue,
    damp2: np.float32,
    *,
    data_term: DataTerm,
    candidate: bool,
    roundoff: bool,
    previous: tuple[float, bool | np.bool_],
) -> tuple[CuPyValue, CuPyValue, CuPyValue, float, bool, bool | np.bool_]:
    """Replace the recurrences with the measured residuals before accepting a stop."""
    k = update_kernels(cp)
    prediction = ops.forward(x)
    cancellation = ops.adjoint(cancellation_magnitude(data, prediction, data_term))
    k["absaxpy"](damp2, x, cancellation)
    residual = project_residual(data - prediction, data_term, xp=cp)
    del prediction
    exact = ops.adjoint(project_residual(residual, data_term, xp=cp))
    k["negaxpy"](damp2, x, exact)
    exact_gamma = _dot(cp, exact, exact)
    at_precision = _all(
        cp, k["bounded"], exact, cancellation, np.float32(8 * np.finfo(np.float32).eps)
    )
    k["difference"](exact, gradient, cancellation)  # the bound is used; reuse its storage
    gap = _dot(cp, cancellation, cancellation)
    del cancellation
    checks = cp.asnumpy(cp.stack((exact_gamma, at_precision, gap)))
    norm2, at_precision, gap = float(checks[0]), bool(checks[1]), float(checks[2])
    restart = candidate or roundoff or at_precision or gap > 0.01 * float(gamma)
    stalled = precision_stalled(norm2, previous[0], previous[1], at_precision)
    return residual, exact, exact_gamma, norm2, restart, roundoff or stalled
