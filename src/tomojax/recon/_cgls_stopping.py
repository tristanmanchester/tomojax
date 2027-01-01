"""Stopping policy shared by resident, streamed and native CGLS."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal, NamedTuple, overload

import numpy as np

if TYPE_CHECKING:
    import jax
    from jax import Array

    from tomojax.core.cuda_types import CuPyValue

    from .types import CGLSStopping, CGLSTermination, DataTerm

    @overload
    def precision_stalled(
        norm2: float,
        previous_norm2: float,
        previous_verified: bool | np.bool_,
        bounded: Literal[True, False],
    ) -> bool | np.bool_: ...

    @overload
    def precision_stalled(
        norm2: Array, previous_norm2: Array, previous_verified: Array, bounded: Array
    ) -> Array: ...


def precision_stalled(
    norm2: float | Array,
    previous_norm2: float | Array,
    previous_verified: bool | np.bool_ | Array,
    bounded: bool | Array,
) -> bool | np.bool_ | Array:
    """A cancellation bound is not proof that a requested tolerance is unattainable.

    Keep improving a verified normal residual even inside its FP32 bound. Only
    compare two recomputed residuals: a recurrence estimate can drift below the
    measured norm, falsely suggesting that progress has stopped.

    After a near-precision check restarts the direction, check the next small
    residual too. Waiting another period lets an unverified recurrence leave
    the cancellation floor before two measured gradients can be compared.
    """
    return bounded & previous_verified & (norm2 >= previous_norm2)


class HeldOut(NamedTuple):
    """One half of a held-out CGLS solve: the views it fits and the views it predicts.

    Both are increasing indices into the scan's views. The solve stops before
    the first update that would not bring its prediction of the ``held`` views
    closer to their data.
    """

    fitted: np.ndarray
    held: np.ndarray


def selected(array: np.ndarray | jax.Array, views: np.ndarray) -> np.ndarray | jax.Array:
    """``array``'s ``views``, as a strided view where they are evenly spaced.

    A strided view of a NumPy or memory-mapped stack copies nothing.
    """
    steps = np.unique(np.diff(views))
    if len(views) and len(steps) <= 1:
        step = int(steps[0]) if len(steps) else 1
        return array[int(views[0]) : int(views[-1]) + 1 : step]
    return array[views]


if TYPE_CHECKING:

    @overload
    def held_gain(alpha: float, inner: float, norm2: float) -> float: ...

    @overload
    def held_gain(alpha: Array, inner: Array, norm2: Array) -> Array: ...


def held_gain(alpha: float | Array, inner: float | Array, norm2: float | Array) -> float | Array:
    """How much a step of ``alpha`` lowers the held-out residual's squared norm.

    With held residual ``e`` and held projection ``q`` of the direction, the
    step leaves ``||e - alpha q||^2 = ||e||^2 - (2 alpha <e, q> - alpha^2 ||q||^2)``.
    """
    return 2 * alpha * inner - alpha * alpha * norm2


class CGLSState(NamedTuple):
    iteration: Array
    x: Array
    residual: Array
    direction: Array
    gamma: Array
    failed: Array
    roundoff: Array
    residual_verified: Array
    held_margin: Array | None
    restarted: Array
    residual_recomputations: Array
    held_residual: Array | None = None

    def advanced(
        self,
        x: Array,
        residual: Array,
        gradient: Array,
        gamma: Array,
        margin: Array | None,
        *,
        held_residual: Array | None = None,
        valid: Array,
        stepped: Array,
        restart: Array,
        verified: Array,
        roundoff: Array,
        measured: Array,
    ) -> CGLSState:
        """Restart a drifted direction and preserve the last finite norm on breakdown.

        Without a ``measured`` normal residual (the update that spends the
        budget computes none), ``gamma`` is the previous one and so is its
        verification.
        """
        import jax.numpy as jnp

        direction = jnp.where(restart, gradient, gradient + (gamma / self.gamma) * self.direction)
        return CGLSState(
            self.iteration + stepped.astype(jnp.int32),
            x,
            residual,
            direction,
            jnp.where(valid, gamma, self.gamma),
            ~valid,
            jnp.where(valid, roundoff, self.roundoff),
            jnp.where(valid & measured, verified, self.residual_verified),
            margin,
            restart,
            self.residual_recomputations + verified.astype(jnp.int32),
            held_residual,
        )


def running(state: CGLSState, *, max_iters: Array, threshold: Array) -> Array:
    """Whether the CGLS loop continues: budget left, tolerance unmet, no breakdown or roundoff."""
    return (
        (state.iteration < max_iters)
        & (state.gamma > threshold * threshold)
        & ~state.failed
        & ~state.roundoff
        & (True if state.held_margin is None else state.held_margin > 0)
    )


def termination(*, failed: bool, converged: bool, roundoff: bool) -> CGLSTermination:
    """The reported reason a CGLS solve stopped."""
    if failed:
        return "numerical_breakdown"
    if converged:
        return "converged"
    return "roundoff_limit" if roundoff else "iteration_limit"


def cancellation_magnitude(
    data: jax.Array | CuPyValue, prediction: jax.Array | CuPyValue, data_term: DataTerm
) -> jax.Array | CuPyValue:
    """Nonnegative projection envelope for the FP32 cancellation bound.

    Contrast uses C = I - P, with P the whole-view mean. Since |C| <= I + P,
    applying |A|ᵀ to this envelope bounds cancellation in Aᵀ C (data - prediction).
    Centering the envelope itself would invalidate the bound.
    """
    size = abs(data) + abs(prediction)
    if data_term == "per_view_contrast":
        size = size + size.mean(axis=(-2, -1), keepdims=True)
    return size


def stopping_record(
    *,
    count: int,
    budget: int,
    gamma: float,
    first_norm: float,
    tolerance: float,
    failed: bool,
    roundoff: bool,
    verified: bool,
    recomputations: int,
    margin: float | Array | None,
) -> CGLSStopping:
    """Numerical convergence, the held-out stop and work.

    ``margin`` is the held-out gain of the update the solve declined, if any.
    """
    converged = not failed and gamma <= tolerance**2
    reason = termination(failed=failed, converged=converged, roundoff=roundoff)
    if not (failed or converged) and margin is not None and float(margin) <= 0:
        reason = "held_out_prediction"  # the declined update ended the solve
    return {
        "effective_iterations": count,
        "converged": converged,
        "termination": reason,
        "early_stop": count < budget and not failed,
        "normal_residual_norm": math.sqrt(gamma),
        "normal_residual_is_recomputed": verified,
        "residual_recomputations": recomputations,
        "initial_normal_residual_norm": first_norm,
        "normal_residual_tolerance": tolerance,
    }
