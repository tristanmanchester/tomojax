"""Pieces of a JAX CGLS update shared by the resident and streamed loops.

:func:`verification` and :func:`verified_gradient` decide when to replace the
normal residual's recurrence by its measured value.

Each half of a held-out solve fits its own views and, before each update,
prices the update's effect on its held-out views' residual. The held-out views
are projected with the same operators as the fitted ones, so a sixteenth of a
scan held out costs a sixteenth of a forward projection per update.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp

from tomojax.core.devices import ViewSplit, view_split
from tomojax.recon._cgls_stopping import held_gain, precision_stalled
from tomojax.recon._data_term import project_residual
from tomojax.recon._projection import projection_operators as _operators
from tomojax.recon._volume_storage import resident_model, views_model

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from tomojax._typed_arrays import Device
    from tomojax.geometry import Detector, Grid

    from ._cgls_stopping import CGLSState, HeldOut
    from ._volume_storage import Model
    from .types import Backend, DataTerm, Interpolation


@partial(
    jax.tree_util.register_dataclass,
    data_fields=("poses", "data"),
    meta_fields=("model", "split"),
)
@dataclass(frozen=True)
class HeldViews:
    """The held-out views' poses, data, projector and devices, for the held-out stop.

    The projector and the device split configure the compiled solve.
    """

    poses: jax.Array
    data: jax.Array
    model: Model
    split: ViewSplit | None

    @classmethod
    def placed(
        cls,
        held: HeldOut,
        data: jax.Array,
        poses: jax.Array,
        model: Model,
        backend: Backend,
        devices: Device | Sequence[Device] | None,
    ) -> HeldViews:
        """``held``'s views with their ``data``, from the scan's ``poses``, placed as a solve's."""
        model = resident_model(views_model(model, held.held, len(poses)), backend)
        split = view_split(devices, len(held.held))
        poses = poses[held.held]
        if split is not None:
            data, poses = split.place(data), split.everywhere(poses)
        return cls(poses, data, model, split)


class Prediction(NamedTuple):
    """A solve's prediction of its held-out views."""

    project: Callable[[jax.Array], jax.Array]
    data: jax.Array

    def residual(self, x: jax.Array) -> jax.Array:
        """The held-out views' measured residual at ``x``."""
        return self.data - self.project(x)

    def step(self, state: CGLSState, alpha: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Decline a step that would predict the held-out views worse.

        Returns the step taken (zero when declined), its gain and the held residual after it.
        """
        assert state.held_residual is not None
        projected = self.project(state.direction)
        margin = held_gain(
            alpha,
            jnp.sum(state.held_residual * projected),
            jnp.sum(projected * projected),
        )
        alpha = jnp.where(margin > 0, alpha, 0.0)
        return alpha, margin, state.held_residual - alpha * projected


def prediction_of(
    held: HeldViews | None,
    grid: Grid,
    detector: Detector,
    det_grid: tuple[jax.Array, jax.Array] | None,
    backend: Backend,
    batch_size: int,
    interpolation: Interpolation,
    data_term: DataTerm,
) -> Prediction | None:
    """Project a volume into the held-out views, as their residual is compared."""
    if held is None:
        return None
    forward, _ = _operators(
        held.poses, grid, detector, det_grid, backend, batch_size, held.model, interpolation,
        split=held.split,
    )  # fmt: skip
    return Prediction(
        lambda volume: project_residual(forward(volume), data_term),
        project_residual(held.data, data_term),
    )


def held_step(
    prediction: Prediction | None, state: CGLSState, alpha: jax.Array
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """The step, its held-out gain and the held residual after it; ``alpha`` alone without."""
    if prediction is None:
        return alpha, state.held_margin, state.held_residual
    return prediction.step(state, alpha)


def verification(
    state: CGLSState,
    x: jax.Array,
    alpha: jax.Array,
    direction_norm2: jax.Array,
    gamma_new: jax.Array,
    gamma: jax.Array,
    threshold: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Check small steps, requested convergence and periodically the FP32 floor."""
    roundoff = jnp.all(
        jnp.abs(alpha * state.direction)
        <= jnp.finfo(jnp.float32).eps * jnp.maximum(jnp.abs(x), jnp.finfo(jnp.float32).tiny)
    )
    small_update = alpha * alpha * direction_norm2 <= jnp.finfo(jnp.float32).eps ** 2 * jnp.sum(
        x * x
    )
    convergence_candidate = gamma_new <= threshold * threshold
    near_precision = gamma_new <= jnp.finfo(jnp.float32).eps * gamma
    check_due = ((state.iteration + 1) % 16 == 0) | state.restarted
    verify = roundoff | small_update | convergence_candidate | (check_due & near_precision)
    return roundoff, convergence_candidate, verify


def verified_gradient(
    exact_gradient: jax.Array,
    gradient: jax.Array,
    cancellation: jax.Array,
    state: CGLSState,
    gamma_new: jax.Array,
    candidate: jax.Array,
    roundoff: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compare the recomputed gradient with its recurrence and cancellation bound."""
    exact_gamma = jnp.sum(exact_gradient * exact_gradient)
    bounded = jnp.all(jnp.abs(exact_gradient) <= 8 * jnp.finfo(jnp.float32).eps * cancellation)
    gap2 = jnp.sum((exact_gradient - gradient) ** 2)
    restart = candidate | roundoff | bounded | (gap2 > 0.01 * gamma_new)
    stalled = precision_stalled(exact_gamma, state.gamma, state.residual_verified, bounded)
    return exact_gamma, restart, stalled
