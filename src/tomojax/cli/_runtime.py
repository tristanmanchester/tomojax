from __future__ import annotations

from contextlib import nullcontext
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping
    from contextlib import AbstractContextManager

from tomojax._typed_arrays import object_list, object_mapping

LOG = logging.getLogger(__name__)


def transfer_guard_context(mode: str) -> AbstractContextManager[object]:
    """JAX's transfer guard in ``mode`` ("log" or "disallow"), or none for "off"."""
    import jax

    return nullcontext() if mode == "off" else jax.transfer_guard(mode)


def beyond_detector(info: Mapping[str, object]) -> str | None:
    """Say what share of a scan's attenuation lies beyond the detector, from 1% up.

    ``info`` is a reconstruction's record or its summary; a scan that ends
    inside the detector has nothing to say.
    """
    record = object_mapping(info.get("truncation"))
    fraction = record.get("outside_fraction")
    parts = []
    if isinstance(fraction, float) and fraction >= 0.005:
        parts.append(f"{fraction:.0%} of attenuation beyond the detector")
    if record.get("background_treatment") == "subtracted":
        parts.append("modeled exterior subtracted from fit data")
    elif record.get("background_treatment") == "additive_poisson":
        parts.append("modeled exterior added to the Poisson mean")
    return ", ".join(parts) or None


def report_automatic(info: Mapping[str, object]) -> None:
    """Report the stopping reason for a limited automatic result on the console."""
    automatic = object_mapping(info.get("automatic"))
    if automatic.get("status") == "limited":
        reasons = object_list(automatic.get("reasons"))
        LOG.warning("Automatic workflow is limited: %s", "; ".join(map(str, reasons)))


_STOPS = {
    "held_out_prediction": "stopped where held-out views were predicted best",
    "projection_discrepancy": "stopped at the estimated projection discrepancy",
    "noise_score": "stopped at the estimated noise level",
    "objective_tolerance": "stopped at the objective tolerance",
    "converged": "converged",
    "roundoff_limit": "stopped at the float32 roundoff limit",
    "numerical_breakdown": "stopped at a numerical breakdown",
    "iteration_limit": "ran to the iteration limit",
}


def solve_summary(info: Mapping[str, object]) -> str | None:
    """How an iterative solve ended and the TV weight it chose, or None for a direct method."""
    count, reason = info.get("effective_iterations"), info.get("termination")
    if not isinstance(count, int) or not isinstance(reason, str):
        return None
    text = f"{count} updates, {_STOPS.get(reason, reason.replace('_', ' '))}"
    weight = info.get("resolved_tv_weight")
    if info.get("tv_weight") is None and isinstance(weight, float):
        text += f"; automatic TV weight {weight:.3g}"
    return text
