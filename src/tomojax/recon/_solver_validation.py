"""Input checks before iterative solvers allocate geometry or estimate norms."""

from __future__ import annotations

from functools import partial
import math
import operator
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from tomojax.errors import InvalidParameter

if TYPE_CHECKING:
    from tomojax._parameters import ReconMethod

    from .fista_tv import FISTAConfig
    from .spdhg_tv import SPDHGConfig


def check_subset_count(method: ReconMethod, subsets: int, views: int) -> None:
    """Each ordered subset must receive at least one acquired view."""
    if subsets > views:
        message = f"{method}: subsets must not exceed the number of views ({views}), got {subsets}"
        raise InvalidParameter("subsets", message)


def check_count(value: int, name: str, *, minimum: int, context: str) -> None:
    requirement = "nonnegative" if minimum == 0 else "positive"
    message = f"{context}: {name} must be a {requirement} integer, got {value!r}"
    try:
        count = operator.index(value)
    except TypeError as error:
        raise InvalidParameter(name, message) from error
    if isinstance(value, bool) or count < minimum:
        raise InvalidParameter(name, message)


def _weight(value: float, name: str, *, positive: bool = False, context: str) -> None:
    requirement = "positive" if positive else "nonnegative"
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise InvalidParameter(name, f"{context}: {name} must be finite and {requirement}")


def validate_fista_config(cfg: FISTAConfig) -> tuple[float | None, float | None]:
    """Check scalar settings and return normalized feasibility bounds."""
    from tomojax.core.devices import refuse_streaming

    refuse_streaming(cfg.devices, cfg.stream, "fista_tv")
    context = "fista config"
    if cfg.data_term not in {"absolute", "per_view_contrast"}:
        raise InvalidParameter(
            "data_term", f"{context}: data_term must be absolute or per_view_contrast"
        )
    for name in ("iterations", "patience"):
        check_count(getattr(cfg, name), name, minimum=0, context=context)
    for name in ("tv_prox_iterations", "power_iterations"):
        check_count(getattr(cfg, name), name, minimum=1, context=context)
    if cfg.views_per_batch is not None:
        check_count(cfg.views_per_batch, "views_per_batch", minimum=1, context=context)
    if cfg.tv_weight is not None:
        _weight(cfg.tv_weight, "tv_weight", context=context)
    if cfg.lipschitz is not None:
        _weight(cfg.lipschitz, "lipschitz", positive=True, context=context)
    if cfg.tolerance is not None:
        _weight(cfg.tolerance, "tolerance", context=context)

    return _fista_constraints(cfg)


def _fista_constraints(cfg: FISTAConfig) -> tuple[float | None, float | None]:
    lower = None if cfg.lower_bound is None else float(cfg.lower_bound)
    upper = None if cfg.upper_bound is None else float(cfg.upper_bound)
    if lower is not None and not math.isfinite(lower):
        raise InvalidParameter(
            "lower_bound", "fista constraints: lower_bound must be finite when provided"
        )
    if upper is not None and not math.isfinite(upper):
        raise InvalidParameter(
            "upper_bound", "fista constraints: upper_bound must be finite when provided"
        )
    if upper is not None and lower is not None and upper < lower:
        raise InvalidParameter(
            "upper_bound",
            "fista constraints: upper_bound must be greater than or equal to lower_bound",
        )
    return lower, upper


def validate_spdhg_config(cfg: SPDHGConfig) -> None:
    """Check scalar settings, including independently optional step sizes."""
    context = "spdhg config"
    if cfg.data_term not in {"absolute", "per_view_contrast"}:
        raise InvalidParameter(
            "data_term", f"{context}: data_term must be absolute or per_view_contrast"
        )
    if cfg.iterations is not None:
        check_count(cfg.iterations, "iterations", minimum=0, context=context)
    for name in ("log_every", "seed"):
        check_count(getattr(cfg, name), name, minimum=0, context=context)
    check_count(cfg.views_per_block, "views_per_block", minimum=1, context=context)
    if cfg.tv_weight is not None:
        _weight(cfg.tv_weight, "tv_weight", context=context)
    _weight(cfg.theta, "theta", context=context)
    if cfg.lower_bound is not None and not math.isfinite(float(cfg.lower_bound)):
        raise InvalidParameter(
            "lower_bound", f"{context}: lower_bound must be finite when provided"
        )
    for name in ("tau", "sigma_data", "sigma_tv"):
        value = getattr(cfg, name)
        if value is not None:
            _weight(value, name, positive=True, context=context)


@partial(jax.jit, static_argnames=("nonnegative",))
def valid_measurements(data: jax.Array, *, nonnegative: bool = False) -> jax.Array:
    """Reduce the FP32 measurement-domain check on the device holding the input."""
    values = data.astype(jnp.float32)
    finite = jnp.isfinite(values)
    return jnp.all(finite & (values >= 0) if nonnegative else finite)


@jax.jit
def _valid_device_weights(weights: jax.Array) -> jax.Array:
    nonnegative = weights >= 0
    if jnp.issubdtype(weights.dtype, jnp.floating):
        # Floating comparisons can flush negative subnormals to -0 on a device.
        # Inspect the sign/magnitude bits instead, still accepting negative zero.
        bits_dtype = jnp.dtype(f"int{weights.dtype.itemsize * 8}")
        bits = jax.lax.bitcast_convert_type(weights, bits_dtype)
        nonnegative = (bits >= 0) | (bits == np.iinfo(bits_dtype.name).min)
    return jnp.all(jnp.isfinite(weights) & nonnegative & (weights <= np.finfo(np.float32).max))


def _supported_weight_dtype(dtype: np.dtype) -> bool:
    # Extended FP4/FP6/FP8 formats have nonstandard signs/promotion and varying
    # backend conversion support. Do not silently accept them as NumPy floats.
    return (
        dtype.kind in "bui"
        or (dtype.kind == "f" and dtype.itemsize >= 2)
        or dtype == jnp.dtype(jnp.bfloat16)
    )


def validate_spdhg_weights(weights: object | None) -> None:
    """Reject invalid weights without uploading host stacks or copying device stacks."""
    if weights is None:
        return
    message = (
        "spdhg_tv: weights must be real, finite in FP32 and nonnegative; "
        "use bool, integer, standard NumPy floating or bfloat16 dtypes"
    )
    if isinstance(weights, jax.Array):
        if not _supported_weight_dtype(weights.dtype) or not bool(
            jax.device_get(_valid_device_weights(weights))
        ):
            raise ValueError(message)
        return

    array = np.asarray(weights)
    if not _supported_weight_dtype(array.dtype):
        raise ValueError(message)
    # flat slices copy at most one chunk, even for non-contiguous arrays/memmaps.
    # Check the original dtype: FP32 conversion can hide tiny negatives or overflow.
    chunk_size = 2**20
    for start in range(0, array.size, chunk_size):
        chunk = array.flat[start : start + chunk_size]
        if not np.all(np.isfinite(chunk) & (chunk >= 0) & (chunk <= np.finfo(np.float32).max)):
            raise ValueError(message)
