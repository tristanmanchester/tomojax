"""Array-only detector operations, shared by scans and correction execution."""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

import numpy as np

if TYPE_CHECKING:
    import jax


def check_binning(factor: int, rows: int, cols: int) -> None:
    """Require at least one complete native detector block."""
    from tomojax.errors import InvalidParameter

    if isinstance(factor, bool) or not isinstance(factor, int | np.integer) or factor < 1:
        raise InvalidParameter(
            "binning", f"binning needs a whole factor of at least 1, not {factor!r}"
        )
    if factor > min(rows, cols):
        raise InvalidParameter("binning", f"binning {factor} leaves no complete detector block")


@overload
def mean_detector_pixels(data: np.ndarray, factor: int) -> np.ndarray: ...


@overload
def mean_detector_pixels(data: jax.Array, factor: int) -> jax.Array: ...


def mean_detector_pixels(data: np.ndarray | jax.Array, factor: int) -> np.ndarray | jax.Array:
    """Average full detector blocks in FP32, dropping incomplete edge blocks.

    ``data`` is ``(views, rows, columns)`` and ``factor`` is positive. The
    array's backend is retained; physical detector geometry belongs to the
    caller. Cast before averaging, as when storing corrected FP32 pixels.
    """
    values = data.astype(np.float32, copy=False)
    views, nv, nu = values.shape
    rows, cols = nv // factor, nu // factor
    if isinstance(values, np.ndarray) and 1 < factor < 8 and values.strides[-1] == values.itemsize:
        # NumPy reduces contiguous columns first, then rows; inner reductions
        # shorter than eight are sequential. Vectorize across output pixels,
        # preserving that FP32 order even for view-strided ASTRA imports.
        # Larger or column-strided blocks can use a different reduction order.
        pixels = values[:, : rows * factor, : cols * factor]
        if factor == 2:
            result = pixels[:, ::2, ::2] + pixels[:, ::2, 1::2]
            result += pixels[:, 1::2, ::2] + pixels[:, 1::2, 1::2]
        else:

            def sum_columns(row: int) -> np.ndarray:
                total = pixels[:, row::factor, ::factor].copy()
                for col in range(1, factor):
                    total += pixels[:, row::factor, col::factor]
                return total

            result = sum_columns(0)
            for row in range(1, factor):
                result += sum_columns(row)
        result /= factor * factor
        return result
    blocks = values[:, : rows * factor, : cols * factor].reshape(views, rows, factor, cols, factor)
    return blocks.mean(axis=(2, 4))
