"""Filtering of the measured columns and the two exterior profiles shared across views."""

from __future__ import annotations

from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from ._continuation import Continuation

if TYPE_CHECKING:
    from tomojax.core.cuda_types import CallbackBuffer, CallbackContext


def filter_rows(rows: jax.Array, kernel: jax.Array, nu: int, pad_lo: int, pad_hi: int) -> jax.Array:
    """Ramp-filter continued rows, keeping ``pad_lo``/``pad_hi`` columns beyond the detector.

    Filtered rows extend past the data; an offset detector's backprojection
    needs that tail on its short side. On CUDA one kernel pads, transforms,
    filters and windows the rows (see ``_ramp_filter.cu``).
    """
    n_fft = 2 * (int(kernel.shape[0]) - 1)
    first, count = (rows.shape[-1] - nu) // 2 - pad_lo, pad_lo + nu + pad_hi

    def transform(rows: jax.Array, kernel: jax.Array) -> jax.Array:
        out = jnp.fft.irfft(jnp.fft.rfft(rows, n=n_fft, axis=-1) * kernel, n=n_fft, axis=-1)
        return output_columns(out, first, count)

    def on_jax(rows: jax.Array, kernel: jax.Array) -> jax.Array:
        # Batches of rows bound the transforms' scratch, about 16 bytes a point.
        flat = rows.reshape(-1, rows.shape[-1])
        total, capacity = flat.shape[0], max(1, _WORKSPACE_BYTES // (16 * n_fft))
        if capacity >= total:
            return transform(rows, kernel)
        size = 1 << (capacity.bit_length() - 1)
        batches = -(-total // size)
        padded = jnp.pad(flat, ((0, batches * size - total), (0, 0)))
        blocks = jax.lax.map(partial(transform, kernel=kernel), padded.reshape(batches, size, -1))
        return blocks.reshape(-1, count)[:total].reshape(*rows.shape[:-1], count)

    if n_fft > _FUSED_MAX or rows.size == 0 or jnp.iscomplexobj(kernel):
        return on_jax(rows, kernel)
    fused = partial(_fused, n_fft=n_fft, first=first, count=count)
    return jax.lax.platform_dependent(rows, kernel, cuda=fused, default=on_jax)


# The longest transform the fused kernel holds: 1024 threads of 8 points. Longer ones
# would need more registers a thread than a V100 gives 1024 threads, and spill.
_FUSED_MAX = 8192
_WORKSPACE_BYTES = 128 * 1024**2


@cache
def _ramp_source(n_fft: int, pairs: int) -> str:
    defines = "".join(
        f"#define {name} {value}\n"
        for name, value in (
            ("L", n_fft),
            ("LOG2L", n_fft.bit_length() - 1),
            ("PY", pairs),
        )
    )
    return defines + Path(__file__).with_name("_ramp_filter.cu").read_text(encoding="utf-8")


def _fused(rows: jax.Array, kernel: jax.Array, *, n_fft: int, first: int, count: int) -> jax.Array:
    from jax.experimental.buffer_callback import buffer_callback

    from tomojax.core.cuda import launch_kernel

    assert n_fft & (n_fft - 1) == 0, "the fused filter takes power-of-two transforms"
    flat = rows.astype(jnp.float32).reshape(-1, rows.shape[-1])
    total, n = flat.shape
    # Eight points a thread; blocks of at least 256 threads, short transforms sharing one.
    threads = n_fft // 8
    pairs = max(1, 256 // threads)
    source = _ramp_source(n_fft, pairs)
    blocks = -(-total // (2 * pairs))

    def launch(
        ctx: CallbackContext,
        out: CallbackBuffer,
        rows: CallbackBuffer,
        kernel: CallbackBuffer,
        twiddles: CallbackBuffer,
    ) -> None:
        launch_kernel(
            source,
            "ramp_rows",
            stream=ctx.stream,
            grid=(blocks,),
            block=(threads, pairs),
            arguments=(rows, kernel, twiddles, out, *map(np.int32, (total, n, first, count))),
            shared=8 * pairs * (n_fft + n_fft // 16),
        )

    call = buffer_callback(
        launch,
        jax.ShapeDtypeStruct((total, count), jnp.float32),
        vmap_method="sequential",
        command_buffer_compatible=True,
    )
    # The kernel scales by 1 / n_fft exactly: n_fft is a power of two.
    spectrum = kernel.astype(jnp.float32) / n_fft
    # exp(-2 pi i m / n_fft) for every m, as float32 pairs.
    angle = -2 * np.pi * np.arange(n_fft) / n_fft
    twiddles = np.stack((np.cos(angle), np.sin(angle)), axis=-1).astype(np.float32)
    out = call(flat, spectrum, jnp.asarray(twiddles))
    return out.reshape(*rows.shape[:-1], count)


def output_columns(out: jax.Array, first: int, count: int) -> jax.Array:
    """Read a contiguous column interval of the circular transform, crossing zero if needed."""
    if first >= 0:
        return out[..., first : first + count]
    return jnp.concatenate([out[..., first:], out[..., : first + count]], axis=-1)


@partial(jax.jit, static_argnames=("distance", "pad_lo", "pad_hi"))
def filtered_profiles(
    radius: jax.Array,
    cosine: jax.Array | None,
    spectrum: jax.Array,
    distance: tuple[float, ...],
    pad_lo: int,
    pad_hi: int,
) -> jax.Array:
    """Filter the two unit-amplitude exterior profiles when every view shares its cosine image."""
    nu = len(distance) // 3
    fits = Continuation(np.asarray(distance), nu, nu)
    unit = jnp.ones_like(radius)
    low, high = fits.tails(partial(jnp.asarray, dtype=radius.dtype), unit, unit, radius)
    zeros = jnp.zeros_like(low)
    pair = jnp.stack(
        (
            jnp.concatenate((low, zeros, zeros), axis=-1),
            jnp.concatenate((zeros, zeros, high), axis=-1),
        )
    )
    if cosine is not None:
        pair *= cosine
    return filter_rows(pair, spectrum, nu, pad_lo, pad_hi)
