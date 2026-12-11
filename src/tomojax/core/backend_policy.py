"""Backend selection and provenance helpers."""

from __future__ import annotations

from typing import Literal

type ProjectorBackend = Literal["jax", "cuda"]


def cuda_backend(platform: str | None = None) -> bool:
    """Whether the selected JAX device belongs to an NVIDIA CUDA backend.

    Without an explicit platform, respect ``jax.default_device`` before the
    process-wide preference. Pass ``jax.default_backend()`` for capability
    checks that must not depend on a temporary device-selection context.
    """
    import jax
    from jax.extend.backend import get_backend

    if platform is None:
        device = jax.config.jax_default_device
        if device is None:
            platform = jax.default_backend()
        else:
            platform = device if isinstance(device, str) else device.platform
    return platform == "gpu" and "cuda" in get_backend(platform).platform_version.lower()


def cupy_available_bytes() -> int:
    """Driver room plus freed blocks reusable by the current CuPy allocator."""
    import cupy as cp

    free, _ = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool()
    return int(free + (pool.free_bytes() if cp.cuda.get_allocator() == pool.malloc else 0))
