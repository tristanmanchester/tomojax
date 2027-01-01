"""Device arrays and cone kernels for slab sweeps: CUDA through CuPy, or JAX on NumPy.

An engine moves slab volumes and detector-row images between host and device
and applies the cone projector to a slab and a row window; the coefficients
it receives place both (see :mod:`._cone_slabs`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from functools import cache, partial
from types import ModuleType
from typing import TYPE_CHECKING, Protocol, TypedDict

import jax
import jax.numpy as jnp
import numpy as np

from tomojax.core.cone import (
    cone_backproject,
    cone_backproject_pair,
    cone_project,
    cone_project_ones,
)

if TYPE_CHECKING:
    import cupy as cp

    from tomojax.core.cuda_types import CuPyValue, SlabArray
    from tomojax.geometry import Detector, Grid

    from .types import Backend


class _Shapes(TypedDict):
    grid: Grid
    detector: Detector
    backend: Backend


class Engine[C](Protocol):
    """Device arrays and the slab kernels of one execution backend."""

    @property
    def xp(self) -> ModuleType: ...

    traffic: dict[str, int]
    grid: Grid
    detector: Detector

    def upload(self, array: np.ndarray) -> SlabArray: ...

    def download(self, array: SlabArray, out: np.ndarray) -> None: ...

    def project(
        self, volume: SlabArray, coeff: C, rows: int, *, out: SlabArray, row_start: int
    ) -> None: ...

    def transpose(
        self, images: tuple[SlabArray, ...], coeff: C, accumulate: tuple[SlabArray, ...]
    ) -> tuple[SlabArray, ...]: ...

    def project_ones(self, coeff: C, rows: int) -> SlabArray: ...

    def norm2(self, value: SlabArray) -> float: ...

    def moves(self, step: SlabArray, current: SlabArray) -> bool:
        """Whether any ``|step|`` exceeds FP32 roundoff of ``current``, without temporaries."""
        ...

    def max_ratio(self, numerator: SlabArray, denominator: SlabArray) -> float:
        """``max(numerator / denominator)`` over positive denominators, without temporaries."""
        ...


_EPS = float(np.finfo(np.float32).eps)
_TINY = float(np.finfo(np.float32).tiny)


@cache
def _squares() -> cp.ReductionKernel:
    import cupy as cp

    return cp.ReductionKernel(
        "T x", "float64 y", "(double)x * (double)x", "a + b", "y = a", "0", "tomojax_squares"
    )


@cache
def _moves() -> cp.ReductionKernel:
    import cupy as cp

    return cp.ReductionKernel(
        "float32 s, float32 c",
        "bool y",
        f"fabsf(s) > {_EPS!r}f * fmaxf(fabsf(c), {_TINY!r}f)",
        "a || b",
        "y = a",
        "false",
        "tomojax_moves",
    )


@cache
def _max_ratio() -> cp.ReductionKernel:
    import cupy as cp

    return cp.ReductionKernel(
        "float32 n, float32 d",
        "float32 y",
        "d > 0 ? n / d : 0.0f",
        "max(a, b)",
        "y = a",
        "0",
        "tomojax_max_ratio",
    )


@dataclass
class CudaEngine:
    """CuPy arrays and the CUDA cone kernels on the current device and stream."""

    grid: Grid
    detector: Detector
    traffic: dict[str, int] = field(default_factory=lambda: {"to_device": 0, "to_host": 0})

    def __post_init__(self) -> None:
        import cupy as cp

        self.xp = cp
        self._grids: dict[int, Grid] = {}
        self._detectors: dict[int, Detector] = {}
        self._uploads: deque[tuple[cp.cuda.Event, np.ndarray]] = deque()
        self._upload_bytes = 0

    def _grid(self, nz: int) -> Grid:
        if nz not in self._grids:
            self._grids[nz] = replace(self.grid, nz=nz, vol_origin=None, vol_center=None)
        return self._grids[nz]

    def _detector(self, rows: int) -> Detector:
        if rows not in self._detectors:
            self._detectors[rows] = replace(self.detector, nv=rows)
        return self._detectors[rows]

    def upload(self, array: np.ndarray) -> CuPyValue:
        """Upload with at most 256 MiB of pending payload, or one larger slab.

        Keep source storage until its copy completes. Small transfers retain
        launch-ahead; a full-volume forward cannot queue unbounded pinned
        staging behind its kernels. Source references and allocator caches
        can occupy more host memory than the pending transfer payload.
        """
        self.traffic["to_device"] += array.nbytes
        pending = self._uploads
        while pending and pending[0][0].done:
            self._upload_bytes -= pending.popleft()[1].nbytes
        while pending and self._upload_bytes + array.nbytes > (256 << 20):
            pending[0][0].synchronize()
            self._upload_bytes -= pending.popleft()[1].nbytes
        value = self.xp.asarray(array)
        event = self.xp.cuda.Event(disable_timing=True)
        self.xp.cuda.get_current_stream().record(event)
        pending.append((event, array))
        self._upload_bytes += array.nbytes
        return value

    def download(self, array: CuPyValue, out: np.ndarray) -> None:
        self.traffic["to_host"] += out.nbytes
        if out.flags.c_contiguous:
            array.get(out=out)
        else:
            out[...] = array.get()

    def project(
        self, volume: CuPyValue, coeff: CuPyValue, rows: int, *, out: CuPyValue, row_start: int
    ) -> None:
        """Add a slab's projection directly to circular rows of ``out``."""
        from tomojax.core.cone import forward_into

        forward_into(
            out,
            coeff,
            volume,
            grid=self._grid(volume.shape[0]),
            det=self._detector(rows),
            ring_start=row_start,
        )

    def transpose(
        self, images: tuple[CuPyValue, ...], coeff: CuPyValue, accumulate: tuple[CuPyValue, ...]
    ) -> tuple[CuPyValue, ...]:
        from tomojax.core.cone import adjoint_into, adjoint_pair_into

        grid = self._grid(accumulate[0].shape[0])
        detector = self._detector(images[0].shape[1])
        if len(images) == 1:
            adjoint_into(accumulate[0], coeff, images[0], accumulate[0], grid=grid, det=detector)
        else:
            adjoint_pair_into(
                (accumulate[0], accumulate[1]),
                coeff,
                images[0],
                images[1],
                accumulate[0],
                accumulate[1],
                grid=grid,
                det=detector,
            )
        return accumulate

    def project_ones(self, coeff: CuPyValue, rows: int) -> CuPyValue:
        from tomojax.core.cone import box_forward_into

        out = self.xp.empty((coeff.shape[0], rows, self.detector.nu), self.xp.float32)
        box_forward_into(out, coeff, grid=self.grid, det=self._detector(rows))
        return out

    def norm2(self, value: CuPyValue) -> float:
        """The FP64 sum of squares, without a squared temporary."""
        return float(_squares()(value))

    def moves(self, step: CuPyValue, current: CuPyValue) -> bool:
        """Whether any ``|step|`` exceeds FP32 roundoff of ``current``, in one fused pass."""
        return bool(_moves()(step, current))

    def max_ratio(self, numerator: CuPyValue, denominator: CuPyValue) -> float:
        """``max(numerator / denominator)`` over positive denominators, in one fused pass."""
        return float(_max_ratio()(numerator, denominator))


@partial(jax.jit, static_argnames=("grid", "detector", "backend"))
def _project(
    volume: jax.Array | np.ndarray,
    coeff: jax.Array | np.ndarray,
    *,
    grid: Grid,
    detector: Detector,
    backend: Backend,
) -> jax.Array:
    return cone_project(jnp.asarray(volume), jnp.asarray(coeff), grid, detector, backend=backend)


@partial(jax.jit, static_argnames=("grid", "detector", "backend"))
def _project_ones(
    coeff: jax.Array | np.ndarray, *, grid: Grid, detector: Detector, backend: Backend
) -> jax.Array:
    return cone_project_ones(jnp.asarray(coeff), grid, detector, backend=backend)


@partial(jax.jit, static_argnames=("grid", "detector", "backend"))
def _transpose(
    images: jax.Array | np.ndarray,
    coeff: jax.Array | np.ndarray,
    accumulate: jax.Array | np.ndarray | None,
    *,
    grid: Grid,
    detector: Detector,
    backend: Backend,
) -> jax.Array:
    return cone_backproject(
        jnp.asarray(images),
        jnp.asarray(coeff),
        grid,
        detector,
        backend=backend,
        accumulate=None if accumulate is None else jnp.asarray(accumulate),
    )


@partial(jax.jit, static_argnames=("grid", "detector", "backend"))
def _transpose_pair(
    images: tuple[jax.Array | np.ndarray, jax.Array | np.ndarray],
    coeff: jax.Array | np.ndarray,
    accumulate: tuple[jax.Array | np.ndarray, jax.Array | np.ndarray],
    *,
    grid: Grid,
    detector: Detector,
    backend: Backend,
) -> tuple[jax.Array, jax.Array]:
    return cone_backproject_pair(
        (jnp.asarray(images[0]), jnp.asarray(images[1])),
        jnp.asarray(coeff),
        grid,
        detector,
        backend=backend,
        accumulate=(jnp.asarray(accumulate[0]), jnp.asarray(accumulate[1])),
    )


@dataclass
class JaxEngine:
    """NumPy arrays with the JAX cone projector, for hosts without the CUDA kernels."""

    grid: Grid
    detector: Detector
    backend: Backend
    traffic: dict[str, int] = field(default_factory=lambda: {"to_device": 0, "to_host": 0})

    def __post_init__(self) -> None:
        self.xp = np

    def _shapes(self, nz: int, rows: int) -> _Shapes:
        grid = replace(self.grid, nz=nz, vol_origin=None, vol_center=None)
        return {"grid": grid, "detector": replace(self.detector, nv=rows), "backend": self.backend}

    def upload(self, array: np.ndarray) -> np.ndarray:
        self.traffic["to_device"] += array.nbytes
        return np.array(array, np.float32)

    def download(self, array: np.ndarray, out: np.ndarray) -> None:
        self.traffic["to_host"] += out.nbytes
        out[...] = array

    def project(
        self, volume: np.ndarray, coeff: np.ndarray, rows: int, *, out: np.ndarray, row_start: int
    ) -> None:
        """Add a slab's projection to circular rows of the NumPy destination."""
        shapes = self._shapes(volume.shape[0], rows)
        values = np.array(_project(volume, coeff, **shapes))
        first = row_start % out.shape[1]
        length = min(rows, out.shape[1] - first)
        out[:, first : first + length] += values[:, :length]
        if length < rows:
            out[:, : rows - length] += values[:, length:]

    def transpose(
        self, images: tuple[np.ndarray, ...], coeff: np.ndarray, accumulate: tuple[np.ndarray, ...]
    ) -> tuple[np.ndarray, ...]:
        shapes = self._shapes(accumulate[0].shape[0], images[0].shape[1])
        if len(images) == 1:
            results = (_transpose(images[0], coeff, accumulate[0], **shapes),)
        else:
            first, second = images
            first_out, second_out = accumulate
            results = _transpose_pair((first, second), coeff, (first_out, second_out), **shapes)
        for target, value in zip(accumulate, results, strict=True):
            target[...] = np.asarray(value)
        return accumulate

    def project_ones(self, coeff: np.ndarray, rows: int) -> np.ndarray:
        shapes = self._shapes(self.grid.nz, rows)
        shapes["grid"] = replace(self.grid, vol_origin=None, vol_center=None)
        return np.array(_project_ones(coeff, **shapes))

    def norm2(self, value: np.ndarray) -> float:
        """The FP64 sum of squares."""
        return float(np.sum(np.square(value, dtype=np.float64)))

    def moves(self, step: np.ndarray, current: np.ndarray) -> bool:
        """Whether any ``|step|`` exceeds FP32 roundoff of ``current``."""
        bound = np.maximum(np.abs(current), _TINY) * np.float32(_EPS)
        return bool(np.any(np.abs(step) > bound))

    def max_ratio(self, numerator: np.ndarray, denominator: np.ndarray) -> float:
        """``max(numerator / denominator)`` over positive denominators."""
        positive = denominator > 0
        return float(np.max(numerator[positive] / denominator[positive], initial=0.0))


def engine_for(grid: Grid, detector: Detector, backend: Backend) -> CudaEngine | JaxEngine:
    """The CUDA engine for the CUDA backend, otherwise the JAX projector on NumPy arrays."""
    if backend == "cuda":
        return CudaEngine(grid, detector)
    return JaxEngine(grid, detector, backend)
