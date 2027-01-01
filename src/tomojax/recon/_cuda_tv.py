"""Stream-owned CUDA storage for the finite-iteration TV/Huber-TV proximal.

A primal update depends on input within coordinate radius one per dual step.
Overlapping slabs therefore need only ``iterations`` input halo samples. A saved
original-input overlap makes output aliasing safe without a second full volume.
"""

from __future__ import annotations

from functools import cache, partial
import math
from typing import TYPE_CHECKING, NotRequired, TypedDict

import jax
from jax.experimental.buffer_callback import buffer_callback
import jax.numpy as jnp
import numpy as np

from tomojax.core.cone import xla_stream

if TYPE_CHECKING:
    from collections.abc import Callable

    import cupy as cp

    from tomojax.core.cuda_types import CallbackBuffer, CallbackContext, CuPyValue

    from ._cone_slabs import HostVolume

_SOURCE = r"""
__device__ __forceinline__ float clipped(float x, float lo, float hi) {
    return fminf(fmaxf(x,lo),hi);
}
extern "C" __global__ void primal(
    const float* x, const float* px, const float* py, const float* pz,
    float* u, int nx, int ny, int nz, float lo, float hi
#if SUPPORT
    , const bool* support, long sx, long sy, long sz, int ox, int oy, int oz
#endif
)
{
    INDEX t=(INDEX)blockIdx.x*blockDim.x+threadIdx.x;
    INDEX n=(INDEX)nx*ny*nz;
    if(t>=n)return;
    int ix=t%nx, iy=(t/nx)%ny, iz=t/((INDEX)ny*nx);
    float dx=0.f, dy=0.f, dz=0.f;
    if(nx>1) dx=ix==0?px[t]:(ix==nx-1?-px[t-1]:px[t]-px[t-1]);
    if(ny>1) dy=iy==0?py[t]:(iy==ny-1?-py[t-nx]:py[t]-py[t-nx]);
    if(nz>1) dz=iz==0?pz[t]:(iz==nz-1?-pz[t-(INDEX)ny*nx]:pz[t]-pz[t-(INDEX)ny*nx]);
    u[t]=clipped(x[t]+((CX*dx+CY*dy)+CZ*dz),lo,hi);
#if SUPPORT
    if(!support[(ix+ox)*sx+(iy+oy)*sy+(iz+oz)*sz])u[t]=0.f;
#endif
}
extern "C" __global__ void dual(
    const float* u, float* px, float* py, float* pz,
    int nx, int ny, int nz, float tau, const float* lam
#if HUBER
    , const float* delta
#endif
)
{
    INDEX t=(INDEX)blockIdx.x*blockDim.x+threadIdx.x;
    INDEX n=(INDEX)nx*ny*nz;
    if(t>=n)return;
    int ix=t%nx, iy=(t/nx)%ny, iz=t/((INDEX)ny*nx);
    float v=u[t];
    float gx=ix+1<nx?u[t+1]-v:0.f;
    float gy=iy+1<ny?u[t+nx]-v:0.f;
    float gz=iz+1<nz?u[t+(INDEX)ny*nx]-v:0.f;
    float x=px[t]+tau*(CX*gx), y=py[t]+tau*(CY*gy), z=pz[t]+tau*(CZ*gz);
    float radius=fmaxf(lam[0],0.f);
#if HUBER
    float shrink=radius>0.f?radius/(radius+tau*delta[0]):0.f;
    x*=shrink;y*=shrink;z*=shrink;
#endif
    float scale=fmaxf(fmaxf(fmaxf(fabsf(x),fabsf(y)),fabsf(z)),radius);
    if(scale==0.f)scale=1.f;
    float qx=x/scale, qy=y/scale, qz=z/scale;
    float norm=sqrtf((qx*qx+qy*qy)+qz*qz);
    if(norm==0.f)norm=1.f;
    if(norm<=radius/scale){px[t]=x;py[t]=y;pz[t]=z;}
    else {float length=radius/norm;px[t]=qx*length;py[t]=qy*length;pz[t]=qz*length;}
}
"""


@cache
def _kernels(
    *,
    narrow: bool,
    device: int,
    gradient_scale_xyz: tuple[float, float, float],
    huber: bool = False,
    support: bool = False,
) -> tuple[cp.RawKernel, cp.RawKernel]:
    import cupy as cp

    with cp.cuda.Device(device):
        constants = "\n".join(
            f"#define C{axis} ({float(value)!r}f)"
            for axis, value in zip("XYZ", gradient_scale_xyz, strict=True)
        )
        module = cp.RawModule(
            code=f"#define HUBER {int(huber)}\n#define SUPPORT {int(support)}\n"
            + constants
            + "\n"
            + _SOURCE.replace("INDEX", "int" if narrow else "long")
        )
        return module.get_function("primal"), module.get_function("dual")


def _plan(shape: tuple[int, ...], iterations: int) -> tuple[int, int, int]:
    axis = max(range(3), key=shape.__getitem__)
    size, plane = shape[axis], math.prod(shape) // shape[axis]
    # Target bounded scratch, but do not pay more than 50% extra halo work.
    budget = max(
        min(64 << 20, 4 * math.prod(shape)),
        4 * plane * (5 * min(size, 6 * iterations) + min(size, iterations)),
    )
    width = min(size, max(2 * iterations + 1, (budget // (4 * plane) - iterations) // 5))
    core = max(1, width - 2 * iterations) if width < size else size
    return axis, core, min(size, core + 2 * iterations)


def workspace_bytes(shape: tuple[int, ...], iterations: int) -> int:
    """External float32 arena allocated by the full-volume or tiled CUDA path."""
    axis, core, width = _plan(shape, iterations)
    volume = math.prod(shape)
    if core == shape[axis]:
        return 4 * 4 * volume
    plane = volume // shape[axis]
    return 4 * plane * (5 * width + min(iterations, shape[axis]))


def _window(array: CuPyValue, axis: int, start: int, stop: int) -> CuPyValue:
    selected = [slice(None)] * 3
    selected[axis] = slice(start, stop)
    return array[tuple(selected)]


class _KernelOptions(TypedDict):
    kernels: tuple[cp.RawKernel, cp.RawKernel]
    iterations: int
    tau: np.float32
    lower: np.float32
    upper: np.float32
    huber_delta: NotRequired[CuPyValue | None]
    support: NotRequired[CuPyValue | None]


def _iterate(
    x: CuPyValue,
    duals: tuple[CuPyValue, ...],
    primal: CuPyValue,
    out: CuPyValue,
    lam: CuPyValue,
    *,
    kernels: tuple[cp.RawKernel, cp.RawKernel],
    iterations: int,
    tau: np.float32,
    lower: np.float32,
    upper: np.float32,
    huber_delta: CuPyValue | None = None,
    support: CuPyValue | None = None,
    support_offset: tuple[int, ...] = (0, 0, 0),
) -> None:
    primal_kernel, dual_kernel = kernels
    dims = tuple(np.int32(size) for size in reversed(x.shape))
    blocks = (-(-x.size // 256),)
    dual_args = (tau, lam) if huber_delta is None else (tau, lam, huber_delta)
    primal_args = (lower, upper)
    if support is not None:
        # Keep the original broadcast shape: no full-volume or per-tile mask copy.
        shape = (1,) * (3 - support.ndim) + support.shape
        strides = (0,) * (3 - support.ndim) + support.strides
        strides = tuple(
            np.int64(0 if n == 1 else s // support.itemsize)
            for n, s in zip(shape, strides, strict=True)
        )
        primal_args += (
            support,
            *reversed(strides),
            *(np.int32(i) for i in reversed(support_offset)),
        )
    for _ in range(iterations):
        primal_kernel(blocks, (256,), (x, *duals, primal, *dims, *primal_args))
        dual_kernel(blocks, (256,), (primal, *duals, *dims, *dual_args))
    primal_kernel(blocks, (256,), (x, *duals, out, *dims, *primal_args))


def _tiles(
    source: CuPyValue,
    target: CuPyValue,
    lam: CuPyValue,
    *,
    axis: int,
    core: int,
    width: int,
    kernels: tuple[cp.RawKernel, cp.RawKernel],
    iterations: int,
    tau: np.float32,
    lower: np.float32,
    upper: np.float32,
    huber_delta: CuPyValue | None = None,
    support: CuPyValue | None = None,
) -> None:
    import cupy as cp

    shape, halo = source.shape, iterations
    plane = math.prod(shape) // shape[axis]
    arena = cp.empty((5, width * plane), cp.float32)
    saved = cp.empty((min(halo, shape[axis]) * plane,), cp.float32)
    alias = source.data.ptr == target.data.ptr
    saved_count = 0
    for first in range(0, shape[axis], core):
        last = min(shape[axis], first + core)
        start, stop = max(0, first - halo), min(shape[axis], last + halo)
        local = list(shape)
        local[axis] = stop - start
        count = math.prod(local)
        tile = arena[0, :count].reshape(local)
        tile[...] = _window(source, axis, start, stop)
        if alias and saved_count:
            left = _window(tile, axis, 0, saved_count)
            left[...] = saved[: left.size].reshape(left.shape)
        if alias:
            keep = _window(tile, axis, max(0, last - halo) - start, last - start)
            saved[: keep.size].reshape(keep.shape)[...] = keep
            saved_count = keep.shape[axis]
        duals = tuple(arena[i, :count] for i in (1, 2, 3))
        for dual in duals:
            dual.fill(0)
        primal = arena[4, :count]
        _iterate(
            tile,
            duals,
            primal,
            primal,
            lam,
            kernels=kernels,
            iterations=iterations,
            tau=tau,
            lower=lower,
            upper=upper,
            huber_delta=huber_delta,
            support=support,
            support_offset=tuple(start if d == axis else 0 for d in range(3)),
        )
        _window(target, axis, first, last)[...] = _window(
            primal.reshape(local), axis, first - start, last - start
        )


def _launch(
    context: CallbackContext,
    out: CallbackBuffer,
    x: CallbackBuffer,
    lam: CallbackBuffer,
    huber_delta: CallbackBuffer | None = None,
    support: CallbackBuffer | None = None,
    *,
    iterations: int,
    tau: float,
    lower: float,
    upper: float,
    gradient_scale_xyz: tuple[float, float, float],
) -> None:
    import cupy as cp

    with xla_stream(context, out):
        source, target, radius = cp.asarray(x), cp.asarray(out), cp.asarray(lam)
        axis, core, width = _plan(source.shape, iterations)
        count = width * math.prod(source.shape) // source.shape[axis]
        options: _KernelOptions = {
            "kernels": _kernels(
                narrow=count < 2**31,
                device=cp.cuda.Device().id,
                gradient_scale_xyz=gradient_scale_xyz,
                huber=huber_delta is not None,
                support=support is not None,
            ),
            "iterations": iterations,
            "tau": np.float32(tau),
            "lower": np.float32(lower),
            "upper": np.float32(upper),
            "huber_delta": None if huber_delta is None else cp.asarray(huber_delta),
            "support": None if support is None else cp.asarray(support),
        }
        if core == source.shape[axis]:
            # No overlap exists: preserve x until the final point-local primal write.
            arena = cp.zeros((4, source.size), cp.float32)
            _iterate(source, tuple(arena[i] for i in range(3)), arena[3], target, radius, **options)
        else:
            _tiles(source, target, radius, axis=axis, core=core, width=width, **options)


def proximal(
    x: jax.Array,
    lam: jax.Array,
    huber_delta: jax.Array | None = None,
    support: jax.Array | None = None,
    *,
    iterations: int,
    tau: float,
    lower: float,
    upper: float,
    gradient_scale_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> jax.Array:
    """Apply the finite-iteration TV update, borrowing or owning ``x`` as XLA permits."""
    call = buffer_callback(
        partial(
            _launch,
            iterations=iterations,
            tau=tau,
            lower=lower,
            upper=upper,
            gradient_scale_xyz=gradient_scale_xyz,
        ),
        jax.ShapeDtypeStruct(x.shape, x.dtype),
        input_output_aliases={0: 0},
        vmap_method="sequential",
    )
    return jax.lax.cond(
        lam > 0,
        lambda _: call(x, lam, huber_delta, support),
        lambda _: jnp.clip(x, lower, upper)
        if support is None
        else jnp.where(support, jnp.clip(x, lower, upper), 0),
        None,
    )


def proximal_host(
    source: HostVolume,
    sink: Callable[[int, int, CuPyValue], None],
    lam: float,
    *,
    iterations: int,
    tau: float,
    lower: float,
    upper: float,
    gradient_scale_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> None:
    """Apply the same finite-step proximal to host volumes, one haloed z slab at a time.

    ``source`` is a HostVolume; ``sink(first, stop, values)`` consumes each
    nonoverlapping output slab without overwriting source. The global finite-grid
    ``tau`` is retained: recomputing it for each tile would change the solver.
    No full-sized dual fields or device input/output volumes are allocated.
    """
    import cupy as cp

    shape = source.array.shape
    plane = math.prod(shape[1:])
    free = cp.cuda.runtime.memGetInfo()[0] + cp.get_default_memory_pool().free_bytes()
    halo = iterations if lam > 0 else 0
    width = min(shape[0], max(2 * halo + 1, int(0.45 * free) // (5 * 4 * plane)))
    core = width - 2 * halo if width < shape[0] else shape[0]
    radius = cp.asarray(lam, cp.float32)
    options: _KernelOptions = {
        "kernels": _kernels(
            narrow=width * plane < 2**31,
            device=cp.cuda.Device().id,
            gradient_scale_xyz=gradient_scale_xyz,
        ),
        "iterations": iterations,
        "tau": np.float32(tau),
        "lower": np.float32(lower),
        "upper": np.float32(upper),
    }
    for first in range(0, shape[0], core):
        last = min(shape[0], first + core)
        start, stop = max(0, first - halo), min(shape[0], last + halo)
        tile = source.view(start, stop)
        if lam > 0 and iterations > 0:
            arena = cp.zeros((4, tile.size), cp.float32)
            _iterate(tile, tuple(arena[i] for i in range(3)), arena[3], arena[3], radius, **options)
            result = arena[3].reshape(tile.shape)
            del arena
        else:
            result = cp.clip(tile, lower, upper)
        sink(first, last, result[first - start : last - start])
        del tile, result
