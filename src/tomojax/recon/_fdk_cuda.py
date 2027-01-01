"""The CUDA FDK backend: texture-filtered half-float views, voxel by voxel.

``buffer_callback`` launches it on XLA's stream of the GPU holding the buffers,
so each of several GPUs runs its own launches (see :func:`xla_stream`). Its
batches of views may also be filtered first, by a cuBLAS matrix product.
"""

from __future__ import annotations

from functools import cache, partial
from threading import Lock
from typing import TYPE_CHECKING

import jax
from jax.experimental.buffer_callback import buffer_callback
import jax.numpy as jnp
import numpy as np

from tomojax.core.cone import xla_stream

if TYPE_CHECKING:
    import cupy as cp
    from cupy.cuda.texture import CUDAarray, TextureObject

    from tomojax.core.cuda_types import CallbackBuffer, CallbackContext, CuPyValue
    from tomojax.core.geometry.base import Detector, Grid

_RUN = 8
_TILE = (8, 2)


_SOURCE = r"""
#include <cuda_fp16.h>
#define NC 25
#define RUN 8
#define TX 8
#define TY 2
#define HALF_PEAK 32768.f

// The largest |x| of n values, into *peak (zeroed beforehand): nonnegative floats
// order as their bits do.
extern "C" __global__ void abs_peak(const float* __restrict__ x, long long n, float* peak)
{
    float m = 0.f;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x)
        m = fmaxf(m, fabsf(x[i]));
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) atomicMax((int*)peak, __float_as_int(m));
}

// Filtered images as half floats, scaled so the peak is HALF_PEAK (half floats
// reach 65504).
extern "C" __global__ void to_half(
    const float* __restrict__ src, const float* __restrict__ peak, __half* __restrict__ dst,
    long long total)
{
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= total) return;
    float gain = *peak > 0.f ? HALF_PEAK / *peak : 1.f;
    dst[i] = __float2half_rn(src[i] * gain);
}

// Quantize in physical detector coordinates, as ASTRA's FDK weights do, then
// move to the texel centre. Texture hardware rounds exact half bins toward
// increasing coordinates.
__device__ __forceinline__ float texture_row(float v)
{
    return floorf(v * 256.f + 0.5f) * (1.f / 256.f) + 0.5f;
}

// Filtered images (view, u, v), from to_half, are the layers of one block-linear
// texture: the texture unit interpolates bilinearly (weights to 1/256, as ASTRA's
// FDK) and returns zero beyond the detector; detector row v is texture column v.
// A warp covers 32 consecutive z voxels of one (x, y) column and each lane steps
// through RUN of them 32 apart, so a warp's samples run down an image column. A
// block holds a TX x TY tile of columns, which share the texture cache.
extern "C" __global__ void fdk_backproject(
    const float* __restrict__ coeff, cudaTextureObject_t images,
    const float* __restrict__ peak, float* __restrict__ vol, int nviews, int nx, int ny,
    int nz, float scale2)
{
    __shared__ float cf[32 * NC];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int groups = (nz + 32 * RUN - 1) / (32 * RUN), tiles_x = (nx + TX - 1) / TX;
    int tile = blockIdx.x / groups, group = blockIdx.x % groups;
    int ix = (tile % tiles_x) * TX + wid / TY, iy = (tile / tiles_x) * TY + wid % TY;
    bool valid = ix < nx && iy < ny;
    if (!valid) ix = iy = 0;
    int iz0 = 32 * RUN * group + lane;
    // Steps j holding any of the warp's voxels (fewer for thin slabs); warp-uniform.
    int runs = min(RUN, (nz - 32 * RUN * group + 31) / 32);
    float acc[RUN];
    #pragma unroll
    for (int j = 0; j < RUN; ++j) acc[j] = 0.f;
    for (int first = 0; first < nviews; first += 32) {
        __syncthreads();
        for (int i = threadIdx.x; i < 32 * NC; i += blockDim.x)
            cf[i] = first * NC + i < nviews * NC ? coeff[(long)first * NC + i] : 0.f;
        __syncthreads();
        if (!valid) continue;
        int count = min(32, nviews - first);
        for (int w = 0; w < count; ++w) {
            const float* c = cf + w * NC;
            int layer = first + w;
            float d0 = (float)ix - c[0], d1 = (float)iy - c[1];
            if (c[15] == 0.f && c[19] == 0.f) {
                // Detector normal and u axis have no z part (turntable views): the
                // depth factor and column are fixed along the column, v is linear in z.
                float lam = c[16] / (c[13] * d0 + c[14] * d1);
                float u = c[23] + lam * (c[17] * d0 + c[18] * d1) + 0.5f;
                float gg = lam * lam;
                float vbase = c[24] + lam * (c[20] * d0 + c[21] * d1 + c[22] * ((float)iz0 - c[2]));
                float vstep = 32.f * lam * c[22];
                #pragma unroll
                for (int j = 0; j < RUN; ++j) {
                    if (j >= runs) break;
                    acc[j] += tex2DLayered<float>(
                        images, texture_row(vbase + (float)j * vstep), u, layer) * gg;
                }
                continue;
            }
            // Other views: the x and y parts are fixed along the column; a fast
            // reciprocal (2 ulp) is ample for a filtered backprojection.
            float n01 = c[13] * d0 + c[14] * d1, u01 = c[17] * d0 + c[18] * d1;
            float v01 = c[20] * d0 + c[21] * d1;
            #pragma unroll
            for (int j = 0; j < RUN; ++j) {
                if (j >= runs) break;
                float d2 = (float)(iz0 + 32 * j) - c[2];
                float lam = __fdividef(c[16], n01 + c[15] * d2);
                float u = c[23] + lam * (u01 + c[19] * d2);
                float v = c[24] + lam * (v01 + c[22] * d2);
                float sample = tex2DLayered<float>(images, texture_row(v), u + 0.5f, layer);
                acc[j] += sample * (lam * lam);
            }
        }
    }
    // Coefficients are dead: reuse their buffer to exchange z-contiguous
    // texture accumulators for x-contiguous output. Padding avoids bank aliasing.
    // TX * TY * 33 floats fit within the coefficient buffer. Every thread,
    // including invalid boundary columns, participates in this exchange.
    if (*peak > 0.f) scale2 *= *peak / HALF_PEAK;
    int ox = (tile % tiles_x) * TX + threadIdx.x % TX;
    int oy = (tile / tiles_x) * TY + (threadIdx.x / TX) % TY;
    int oz = 32 * RUN * group + threadIdx.x / (TX * TY);
    int read_warp = (threadIdx.x % TX) * TY + (threadIdx.x / TX) % TY;
    int read_lane = threadIdx.x / (TX * TY);
    for (int j = 0; j < runs; ++j) {
        __syncthreads();
        cf[wid * 33 + lane] = acc[j];
        __syncthreads();
        int z = oz + 32 * j;
        if (ox < nx && oy < ny && z < nz) {
            long index = ((long)z * ny + oy) * nx + ox;
            vol[index] += cf[read_warp * 33 + read_lane] * scale2;
        }
    }
}
"""


@cache
def _module() -> cp.RawModule:
    import cupy as cp

    return cp.RawModule(code=_SOURCE)


# Keep resources until their stream event completes, then free them on that
# GPU's next launch. A stream host callback must not own the last reference:
# CUDA resource destructors are forbidden on the callback thread.
_RETIRED: dict[int, list[tuple[cp.cuda.Event, TextureObject, CUDAarray, CuPyValue]]] = {}
_RETIRED_LOCK = Lock()
_ARRAY_LAYERED = 1  # cudaArrayLayered


def _layers(half: cp.ndarray, stream: cp.cuda.Stream) -> tuple[TextureObject, CUDAarray]:
    """A bilinear, zero-bordered layered texture over ``(view, u, v)`` half images.

    A CUDA array is block linear: the texture cache holds 2D neighbourhoods,
    where pitched rows hold only runs along v. Returns the texture and its array.
    """
    import cupy as cp

    runtime, texture = cp.cuda.runtime, cp.cuda.texture
    channel = texture.ChannelFormatDescriptor(16, 0, 0, 0, runtime.cudaChannelFormatKindFloat)
    sampling = texture.TextureDescriptor(
        (runtime.cudaAddressModeBorder,) * 2,
        runtime.cudaFilterModeLinear,
        runtime.cudaReadModeElementType,
        borderColors=(0, 0, 0, 0),
    )
    views, width, nv = (int(n) for n in half.shape)
    array = texture.CUDAarray(channel, nv, width, views, _ARRAY_LAYERED)
    array.copy_from(half, stream)
    resource = texture.ResourceDescriptor(runtime.cudaResourceTypeArray, cuArr=array)
    return texture.TextureObject(resource, sampling), array


def _filter_into(
    stream: cp.cuda.Stream, images: CuPyValue, rows: CuPyValue, operator: CuPyValue, *, add: bool
) -> None:
    """``images[k] = operator.T @ rows[k].T``: filtered rows as ``(view, u, v)`` images.

    cuBLAS, called directly: XLA would autotune the product for seconds on first use.
    """
    import cupy as cp
    from cupy_backends.cuda.libs import cublas

    handle = cp.cuda.Device().cublas_handle
    cublas.setStream(handle, stream.ptr)
    cublas.setPointerMode(handle, cublas.CUBLAS_POINTER_MODE_HOST)
    views, nv, nu = rows.shape
    width = operator.shape[1]
    one, beta = np.ones(1, np.float32), np.array(add, np.float32)
    # Column-major, images[k] is (nv, width) = rows[k] (nv, nu) @ operator (nu, width).
    cublas.sgemmStridedBatched(
        handle, cublas.CUBLAS_OP_T, cublas.CUBLAS_OP_T, nv, width, nu,
        one.ctypes.data, rows.data.ptr, nu, nv * nu, operator.data.ptr, width, 0,
        beta.ctypes.data, images.data.ptr, nv, nv * width, views,
    )  # fmt: skip


def _to_half(images: CuPyValue, half: CuPyValue) -> CuPyValue:
    """Convert ``(view, u, v)`` images into ``half``'s texture layout; returns their peak."""
    import cupy as cp

    module = _module()
    peak = cp.zeros(1, cp.float32)
    module.get_function("abs_peak")((256,), (256,), (images, np.int64(images.size), peak))
    total = half.size
    module.get_function("to_half")(
        (-(-total // 256),), (256,), (images, peak, half, np.int64(total))
    )
    return peak


def _launch(
    context: CallbackContext,
    out: tuple[CallbackBuffer, ...],
    *buffers: CallbackBuffer,
    grid: Grid,
    scale: float,
) -> None:
    import cupy as cp

    with xla_stream(context, out[0]) as stream:
        with _RETIRED_LOCK:
            retired = _RETIRED.setdefault(cp.cuda.Device().id, [])  # the buffers' GPU
            retired[:] = [entry for entry in retired if not entry[0].done]
        finished = cp.cuda.Event(disable_timing=True)
        if len(out) == 3:  # unfiltered rows and the filter's operator
            target, half, images = (cp.asarray(b) for b in out)
            coeff, rows, operator, initial, *extra = (cp.asarray(b) for b in buffers)
            if extra and images.data.ptr != extra[0].data.ptr:
                images[...] = extra[0]
            _filter_into(stream, images, rows, operator, add=bool(extra))
        else:
            target, half = (cp.asarray(b) for b in out)
            coeff, images, initial = (cp.asarray(b) for b in buffers)
        if target.data.ptr != initial.data.ptr:
            target[...] = initial
        peak = _to_half(images, half)
        layers, array = _layers(half, stream)
        tiles = -(-grid.nx // _TILE[0]) * -(-grid.ny // _TILE[1]) * -(-grid.nz // (32 * _RUN))
        try:
            _module().get_function("fdk_backproject")(
                (tiles,),
                (32 * _TILE[0] * _TILE[1],),
                (
                    coeff, np.uint64(layers.ptr), peak, target, np.int32(coeff.shape[0]),
                    np.int32(grid.nx), np.int32(grid.ny), np.int32(grid.nz),
                    np.float32(scale**2),
                ),
            )  # fmt: skip
            finished.record(stream)
            with _RETIRED_LOCK:
                retired.append((finished, layers, array, peak))
        except BaseException:
            # A failed event/retirement setup must not free textures while an
            # already-enqueued kernel uses them. Only the failure path waits.
            stream.synchronize()
            raise


def backproject_cuda(
    filtered: jax.Array,
    coeff: jax.Array,
    grid: Grid,
    detector: Detector,
    scale: float,
    out: jax.Array,
    operator: jax.Array | None = None,
    exterior: jax.Array | None = None,
) -> jax.Array:
    """Add the backprojection of ``(view, nv, width)`` filtered rows to ``out``.

    With an ``operator`` (see :func:`_filter_operator`), ``filtered`` are the
    weighted rows it filters, and the kernel filters them first. Either way the
    images become half floats for the texture unit, which filters those twice as
    fast; each batch is scaled to its peak, so they keep 11 significant bits.
    """
    views, width = int(filtered.shape[0]), int(filtered.shape[2])
    if operator is not None:
        width = int(operator.shape[1])
    shapes = (
        jax.ShapeDtypeStruct((grid.nz, grid.ny, grid.nx), jnp.float32),
        jax.ShapeDtypeStruct((views, width, detector.nv), jnp.float16),
    )
    launch = partial(_launch, grid=grid, scale=float(scale))
    if operator is None:
        call = buffer_callback(launch, shapes, input_output_aliases={2: 0})
        return call(coeff, jnp.swapaxes(filtered, 1, 2), out)[0]
    images = jax.ShapeDtypeStruct((views, width, detector.nv), jnp.float32)
    if exterior is not None:
        call = buffer_callback(launch, (*shapes, images), input_output_aliases={3: 0, 4: 2})
        return call(coeff, filtered, operator, out, exterior)[0]
    call = buffer_callback(launch, (*shapes, images), input_output_aliases={3: 0})
    return call(coeff, filtered, operator, out)[0]
