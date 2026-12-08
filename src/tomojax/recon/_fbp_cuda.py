"""Voxel-driven CUDA backprojection of filtered parallel-beam projections."""

from __future__ import annotations

from functools import cache, partial
from typing import TYPE_CHECKING

import jax
from jax.experimental.buffer_callback import buffer_callback
import jax.numpy as jnp
import numpy as np

from tomojax.core.cuda import launch_kernel
from tomojax.core.geometry.base import Detector, Grid, grid_volume_origin

if TYPE_CHECKING:
    from tomojax.core.cuda_types import CallbackBuffer, CallbackContext

_SOURCE = r"""
__device__ __forceinline__ float sample(
    const float* image, int u, int v, int nu, int nv) {
    return (unsigned)u < (unsigned)nu && (unsigned)v < (unsigned)nv
        ? image[(long)v * nu + u] : 0.f;
}

extern "C" __global__ void backproject(
    const float* __restrict__ poses, const float* __restrict__ images,
    const float* initial, float* out, int nviews)
{
    __shared__ float cf[32 * 16];
    // A block covers a TILE_X by TILE_Y patch of voxels over a run of RUN z planes, so
    // the detector samples one view projects it onto are few and reused from L1.
    constexpr int tiles_x = (nx + TILE_X - 1) / TILE_X;
    constexpr int tiles = tiles_x * ((ny + TILE_Y - 1) / TILE_Y);
    int tile = blockIdx.x % tiles;
    int ix = tile % tiles_x * TILE_X + threadIdx.x % TILE_X;
    int iy = tile / tiles_x * TILE_Y + threadIdx.x / TILE_X;
    int first = blockIdx.x / tiles * RUN;
    bool inside = ix < nx && iy < ny;
    float x[RUN], y[RUN], z[RUN], total[RUN], fixed_wv[RUN];
    int fixed_iv[RUN];
    // Match the reference's rounded reciprocal before the coordinate multiply.
    #pragma unroll
    for (int j = 0; j < RUN; ++j) {
        int iz = first + j;
        x[j] = (float)ix * vx + ox;
        y[j] = (float)iy * vy + oy;
        z[j] = (float)iz * vz + oz;
        total[j] = 0.f;
        if (MODE == 0) {
            float v = (z[j] - cv) * (1.f / dv) + (float)((nv - 1) % 2) * 0.5f;
            fixed_iv[j] = (int)floorf(v + 0.5f) + (nv - 1) / 2;
        } else if (MODE == 1) {
            float v = ((poses[10] * z[j] + poses[11]) - cv) / dv
                + (float)((nv - 1) % 2) * 0.5f;
            float lower = floorf(v);
            fixed_wv[j] = v - lower;
            fixed_iv[j] = (int)lower + (nv - 1) / 2;
        }
    }
    for (int start = 0; start < nviews; start += 32) {
        __syncthreads();
        for (int i = threadIdx.x; i < 32 * 16; i += blockDim.x)
            cf[i] = start * 16 + i < nviews * 16 ? poses[start * 16 + i] : 0.f;
        __syncthreads();
        int stop = min(32, nviews - start);
        for (int view = 0; view < stop; ++view) {
            const float* p = cf + view * 16;
            const float* image = images + (long)(start + view) * nu * nv;
            #pragma unroll
            for (int j = 0; j < RUN; ++j) {
                float wx = (p[0] * x[j] + p[1] * y[j]) + p[3];
                if (MODE == 2) wx += p[2] * z[j];
                float u = (wx - cu) * (1.f / du) + (float)((nu - 1) % 2) * 0.5f;
                float lower = floorf(u), wu = u - lower;
                int iu = (int)lower + (nu - 1) / 2;
                int iv = MODE == 2 ? 0 : fixed_iv[j];
                float wv = MODE == 1 ? fixed_wv[j] : 0.f;
                if (MODE == 2) {
                    float wz = ((p[8] * x[j] + p[9] * y[j]) + p[10] * z[j]) + p[11];
                    float v = (wz - cv) * (1.f / dv) + (float)((nv - 1) % 2) * 0.5f;
                    float lv = floorf(v);
                    wv = v - lv;
                    iv = (int)lv + (nv - 1) / 2;
                }
                float value = sample(image, iu, iv, nu, nv) * (1.f - wu)
                    + sample(image, iu + 1, iv, nu, nv) * wu;
                if (MODE != 0) {
                    float row1 = sample(image, iu, iv + 1, nu, nv) * (1.f - wu)
                        + sample(image, iu + 1, iv + 1, nu, nv) * wu;
                    value = value * (1.f - wv) + row1 * wv;
                }
                total[j] += value;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < RUN; ++j) {
        long index = ((long)(first + j) * ny + iy) * nx + ix;
        if (inside && first + j < nz)
            out[index] = total[j] + (ACCUMULATE ? initial[index] : 0.f);
    }
}
"""

_AXIAL_SOURCE = r"""
// A block covers a TILE_X by TILE_Y patch of voxels, so the detector samples one
// view projects it onto are few and reused from L1. Each thread shares one u
// interpolation across a z run. Packing aligned detector rows at each u lets one
// load serve four z planes.
struct alignas(4 * LANES) RowGroup { float value[LANES]; };

__device__ __forceinline__ RowGroup read_rows(const float* image, int u, int v) {
    if ((unsigned)u >= nu || (unsigned)v >= nv) return {};
    long index = LANES == 4 ? (long)u * nv + v : (long)v * nu + u;
    return *reinterpret_cast<const RowGroup*>(image + index);
}

extern "C" __global__ void backproject_axial(
    const float* __restrict__ poses, const float* __restrict__ images,
    const float* initial, float* out, int nviews)
{
    __shared__ float3 cf[128];
    constexpr int tiles_x = (nx + TILE_X - 1) / TILE_X;
    int ix = blockIdx.x % tiles_x * TILE_X + threadIdx.x % TILE_X;
    int iy = blockIdx.x / tiles_x * TILE_Y + threadIdx.x / TILE_X;
    long xy = (long)iy * nx + ix, plane = (long)nx * ny;
    int z = blockIdx.y * RUN;
    float x = (float)ix * vx + ox, y = (float)iy * vy + oy;
    float total[RUN] = {};
    for (int start = 0; start < nviews; start += blockDim.x) {
        __syncthreads();
        int v = start + threadIdx.x;
        if (v < nviews) {
            const float* p = poses + v * 16;
            cf[threadIdx.x] = make_float3(p[0], p[1], p[3]);
        }
        __syncthreads();
        for (int view = 0; view < min((int)blockDim.x, nviews - start); ++view) {
            float3 p = cf[view];
            float wx = (p.x * x + p.y * y) + p.z;
            float u = (wx - cu) * (1.f / du) + (float)((nu - 1) % 2) * .5f;
            float lower = floorf(u), wu = u - lower;
            int iu = (int)lower + (nu - 1) / 2;
            const float* image = images + (long)(start + view) * nu * nv;
            #pragma unroll
            for (int j = 0; j < RUN; j += LANES) {
                int v = FIRST_ROW + z + j;
                RowGroup a = read_rows(image, iu, v), b = read_rows(image, iu + 1, v);
                #pragma unroll
                for (int k = 0; k < LANES; ++k)
                    total[j + k] += a.value[k] * (1.f - wu) + b.value[k] * wu;
            }
        }
    }
    if (ix < nx && iy < ny) {
        #pragma unroll
        for (int j = 0; j < RUN; ++j) {
            long index = (long)(z + j) * plane + xy;
            if (z + j < nz) out[index] = total[j] + (ACCUMULATE ? initial[index] : 0.f);
        }
    }
}
"""


_TILE = (16, 8)  # the voxel patch of each 128-thread block


@cache
def _source(
    grid: Grid,
    detector: Detector,
    mode: int,
    run: int,
    *,
    accumulate: bool,
    axial: bool,
    lanes: int,
) -> str:
    integers = {"nx": grid.nx, "ny": grid.ny, "nz": grid.nz, "nu": detector.nu, "nv": detector.nv}
    ox, oy, oz = grid_volume_origin(grid)
    floats = {
        "ox": ox,
        "oy": oy,
        "oz": oz,
        "vx": grid.vx,
        "vy": grid.vy,
        "vz": grid.vz,
        "du": detector.du,
        "dv": detector.dv,
        "cu": detector.center[0],
        "cv": detector.center[1],
    }
    constants = "".join(f"constexpr int {key} = {value};\n" for key, value in integers.items())
    constants += "".join(
        f"constexpr float {key} = {np.float32(value):.9e}f;\n" for key, value in floats.items()
    )
    first_row = round((oz - detector.center[1]) / detector.dv + (detector.nv - 1) / 2)
    return (
        constants
        + f"#define MODE {mode}\n#define RUN {run}\n#define ACCUMULATE {int(accumulate)}\n"
        + f"#define FIRST_ROW {first_row}\n#define LANES {lanes}\n"
        + f"#define TILE_X {_TILE[0]}\n#define TILE_Y {_TILE[1]}\n"
        + (_AXIAL_SOURCE if axial else _SOURCE)
    )


def _launch(
    context: CallbackContext,
    out: CallbackBuffer,
    poses: CallbackBuffer,
    images: CallbackBuffer,
    *initial: CallbackBuffer,
    grid: Grid,
    detector: Detector,
    mode: int,
    run: int,
    axial: bool,
    lanes: int,
) -> None:
    tiles = -(-grid.nx // _TILE[0]) * -(-grid.ny // _TILE[1])
    launch_kernel(
        _source(grid, detector, mode, run, accumulate=bool(initial), axial=axial, lanes=lanes),
        "backproject_axial" if axial else "backproject",
        options=("--fmad=false",),
        stream=context.stream,
        grid=(tiles, -(-grid.nz // run)) if axial else (tiles * -(-grid.nz // run),),
        block=(128,),
        arguments=(poses, images, initial[0] if initial else out, out, np.int32(poses.shape[0])),
    )


def backproject_filtered_cuda(
    poses: jax.Array,
    filtered: jax.Array,
    *,
    grid: Grid,
    detector: Detector,
    z_mode: str,
    accumulate: jax.Array | None = None,
    run: int | None = None,
) -> jax.Array:
    """Sum filtered views at voxel centers, adding to an optional accumulator."""
    mode = {"integer": 0, "fixed": 1, "general": 2}[z_mode]
    first = (grid_volume_origin(grid)[2] - detector.center[1]) / detector.dv
    first += (detector.nv - 1) / 2
    axial = mode == 0 and grid.vz == detector.dv and abs(first - round(first)) <= 1e-5
    if run is None:
        run = min(16 if mode == 0 and grid.nx * grid.ny * grid.nz >= 16 * 1024**2 else 4, grid.nz)
    packed = axial and run % 4 == 0 and detector.nv % 4 == 0 and round(first) % 4 == 0
    if packed:
        filtered = filtered.swapaxes(1, 2)
    shape = (grid.nz, grid.ny, grid.nx)
    call = buffer_callback(
        partial(
            _launch,
            grid=grid,
            detector=detector,
            mode=mode,
            run=run,
            axial=axial,
            lanes=4 if packed else 1,
        ),
        jax.ShapeDtypeStruct(shape, jnp.float32),
        input_output_aliases={2: 0} if accumulate is not None else {},
        vmap_method="sequential",
    )
    operands = [poses, filtered]
    if accumulate is not None:
        operands.append(accumulate)
    return call(*operands)
