"""Replay CUDA cone pruning on the host against exhaustive independent ray tests."""

import ctypes
from itertools import product
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest

from tomojax.core import cone
from tomojax.geometry import ConeBeam, ConeGeometry, Detector, Grid, stack_view_poses

_HOST = r"""
#include <cmath>
#include <algorithm>
using std::min;
using std::max;
#define __device__
#define __forceinline__ inline
#define __fmaf_rn std::fma
float __fsub_rn(float a,float b) { return a-b; }
float __fadd_rn(float a,float b) { return a+b; }
float __fmul_rn(float a,float b) { return a*b; }
float reciprocal(float a) { return 1.f/a; }
"""

_WRAPPERS = r"""
extern "C" int sample(const float* c,int u,int v,int k,float* out) {
    float x,y,z;
    ray_of(c,u,v,x,y,z);
    int a=ray_axis(x,y,z);
    for (int i=0;i<3;i++) {
        int b=i==0?1:0, d=i==2?1:2;
        float p[1][1],q[1][1], col[3];
        for(int j=0;j<3;j++) col[j]=std::fma(float(u),c[6+j],c[3+j]);
        run_crossings<false>(p,q,v,v,col[i],col[b],col[d],c[i],c[b],c[d],
                             c[9+i],c[9+b],c[9+d],i,k);
        out[2*i]=p[0][0]; out[2*i+1]=q[0][0];
    }
    return a;
}
extern "C" bool uniform(const float* c,int a,const int* box) {
    return axis_uniform(c,a,box[0],box[1],box[2],box[3]);
}
extern "C" bool footprint(const float* c,const int* ab,int a,int b0,int nb,int d0,int nd,
                          int k,int na,int nu,int nv,int* box) {
    float count;
    return tile_footprint<2>(c,ab,a,a==0?1:0,a==2?1:2,b0,nb,d0,nd,k,na,nu,nv,
                             box[0],box[1],box[2],box[3],count);
}
"""


@pytest.fixture(scope="module")
def helpers(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("formal-check requires g++")
    code = (Path(__file__).parents[1] / "src/tomojax/core/cone_kernels.cu").read_text()
    pieces = [_HOST, next(line for line in code.splitlines() if line.startswith("#define SEL("))]
    for name in (
        "crosses_zero",
        "pixel_bound",
        "comp",
        "ray_axis",
        "ray_of",
        "cell_rays",
        "tile_footprint",
        "axis_uniform",
        "run_crossings",
    ):
        match = re.search(
            rf"^(?:template.*\n)?__device__ __forceinline__ \w+ {name}\([^{{]*{{[^{{\n]*}}|"
            rf"^(?:template.*\n)?__device__ __forceinline__ \w+ {name}\([^{{]*{{[\s\S]*?\n}}",
            code,
            re.MULTILINE,
        )
        assert match, name
        pieces.append(match[0])
    directory = tmp_path_factory.mktemp("cone")
    library = directory / "cone.so"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-ffp-contract=off",
            "-O2",
            "-x",
            "c++",
            "-",
            "-o",
            str(library),
        ],
        input="\n".join([*pieces, _WRAPPERS]),
        text=True,
        check=True,
    )
    lib = ctypes.CDLL(str(library))
    f = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    lib.sample.argtypes = [f, ctypes.c_int, ctypes.c_int, ctypes.c_int, f]
    lib.sample.restype = ctypes.c_int
    lib.uniform.argtypes = [f, ctypes.c_int, i]
    lib.uniform.restype = ctypes.c_bool
    lib.footprint.argtypes = [f, i] + [ctypes.c_int] * 9 + [i]
    lib.footprint.restype = ctypes.c_bool
    return lib


def test_ties_source_crossings_and_sign_reversal(helpers):
    c = np.zeros(25, "f")
    full = np.array([0, 2, 0, 2], np.int32)
    coords = np.empty((3, 2), "f")
    for ray in product([1.0, -1.0, np.nextafter(np.float32(1), np.float32(2))], repeat=3):
        c[3:6] = ray
        a = helpers.sample(c, 0, 0, 1, coords)
        assert a == np.argmax(np.abs(ray))
        assert not helpers.uniform(c, a, full)
        assert (coords[:, 0] > -1e9).tolist() == [i == a for i in range(3)]
    c[3:6] = (1, 0.5, 0.1)
    c[6] = -1
    assert not helpers.uniform(c, 0, full)
    assert helpers.sample(c, 1, 0, 1, coords) == 1
    # The denominator changes sign. Corner division alone would discard
    # the outer pixels (both projected coordinates round to zero).
    c[14], c[16] = 1, 1
    box = np.empty_like(full)
    assert helpers.footprint(c, full, 0, 0, 2, 0, 2, 0, 3, 3, 3, box)
    np.testing.assert_array_equal(box, full)


def _ray(c, u, v):
    # A binary64 calculation followed by a single cast for each FMA.
    col = (c[3:6].astype(float) + u * c[6:9].astype(float)).astype("f")
    return (col.astype(float) + v * c[9:12].astype(float)).astype("f") - c[:3]


def _check_row_budget(c, samples, use, a, shape, grid, det, frame, pose):
    # Apply Coverage.displaced to each crossing that can touch the grid.
    # Work in world coordinates relative to the source. Project onto the
    # stored frame, which need not be exactly orthogonal after its FP32 cast.
    center, eu, ev, source = frame.astype(float)
    normal = np.cross(ev, eu)  # orient depth toward the detector
    distance = normal @ (center - source)
    mid = (det.nv - 1) / 2 + (source - center) @ ev / det.dv
    num = mid * normal + (distance / det.dv) * ev
    spacing = np.array([grid.vx, grid.vy, grid.vz])
    b, d = np.delete(np.arange(3), a)
    z, y, x = np.nonzero(np.broadcast_to(use, (shape[a], *use.shape)))
    q = np.empty((len(x), 3))
    q[:, a], q[:, b], q[:, d] = z, samples[z, y, x, a, 0], samples[z, y, x, a, 1]
    active = ((q > -1) & (q < shape)).all(axis=1)
    q, y, x = q[active], y[active], x[active]
    if not len(q):
        return
    local = (q - (np.array(shape) - 1) / 2) * spacing
    world = local @ pose[:3, :3].T + pose[:3, 3] - source
    depth = world @ normal
    uv = (x - (det.nu - 1) / 2) * det.du
    vv = (y - (det.nv - 1) / 2) * det.dv
    line = center - source + uv[:, None] * eu + vv[:, None] * ev
    ref = line * (depth / distance)[:, None]
    eta = abs(ref @ num - y * (ref @ normal))
    loss = eta + (abs(num - y[:, None] * normal) * abs(world - ref)).sum(axis=1)
    assert np.all(depth > 0)
    assert np.all(loss < 1e-3 * depth)
    assert np.all(abs(world @ num / depth - y) <= loss / depth + 1e-12)

    # Inverse plane used by tile_footprint. Check both axes independently.
    delta = q - c[:3]
    projected = (
        c[23:25] + (delta @ c[17:23].reshape(2, 3).T) * (c[16] / (delta @ c[13:16]))[:, None]
    )
    np.testing.assert_allclose(projected, np.stack([x, y], axis=1), rtol=0, atol=1e-3)


def _check_corner_condition(c, a, k, last, b0, nb, d0, nd):
    # Check test_cone_corner_envelope's sufficient condition on each tile.
    b, d = np.delete(np.arange(3), a)
    corners = np.empty((8, 3))
    corners[:, [a, b, d]] = list(product((k, last), (b0 - 1, b0 + nb), (d0 - 1, d0 + nd)))
    delta = corners - c[:3]
    den = delta @ c[13:16]
    assert np.all(den > 0) or np.all(den < 0)
    assert np.all(abs(delta) @ abs(c[13:16]) <= 4 * abs(den))
    projections = abs(delta) @ abs(c[17:23].reshape(2, 3).T)
    assert np.all(abs(c[16] / den)[:, None] * projections <= 65536)
    assert np.max(abs(c[23:25])) <= 65536


def test_corner_pruning_keeps_every_contributor(helpers):
    shape = (7, 6, 5)
    grid = Grid(*shape, 0.91, 1.05, 0.82)
    det = Detector(19, 17, 1.23, 1.08, (0.31, -0.27))
    geometry = ConeGeometry(
        grid,
        det,
        [0, 41, 88, 137],
        ConeBeam(8, 17, detector_roll=14, detector_pitch=6, detector_yaw=-7),
        tilt=29,
    )
    poses = stack_view_poses(geometry, 4)
    coeff = np.asarray(cone.cone_coefficients(poses, grid, det, geometry.beam))
    v, u = np.indices((det.nv, det.nu))
    uniform = set()
    observed = set()
    frame = cone.beam_frame(geometry.beam, det)
    for c, pose in zip(coeff, np.asarray(poses), strict=True):
        rays = _ray(c, u[..., None], v[..., None])
        axes = np.argmax(abs(rays), axis=-1)
        samples = np.empty((max(shape), det.nv, det.nu, 3, 2), "f")
        for k, y, x in np.ndindex(samples.shape[:3]):
            assert helpers.sample(c, x, y, k, samples[k, y, x]) == axes[y, x]
        for a in range(3):
            use = axes == a
            assert np.array_equal(samples[0, :, :, a, 0] > -1e9, use)
            if not np.any(use):
                continue
            _check_row_budget(c, samples, use, a, shape, grid, det, frame, pose)
            b, d = np.delete(np.arange(3), a)
            ab = np.array([u[use].min(), u[use].max(), v[use].min(), v[use].max()], np.int32)
            for k, b0, d0 in product(
                range(0, shape[a], 2), range(0, shape[b], 3), range(0, shape[d], 3)
            ):
                nb, nd = min(3, shape[b] - b0), min(3, shape[d] - d0)
                _check_corner_condition(c, a, k, min(k + 1, shape[a] - 1), b0, nb, d0, nd)
                box = np.empty_like(ab)
                found = helpers.footprint(
                    c, ab, a, b0, nb, d0, nd, k, shape[a], det.nu, det.nv, box
                )
                lo, hi, first, last = box
                inside = (lo <= u) & (u <= hi) & (first <= v) & (v <= last)
                assert found == np.any(inside)
                if found:
                    same = helpers.uniform(c, a, box)
                    uniform.add(same)
                    if same:
                        assert np.all(axes[inside] == a)
                for plane in range(k, min(k + 2, shape[a])):
                    p, q = samples[plane, :, :, a, :].transpose(2, 0, 1)
                    hit = use & (p > b0 - 1) & (p < b0 + nb) & (q > d0 - 1) & (q < d0 + nd)
                    assert not np.any(hit & ~inside)
                    if np.any(hit):
                        observed.add(a)
    assert uniform == {False, True}
    assert observed == {0, 1, 2}
