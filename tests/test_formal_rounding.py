"""Arithmetic linking the real proofs to the rounded programs."""

from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import z3 as z

from .formal_z3 import prove
from .test_joseph_gather_host import compile_gather

EPS = Fraction(1, 2**24)


def _sat(*constraints):
    solver = z.Solver()
    solver.set(timeout=30000)
    solver.add(*constraints)
    assert solver.check() == z.sat, solver.reason_unknown()
    return solver.model()


def _gamma(n):
    return (1 + EPS) ** n - 1


def test_products_sums_and_shared_offsets():
    # If a subtree with exact absolute term sum m has error <= g*m,
    # its rounded value has magnitude <= (1+g)*m. Combining two such
    # subtrees adds at most one round. This covers an FMA too.
    x, y, a, b, e, d, r = z.Reals("x y a b e d r")
    for n in range(5):
        g = _gamma(n)
        prove(
            z.Abs(x) <= a,
            z.Abs(y) <= b,
            z.Abs(e) <= a * g,
            z.Abs(d) <= b * g,
            z.Abs(r) <= z.Abs(x + y + e + d) * EPS,
            z.Abs(e + d + r) > (a + b) * _gamma(n + 1),
        )
    # Forward: fl(fl(fl(u*ub)+fl(v*vb))+h). h itself is shared with the
    # inverse. This tighter bound pays for rounding h's addition only once.
    prove(
        z.Abs(x) <= a,
        z.Abs(y) <= b,
        z.Abs(e) <= a * _gamma(2),
        z.Abs(r) <= z.Abs(x + e + y) * EPS,
        z.Abs(e + r) > a * _gamma(3) + b * EPS,
    )


def supported_error(products, offset, coordinate):
    # Work backwards from a contributing coordinate. Before rounding, a
    # value has magnitude at most |rounded value| / (1 - EPS).
    last = coordinate / (1 - EPS)
    previous = (last + offset) / (1 - EPS)
    return EPS * (products + previous + last)


def test_forward_error_inside_support():
    # x and y are the exact products. Both paths use the same stored h.
    x, y, h, t, r, a, H, T = z.Reals("x y h t r a H T")
    dx, dy, ds, dq = z.Reals("dx dy ds dq")
    s = x + dx + y + dy
    p = s + ds + h
    q = p + dq
    prove(
        z.Abs(x) + z.Abs(y) <= a,
        z.Abs(h) <= H,
        z.Abs(t) <= T,
        z.Abs(q - t) < r,
        z.Abs(dx) <= EPS * z.Abs(x),
        z.Abs(dy) <= EPS * z.Abs(y),
        z.Abs(ds) <= EPS * z.Abs(s),
        z.Abs(dq) <= EPS * z.Abs(p),
        z.Abs(q - (x + y + h)) > supported_error(a, H, T + r),
    )


def test_center_width_and_both_padded_endpoints():
    # M = |B| (max|voxel| + max|h|), W = radius*sum|B| for one
    # inverse row. Endpoints bound every lane by monotonicity of fl(k*s+t).
    m, w, c, dc, dw, p, e, h, loss = z.Reals("m w c dc dw pad e h loss")
    size = m + w + 1
    # eb, product and three additions. The radius is a power of two.
    # Allow one extra rounding level in the nonnegative sum.
    bounds = [
        m >= 0,
        w >= 0,
        z.Abs(c) <= m,
        z.Abs(dc) <= m * _gamma(3),
        z.Abs(dw) <= w * EPS,
        p >= size * (16 * EPS * (1 - EPS) ** 6),
        p <= size * (16 * EPS * (1 + EPS) ** 6),
        loss >= 0,
        loss <= size * (10 * EPS),
    ]
    # Orient the center so both endpoints are additions. Min/max over
    # the rounded centers can only widen a single lane's box.
    edge = c + dc + w + dw
    # The worst negative center error must still leave the full loss.
    prove(
        *bounds,
        z.Abs(e) <= z.Abs(edge) * EPS,
        z.Abs(h) <= z.Abs(edge + e + p) * EPS,
        w + dw + e + p + h < w + m * _gamma(3) + loss,
    )
    _sat(
        *bounds[:-1],
        loss == size * (16 * EPS),
        dc < 0,
        dw < 0,
        e == 0,
        h == 0,
        edge + e + p + h < c + w + loss,
    )


@pytest.mark.parametrize("radius", [1, 2])
def test_sheared_binary32_box(radius, tmp_path_factory):
    # All 16x16 detector pixels. Both components depend on u and v.
    # Recompute the inverse using the same stored binary32 inputs.
    f = z.Float32()

    def fp(x):
        return z.FPVal(str(x), f)

    bits = z.BitVecs("u v", 4)
    u, v = (z.fpUnsignedToFP(z.RNE(), i, f) for i in bits)
    a, b, c, d = map(fp, (0.7, -0.41, 0.33, 0.61))
    det = a * d - b * c
    ib, ic, jb, jc = (n / det for n in (d, -b, -c, a))
    k = fp(7)
    hb, hc = fp(0.17) * k + fp(3.12), fp(-0.21) * k + fp(2.07)
    q, t = (a * u + b * v) + hb, (c * u + d * v) + hc
    x, y, r = fp(5), fp(6), fp(radius)
    hit = z.And(z.fpAbs(q - x) < r, z.fpAbs(t - y) < r)
    host = compile_gather(tmp_path_factory, radius - 1)
    for pixel, i, j in ((u, ib, ic), (v, jb, jc)):
        center = i * (x - hb) + j * (y - hc)
        width = r * (z.fpAbs(i) + z.fpAbs(j))
        pad = fp(2**-20) * (
            z.fpAbs(i) * (x + z.fpAbs(hb)) + z.fpAbs(j) * (y + z.fpAbs(hc)) + width + 1
        )
        prove(hit, z.Or(pixel <= center - width - pad, pixel >= center + width + pad))
        # Drop the off-diagonal width. Recover a real lost pixel per axis.
        narrow = r * z.fpAbs(i if pixel is u else j)
        model = _sat(hit, z.Or(pixel <= center - narrow - pad, pixel >= center + narrow + pad))
        image = np.zeros((1, 16, 16), np.float32)
        image[0, model[bits[1]].as_long(), model[bits[0]].as_long()] = 1
        coeff = np.array(
            [[0, 0.7, -0.41, 0.17, 3.12, 0.33, 0.61, -0.21, 2.07, 1, 0, 0, 0, 0]], np.float32
        )
        for index, coef in enumerate((ib, ic, jb, jc), 10):
            coeff[0, index] = np.uint32(z.simplify(z.fpToIEEEBV(coef)).as_long()).view("f")
        sample = np.array([[0, 7, 5, 6]], np.int32)
        expected = host.evaluate(coeff, image, sample, 1, dense=True)
        assert expected.item() != 0
        np.testing.assert_array_equal(host.evaluate(coeff, image, sample, 1), expected)


def test_cone_axis_comparisons_and_margin():
    # b and c are the remaining axes in ascending order in run_crossings.
    rays = z.Reals("x y z")
    x, y, k = map(z.Abs, rays)
    winner = z.If(y > x, z.If(k > y, 2, 1), z.If(k > x, 2, 0))
    for a in range(3):
        aa = z.Abs(rays[a])
        b, c = [z.Abs(r) for i, r in enumerate(rays) if i != a]
        hit = z.And(aa >= b if a == 0 else aa > b, aa > c if a == 2 else aa >= c)
        prove(hit != (winner == a))
    _sat(x == y, y > k, winner != 1)

    # Each signed gap s*ra +/- rb is affine. Apply the segment lemma
    # twice on a rectangle, once for the endpoints of a separable column.
    left, r, t, m = z.Reals("left right t margin")
    prove(t >= 0, t <= 1, left > m, r > m, (1 - t) * left + t * r <= m)
    # Removing the same-sign check accepts endpoints (+1,.5),(-1,.5).
    _sat(t == 0.5, z.Abs(1 - 2 * t) < 0.5)
    size, stored, g, corner, inside, observed = z.Reals("size stored g corner inside observed")
    # g is the exact signed gap. At most five roundings per component
    # even with separate multiply/add and the source subtracted first.
    budget = size * (2 * _gamma(5))
    source = (Path(__file__).parents[1] / "src/tomojax/core/cone_kernels.cu").read_text()
    assert "float margin = size * 3.0517578125e-05f;" in source
    assumptions = [
        size > 0,
        stored >= size * (1 - EPS) ** 14,
        z.Abs(corner - g) <= budget,
        z.Abs(inside - g) <= budget,
        z.Abs(observed - corner) <= z.Abs(corner) * EPS,
    ]
    # The corner test certifies a uniform lower bound for interpolation.
    prove(*assumptions, observed > stored * (2**-15), g <= budget)
    prove(*assumptions, g > budget, inside <= 0)
    _sat(*assumptions, observed > 0, inside < 0)


def test_tail_blocks_and_uneven_partitions():
    n, b, start, j = z.Ints("n b start j")
    at = z.If(start < n - b, start, n - b)
    valid = z.If(start + b <= n, b, n - start)
    domain = [n >= b, b > 0, start >= 0, start < n, j >= 0, j < b]
    prove(*domain, (j >= b - valid) != z.And(start <= at + j, at + j < n))
    _sat(*domain, j < valid, at + j < start)
    # Any active index has a unique owner and local offset in a padded
    # equal-width partition, even if an entire shard is padding.
    width, devices, i, d = z.Ints("width devices i d")
    total = width * devices
    shape = [width > 0, devices > 0, total - devices < n, n <= total, i >= 0, i < n]
    prove(
        *shape,
        z.Or(
            i / width >= devices,
            i / width < 0,
            i % width < 0,
            i % width >= width,
            (i / width) * width + i % width != i,
        ),
    )
    prove(*shape, j >= 0, j < width, d * width + j == i, z.Or(d != i / width, j != i % width))
    _sat(*shape, i == n - 1, n < total, i >= (width - 1) * devices)


@pytest.mark.parametrize("start", range(0, 360, 90))
def test_inverse_residual_budget_on_production_shears(start):
    import jax.numpy as jnp

    from tomojax.core.joseph import plane_coefficients
    from tomojax.geometry import Detector, Grid, LaminographyGeometry, stack_view_poses

    grid = Grid(2048, 2048, 2048, 1.0, 1.1, 0.9)
    det = Detector(4096, 3072, 0.65, 0.8)
    angles = list(range(start, start + 90))
    geometry = LaminographyGeometry(grid, det, angles, tilt=23.0)
    rotation = np.array([[0.96, 0, 0.28, 0], [0, 1, 0, 0], [-0.28, 0, 0.96, 0], [0, 0, 0, 1]])
    poses = rotation @ np.asarray(stack_view_poses(geometry, len(angles)))
    coeff = np.asarray(plane_coefficients(jnp.asarray(poses), grid, det))
    limits = np.array([det.nu - 1, det.nv - 1], dtype=object)

    def exact(a):
        return np.vectorize(lambda x: Fraction(float(x)), otypes=[object])(a)

    # Check four consecutive voxels at corners, edges, faces and the center.
    # Each certificate covers the full detector without sampling pixels.
    runs = np.array(
        [
            [[x, y, z + j] for j in range(4)]
            for x, y, z in product((0, 1024, 2047), (0, 1024, 2047), (0, 1024, 2044))
        ],
        "f",
    )
    for angle, row in zip(angles, coeff, strict=True):
        A = exact(row[[1, 2, 5, 6]].reshape(2, 2))
        assert np.all(A != 0), angle
        B = exact(row[10:].reshape(2, 2))
        residual = abs(np.eye(2, dtype=int) - B @ A)
        k, b, c = np.roll(runs, -int(row[0]), axis=2).transpose(2, 0, 1)
        offsets = k[..., None] * row[[3, 7]] + row[[4, 8]]
        H = exact(abs(offsets).max(axis=1).T)
        T = exact(np.stack([b, c]).max(axis=2))
        M = abs(B) @ (T + H)
        # Bound all possible hits first, then use their support to bound
        # cancellation in the two additions. Each column represents one run.
        full = residual @ limits[:, None] + abs(B) @ (
            _gamma(3) * (abs(A) @ limits[:, None]) + EPS * H
        )
        for radius in (1, 2):
            width = radius * abs(B).sum(axis=1, keepdims=True)
            candidates = np.minimum(limits[:, None], M + width + full)
            products = abs(A) @ candidates
            error = np.minimum(
                _gamma(3) * products + EPS * H, supported_error(products, H, T + radius)
            )
            loss = residual @ candidates + abs(B) @ error
            assert np.all(loss <= 10 * EPS * (M + width + 1)), (angle, radius)


def test_step_casts_fit_the_safety_factor():
    # Normal or exact nonnegative operations. The exact length and ratio
    # are the common calibration inputs already computed on the host. A
    # factor or partial sum rounds once per level, including the final cast.
    x, y, a, b, r = z.Reals("x y a b r")
    for n in range(6):
        prove(
            x >= 0,
            y >= 0,
            a >= x * (1 - EPS) ** n,
            b >= y * (1 - EPS) ** n,
            r >= (a + b) * (1 - EPS),
            r < (x + y) * (1 - EPS) ** (n + 1),
        )
        prove(
            x >= 0,
            y >= 0,
            a <= x * (1 + EPS) ** n,
            b <= y * (1 + EPS) ** n,
            r <= (a + b) * (1 + EPS),
            r > (x + y) * (1 + EPS) ** (n + 1),
        )

    # Each numerator or denominator of tau, sigma_data, sigma_tv has
    # depth <= 6 (including the three-axis sum). Division and FP32 cast
    # contribute two more factors. The TV-zero numerator stays exactly zero.
    nominal, stored = z.Reals("nominal stored")
    prove(
        nominal >= 0,
        stored * (1 - EPS) ** 6 <= nominal * (1 + EPS) ** 8,
        stored > nominal * Fraction(201, 200),
    )
    # A universal 1% underestimate per factor would be too much.
    assert (1.01**4) * 0.99**2 > 1


def test_cone_corner_envelope():
    # For each of the 8 corners let D = n.(corner-S), P = Au.(corner-S).
    # Subtract, multiply, and add twice. Normalize by |D|. D keeps its
    # sign if its absolute term sum is at most four times |D|.
    # Bound |h/D| sum |Au_i (corner_i-S_i)| and the additive offset by
    # 65536 pixels. Repeat for Av. Coverage.ratio then bounds the error
    # of the unrounded quotient of the two rounded dot products.
    limit = 65536
    dd, dn, q, e, r, offset = z.Reals("dd dn q e r offset")
    depth_loss = 4 * _gamma(4)
    budget = [
        dd >= 0,
        dd <= depth_loss,
        dn >= 0,
        dn <= limit * _gamma(4),
        z.Abs(q) <= limit,
        z.Abs(offset) <= limit,
        z.Abs(e) * (1 - depth_loss) <= dn + limit * dd,
        z.Abs(r) <= z.Abs(q + e) * _gamma(2),
    ]
    # r covers dividing h by the computed depth and multiplying by P.
    # A fused multiply-add can use the same bounds.
    prove(*budget, z.Abs(e + r) + z.Abs(offset + q + e + r) * EPS >= Fraction(1, 4))
    # If depth is unresolved near the source, this certificate cannot
    # be used even if all rounded depths have the same sign.
    _sat(dd > 1, q == 1, (1 - dd) * q < 0)

    # Clamping to the CUDA sentinels before integer conversion cannot
    # exclude a detector pixel already inside the outward-rounded box.
    p, size = z.Ints("pixel size")
    edge = z.Real("edge")
    clamp = z.If(edge < -2, -2, z.If(edge > size + 1, size + 1, edge))
    prove(p >= 0, p < size, z.ToInt(edge) <= p, z.ToInt(clamp) > p)
    prove(p >= 0, p < size, p <= -z.ToInt(-edge), p > -z.ToInt(-clamp))
