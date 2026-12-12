"""Symbolic checks for the cone floor and Joseph clipping kernels."""

from pathlib import Path
import re

import numpy as np
import pytest
import z3 as z

from .formal_z3 import prove

pytest_plugins = ("tests.test_joseph_gather_host",)


def test_floor_split():
    # Read the two constants from the kernel. A change to the instructions
    # requires revisiting their IEEE-754 and two's-complement interpretation.
    source = Path(__file__).parents[1] / "src/tomojax/core/cone_kernels.cu"
    body = source.read_text().split("int floor_split(", 1)[1].split("{", 1)[1].split("}", 1)[0]
    match = re.fullmatch(
        r"constfloatmagic=(\d+)\.f;floatt=__fadd_rd\(x,magic\);"
        r"whole=__fsub_rn\(t,magic\);return__float_as_int\(t\)-(0x[\da-fA-F]+);",
        "".join(re.sub(r"//.*", "", body).split()),
    )
    assert match, "update the floor_split model for the new CUDA instructions"
    magic = z.FPVal(int(match[1]), z.Float32())
    bias = int(match[2], 16)
    x = z.FP("x", z.Float32())
    domain = z.fpAbs(x) < z.FPVal(2**22, z.Float32())
    expected = z.fpRoundToIntegral(z.RTN(), x)
    t = z.fpAdd(z.RTN(), x, magic)
    whole = z.fpSub(z.RNE(), t, magic)
    # Numeric equality allows the two signs of zero.
    prove(domain, z.Not(z.fpEQ(whole, expected)))
    bits = z.fpToIEEEBV(t)
    prove(domain, z.Not(z.BVSubNoOverflow(bits, z.BitVecVal(bias, 32))))
    prove(domain, z.Not(z.BVSubNoUnderflow(bits, z.BitVecVal(bias, 32), True)))
    prove(domain, bits - bias != z.fpToSBV(z.RTZ(), expected, z.BitVecSort(32)))

    # Mutation: a compiler rewrite to ordinary round-to-nearest addition.
    wrong = z.fpSub(z.RNE(), z.fpAdd(z.RNE(), x, magic), magic)
    solver = z.Solver()
    solver.add(domain, x > 0, x < 1, z.Not(z.fpEQ(wrong, expected)))
    assert solver.check() == z.sat


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("inclusive", [False, True])
def test_coordinate_crossing(positive, inclusive):
    # For finite ordered coordinates the rounded affine map is monotone,
    # possibly with plateaus. Its crossing predicate switches once, at cut
    # (stop if never). The reciprocal estimate may seed *any* in-range at.
    first, at, stop, cut = z.Ints("first at stop cut")
    bounds = z.And(first <= at, at <= stop, first <= cut, cut <= stop)
    q, target = z.Reals("q target")

    def crossed(value):
        if positive:
            return value >= target if inclusive else value > target
        return value <= target if inclusive else value < target

    # A monotone coordinate implies a monotone predicate, including equality.
    later = z.Real("later")
    prove(later >= q if positive else later <= q, crossed(q), z.Not(crossed(later)))
    # Left loop: the distance to first decreases. On exit at <= cut.
    prev = z.Real("prev")
    left = z.And(at > first, crossed(prev))
    before = z.And(bounds, (at - 1 >= cut) == crossed(prev))
    prove(before, left, z.Or(at - 1 < first, at - 1 - first >= at - first))
    prove(before, z.Not(left), at > cut)
    # Right loop: preserve at <= cut and decrease the distance to stop.
    right = z.And(at < stop, z.Not(crossed(q)))
    after = z.And(bounds, at <= cut, (at >= cut) == crossed(q))
    prove(after, right, z.Or(at + 1 > cut, stop - (at + 1) >= stop - at))
    prove(after, z.Not(right), at != cut)


def test_clip_coordinate():
    # Model both shortcut tests and the two calls to coordinate_crossing.
    # An increasing start predicate becomes true at the first included
    # pixel. The end predicate becomes true at the first excluded pixel.
    slope, low, high, lower, upper = z.Reals("slope low high lower upper")
    first, stop, i, start_cut, end_cut = z.Ints("first stop i start_cut end_cut")
    positive = slope > 0
    start = z.If(positive, high > lower, low < upper)
    end = z.If(positive, low >= upper, high <= lower)
    inside = z.And(high > lower, low < upper)
    valid = z.And(first <= i, i < stop, low <= high, lower < upper)
    at_first, at_last = z.Reals("at_first at_last")
    ordered = z.If(
        positive, z.And(at_first <= high, low <= at_last), z.And(at_first >= low, high >= at_last)
    )
    search_left = z.If(positive, at_first <= lower, at_first >= upper)
    search_right = z.If(positive, at_last >= upper, at_last <= lower)
    left = z.If(search_left, start_cut, first)
    right = z.If(search_right, end_cut, stop)
    cuts = z.And(
        z.Implies(search_left, (i >= start_cut) == start),
        z.Implies(z.And(i >= left, search_right), (i >= end_cut) == end),
    )
    kept = z.If(slope == 0, z.Not(z.Or(high <= lower, low >= upper)), z.And(left <= i, i < right))
    prove(valid, ordered, cuts, kept != inside)
    # A supported voxel in a tile must survive its conservative bounds.
    q, center, radius = z.Reals("q center radius")
    prove(
        valid,
        ordered,
        cuts,
        low <= q,
        q <= high,
        lower <= center - radius,
        center + radius <= upper,
        z.Abs(q - center) < radius,
        z.Not(kept),
    )


def test_inverse_only_misses_a_ray(gather_host):
    # Removing both correction loops from coordinate_crossing would return
    # floor(target * inverse) + 1. Find a strict lower crossing it misses.
    slope = z.FPVal("0.1", z.Float32())
    inverse = z.fpDiv(z.RNE(), z.FPVal(1, z.Float32()), slope)
    target = z.FP("target", z.Float32())
    i = z.FP("index", z.Float32())
    solver = z.Solver()
    solver.add(
        i > 0,
        i < 10,
        i == z.fpRoundToIntegral(z.RTN(), i),
        target > 0,
        z.fpMul(z.RNE(), slope, i) > target,
        z.fpMul(z.RNE(), target, inverse) >= i,
    )
    assert solver.check() == z.sat
    bits = solver.model().eval(z.fpToIEEEBV(target)).as_long()
    boundary = np.uint32(bits).view(np.float32)
    # Move the boundary into the offset so the physical interval is (0, 2).
    case = np.array([[0, 0.1, -boundary, -boundary, 0, 2]], np.float32)
    bounds = np.array([[0, 16]], np.int32)
    first, stop = gather_host.clip(case, bounds)[0]
    assert solver.model().eval(z.fpToSBV(z.RTZ(), i, z.BitVecSort(32))).as_long() == 9
    assert first == 9 and stop == 16
