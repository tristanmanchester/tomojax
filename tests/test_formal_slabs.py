"""Ring safety for arbitrary monotone windows and exhaustive small production sweeps."""

from dataclasses import replace
from itertools import combinations, pairwise, product
from unittest.mock import Mock

import numpy as np
import pytest
import z3 as z

import tomojax as tj
from tomojax.recon import _cone_slabs as slabs  # check-public-imports: allow-private

from .formal_z3 import prove


def test_window_widening():
    # Sorting already makes starts monotone. Prefix max and common height
    # preserve the order and contain the original (nonempty) windows.
    n, a, b, c, d, height = z.Ints("nv a b c d height")
    ordered = z.And(a >= 0, a < b, b <= n, a <= c, c < d, d <= n)
    top = z.If(b < d, d, b)
    prove(ordered, z.Or(top < b, top < d, top > n))
    x, y = (z.If(i < n - height, i, n - height) for i in (a, c))
    prove(
        ordered,
        height <= n,
        height >= b - a,
        height >= top - c,
        z.Or(x < 0, x > y, x > a, y > c, x + height < b, y + height < top, y + height > n),
    )


def test_sweep_step():
    # Before processing [a,b), previous stops are <= done, later starts
    # are >= a. A row is finished iff covered by some processed window.
    a, b, done, row = z.Ints("a b done row")
    valid = z.And(a >= 0, a < b, done >= 0, done <= b, a <= row, row < b)
    # A previous window ending at done started at or before a. Therefore
    # a current row below done was already finished, even across gaps.
    previous_start = z.Int("previous_start")
    old = z.And(previous_start <= row, row < done)
    finish = z.And(z.If(done > a, done, a) <= row, row < b)
    prove(valid, previous_start <= a, old == finish)
    # project_through(b) includes every contributor before finish.
    start, stop = z.Ints("start stop")
    contributes = z.And(start <= row, row < stop)
    prove(valid, contributes, start >= b)
    # Any newly projected window starts after the preceding frontier.
    prove(valid, old, start >= done, contributes)


def test_live_slots():
    # At iteration k, a live row has been contributed by some slab p
    # already projected, and is still needed by a slab u >= k. These
    # witnesses may differ, including when windows overlap in a chain.
    first = z.Function("first", z.IntSort(), z.IntSort())
    stop = z.Function("stop", z.IntSort(), z.IntSort())
    k, last, size = z.Ints("k last size")
    # last is the final slab whose start is below stop(k). The monotone
    # starts and stops make this the top used in plan_slabs.
    plan = z.And(
        k >= 0, k <= last, first(k) < stop(k), first(last) < stop(k), size >= stop(last) - first(k)
    )
    p, u, row = z.Ints("projected consumer row")
    # Instantiate monotonicity at just the two index pairs needed here.
    live = z.And(
        p >= 0,
        p <= last,
        first(p) <= row,
        row < stop(p),
        k <= u,
        first(u) <= row,
        row < stop(u),
        stop(p) <= stop(last),
        first(k) <= first(u),
    )
    prove(plan, live, z.Or(row < first(k), row >= first(k) + size))
    # Two distinct rows in that span cannot be separated by a positive
    # multiple of the ring size, as equal circular slots would require.
    i, j, laps = z.Ints("i j laps")
    prove(first(k) <= i, i < j, j < first(k) + size, laps >= 1, j - i == laps * size)


def test_wrap():
    size = z.Int("size")
    # Ring.spans splits a window at the wrap without dropping a row.
    slot, length, offset = z.Ints("slot length offset")
    split = z.If(length < size - slot, length, size - slot)
    actual = z.If(offset < split, slot + offset, offset - split)
    prove(
        slot >= 0,
        slot < size,
        offset >= 0,
        offset < length,
        length <= size,
        actual != (slot + offset) % size,
    )


class RowEngine:
    """One voxel per slab. Its column is one on its window and zero elsewhere."""

    xp = np
    upload = staticmethod(np.asarray)

    def project(self, volume, coeff, rows, *, out, row_start):
        slots = np.arange(row_start, row_start + rows) % out.shape[1]
        out[:, slots] += volume

    def transpose(self, images, coeff, accumulate):
        return (np.sum(images[0], keepdims=True),)


def check_sweep(plan):
    matrix = np.zeros((plan.detector.nv, plan.count))
    for k, (a, b) in enumerate(plan.windows):
        matrix[a:b, k] = 1
    # Distinct bits identify every contributor. Finish adds a row-dependent
    # signal so transpose detects misplaced or overwritten rows too.
    x = 2 ** np.arange(plan.count)
    y = matrix @ x
    seen = np.zeros_like(y)
    result = np.zeros(plan.count)

    def finish(batch, start, stop, rows):
        assert np.array_equal(rows[0].ravel(), y[start:stop]), "wrong contributors"
        seen[start:stop] += 1
        rows[0][0, :, 0] += np.arange(start, stop)

    def sink(k, accumulators, sources):
        result[k] = accumulators[0].item()

    sweep = slabs.Sweep(plan, Mock(wraps=RowEngine(), xp=np), np.zeros((1, 25)), 1)
    sweep.run(np.array([0]), source=lambda k: (x[k],), finish=finish, sink=sink)
    assert np.array_equal(seen, y > 0)
    assert np.array_equal(result, matrix.T @ (y + np.arange(len(y))))


def make_plan(monkeypatch, windows, common):
    monkeypatch.setattr(slabs, "slab_windows", lambda *_: list(windows))
    grid = tj.Grid(1, 1, len(windows), 1, 1, 1)
    return slabs.plan_slabs(
        np.empty(0), np.empty(0), grid, tj.Detector(1, 4, 1, 1), 1, common_height=common
    )


@pytest.mark.parametrize("common", [False, True])
def test_production_schedules(monkeypatch, common):
    for windows in product(combinations(range(5), 2), repeat=3):
        plan = make_plan(monkeypatch, windows, common)
        ordered = [plan.windows[k] for k in plan.order]
        assert all(a <= c and b <= d for (a, b), (c, d) in pairwise(ordered))
        for (a, b), (c, d) in zip(plan.windows, windows, strict=True):
            assert 0 <= a <= c < d <= b <= 4
        check_sweep(plan)


def test_short_ring_witness(monkeypatch):
    # Find two overlapping windows that individually fit, but collide if
    # capacity drops by one. Replay the solver's witness on the real sweep.
    b, c, d, i, j = z.Ints("b c d i j")
    solver = z.Solver()
    size = d - 1
    solver.add(
        c > 0,
        c < b,
        b < d,
        d <= 4,
        b <= size,
        d - c <= size,
        i >= 0,
        i < c,
        b <= j,
        j < d,
        i % size == j % size,
    )
    assert solver.check() == z.sat
    windows = [(0, solver.model()[b].as_long()), tuple(solver.model()[i].as_long() for i in (c, d))]
    plan = make_plan(monkeypatch, windows, False)
    check_sweep(plan)
    with pytest.raises(AssertionError, match="wrong contributors"):
        check_sweep(replace(plan, ring=plan.ring - 1))
