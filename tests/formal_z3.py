"""Shared symbolic assertions for just formal-check."""

import z3 as z


def prove(*constraints):
    """Ask for a counterexample. An inconclusive solver result fails the test too."""
    solver = z.Solver()
    solver.set(timeout=30000)
    solver.add(*constraints)
    result = solver.check()
    assert result == z.unsat, solver.model() if result == z.sat else solver.reason_unknown()
