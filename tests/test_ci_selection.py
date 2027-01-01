from collections import Counter

import pytest

from tests.ci_selection import affected, partition


def test_partition_is_complete_reproducible_and_balanced():
    nodes = [f"test.py::test_fit[{i}]" for i in range(80)] + ["slow", "other", "new"]
    times = {"slow": 25, "other": 19, "removed": 999}
    for history in ({}, times):
        plan = partition(nodes, 4, history)
        assert plan == partition(nodes[::-1], 4, history)
        assert set(plan) == set(nodes)
        loads = Counter()
        for case, shard in plan.items():
            loads[shard] += history.get(case, 1)
        assert set(loads) == {1, 2, 3, 4}
        assert max(loads.values()) - min(loads.values()) <= 7
    with pytest.raises(ValueError, match="positive"):
        partition(nodes, 0, times)


def test_partition_reuses_small_parametrized_families():
    cases = [f"test_{i}[{p}]" for i in range(32) for p in (1, 2)]
    plan = partition(cases, 4, {})
    assert all(plan[f"test_{i}[1]"] == plan[f"test_{i}[2]"] for i in range(32))


def test_affected_includes_changed_tests_and_falls_back_on_shared_changes():
    tests = {
        "tests/test_cgls.py",
        "tests/test_worker.py",
        "tests/test_alignment.py",
        "tests/test_architecture.py",
        "tests/test_formal_operators.py",
    }
    changes = ["src/tomojax/recon/cgls.py", "tests/test_worker.py"]
    assert affected(changes, tests) == tests - {"tests/test_alignment.py"}
    for path in ("tests/conftest.py", "unknown", "src/tomojax/core/projector.py"):
        assert affected([*changes, path], tests) == tests
    assert affected([], tests) == tests


def test_documentation_selection_checks_examples_and_vocabulary():
    tests = {"tests/test_docstrings.py", "tests/test_vocabulary.py", "tests/test_cgls.py"}
    assert affected(["docs/learned-reconstruction.md"], tests) == tests - {"tests/test_cgls.py"}
