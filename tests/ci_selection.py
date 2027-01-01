"""Plan hosted CPU shards and audit a proposed pull-request selection."""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
import math
from pathlib import Path
import subprocess


def partition(nodes: Sequence[str], count: int, durations: Mapping[str, float]) -> dict[str, int]:
    """Pack related cases together, splitting large families to bound the tail.

    Every runner gets the same timing snapshot. New cases cost one typical short
    test. Cold starts use case counts. Break ties by name and then shard number.
    """
    if count < 1:
        raise ValueError("the shard count must be positive")
    groups: dict[str, list[str]] = defaultdict(list)
    costs = {}
    for node in sorted(nodes):
        groups[node.partition("[")[0]].append(node)
        duration = durations.get(node, 1.0)
        costs[node] = max(duration, 0.01) if math.isfinite(duration) else 1.0
    limit = sum(costs.values()) / (4 * count)
    batches = []
    for group in groups.values():
        batch: list[str] = []
        weight = 0.0
        for node in group:
            if batch and weight + costs[node] > limit:
                batches.append((weight, batch))
                batch, weight = [], 0.0
            batch.append(node)
            weight += costs[node]
        batches.append((weight, batch))
    loads = [0.0] * count
    assignment = {}
    for weight, batch in sorted(batches, reverse=True):
        index = min(range(count), key=loads.__getitem__)
        loads[index] += weight
        assignment.update(dict.fromkeys(batch, index + 1))
    return assignment


# Only suggest reductions for well-defined areas. Cross-cutting changes,
# configuration, shared fixtures and unrecognised paths keep the full suite.
AREAS = {
    "src/tomojax/recon/": (
        "recon",
        "cgls",
        "sirt",
        "fista",
        "mlem",
        "spdhg",
        "fourier",
        "fbp",
        "fdk",
        "solver",
        "slab",
        "checkpoint",
        "truncation",
        "formal",
    ),
    "src/tomojax/alignment/": ("align", "joint", "pose", "center", "checkpoint", "formal"),
    "src/tomojax/cli/": ("cli", "mcp", "worker", "parameter", "progress"),
    "src/tomojax/wire/": ("wire", "cli", "mcp", "worker", "parameter", "progress", "export"),
    "studio/": ("studio", "mcp", "worker", "fetch"),
}


def affected(paths: Iterable[str], tests: set[str]) -> set[str]:
    """Predict affected CPU modules. This never deselects a hosted test."""
    selected = set()
    for path in paths:
        if path in tests:
            selected.add(path)
        elif path.endswith(".md") and path.startswith("docs/"):
            selected.update(t for t in tests if "doc" in t or "vocabulary" in t)
        else:
            tags = next((v for prefix, v in AREAS.items() if path.startswith(prefix)), None)
            if tags is None:
                return tests
            selected.update(t for t in tests if any(tag in t for tag in tags))
    if not selected:
        return tests
    return selected | {
        t
        for t in tests
        if any(tag in t for tag in ("architecture", "static_gates", "surface", "workflow"))
    }


def changed_tests(base: str) -> set[str]:
    """Compare checkout to a local base or the merge commit's first parent."""
    tests = {path.as_posix() for path in Path("tests").rglob("test_*.py")}
    diff = subprocess.run(
        ["git", "diff", "--no-renames", "--name-only", "-z", base, "--"],
        capture_output=True,
        text=True,
        check=False,
    )
    if diff.returncode:
        return tests
    return affected(diff.stdout.rstrip("\0").split("\0"), tests)
