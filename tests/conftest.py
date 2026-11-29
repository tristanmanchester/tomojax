from collections.abc import Iterator
from itertools import islice
import os
from pathlib import Path
import sys
import zlib

import pytest

if os.environ.get("JAX_PLATFORMS") == "cpu":
    # Several CPU devices, so tests can share views among devices (test_devices.py).
    os.environ.setdefault("JAX_NUM_CPU_DEVICES", "4")

if worker := os.environ.get("PYTEST_XDIST_WORKER"):
    count = int(os.environ["PYTEST_XDIST_WORKER_COUNT"])
    if sys.platform == "linux":
        # XLA sizes its thread pool to the CPUs the process may run on. Give each
        # Linux worker a share of the cores so its pool leaves room for its peers.
        cores = sorted(os.sched_getaffinity(0))
        index = int(worker.removeprefix("gw"))
        os.sched_setaffinity(0, cores[index % len(cores) :: count] or cores)
    if os.environ.get("JAX_PLATFORMS") != "cpu":
        # Bound each worker's JAX pool on the shared GPU. Contexts, CuPy and
        # library workspaces also need device memory outside these pools.
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", f"{0.7 / count:.3f}")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Start the slow tests first, and skip ``gpu``-marked tests without a CUDA device."""
    if shard := os.environ.get("TOMOJAX_TEST_SHARD"):
        # "2/4": hosted CI splits the suite among jobs, each taking the tests whose name
        # hashes to its number.
        index, count = (int(part) for part in shard.split("/"))
        mine = [zlib.crc32(item.nodeid.encode()) % count == index - 1 for item in items]
        config.hook.pytest_deselected(
            items=[item for item, keep in zip(items, mine, strict=True) if not keep]
        )
        items[:] = [item for item, keep in zip(items, mine, strict=True) if keep]
    # Work stealing initially divides the collection into equally sized queues.
    # Start each queue with a share of the slow cases. Keep other tests together
    # in collection order so each worker can reuse its fixtures and JAX programs.
    count = 1
    if os.environ.get("JAX_PLATFORMS") != "cpu":
        count = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
    slow = [item for item in items if item.get_closest_marker("slow")]
    if slow:
        fast = (item for item in items if not item.get_closest_marker("slow"))
        ordered = []
        for remaining in range(count, 0, -1):
            size = (len(items) - len(ordered)) // remaining
            batch = slow[remaining - 1 :: count]
            ordered.extend(batch)
            ordered.extend(islice(fast, size - len(batch)))
        items[:] = ordered
    import jax

    if jax.default_backend() == "gpu":
        return
    skip = pytest.mark.skip(reason="requires CUDA")
    for item in items:
        if item.get_closest_marker("gpu") is not None:
            item.add_marker(skip)


@pytest.fixture(autouse=True, scope="module")
def _release_compiled_programs() -> Iterator[None]:
    """Drop each module's compiled programs once it finishes.

    One process compiling the whole suite's programs ends in XLA's CPU compiler
    crashing late in the run; the persistent cache still makes recompiling cheap.
    """
    yield
    import jax

    jax.clear_caches()
    # Return the freed heap to the system: glibc otherwise keeps several GB of
    # per-module scratch, so one process grows by the sum of every module's peak.
    if sys.platform == "linux":
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)


@pytest.fixture(params=["gpu", "cpu"])
def projector_device(request):
    """Exercise both lowerings on a CUDA host, without changing its default backend."""
    import jax

    if jax.default_backend() != "gpu":
        pytest.skip("requires a CUDA host")
    device = jax.devices(request.param)[0]
    with jax.default_device(device):
        yield device
