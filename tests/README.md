# Tests

Run the CPU suite with `just test` and the local CPU merge gate with
`just merge-gate` (which hides GPUs via bubblewrap on Linux and renders Studio
screenshots through Mesa lavapipe).

Run `just test-cuda` with an idle local GPU. It checks the CUDA backend, runs
the memory probes on the first visible card, then runs the remaining tests in
one process with all selected cards visible. The JUnit reports go in
`.artifacts/cuda/`. The final pass runs `just test-sharding`, so a single-card
machine still exercises the slow alignment fits across four logical CPU devices.

On a host with two or more GPUs, `just test-cuda-multi` runs the device sharing
tests alone. Both CUDA commands accept a commit to check against a clean checkout.
See [contributor checks](../CONTRIBUTING.md#run-checks).

## Hosted CPU tests

CI collects the full CPU selection once and shares the plan and a standalone
Rust worker with every shard. The planner uses durations from the last successful
CPU run on main. Without timings, each case starts with equal weight. Small
parametrized families stay together so JAX can reuse compiled functions.
A shard fails if its collection differs from the plan.

Each shard also reports which tests a path-based selection would have run and
lists failures it would have missed. This is observation only. Every case in
the CPU selection still runs. Shared files and unknown paths select everything.

To inspect a local split, set `TOMOJAX_TEST_SHARD=1/4` when running pytest.
Set `TOMOJAX_TEST_REPORT` to a temporary JSON path to collect timings, including
setup and teardown. To reuse a worker, set `TOMOJAX_TEST_WORKER` to the absolute
path of the matching `tomojax-worker` executable. The CLI launcher also looks
for that filename on PATH. With no shared executable, the tests build locally.

## Select a focused check

- `surface` marks explicit public API, CLI, IO/preprocessing, simulation, angle
  sidecar, and alignment-fit contract modules. It is not applied to the whole suite.
  `just surface-check` runs this set excluding numerical and GPU-marked cases.
- `numerical` identifies reconstruction/alignment checks that may compile JAX
  kernels. `just test` runs every CPU test (`not gpu`), including cases marked
  both `numerical` and `slow`; `just merge-gate` runs `ci-tests`
  (`not gpu and not slow`).
- `gpu` requires real accelerator execution; ordinary CPU runs cannot validate it.
- `fresh_gpu` marks GPU tests that need an exclusive card and a clean allocator
  state. They run before the rest of the CUDA suite.
- `multi_device` marks tests that distribute work or check placement across devices.
  Add `gpu` too when the test requires physical GPUs.
- `cuda` and `slow` further describe applicable tests; use the full suite before
  inferring that a focused selection covers an implementation change.

## What the suite checks

Public tests cover module imports and dependency boundaries, CLI routing and
output contracts, NeXus/HDF5/TIFF roundtrips, flat/dark correction, acquisition
ordering, physical metadata, and deterministic simulation.

Numerical tests check independent analytic or dense references, forward/adjoint
consistency, physical geometry, interpolation boundaries, gradients, iterative
convergence, active alignment parameters, bordered solves, and geometry replay. GPU tests compare
real CUDA implementations with their references. See [benchmarks](../bench/README.md)
for performance comparisons.

Hypothesis generates geometries, subgrids and sequences of scan edits in
`test_properties.py`. The scan model tracks the original views and pixel centers
through each edit and save. In `test_checkpoint.py` and `test_export_resume.py`,
generated retries check which work survives interruption and whether the final
volume matches an uninterrupted run. Hypothesis prints a reduced failing example
that you can keep as an `@example` regression.

`test_gui_worker.py` pauses a worker to try every ordering of two plane requests
and a handle close, on shared and separate display channels. `test_surface_parity.py`
runs the same requests through Python, the CLI, `tomojax serve` and MCP, then
compares the saved results or the parameter each interface rejected.

The source and installed-wheel smoke checks exercise the same CLI path:
`simulate`, `reconstruct`, and `inspect --preview-dir` (verifying the three
central PNG previews). The wheel check runs in a fresh environment outside the
checkout.
