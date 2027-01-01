# Tests

Run `just pre-merge HEAD` on a clean checkout with an idle GPU. It runs two checks in parallel.

- `just merge-gate` hides GPUs on Linux and runs the CPU tests, package checks, proofs and Studio verification.
- `just test-cuda HEAD` runs the exclusive CUDA checks on the first visible card. Three pytest workers then share the GPU for the remaining CUDA and slow functional tests. At the same time, `just test-sharding` checks how TomoJAX divides work across four logical CPU devices.

Set `TOMOJAX_CUDA_WORKERS=1` to run the shared tests in one worker on a smaller card. JUnit reports go in `.artifacts/cuda/`. Omit the commit from `just test-cuda` to test local edits.

For releases, alignment memory planning and large-file storage, run `just merge-gate` and `just test-cuda-full HEAD`. The full CUDA run includes every test, including the cases already run on CPU. It measures cold GPU peaks before starting the shared workers. A separate process runs the storage tests one at a time alongside those workers.

On a host with two or more GPUs, `just test-cuda-multi HEAD` runs the device sharing tests alone. See [contributor checks](../CONTRIBUTING.md#run-checks).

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
- `cuda` runs the same test on CPU and CUDA. Use it when dispatch, placement or numerical behavior differs between the two.
- `slow` moves functional tests over about ten CPU seconds to the CUDA gate.
- `stress` reserves multi-GiB file transfers and cold GPU peak measurements for `just test-cuda-full`. Use `slow` with storage tests and `gpu` plus `fresh_gpu` with exclusive GPU probes.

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
