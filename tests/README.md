# Tests

Run the CPU suite with `just test` and the local CPU merge gate with
`just merge-gate` (which hides GPUs via bubblewrap on Linux and renders Studio
screenshots through Mesa lavapipe).
Run `just test-cuda COMMIT` from the checkout to submit the GPU suite to Diamond.
Each shard first runs its `fresh_gpu` cases on an exclusive card. The shared
pass sees all allocated devices for multi-GPU operations. The default request
uses two V100S cards and twelve CPUs. `just test-cuda COMMIT 4` requests a whole
node. The command prints test failures and returns the job's exit status.
See [contributor checks](../CONTRIBUTING.md#run-checks).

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
  state; `just test-cuda` runs them before the shared multi-GPU pass.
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
