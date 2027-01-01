# TomoJAX

TomoJAX is a general tomography library: parallel-beam, cone-beam and
laminography projection, reconstruction and alignment, in JAX with CUDA
kernels. The aim is to be faster and more accurate than ASTRA and TIGRE on
real scans while `tj.load`, `tj.reconstruct` and `tj.align` just work.

## Constraints

- Keep the backprojector the exact transpose of the forward projector.
- Improvements must be general, not tuned to one benchmark, phantom or dataset.
- A faster or lower-residual result only counts once the reconstruction or pose
  error has been checked too: `tools/check_numerical_equivalence.py` compares
  both with a baseline saved before the change.
- Results must match to a precision that matters physically, not bit for bit: a
  difference below the equivalence check's tolerance is no difference.
- Real data is within a few orders of magnitude of 1 in sensible units; do not
  engineer for values like 1e-30 or 1e30.
- Fix a method that gets a case wrong; do not detect the case and bypass it
  ("Fix the method, don't wrap it" in CONTRIBUTING.md). Prefer deletion or
  simplification over defensive guards, especially when bad inputs already fail
  clearly.
- Start review with deterministic checks. Limit prose review to one or two rounds.

## Checks

- Start with `just fast-check`. It runs Ruff, ty, import checks, architecture
  tests, solver mutations, CPU shard tests and wire drift checks in parallel.
  Use `just edit-check` for Ruff and ty between edits. `just surface-check`
  exercises the CLI, accelerator smoke checks and public surface tests.
- Run `just formal-check` when changing Joseph interpolation, pose derivatives,
  detector bounds or clipping, `floor_split`, cone axis/footprint pruning, cone
  slab geometry, assembly or scheduling, alignment elimination, gauges or
  majorizers, TV differences, CGLS steps, opposite-view mirror logic, automatic
  or rounded SPDHG steps, or multi-device view sharding.
  Keep the [Lean proofs and Z3 models](formal/README.md)
  in sync with the mathematics, including their assumptions, counterexamples
  and production comparisons. Z3 runs in pytest. The merge gate and CI also
  check Lean and require each deliberate mutation to fail.
- Run `just guardrails` after intentional API changes or ratchet decreases.
  Regenerate wire files in order with `uv run python tools/build_wire_options.py`
  then `uv run python tools/build_wire_schemas.py`; `--check` on either reports
  drift without writing.
- Run the tests your change touches, on GPU for GPU changes. Before merging
  into main, run `just pre-merge HEAD` on a clean checkout. This runs the CPU
  gate (`just merge-gate`) and `just test-cuda HEAD` in parallel, including
  slow alignment fits and CPU sharding. For releases, alignment memory planning
  and large-file storage changes, run `just merge-gate` and `just test-cuda-full HEAD`
  to include cold GPU peaks and multi-GiB storage checks. Use `just test-cuda-multi HEAD`
  on a host with at least two GPUs to check transfers between cards. Hand off a ready commit.

## Studio

`just studio-check` runs `cargo fmt --check`, Clippy with `-D warnings`,
`cargo test`, and the live-worker workflows on Rust 1.99.1 with GPUs hidden. For project, protocol, job and preview logic,
`cargo test --manifest-path studio/Cargo.toml -p studio-core` takes seconds and
builds no window, GPU or HDF5 library. After a visual change run `just studio-verify`,
which builds Studio and captures each workspace headless into
`.artifacts/studio-snap/`, and look at the images.
[Studio verification](studio/README.md#verification) · [Studio architecture](studio/ARCHITECTURE.md)

See the [architecture map](docs/architecture-map.md), [conventions](CONTRIBUTING.md),
[measurements](docs/measurements.md) and [benchmark drivers](bench/).

Say what changed and how it was checked in a few plain sentences. Evidence
(logs, scripts, archived results) stays out of the repository.
