# tomojax.core

## Purpose

`tomojax.core` owns TomoJAX's low-level numerical foundation. Its public package
root intentionally exposes only shared runtime primitives, while the package also
contains the geometry contracts, projector kernels, validation helpers, backend
policy, and multiresolution utilities used by higher-level domains.

Higher-level packages should treat `tomojax.core` as the implementation owner for
the base math and execution contracts. Product-facing APIs are layered in
`tomojax.geometry`, `tomojax.forward`, `tomojax.recon`, `tomojax.alignment`, and
`tomojax.io`.

## Public API

The `tomojax.core` package root remains deliberately small:

- `setup_logging(level="INFO")`
- `log_jax_env()`
- `format_duration(seconds)`

Numerical foundations are imported by their owning modules rather than re-exported
from the root:

- `tomojax.core.geometry`: canonical geometry dataclasses, transforms, axis
  utilities, view construction, and shared grid-origin helpers. Public geometry
  packages build on these contracts.
- `tomojax.core.joseph` and `tomojax.core.cone`: the plane-sampled projector and
  its exact transpose, the JAX reference for parallel beams, laminography and
  cone beams. The reference Joseph transpose recomputes interpolation indices
  and weights per plane instead of saving a ray-by-plane tape.
- `tomojax.core.cuda_projector`: the CUDA kernels of the Joseph projector and
  their JAX bindings. They are performance implementations, not a separate
  public domain API.
- `tomojax.core.validation`: shape, dtype, and geometry validation shared across
  numerical modules.
- `tomojax.core.backend_policy`: backend normalization and provenance helpers.
- `tomojax.core.multires`: multiresolution scheduling primitives consumed by
  alignment and reconstruction orchestration.
- `tomojax.core.hardening`: the single-material beam hardening curve, a
  positive mixture of exponentials, with its inverse and its fit to path
  lengths, used by `tomojax.corrections.BeamHardening`.
- `tomojax.core.checkpoint`: atomic directory-based checkpoint store, periodic
  save schedule, main-thread `SIGTERM` handling, saving on a watch's cancel,
  loop/slab helpers used by `tj.reconstruct` and
  `tj.align`, raw-source recipe fingerprinting without fitting detector rows
  first, and `describe`, the run and saves a checkpoint holds.

## Dependencies

`tomojax.core` may depend on standard library modules, NumPy and JAX. It must not depend on alignment, reconstruction,
datasets, I/O, or CLI packages. Optional backend discovery belongs in
`tomojax.backends`; core projector code may call those resolvers, but higher
workflow policy stays outside core.

## Invariants

- Public imports go through `tomojax.core`, not private `_logging`.
- Missing CUDA dependencies must not prevent CPU/reference execution.
- Geometry and projector contracts are source-level foundations for the rest of
  the package, but the core root should not become a broad facade for them.
- CUDA implementations must be optional fast paths with explicit fallback
  reasons; unexpected kernel errors should not be silently swallowed.
- Public volume arrays are `(z, y, x)`. Resident CUDA cone solvers may use a
  private z-contiguous representation, with matching projector, transpose and
  pose derivatives. Boundary permutations allocate one output and a bounded
  shared-memory tile, rather than volume-sized autotuning trials.
- Domain orchestration belongs outside core. Core modules should expose reusable
  math and validation primitives, not alignment, reconstruction, data-loading, or
  CLI workflows.

## Tests

Core contracts are covered through focused subsystem tests rather than a single
core-only suite:

- `tests/test_geometry_math.py` covers geometry math helpers.
- `tests/test_cuda_kernel_sources.py` covers optional CUDA kernel contracts
  and resolver import behavior.
- `tests/test_numerical_engines.py` and `tests/test_recon_workflows.py` cover
  projector behavior through forward and reconstruction workflows.
- `tests/test_product_surface.py` checks the public root import surface.
