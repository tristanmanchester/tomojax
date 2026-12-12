# Formal checks

Run `just formal-check` to check all six cases and compare the models with
production operators on CPU. Install the locked development dependencies
with `just setup`, plus g++ and [Elan](https://github.com/leanprover/elan).
The first Lean run downloads the pinned toolchain and Mathlib dependencies.

* `just z3-check` runs the symbolic tests and counterexamples. Standard pytest
  discovery includes these in `just test`, the merge gate and the CI shards.
* `just lean-check` runs in `just merge-gate` and a dedicated CI job. The job
  caches the toolchain and dependencies and rebuilds TomoJAX's proofs.
  Run `just lean-cache` after adding Mathlib imports to fetch compiled modules.

## Lean proofs

[The root module](TomoJAX.lean) checks the axioms used transitively by the
results. It permits only propositional extensionality, classical choice and
quotient soundness. A proof placeholder or a new axiom fails the build.

[The check driver](../tools/check_lean.py) then changes one formula per
module in temporary copies. Lean must reject a reversed linear interpolation
weight, a sign error in the spline response and a doubled TV dual step.
If a formula moves or changes, update its mutation with the proof.

* [Joseph projection](TomoJAX/Projector.lean) — `Projector.clipped` proves
  the inner-product identity over the reals for finite rays and voxels.
  The forward operator marches through planes and samples the linear or
  signed cubic stencil with zero extension. The gather evaluates distance
  kernels at each voxel. Each ray supplies the same plane coordinates and
  path weight to both algorithms. A gather may prune pixels provided it
  covers the open support rectangle of each voxel. The CPU tests compare
  the JAX pair with an independent ray matrix and the compiled gather
  header with exhaustive sums.
* [Joint alignment](TomoJAX/Alignment.lean) — `Alignment.eliminate` proves
  equivalence of the full and reduced block equations for an invertible
  pivot. `root` and `join` construct a verified solver for any finite stack
  of spline levels. Each join proves the upward transfer and downward
  response solve the original coupled equations, given a symmetric
  incoming stiffness and a symmetric two-sided pivot inverse. `gauge`
  proves uniqueness within an orbit if the constraints invert the supplied
  gauge directions and the observable annihilates them. Real scans can
  have additional ambiguities. The tests compare the production solve with
  a dense constrained system and check rigid coordinate cancellation.
* [Automatic SPDHG steps](TomoJAX/Steps.lean) — `Steps.automatic` proves
  the combined data and TV quadratic form is bounded by 0.99² times the
  squared norm of the input. It assumes nonnegative block entries, valid
  row and column bounds, uniform sampling, and positive length and scale
  bounds. It covers anisotropic differences, missing boundary edges and a
  shorter final block. The test checks the reported steps against the
  scalar bound and the largest eigenvalue for each block. This result
  excludes manual overrides and makes no claim about stopping accuracy.

## Z3 checks

* [Cone FP32 floor](../tests/test_formal_cuda.py) — the test reads the constants
  and checks the instruction sequence in `floor_split`. For every binary32
  input with |x| < 2²², Z3 checks both floor outputs and signed subtraction
  overflow under the specified rounding modes. The two signs of zero are
  numerically equal. Replacing downward rounding with nearest exposes a
  counterexample.
* [Gather clipping](../tests/test_formal_cuda.py) — the search may start anywhere
  inside its inclusive index bounds. Given finite monotone rounded coordinates,
  the loop invariants and decreasing distances establish termination at the
  required crossing, including plateaus. The interval checks cover both signs,
  zero slope and the endpoint shortcuts. With slope 0.1, the inverse-only
  estimate can skip row 9. The test replays the solver's witness against
  `clip_coordinate` in the production header. The outer inverse-coordinate
  bounding box and its roundoff margins remain separate assumptions.
* [Cone slab ring](../tests/test_formal_slabs.py) — the integer checks cover
  window widening, row completion, live-slot separation and wraparound.
  They assume valid geometric windows and the planner's capacity rule.
  The production planner and sweep also run on all 2,000 ordered triples
  of nonempty windows on four rows across both height modes, using a small
  matrix operator. Removing one ring row corrupts a solver-generated case.
  Real cone and segmented sweeps are compared with the full normal operator.

When changing a formula or loop, update the corresponding model and replay
its production comparisons. Lean checks the mathematical definitions and Z3
checks the encoded instructions or invariants. Neither verifies the CUDA
compiler, every device execution, or floating-point accuracy of a complete
reconstruction. Keep the numerical equivalence and GPU checks for changes
to production computation.
