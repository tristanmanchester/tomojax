# Formal verification

A backprojector can lose a detector row even when its inverse formula is correct on paper.
For a slope of `0.1f` and an offset of `-0.9f`, the forward calculation places row 9 just inside the support interval `(0, 2)`.
The inverse estimate starts at row 10. TomoJAX rechecks the boundary with the forward arithmetic and recovers row 9.
[Reproduce the example](#why-row-9-matters) with NumPy or run the test against the production code.

TomoJAX checks nine properties. Lean 4 proves the algebra and geometry over the real numbers.
Z3 searches for counterexamples to statements about floating-point instructions, loop bounds, and integer schedules.
Each check includes a deliberately faulty variant that the tests must catch.

| Component | Tool | What must stay true |
| --- | --- | --- |
| [Joseph interpolation](#joseph-adjointness) | Lean | The backprojector is the transpose of the forward projector. |
| [Joseph detector bounds](#joseph-detector-bounds) | Lean and Z3 | The outer box retains every contributing pixel when its margins cover the coordinate error. |
| [Cone-beam slab geometry](#cone-beam-slab-geometry) | Lean | The projected corners bound every row reached inside a slab at positive depth. |
| [Signed cubic alignment](#signed-cubic-alignment) | Lean | The diagonal used for initialization bounds the weighted normal matrix even with negative interpolation weights. |
| [Joint alignment](#joint-alignment-elimination-and-gauge-uniqueness) | Lean | The two-pass solve satisfies the full equations. The constraints select one solution along each supplied gauge orbit. |
| [Automatic SPDHG steps](#automatic-spdhg-step-sizes) | Lean | Each block satisfies the combined data and total variation (TV) bound. |
| [Cone-beam `floor_split`](#cone-beam-floor-arithmetic) | Z3 | Both floor outputs are correct for every binary32 input with magnitude below `2²²`. |
| [Joseph gather clipping](#joseph-gather-interval-clipping) | Z3 | The search terminates and retains every row in the rounded support interval. |
| [Cone-beam slab scheduling](#cone-beam-slab-ring-buffer) | Z3 | Each covered row finishes once, and live rows never share a buffer slot. |

## Run the checks

Install `g++` for the host tests and [Elan](https://github.com/leanprover/elan) for Lean.
From the repository root, run `just setup` once to install the locked development dependencies, including `z3-solver`.
Then run the full set of checks on CPU.

```bash
just formal-check
```

The first run downloads the pinned Lean toolchain and compiled Mathlib dependencies.
The command also compares production code with independent references, including dense matrices and exhaustive ray sums.
These comparisons help catch differences between the model and the implementation.
The proofs assume the conditions listed below. They leave CUDA compilation, device execution, and the accuracy of complete reconstructions to separate [numerical and GPU checks](../CONTRIBUTING.md#run-checks).

| Command | When to use it | Automatic coverage |
| --- | --- | --- |
| `just formal-check` | After editing any of the nine cases. Runs Lean, Z3, and the CPU comparisons. | Run locally for the combined check. |
| `just z3-check` | Run the two symbolic pytest modules, including the counterexamples. | `just test`, `just ci`, `just merge-gate`, and the CI test shards |
| `just lean-check` | Build the proofs, check their axioms, and test six faulty formulas. | `just merge-gate` and the [Lean CI job](../.github/workflows/ci.yml) |
| `just lean-cache` | Fetch compiled dependencies after adding Mathlib imports. | The Lean driver fetches them on a fresh setup. |

## Lean proofs

[TomoJAX.lean](TomoJAX.lean) checks the axioms used by the main results and their dependencies.
It allows only `propext`, `Classical.choice`, and `Quot.sound`. A `sorry` placeholder or a custom axiom fails the build.
CI caches the toolchain and Mathlib, then rebuilds TomoJAX's proofs.

After a successful build, [tools/check_lean.py](../tools/check_lean.py) changes one formula per module in temporary copies.
Lean must report an unsolved goal or the expected failure of the arithmetic tactic for that proof.
A syntax error or missing import fails the check.

### Joseph adjointness

The forward projector samples a volume along rays. The backprojector gathers contributions from those rays at each voxel.
For iterative solvers to use the pair as `A` and `Aᵀ`, both directions must give the same weight to each ray–voxel pair.

[Projector.lean](TomoJAX/Projector.lean) models Joseph projection with zero extension outside the volume.
It covers linear interpolation (radius 1) and signed cubic interpolation (radius 2).

- `weights` and `stencil` prove that the forward stencil taps at offsets `{-1, 0, 1, 2}` from `⌊q⌋` equal the distance kernel `kernel cubic |q - b|` used by voxel-driven gathers.
- `expand`, `adjoint`, and `clipped` prove the inner-product identity `∑_p forward(x, p) · y_p = ∑_v x_v · gather(y, v)` over `ℝ` for finite rays and voxels, provided each voxel's candidate pixel set `visits v` covers its open support rectangle `(b_v - radius, b_v + radius) × (c_v - radius, c_v + radius)`. Implementations may overestimate the rectangle, including on an entire voxel tile, without breaking adjointness.

**Assumptions.** Both operators use the same plane coordinates and path weights.
The [clipping check](#joseph-gather-interval-clipping) covers the one-dimensional row search.
The [outer box proof](#joseph-detector-bounds) supplies the coverage condition for two-dimensional pruning.

**CPU comparisons.** The [projector tests](../tests/test_joseph_projector.py) compare the JAX pair with an independent physical ray matrix and check the inner-product identity.
The [host tests](../tests/test_joseph_gather_host.py) compile the production [gather header](../src/tomojax/core/joseph_gather.cuh) with `g++` and compare the results bit for bit with exhaustive float32 ray sums.
They cover runs of one to four voxels, both detector layouts, and linear, cubic, absolute-weight, and `Z_FAST` configurations.

**Deliberate mutation.** Reverse the linear weight at offset 1 from `t` to `1-t`.

### Joseph detector bounds

Before the row search, [`gather_view`](../src/tomojax/core/joseph_gather.cuh) bounds a voxel run on both detector axes.
If an outer edge cuts off a pixel, the row search never gets a chance to recover it.

[Bounds.lean](TomoJAX/Bounds.lean) treats one detector axis at a time.
Let `(ib, ic)` be a nonzero row of the inverse plane map and `r` the interpolation radius.
Moving by less than `r` in both plane coordinates moves the detector position by less than `r (|ib| + |ic|)`.
`contains` proves that expanding the range of voxel centers by this width and the error margin, then applying the kernel's floor, ceiling, and detector limits, retains the pixel.
`boxed` applies that result on both axes to prove the transpose identity via `Projector.clipped`.

**Assumptions.** The center range encloses each projected voxel center and the padding covers the inverse map's residual in detector pixels.
An exact inverse has zero residual. The [Z3 tests](../tests/test_formal_cuda.py) check two aspects of float32 arithmetic.

- If the unpadded edge has magnitude at most `scale` and `1 ≤ scale ≤ 2³⁰`, adding or subtracting `8 × 2⁻²³ × scale` moves the edge outward by at least eight representable values. The test counts the two zeros as one value.
- For a single voxel at coordinate `r`, pitch `0.1f`, and no shear, the padded interval retains every supported pixel for both radii, all 256 indices from 0 to 255, and every binary32 offset.

The first check measures the final expansion. The second includes the forward and inverse rounding in that geometry.
Accumulated error for arbitrary sheared maps still needs numerical testing.

**Deliberate mutations and CPU replay.** Lean rejects subtracting the second absolute coefficient in the width.
Z3 finds a missed pixel when the padding is zero. The test compiles the original header and a temporary copy with `mu` and `mv` removed.
On each detector axis the original agrees with the exhaustive ray sum, while the modified copy loses the contribution.

### Cone-beam slab geometry

The [slab planner](../src/tomojax/recon/_cone_slabs.py) expands each slab by one voxel to include the reach of linear interpolation.
It projects just eight corners per view. A missing row here would be missing from the [ring buffer](#cone-beam-slab-ring-buffer) even if the schedule were perfect.

[Slabs.lean](TomoJAX/Slabs.lean) writes the projected row as `n / d`, where the numerator and oriented depth are affine in the box coordinates.
For positive depth, the row lies in `[lo, hi]` exactly when `lo d ≤ n ≤ hi d`.
These inequalities and positive depth extend from the corners to every point in the box by interpolation along each axis.
`covers` then proves inclusion in the clamped, half-open integer window. If a corner reaches or crosses the source plane, the planner keeps the full detector.

**Assumptions.** The expanded slab contains the contributing sample, the corner bounds hold in every view, and the discrepancy between the projected and actual row is at most one row in the positive-depth case.
The proof leaves the numerical accuracy of the frame and pose calculations to the [CPU tests](../tests/test_cone_host_slabs.py).
They check exact windows for a simple geometry, exercise the source-plane fallback, and project slabs of ones through tilted views to locate all contributing rows before the planner widens the windows.

**Deliberate mutation.** Change the exclusive stop from `ceil(hi) + 2` to `ceil(hi) + 1`.
When `hi` is an integer, the shorter window excludes the last row allowed by the error margin.

### Signed cubic alignment

A ray halfway between two voxels can have cubic weights `[-1, 9, 9, -1] / 16`.
For a unit signal at the first voxel, the squared response is `1/256`.
Using signed row sums gives a supposed upper bound of `−1/16`. The [alignment code](../src/tomojax/alignment/_joint/_projection.py) uses absolute weights and gets `5/64`.

[Majorizer.lean](TomoJAX/Majorizer.lean) proves the bound for any finite signed projection matrix `A`, entrywise nonnegative residual filter `K`, and diagonal weights `W ≥ 0`.
With `B = K |A|`, the entries of `B` dominate `|K A|`.
For every direction `x`, the diagonal matrix `D = diag(Bᵀ W B 1)` satisfies `xᵀ (K A)ᵀ W (K A) x ≤ xᵀ D x`.
This bounds the quadratic term used for initialization. The proof excludes any extra signed filtering and convergence of the nonlinear fit.

**Deliberate mutation and CPU replay.** Replace `|A|` with `A` in the bound.
The [alignment tests](../tests/test_joint_cone.py) reproduce the four-voxel example with both absolute-weight flags off.
They also compare the production diagonal with a dense filtered matrix and check the smallest eigenvalue of the difference.

### Joint alignment elimination and gauge uniqueness

In joint alignment, a common motion of the object and the views can leave the measurements unchanged.
A gauge constraint picks one representative from these equivalent poses.
The [two-pass spline solver](../src/tomojax/alignment/_joint/_spline_solve.py) must preserve these constraints as it eliminates variables and recovers the fitted poses.

[Alignment.lean](TomoJAX/Alignment.lean) connects the two passes to the original equations.

- `jump` completes the square in the auxiliary endpoint force `t`. Maximizing over `t` gives the jump energy `s² (r - l)² / 2`, including when the link weight `s²` is zero.
- `eliminate` proves that block Gaussian elimination onto the Schur complement is equivalent to the full coupled system whenever the pivot block `P` has a two-sided inverse `U` (allowing indefinite KKT pivots that include constraint multipliers).
- `root` and `join` construct a verified two-pass solver (`Level K`) for any finite stack of spline levels. Given a symmetric incoming stiffness `K` (`Kᵀ = K`) and a symmetric two-sided pivot inverse `U` (`Uᵀ = U`), `join` proves that upward transfer `Tᵀ b` and downward recovery `J b + T z` (with `T = A - B U C`, `J = B U Bᵀ`, and coupled cross-block `C = C₀ + Bᵀ K A`) solve the original coupled equations.
- `gauge` proves that if `C G` has a two-sided inverse and an observable `M` satisfies `M G = 0`, every orbit `x + G t` meets the constraint surface `C y = 0` at a unique point `y` with `M y = M x`.

**Limits.** The proof gives uniqueness only along the supplied directions `G`. A real scan may have [other ambiguities](../docs/known-limitations.md#alignment).
The result leaves floating-point conditioning and convergence of the outer alignment loop open.

**CPU comparisons.** The [alignment tests](../tests/test_alignment_fit.py) compare `MotionPrior.factor` and `MotionPrior.solve` with dense float64 constrained solves for parallel and cone geometries, including independent views with zero coupling weights.
A [rigid gauge test](../tests/test_joint_cone.py) checks that the pose changes cancel a common change of object coordinates in all six rigid degrees of freedom.

**Deliberate mutation.** Change the downward pass from `J b + T z` to `J b - T z`.

### Automatic SPDHG step sizes

Stochastic primal-dual hybrid gradient (SPDHG) updates one data block at a time.
An oversized step can violate the bound for a single block, even if the final block has fewer views.
TomoJAX [chooses scalar steps](../src/tomojax/recon/_spdhg_steps.py) from row and column sums without running power iterations.

[Steps.lean](TomoJAX/Steps.lean) combines a bound on the projection matrix `A` with a bound on the squared finite differences `tv(x)` used for TV regularization.

- `schur` proves `‖A x‖² ≤ R B ‖x‖²` for any matrix with nonnegative entries, row sums `≤ R`, and column sums `≤ B`.
- `differences` proves `tv(x) ≤ 4 (∑_d c_d²) ‖x‖²` for anisotropic finite differences restricted to interior edges (omitting missing boundary edges).
- `automatic` combines these inequalities. With `blocks` equally likely data blocks, the primal step `τ` and dual steps `σ_data` and `σ_tv` satisfy
  `τ (σ_data · blocks · ‖A x‖² + σ_tv · tv(x)) ≤ 0.99² ‖x‖²` for every `x` and each block `A`.

**Assumptions.** Each block has nonnegative entries and valid row and column bounds.
The proof requires positive `path`, `peak`, `blocks`, and `length`, nonnegative `B`, `weight`, and `ratio`, and `0 ≤ c_d ≤ peak`.
It covers the zero-denominator fallback (`length²`) and a shorter final block because it counts only actual rows.
Signed cubic interpolation and manual step overrides fall outside the theorem. The bound alone gives no guarantee of convergence or stopping accuracy.

**CPU comparison.** The [solver test](../tests/test_solver_runtime.py) runs SPDHG on a shifted, anisotropic laminography grid.
It checks both the scalar bound and the largest eigenvalue of the combined matrix for each block, including the one-view final block.

**Deliberate mutation.** Double the TV dual step by replacing `length * ratio / (2 * peak)` with `length * ratio / peak`.

## Z3 checks

[The shared `prove` helper](../tests/formal_z3.py) asks Z3 for an input that violates the property under its assumptions.
The check passes only when Z3 rules out such an input (`unsat`). For a deliberately faulty variant, the test instead requires a counterexample (`sat`).

### Cone-beam floor arithmetic

The [cone-beam backprojector](../src/tomojax/core/cone_kernels.cu) needs the floor of a sample coordinate twice, as an integer voxel index and as a float for interpolation.
An off-by-one error can send a contribution to the wrong voxel.
To compute both outputs, `floor_split` adds `12582912.f` with downward rounding.
It subtracts the same constant with round-to-nearest to recover the float and subtracts `0x4B400000` from the intermediate bit pattern to recover the integer.

[`test_floor_split`](../tests/test_formal_cuda.py) checks the instruction sequence in the CUDA source and reads both constants from it.
Z3 checks the following properties for every IEEE 754 binary32 input with `|x| < 2²²`.

1. The float equals `floor(x)` numerically. Positive and negative zero compare equal.
2. The signed 32-bit subtraction stays in range.
3. The integer equals the exact integer value of `floor(x)`.

That range contains **2,499,805,184 bit patterns**, counting both signs of zero.
There are two signs, 149 possible stored exponents (0 through 148), and `2²³` possible values of the fraction field per sign and exponent.
Z3 reasons about them symbolically. The guarantee covers the modeled instructions within that range. It leaves out compiler transformations and device execution.

**Deliberate mutation.** Replace downward rounding with round-to-nearest-even in the addition.
Z3 finds an input between 0 and 1 for which the modified calculation returns 1 and the correct floor is 0.

### Joseph gather interval clipping

In [Joseph backprojection](../src/tomojax/core/joseph_gather.cuh), `clip_coordinate` narrows the detector rows that a group of voxels needs to visit.
Dropping a row that carried a nonzero forward weight would break the transpose identity.

[The clipping tests](../tests/test_formal_cuda.py) split the argument into two parts.

- `test_coordinate_crossing` assumes finite, monotone rounded coordinates. Adjacent rows may round to the same value.
  Starting anywhere in `[first, stop]`, each correction loop moves closer to its bound and the search ends at the exact crossing.
  The check covers both slope signs and strict and inclusive comparisons.
- `test_clip_coordinate` combines the crossings with the endpoint shortcuts and the zero-slope branch.
  For a row with coordinate range `[low, high]`, the clip keeps it exactly when `high > lower` and `low < upper`.
  This retains every voxel contribution strictly inside the support radius, provided the tile bounds contain the voxel's support.

**CPU comparison.** The [host test](../tests/test_joseph_gather_host.py) evaluates every row of 2,048 intervals and compares the results with the compiled `clip_coordinate`.
The cases include rounded plateaus near `2²³` and tiny slopes down to `±1e-40`.
The [detector bounds check](#joseph-detector-bounds) covers the earlier pruning step.

#### Why row 9 matters

The deliberate mutation removes both correction loops and trusts the inverse estimate alone.
Consider rows 0 through 15, with slope `0.1f`, offset `-0.9f`, and open support interval `(0, 2)`.

- Going forward, `0.1f × 9` rounds to the next float above `0.9f`. After adding the offset the coordinate is `2⁻²⁴`, just inside the interval.
- Going backward, the reciprocal slope rounds to `10.0f` and `0.9f × 10.0f` rounds to `9.0f`. For a strict lower bound, the inverse estimate starts at `floor(9) + 1 = 10`.

Run this snippet to see both results in float32.

```bash
uv run --no-sync python - <<'PYTHON'
import numpy as np

slope = np.float32(0.1)
inverse = np.float32(1.0) / slope
target = np.float32(0.9)
q_row = slope * np.float32(9)
inverse_first = int(np.floor(target * inverse)) + 1

print(f"target       = {target:.10g}")
print(f"slope * 9    = {q_row:.10g}")
print(f"distance     = {q_row - target:.7g}")
print(f"inverse clip = {inverse_first}")
PYTHON
```

The positive distance shows why row 9 contributes.

```text
target       = 0.8999999762
slope * 9    = 0.9000000358
distance     = 5.960464e-08
inverse clip = 10
```

To have Z3 find the counterexample and replay it against the production header, run the focused test.

```bash
JAX_PLATFORMS=cpu uv run --no-sync pytest -q tests/test_formal_cuda.py -k test_inverse_only_misses_a_ray
```

The header uses 10 as a starting point. The first loop evaluates row 9 with the forward arithmetic and moves the start back one row.
The test expects `[9, 16)` in all four host builds.

### Cone-beam slab ring buffer

The [cone-beam slab sweep](../src/tomojax/recon/_cone_slabs.py) streams a volume in slabs and reuses a circular buffer of detector rows.
A row can have contributions from several slabs. The sweep must finish it only after the last contribution arrives and keep it until the last slab that needs it has backprojected.

[The slab tests](../tests/test_formal_slabs.py) check four integer properties.

- `test_window_widening` checks that widening preserves the order of the starts and stops and retains every row of the original windows, including with `common_height`.
- `test_sweep_step` checks that each row in the current window below the finished frontier has already been processed.
  The sweep projects all contributors before finishing a row, and later projections cannot write into finished rows.
- `test_live_slots` checks that distinct live rows have distinct slots.
  For slab `k`, let `last` be the final slab starting before `stop(k)` in sweep order.
  The planner reserves at least `stop(last) - first(k)` rows, enough to hold the live span.
- `test_wrap` checks that splitting a window across the end of the buffer still maps every row to the correct slot.

**Assumptions.** The [geometric windows](#cone-beam-slab-geometry) cover every row that a slab can reach.
The sweep uses the capacity from `plan_slabs`. The integer checks leave I/O outside the model.

**CPU comparisons.** `test_production_schedules` runs the production planner and sweep with a small matrix operator.
A four-row detector has ten nonempty windows. Taking every ordered triple in both height modes gives 2,000 schedules.
The test checks the contributors to each row and the transposed results.
[The cone tests](../tests/test_cone_host_slabs.py) also compare cone and segmented-orbit sweeps with full-volume projection followed by backprojection.

**Deliberate mutation.** Shorten the ring by one row.
For example, the windows `[0, 2)` and `[1, 3)` each fit in two slots, but their live span needs three.
In two slots, rows 0 and 2 collide. `test_short_ring_witness` replays a solver-generated example on `Sweep` and requires the smaller ring to fail with `wrong contributors`.

## Diagnose a failed check

Look for these six rejections in a successful `just lean-check` run.

```text
Projector rejected 'if i = 1 then 1-t else 0'
Bounds rejected '(|a.ib| - |a.ic|) * r'
Slabs rejected '⌈hi⌉ + 1'
Majorizer rejected 'K i p * A p j'
Alignment rejected 'J *ᵥ b - T *ᵥ parent.solve'
Steps rejected 'length * ratio / peak'
```

| Symptom | What to check |
| --- | --- |
| `depends on unexpected axiom` | Look for a placeholder such as `sorry` or a new axiom in the theorem's dependencies. |
| `Update the ... mutation for the current formula` | The replacement must match exactly once. Update `MUTATIONS` in [the Lean driver](../tools/check_lean.py) with the proof. |
| `accepted the incorrect formula` | Check whether the theorem constrains the changed expression. If Lean reports a syntax or import error instead, fix the mutation so it reaches the proof. |
| Z3 prints a model | Replay the values to distinguish a broken invariant from a missing assumption. |
| Z3 returns `unknown` | Read the reason in the assertion. Each `prove` call has a 30-second timeout. |
| `update the floor_split model for the new CUDA instructions` | Update the source pattern and Z3 operations together, including the rounding modes. |

When changing a formula or loop, update the matching proof or model, its assumptions, and the faulty variant.
Run `just formal-check` to compare the revised model with production behavior.
For numerical changes, save a baseline **before** editing and run the [equivalence check](../tools/check_numerical_equivalence.py) afterward.
For GPU changes, also run `just test-cuda HEAD` on the committed revision as described in [Contributing](../CONTRIBUTING.md#run-checks).
