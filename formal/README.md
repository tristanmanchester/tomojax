# Formal verification

A backprojector can lose a detector row even when its inverse formula is correct on paper.
For a slope of `0.1f` and an offset of `-0.9f`, the forward calculation places row 9 just inside the support interval `(0, 2)`.
The inverse estimate starts at row 10. TomoJAX rechecks the boundary with the forward arithmetic and recovers row 9.
[Reproduce the example](#why-row-9-matters) with NumPy or run the test against the production code.

Lean 4 proves exact algebraic and geometric identities over the real numbers.
Z3 checks floating-point instructions, loop bounds, rounding budgets, and integer schedules by searching for counterexamples.
The suite also tests deliberately faulty variants and compares production code with independent calculations.

The checks fall into three levels of assurance:

- **Proved over `ℝ` (Lean 4):** exact identities and inequalities for the discrete math models, checked with no `sorry` or custom axioms.
- **Conditional or finite-range (Lean 4 and Z3):** rounding-aware and scheduling guarantees that hold when explicit arithmetic, range, or coverage conditions are met.
- **Empirically checked (CPU and GPU tests):** production code compared against independent dense matrices, exhaustive ray sums, finite differences, numerical equivalence baselines ([`tools/check_numerical_equivalence.py`](../tools/check_numerical_equivalence.py)), and full-scan GPU suites covering compiler code generation, device execution, and end-to-end reconstruction and alignment accuracy.

| Component | Tool | Scope | What must stay true |
| --- | --- | --- | --- |
| [Joseph interpolation](#joseph-adjointness) | Lean | Proved over `ℝ` | The backprojector is the transpose of the forward projector. |
| [Pose derivatives](#pose-derivatives) | Lean | Proved on smooth regions | The analytic Jacobian differentiates the discrete ray sum, including coordinate and path-length terms. |
| [Joseph detector bounds](#joseph-detector-bounds) | Lean and Z3 | Conditional | The outer box retains every contributing pixel when its margins cover the coordinate error. |
| [Rounded detector coordinates](#rounded-detector-coordinates) | Lean and Z3 | Conditional | A computable residual bound suffices for the actual padding on each detector axis of sheared maps. |
| [Cone axis and footprint](#cone-axis-and-footprint) | Lean and Z3 | Conditional | Certified tiles preserve the ray axis and cover the support within explicit rounding bounds. |
| [Cone-beam slab geometry](#cone-beam-slab-geometry) | Lean | Conditional | The projected corners bound every row reached inside a slab at positive depth. |
| [Slab assembly](#slab-assembly) | Lean | Conditional | Overlapping windows yield the full forward and transpose sums given coverage and scheduling. |
| [Signed cubic alignment](#signed-cubic-alignment) | Lean | Proved over `ℝ` | The initialization diagonal bounds the weighted normal matrix even with negative interpolation weights. |
| [Joint alignment](#joint-alignment-elimination-and-gauge-uniqueness) | Lean | Proved over `ℝ` | The two-pass solve satisfies the full equations, and constraints select one solution along each supplied gauge orbit. |
| [TV differences](#tv-differences) | Lean | Proved over `ℝ` | Divergence is the negative adjoint of the anisotropically scaled gradient, including on singleton axes. |
| [CGLS](#cgls) | Lean | Proved over `ℝ` | An unmodified matched step cannot increase the fitted residual norm in exact arithmetic. |
| [Opposite views](#opposite-views) | Lean | Proved over `ℝ` | Reflecting an unrolled parallel ray preserves its line; an off-midplane cone ray can miss it. |
| [Automatic SPDHG steps](#automatic-spdhg-step-sizes) | Lean | Proved over `ℝ` | Each block, including a short final block, satisfies the combined data and total variation (TV) bound. |
| [Rounded SPDHG steps](#rounded-spdhg-steps) | Lean and Z3 | Conditional | The `0.99` safety factor absorbs bounded rounding errors in sensitivities, scales, and stored steps. |
| [View sharing](#view-sharing) | Lean and Z3 | Proved over `ℝ` + Z3 | Weighted uneven view-shard reductions match single-device sums with global normalization and regularization applied once. |
| [Cone-beam `floor_split`](#cone-beam-floor-arithmetic) | Z3 | Finite range | Both floor outputs are exact for every binary32 input with magnitude below `2²²`. |
| [Joseph gather clipping](#joseph-gather-interval-clipping) | Z3 | Finite range | The row search terminates and retains every row in the rounded support interval. |
| [Cone-beam slab scheduling](#cone-beam-slab-ring-buffer) | Z3 | Integer schedule | Each covered row finishes once, and live rows never share a buffer slot. |

## Run the checks

Install `g++` for the host tests and [Elan](https://github.com/leanprover/elan) for Lean.
From the repository root, run `just setup` once to install the locked development dependencies, including `z3-solver`.
Then run the full set of checks on CPU.

```bash
just formal-check
```

The first run downloads the pinned Lean toolchain and compiled Mathlib dependencies.
The command also compares production code directly against independent dense matrices and exhaustive ray sums to confirm the implementation matches the proved models.
GPU execution and end-to-end reconstruction accuracy are verified by the separate [numerical and GPU suites](../CONTRIBUTING.md#run-checks).

| Command | When to use it | Automatic coverage |
| --- | --- | --- |
| `just formal-check` | After changing a verified operation. Runs Lean, Z3, and the CPU comparisons. | Run locally for the combined check. |
| `just z3-check` | Run the symbolic pytest modules, including the counterexamples. | `just test`, `just ci`, `just merge-gate`, and the CI test shards |
| `just lean-check` | Build the proofs, check their axioms, and test the faulty formulas. | `just merge-gate` and the [Lean CI job](../.github/workflows/ci.yml) |
| `just lean-cache` | Fetch compiled dependencies after adding Mathlib imports. | The Lean driver fetches them on a fresh setup. |

## Lean proofs

[TomoJAX.lean](TomoJAX.lean) checks the axioms used by the main results and their dependencies.
It allows only `propext`, `Classical.choice`, and `Quot.sound`. A `sorry` placeholder or a custom axiom fails the build.
CI caches the toolchain and Mathlib, then rebuilds TomoJAX's proofs.

After a successful build, [tools/check_lean.py](../tools/check_lean.py) changes one formula at a time in temporary copies.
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

### Pose derivatives

[Pose.lean](TomoJAX/Pose.lean) fixes the marching axis and varies the pose along any differentiable scalar curve.
For an origin `(a, b)` and direction `(u, v)` in voxel units, the crossing of plane `k` is `b + λv` with `λ = (k − a) / u`.
`crossing` gives its derivative `b′ + λv′ − (a′ + λu′) v / u`, applied to both transverse coordinates.
`squared` and `path` differentiate `√(Σᵢ (spacingᵢ dᵢ)²) / |u|`, including the direction-dependent numerator for cone rays (for parallel unit rays the physical numerator is 1).

`tapD` differentiates each linear and signed cubic tap, and `jacobian` proves a `HasDerivAt` statement for `Projector.forward` itself.
Each contribution differentiates both the transverse tap weights and the physical path length.

**Assumptions.** The grid is fixed with constant voxel values and zero extension, physical ray length is positive, and the marching component is nonzero with locally fixed sign.
At the evaluation point each transverse coordinate must lie strictly inside a cell so continuity keeps the floors locally constant.

**Knots and axis switches.** `knot` gives the two cell slopes for consecutive values `l, x, r` (including padded zeros): `x − l` and `r − x` for linear interpolation, and `(r − l) / 2` from both sides for cubic.
Because the floor convention selects the cell to the right of an integer coordinate, that branch slope need not be a two-sided derivative for linear interpolation.
Changing the dominant axis can also change the quadrature.
A [single-voxel example](../tests/test_formal_pose.py) gives left and right slopes `−5√2 / 8` and `−9√2 / 8` as the direction crosses `(1, 1, 0)`.

**Production comparison.** [The pose tests](../tests/test_formal_pose.py) sum a distance kernel over voxels in float64 using physical detector points and perturbed rigid transforms, comparing central differences in all six pose coordinates against parallel linear/cubic pose columns and the cone projection JVP (including CUDA when available).
The proof starts from differentiable ray inputs; the tests exercise the pose-to-ray map and the production kernels.

**Deliberate mutation.** Replace the path-length derivative term `tap c b i * tap c e j * dp` with `0`.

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
The next check covers accumulated error for sheared maps under an explicit condition.

**Deliberate mutations and CPU replay.** Lean rejects subtracting the second absolute coefficient in the width.
Z3 finds a missed pixel when the padding is zero. The test compiles the original header and a temporary copy with `mu` and `mv` removed.
On each detector axis the original agrees with the exhaustive ray sum, while the modified copy loses the contribution.

### Rounded detector coordinates

[Coverage.inverse and Coverage.rounded](TomoJAX/Coverage.lean) work with the stored two-by-two forward matrix `A` and inverse `B`.
For a run, let `H` bound the absolute rounded plane offsets `h`, and `T` bound the absolute transverse voxel indices.
The endpoints suffice because the rounded multiply and add for each offset are monotone in the plane index.
The forward and inverse use the same `h`. There is no need to reconstruct an ideal offset.
Use componentwise absolute values and inequalities, `ε = 2⁻²⁴`, `gₙ = (1+ε)ⁿ−1`, detector index maxima `P`, and radius `r`.

- The rounded forward coordinate differs from `A p + h` by at most `E(P) = g₃ |A| P + ε H`.
- The inverse residual is at most `L(P) = |I−BA| P + |B| E(P)`. The off-diagonal terms include leakage between detector axes.
- Set `M = |B| (T+H)` and `W = r |B| (1,1)ᵀ`. Any contributing pixel must already satisfy `p ≤ M+W+L(P)`. This gives a tighter input `P′ = min(P, M+W+L(P))` for the same bound.

A contributing coordinate lies within `r` of the voxel, so its rounded magnitude is at most `Q = T + r`.
Work backwards through the two additions. Before the final rounding the magnitude is at most `D = Q / (1−ε)`.
Removing the shared offset and undoing the previous rounding bounds the sum of the two rounded products by `S = (D + H) / (1−ε)`.
The products contribute at most `ε |A| P′` of error. The additions contribute at most `ε (S + D)`.
This gives a tighter bound when large terms cancel near the edge of the volume.

**Sufficient condition and limits.** In `L(P′)`, use the smaller of `E(P′)` and `ε (|A| P′ + S + D)` in each plane coordinate.
On each detector axis, check `L(P′) ≤ 10 ε (M + W + 1)`.
The center error is at most `g₃ M` and the width error at most `ε W`.
The [Z3 models](../tests/test_formal_rounding.py) account for roundoff in the positive sum used for the `16 ε` padding and in the two final additions or subtractions, so the outer bounds cover the center error, support width, and inverse residual before integer conversion.
These real error bounds assume round-to-nearest with finite, normal or exact results, exactly represented indices, and in-range integer conversions. The certificate is a sufficient condition: any lattice passing it is guaranteed complete pixel coverage.

**Z3 and CPU replay.** Z3 checks the error bound for a contributing coordinate under the rounding assumptions above.
The test evaluates the condition with exact rational arithmetic on stored float32 coefficients for a 4096 × 3072 detector.
It checks four consecutive voxels at 27 positions on a 2048³ grid, for each integer view angle from 0° through 359° and both interpolation radii.
These tests sample one laminography geometry. TomoJAX does not evaluate this condition when loading a scan.
A separate IEEE binary32 model enumerates both coordinates symbolically on a fixed sheared 16 × 16 lattice, including the determinant, reciprocal divisions, offsets, centers, widths, and padding.
Removing the cross-axis width loses a pixel on each axis for both radii, and the tests replay those witnesses through the compiled gather header.

### Cone axis and footprint

[The CUDA cone kernels](../src/tomojax/core/cone_kernels.cu) choose the largest absolute direction component in voxel units, with the smaller index winning a tie.
[Z3](../tests/test_formal_rounding.py) verifies that the run predicate matches that tie-breaking rule on all three axes.
For `axis_uniform`, the winning component must keep the same sign `s` at all tile corners so that both signed gaps `s rₐ ± rᵦ` are affine in the detector coordinates; interpolating along each axis then preserves a strict lower bound.
Testing absolute values alone would accept endpoints `(±1, 0.5)` whose midpoint switches to the other axis.

For exactly represented pixel indices under the rounding model above, take `S` to be the sum of absolute source, detector origin, and maximum pixel displacement terms over all components.
At most five rounded operations per component bound the gap error by `2 g₅ S`.
The check allows a stored size as low as `(1 − ε)¹⁴ S` plus rounding in the gap subtraction, so a measured minimum above `2⁻¹⁵` times that stored size leaves enough margin for both corners and interior rays.
The same margin governs the [separable-view check](../src/tomojax/core/_cone_coefficients.py), where each column has fixed lateral components and affine height.
Without that margin, subtracting the source before adding the last row could give `31.999998 < 32` where CUDA's fused multiply-add followed by subtraction gave `32.000004 > 32`.
The shortcut then selected the separable path even though the last ray needed a different marching axis.
[The regression](../tests/test_formal_pose.py) keeps borderline views on per-ray axis selection.

**Footprint.** For a fixed-sign denominator, orient depth positively and apply the affine box theorem to the tile expanded by one tap ([`Coverage.footprint`](TomoJAX/Coverage.lean)).
Inclusive floor and ceiling retain each contributing integer pixel whenever the corner error plus the forward-to-inverse pixel discrepancy is strictly below 1.
When the computed depth interval contains zero, the source-plane fallback keeps the entire per-axis box.
For a sufficient corner certificate, take `D = n · (corner − source)`, detector plane constant `h`, and either detector dual vector `Aᵤ`; require the sum of absolute terms of `D` to be at most `4|D|`, and both the additive pixel offset and `|h / D| Σᵢ |Aᵤᵢ (cornerᵢ − sourceᵢ)|` to be at most `65536`.
Z3 then bounds the corner error below 0.25 pixel. This condition excludes unresolved depth signs.

**Assumptions and empirical checks.** [The compiled host test](../tests/test_formal_cone.py) checks these conditions on tilted views, evaluates every ray against the tile decision, and verifies both inverse coordinates against sampled pixels within `0.001` pixel; it also exercises sign changes, adjacent floats at ties, partial tiles, and the source-plane fallback.
The host replay substitutes a rounded reciprocal for device assembly and assumes the initial per-axis box contains all contributing pixels; compiled GPU execution and fixed-point accumulation are exercised directly by the [CUDA cone transpose tests](../tests/test_cuda_cone_transpose.py).

**Single-slice fan beams.** When a single detector row projects one slice and the two accumulator planes fit the scratch limit, [the CUDA kernel](../src/tomojax/core/cone_kernels.cu) visits every ray directly.
It uses the same per-ray axis and path length in both directions. For a lateral marching axis, zero extension leaves one vertical weight `max(1 − |z|, 0)`. A z-dominant ray samples one xy plane.
The real-arithmetic [adjoint identity](#joseph-adjointness) applies to these weights.
The [dense transpose test](../tests/test_cuda_cone_transpose.py) and [boundary and accumulation tests](../tests/test_cone_packets.py) check the compiled kernels, including signed sums and ties.
Integer accumulation is deterministic. Its scaling uses the fact that each ray contributes at most once to each voxel and its step length is at most √3 times the largest voxel pitch. The proof does not cover rounding to fixed point.

**Deliberate mutation.** Change the lower inclusive bound in `Coverage.footprint` from `⌊lo⌋ ≤ pixel` to strict `⌊lo⌋ < pixel`.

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

### Slab assembly

[`Coverage.assemble`](TomoJAX/Coverage.lean) connects the corner windows to the full forward and transpose operators for any partition of voxels (including a short final slab), any sweep permutation, and overlapping detector windows.
For each nonzero matrix entry, `reaches` requires a crossing inside the expanded slab satisfying the geometric conditions above, or the full-detector fallback.
`member` proves that its row lies in the planned window, and the [ring-buffer schedule](#cone-beam-slab-ring-buffer) delivers each window's rows once (possibly after widening).
The forward sum then includes every voxel contribution once via its owning slab, and the transpose sums the window of each voxel's owner because terms outside it vanish.

**One-row allowance.** For a reference numerator and depth `n₀ = p d₀`, perturbations bounded by `eₙ, e_d` suffice if `eₙ + |p| e_d ≤ d` at actual positive depth `d` (`Coverage.ratio`).
`Coverage.displaced` extends this to an imperfect reference line: with numerator and depth coefficient vectors `a, b`, coordinate errors `δᵢ`, and reference mismatch `η ≥ |n₀ − p d₀|`, the row error is bounded by `(η + Σᵢ |aᵢ − p bᵢ| δᵢ) / d`.

**Assumptions and empirical checks.** [The host replay](../tests/test_formal_cone.py) evaluates this bound in world coordinates against the stored lab frame for the contributing crossings in four tilted views and requires it to stay below `0.001` row.
The equality theorem assumes identical matrix coefficients in both assemblies; rounding after shifting the slab origin or detector row can change those coefficients and is checked separately by the [production sweep tests](../tests/test_cone_host_slabs.py).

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

**Scope.** Uniqueness holds along the supplied gauge directions `G` ([other physical ambiguities](../docs/known-limitations.md#alignment)); floating-point conditioning and outer-loop convergence are tested empirically in the alignment suite.

**CPU comparisons.** The [alignment tests](../tests/test_alignment_fit.py) compare `MotionPrior.factor` and `MotionPrior.solve` with dense float64 constrained solves for parallel and cone geometries, including independent views with zero coupling weights.
A [rigid gauge test](../tests/test_joint_cone.py) checks that the pose changes cancel a common change of object coordinates in all six rigid degrees of freedom.

**Deliberate mutation.** Change the downward pass from `J b + T z` to `J b - T z`.

### TV differences

[`Operators.tvAdjoint`](TomoJAX/Operators.lean) proves `⟨grad u, p⟩ = −⟨u, div p⟩` over `ℝ` for every finite grid with arbitrary per-axis scales.
A cyclic shift indexes the next voxel, with the last outgoing edge of each line masked before taking differences or moving flux back, so boundary wraparound cannot occur.
On a singleton axis both terms vanish.

**CPU comparison and deliberate mutation.** [The incidence matrix test](../tests/test_numerical_engines.py) checks every entry of `grad3` and `div3` in both storage orders with unequal scales and arbitrary terminal flux.
Lean rejects changing the forward difference `c * (u (next i) - u i)` to a sum `c * (u (next i) + u i)`.

### CGLS

[`Operators.cgls`](TomoJAX/Operators.lean) takes `r = y − Ax`, `g = Aᵀr`, and `q = Ap` for a matched finite real matrix, starting from `p = g`.
Given `⟨g, p⟩ = ‖g‖²` and `‖q‖² > 0`, the step `α = ‖g‖² / ‖q‖²` makes `r′ = r − αq` orthogonal to `q`, lowers the squared fitted residual by `α ‖g‖²`, and preserves `⟨g′, p′⟩ = ‖g′‖²` for `p′ = g′ + βp` (including the standard `β = ‖g′‖² / ‖g‖²` when `g ≠ 0`).

**Scope.** The theorem proves non-increasing fitted residual norm until stationarity or breakdown for unmodified matched steps in exact arithmetic. Image error, held-out stopping, and floating-point roundoff are verified by the numerical suite.

**CPU comparison and deliberate mutation.** [The dense comparison](../tests/test_formal_operators.py) recomputes the fitted residual across three production iterates and checks that tripling each step increases it.
Lean rejects reversing the residual update from `r i - α * q i` to `r i + α * q i`.

### Opposite views

[`Mirror.opposed`](TomoJAX/Mirror.lean) uses detector coordinate `u = (j − mid) pitch + offset`.
For a stationary unrolled parallel scan, reflecting about `mid − offset / pitch` negates `u`; advancing 180° and reversing the beam parameter traces the same object-space line at the same height.
[`Mirror.cone`](TomoJAX/Mirror.lean) gives an off-midplane cone counterexample: for opposite sources at `y = ±2` and a central detector column at height 1 (source-to-detector distance 4), the two rays sit at heights `3/4` and `1/4` at `y = 1`, and only height 0 produces identical lines.

**Assumptions and limits.** The identity applies to exact opposing rays on an unrolled parallel detector. The proof excludes fractional-column interpolation, angular resampling, detector response estimation, and motion.
On an evenly sampled full turn, [`Rings`](../src/tomojax/corrections/_rings.py) compares opposite angular arcs. On a partial turn it can still use measured pairs, such as the two endpoints of an inclusive 0°–180° scan.
Both comparisons require a stationary parallel scan with `detector_roll == 0`. On a rolled detector, reflected columns in the same row can sample different heights.

**CPU comparison and deliberate mutation.** [The ray test](../tests/test_formal_operators.py) checks these coordinates, the sign of a nonzero center offset, and a rolled parallel counterexample.
Lean rejects flipping the reflection axis sign from `mid - offset / pitch` to `mid + offset / pitch`.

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
Signed cubic interpolation and manual step overrides fall outside the theorem. Step-size stability holds analytically; convergence speed and reconstruction accuracy are measured in the benchmark suite.

**CPU comparison.** The [solver test](../tests/test_solver_runtime.py) runs SPDHG on a shifted, anisotropic laminography grid.
It checks both the scalar bound and the largest eigenvalue of the combined matrix for each block, including the one-view final block.

**Deliberate mutation.** Double the TV dual step by replacing `length * ratio / (2 * peak)` with `length * ratio / peak`.

### Rounded SPDHG steps

[`RoundedSteps.stable`](TomoJAX/RoundedSteps.lean) applies the nominal step formulas (`RoundedSteps.nominal`) to measured row and column maxima `R, B`.
For a nonnegative block, take `f = 201 / 200 = 1.005`. The exact row and column maxima must be at most `f R` and `f B`.
If the stored nonnegative primal and dual steps each grow by at most a factor of `f` and the squared TV-difference bound grows by at most `f²`, the combined operator factor is at most `f⁴ × 0.99² < 1`.

`sensitivity` gives one sufficient condition for a nonnegative sum: each term retains at least `(1 − 2⁻²⁴)ᵏ` of its contribution for rounding depth `k ≤ 83,000`, independent of how many terms the matrix contains.

**Assumptions and limits.** This bound is conditional on nonnegative linear weights and does not establish that every GPU accumulator satisfies the depth condition; cancellation, changed interpolation weights, and fixed-point truncation require separate bounds or direct checks.

**Z3, CPU comparison, and deliberate mutation.** [Z3](../tests/test_formal_rounding.py) checks the scalar rounding allowance for normal or exact operations with common calibration inputs and the shifted final-block mask for partial trailing blocks.
[The dense test](../tests/test_solver_runtime.py) compares the measured maxima against float64 sums of the stored entries, recomputes all three steps, and checks the largest eigenvalue after FP32 casts on all three blocks.
Lean rejects raising `f` from `201/200` (`1.005`) to `101/100` (`1.01`).

### View sharing

[`Operators.shards`](TomoJAX/Operators.lean) models multi-device view sharding by partitioning detector samples according to their view's owner.
It proves exact equality over `ℝ` of the weighted least-squares objective and each gradient component for arbitrary finite partitions, including uneven shard sizes: each sample contributes `wᵢ rᵢ² / 2` and `wᵢ rᵢ Jᵢⱼ`, with one global normalization and the regularizer and its gradient added once after reduction.

**Assumptions and limits.** Residuals, weights, and Jacobian entries for a view must agree across layouts, and padding must contribute zero.
Taking a mean of local shard means can change the objective and gradient when shard sizes or weights differ.
Floating-point reduction order across devices can still change low bits.

**Z3, multi-device comparison, and deliberate mutation.** [Z3](../tests/test_formal_rounding.py) checks that ceiling division assigns every real view to exactly one shard and local slot. Rounding down can lose the last view.
[The multi-device test](../tests/test_solver_runtime.py) distributes five views across two devices and compares weighted and unweighted objectives and gradients against a single dense matrix.
The test uses two GPUs when available. For `just formal-check`, [pytest](../tests/conftest.py) defaults to four virtual CPU devices and the test uses the first two.
Lean rejects dropping `weight i *` from the per-sample reduction.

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

#### Why the second loop matters

With the same slope, offset `-0.9000001f`, and support `(-1, 1)`, row 19 lands just below 1.
The inverse estimate gives an exclusive stop of 19. The second loop moves it to 20.
`test_crossing_loop_mutations` compiles two temporary copies of the production header, disabling one correction loop in each.
Each copy must drop the corresponding single-pixel contribution while the original must match the exhaustive sum.
On CUDA, `test_cuda_rounded_crossing_matches_forward_tap` compares the forward and transpose weights at both edges.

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

Look for these rejections in a successful `just lean-check` run.

```text
Projector rejected 'if i = 1 then 1-t else 0'
Bounds rejected '(|a.ib| - |a.ic|) * r'
Slabs rejected '⌈hi⌉ + 1'
Majorizer rejected 'K i p * A p j'
Alignment rejected 'J *ᵥ b - T *ᵥ parent.solve'
Steps rejected 'length * ratio / peak'
Pose rejected '0'
Operators rejected 'c * (u (next i) + u i)'
Operators rejected 'fun i => r i +'
Coverage rejected '⌊lo⌋ < pixel ∧ pixel ≤ ⌈hi⌉'
Operators rejected 'f i'
Mirror rejected 'mid + offset / pitch'
RoundedSteps rejected '101/100'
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
