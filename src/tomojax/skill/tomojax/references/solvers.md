# Direct inverses and matched projection

## Choosing an iterative solver and stopping rule

Unpenalized CGLS and SIRT have no image-space regularizer: running them for hundreds of updates continues to lower the fitted residual while fitting measurement noise and discretization error. Stopping early acts as their regularization. With `iterations` omitted, each iterative solver uses one of three stopping behaviors:

| Solver | Default stopping rule | Work cap / budget | Fixed budget or plain path |
| --- | --- | --- | --- |
| `fista` | Proximal-gradient noise-score stop (`tv_weight=None`, `tolerance=None`) | Up to 200 updates | Pass explicit `tv_weight`, `tolerance=0`, or `iterations=N` |
| `cgls` | Held-out stop on two halves of the views, averaged (when unpenalized and `tolerance=None`) | Up to 50 updates per half | Pass `iterations=N`, explicit tolerance, or `damping` / `gradient_damping` |
| `sirt` (`subsets=1`) | Projection-discrepancy stop; FISTA momentum on unless `relaxation` is set above 1 | Up to 50 sweeps | Pass `iterations=N` (plain sweeps; add `acceleration=True` for momentum) or `SIRTConfig(acceleration=False)` for plain automatic SIRT |
| `sirt` (`subsets > 1`), `mlem` | Fixed sweep budget (no momentum) | 50 sweeps | Pass `iterations=N` |
| `spdhg` | Block budget scales with view count | ceil(600 × √B) updates for B blocks | Pass `iterations=N` |
| `cgls_multires` | Explicit per-level budgets (`(32, 16)`), numerical stopping per level | Per-level budgets | Pass `iterations_per_level=(...)` |

Inspect `info` after an automatic iterative run (MCP results put every scalar field at the top level and include the stopping summary in the text):

- `termination`: `"held_out_prediction"` (CGLS) when each half stopped where it best predicted views held out from the other half, `"projection_discrepancy"` (SIRT) or `"noise_score"` (FISTA) when the solver stopped at the estimated error level, `"objective_tolerance"` (FISTA with an explicit `tolerance`), `"iteration_limit"` when the budget ended the run, or `"converged"`, `"roundoff_limit"`, or `"numerical_breakdown"` for CGLS. `early_stop` is `False` when the cap was exhausted.
- `effective_iterations`, plus `resolved_tv_weight`, `effective_tv_weight`, `noise_score_rms`, `slab_stopping` (on banded automatic axial solves), and `loss_full_view_interval` (on dense axial bands) for FISTA (`spdhg` uses the same isolated-voxel noise calibration when `tv_weight=None` and reports `resolved_tv_weight` and `effective_tv_weight`), `halves` (each half's record) for automatic CGLS, or `measurement_noise_rms`, `projection_error_rms`, `pre_update_residual_rms` and resolved `acceleration` for SIRT, plus `slab_stopping` on independent axial SIRT slabs.

On real scans, motion, scatter, calibration bias, and correlated detector errors often leave SIRT's projection residual above `projection_error_rms` at 50 sweeps, so `termination="iteration_limit"` is expected there; CGLS's held-out views carry those errors and stop it. Check the slices before raising `iterations`, or switch to `fista` when noise needs explicit TV regularization. To replay an automatic SIRT run, pass both `iterations` and `acceleration` from `info`. On matching axial parallel scans, repeat the original FISTA settings to reproduce each band’s TV weight and stopping update.

For an unposed, unrolled axial parallel scan whose grid matches the detector rows one-to-one with `data_term="absolute"`, default automatic `fista` (`tv_weight=None`) calibrates TV noise on native detector neighborhoods from a fixed acquisition-wide sample and solves only the overlapping 32-plane bands containing requested slices (reusing full-data gradients across rotating angle groups between full-view checks on dense scans), so each trial slice matches the whole volume. On a full-turn laminography scan, default automatic `fista` fits a coarse background through the full depth (reading all detector rows) and refines only the native-resolution bands containing requested slices, extending each band sideways by the distance a ray travels across it (up to the edge of the coarse model) so fine structure just outside the output stays out of neighboring slice edges and trials match the whole volume. Fixed-iteration `fista` with an explicit `tv_weight` (positive or `0`) and no objective-tolerance early stopping (`tolerance` omitted or `0`, or `patience=0`) also calibrates TV contrast and step size from one fixed acquisition-wide sample (midpoints of up to 16 equal row intervals and up to 256 equal view intervals across all detector columns) and holds only the selected span plus `iterations * tv_prox_iterations` TV neighbor rows on each side (`0` when `tv_weight=0`). Per-view contrast, explicit weight with objective-tolerance stopping (positive `tolerance` with positive `patience`), per-view poses, rolled detectors, non-matching axial grids, cone beam, and explicit-weight laminography still need the full scan.

## Truncated and region-of-interest scans

When the object extends past the detector edges, all seven reconstruction methods model the exterior by default (`exterior="cylinder"`). `fourier`, `fbp`, and cone-beam FDK continue each detector row past its outer edges before filtering, as the projection of a uniform cylinder about the rotation axis fitted to the row's edge values (on an offset full turn, an edge covered by opposing views continues as zero). Rows ending at zero continue as zero, so contained objects reconstruct unchanged. On rolled detectors, `fourier`, `fbp`, and FDK filter along physical horizontal detector lines (quarter turns permute axes directly; other roll angles use cubic resampling), with FBP fitting each horizontal line's exterior cylinder once across all views and reading each native view batch once per slab, and FDK deriving angular weights and short-scan coverage from the effective source orbit (including pose-carried axial angles).

In `tj.reconstruct`, iterative solvers (`cgls`, `sirt`, `fista`, `spdhg`, `mlem`) estimate the contribution from outside the reconstruction grid with a coarse 20-iteration fit to the continued rows (skipped when detector edges are zero or every extended ray hits the grid, and reused by later solves of the same pixels and geometry in the session), scaled by one gain per fitted volume (one for a coupled cone-beam fit, and one per plane where axial planes are fitted independently, so a slice trial matches the whole volume). Before projecting that exterior onto the measured rays, TomoJAX averages the exterior attenuation in-plane at the angular resolution set by the fitted view spacing so few-view scans do not carry coarse-fit lattice artifacts into the fine solve. CGLS, SIRT, FISTA, and SPDHG subtract only that calibrated exterior contribution once before the fine solve, leaving interior material to the fine solver; MLEM adds its nonnegative estimate to the predicted counts in each update. An FBP or FDK warm start uses the same `exterior` setting. Set `exterior="zero"` in the method configuration (`FBPConfig`, `FDKConfig`, `FourierConfig`, `CGLSConfig`, `SIRTConfig`, `FISTAConfig`, `SPDHGConfig`, or `MLEMConfig`, or `config: {"exterior": "zero"}` with an explicit `method` in MCP) to assume zero beyond the detector and fit the original measurements directly. Direct solver calls below (`recon.cgls`, `recon.sirt`, `recon.fista`, `recon.spdhg`, `recon.mlem`) fit the arrays they receive without running the exterior estimate.

Every reconstruction carries `info["truncation"]` (`edge_ratio`, `outside_fraction`, `interior_shift`, `radius`, `field_of_view_radius`, where `field_of_view_radius` is the nearer edge, or the far edge on an offset axial parallel full turn, and the median over sampled horizontal chords on a rolled detector); iterative methods add `outside_grid`, `data_model` (`"continued_exterior"`, `"oblique_ray_background"`, or `"measured"`), and `background_treatment` (`"subtracted"`, `"additive_poisson"`, or `"none"`). Compare `interior_shift` with the contrast of interest: analytic continuation preserves fine detail inside the field of view, the absolute level depends on the cylinder model, non-cylindrical exteriors such as a square bar retain partial cupping and rim error, and a shorter automatically stopped iterative fit can recover less weak fine detail.

## Direct solver calls

With a parallel scan in `scan`, supply its projections in (view, v, u) order.
Call `scan.held().projections` for a raw scan before calling low-level solvers
(`fbp_host`, `fdk_host`, and `fourier` also read raw scans directly).
The iterative inverses return diagnostics alongside the image.

```python
from tomojax import recon
projections = scan.held().projections
args = (scan.geometry, scan.grid, scan.detector, projections)
coarse, history = recon.cgls_multires(*args, factors=(2, 1), iterations_per_level=(3, 3))
tv, info = recon.fista(*args, config=recon.FISTAConfig(iterations=5))
positive, info = recon.mlem(*args, config=recon.MLEMConfig(iterations=5))
relaxed, info = recon.sirt(*args, config=recon.SIRTConfig(iterations=5))
filtered = recon.fbp(*args)
host = recon.fbp_host(*args, config=recon.FBPHostConfig(slices_per_batch=4))
frequency = recon.fourier(*args)
```

For a circular cone-beam scan, build the arguments from that scan and run
`cone_volume = recon.fdk(*args, config=recon.FDKConfig())` or
`cone_host = recon.fdk_host(*args, config=recon.FDKHostConfig(slices_per_batch=4))`.

## Held-out detector columns

Use a solver with observation weights so the image fit never sees the held-out
columns. Freeze the guards before fitting and use unfiltered observations.

```python
from tomojax.evaluation import Split
projections = scan.held().projections
split = Split.detector(projections.shape, start=2, width=2, period=8, guard=1)
weights = np.broadcast_to(split.train, projections.shape).astype("float32")
x, info = recon.spdhg(*args, weights=weights, config=recon.SPDHGConfig(iterations=10))
operator = tj.Projector(scan.geometry)
prediction = operator(x)
gradient = operator.adjoint(prediction - projections)
score = split.score(prediction, projections)
(score.mse, score.relative_l2)
```

## Differentiable forward model

On an unrolled parallel detector, measure a translation along lab x. The
single pose direction is a derivative of translation per geometry length unit.

```python
import jax.numpy as jnp
from tomojax import forward, geometry
poses = geometry.stack_view_poses(scan.geometry, len(scan.angles))
target = jnp.asarray(scan.held().projections)
inputs = (x, poses, scan.grid, scan.detector)
predicted = forward.project_joseph(*inputs)
loss, gradients = forward.joseph_l2_value_and_grad(x, poses, target, scan.grid, scan.detector)
directions = jnp.zeros((*poses.shape, 1)).at[:, 0, 3, 0].set(1)
blocks = forward.joseph_pose_normal_equations(x, poses, directions, target, scan.grid, scan.detector)
```
