# Scope and physical boundaries

This page states the physical assumptions of tomography reconstruction and alignment alongside TomoJAX's current solver, hardware, and format boundaries, so you know exactly what each model assumes and when to switch settings.

## Reconstruction and regularization

- **Laminography missing cone:** In tilted-axis laminography, a cone of frequencies around the rotation axis is physically unmeasured. FBP reconstructs every measured frequency cleanly while leaving that cone empty, elongating features along the axis. Nonnegative FISTA-TV recovers part of the missing cone from volume bounds and total variation:

  ![A sandstone slab in laminography: in-plane slices and vertical sections of the truth, FBP and FISTA-TV. In the FBP section the grains are smeared along the axis and the slab has no top or bottom; FISTA-TV restores the slab's faces.](images/rock-missing-cone.png)

  On a simulated 0.28 mm sandstone slab in 35° laminography (720 views), nonnegative FISTA-TV cuts relative error inside the slab from **0.555** (FBP) to **0.137**, restoring the top and bottom slab faces while slightly smoothing the finest grains:

  ```bash
  uv run python examples/gallery/rock_missing_cone.py rock-missing-cone.png
  ```

- **Phase-contrast fringes under FISTA-TV:** Total variation smooths bright/dark propagation phase-contrast fringe pairs into bands, whereas FBP preserves them. Use FBP (or `Paganin` phase retrieval before iterative reconstruction) on propagation phase-contrast scans, and align before comparing solvers so motion blur is not mistaken for regularization.
- **Automatic TV calibration (FISTA-TV and SPDHG-TV):** Automatic `tv_weight` and FISTA's noise-score stopping model independent detector noise and roughly uniform voxel coverage. Remove coherent detector artifacts first with `Rings()`, and pass an explicit `tv_weight` when targeting a specific specimen contrast or resolution. SPDHG uses the same isolated-voxel noise calibration for `tv_weight=None` with a fixed block budget (`ceil(600 × √B)` updates for `B` view blocks); its automatic step-size guarantee covers nonnegative linear weights under bounded rounding ([rounded SPDHG steps](../formal/README.md#rounded-spdhg-steps)).
- **Automatic SIRT stopping:** Full-data SIRT stops when the projection residual RMS reaches an estimate of detector noise plus linear-interpolation sampling error (capped at 50 sweeps, with FISTA momentum enabled unless `relaxation > 1`; plain full-data SIRT defaults to `relaxation=1.75`). When real-scan motion, scatter, or calibration bias keeps the residual above that local noise floor past 50 sweeps, SIRT finishes at the cap (`termination="iteration_limit"`). Pass an explicit `iterations=` to run a custom budget, or switch to `fista` for explicit TV regularization.
- **FDK geometry scope:** FDK is an exact circular-orbit inverse in the midplane and develops cone-angle artifacts away from the midplane at wide cone angles. Use an iterative solver (`cgls`, `fista`, `sirt`) for wide cones or multi-orbit scans.
- **Objects wider than the detector (local tomography):** Unmeasured rays beyond the detector leave a smooth background degree of freedom. By default (`exterior="cylinder"`), analytic methods continue each detector row as a uniform cylinder about the rotation axis and iterative methods subtract (or, for MLEM, add) a calibrated coarse exterior projection.
  - Inside the field of view, analytic continuation preserves edges, local contrast, and fine detail while keeping the interior level within **1%** for a body 15% wider than the field of view, within **3%** for a tube or wide plate, and within **6%** for a body 3× wider than the field of view (with bowl error under 4%).
  - Strongly non-cylindrical exteriors whose corners leave the field only in some views (such as a square bar) retain partial cupping and rim error; pass `exterior="zero"` in any solver config to assume zero outside the detector. See [truncated scans](quickstart.md#truncated-and-region-of-interest-scans).
- **Fourier-slice inverse (`fourier`):** Designed for axial parallel half turns and full turns (including offset-detector full turns, rolled detectors, nonuniform angles, and per-view axial `z` rotations and translations). Tilted axes, out-of-plane pose rotations, and differentiable projection use `fbp` or iterative solvers. Setting `filter="ramp"` (or `"hann"`, `"shepp-logan"`) matches FBP's detector response while keeping Fourier speed.
- **No naive projection-MSE cross-validation:** Fixed-budget held-out projection MSE systematically over- or under-iterates by 1.4×–3.3× on real scans with correlated noise or truncation ([stopping-rule limits](held-out-evaluation.md#stopping-rule-limits)). TomoJAX instead uses split-half held-out stopping for default unpenalized `cgls` and noise-calibrated automatic stopping for `fista` and `sirt`.

## Alignment

See [align a scan](align-a-scan.md#check-the-result) for choosing `fit=` parameters and verifying results.

- **Rigid-body motion model:** `tj.align` models rigid object motion per view. Deforming samples or independently moving parts are tracked by their rigid average.
- **Unobservable global gauge:** A global rigid shift of the object (and, in parallel beam, a constant translation traded against `Detector.center`; in 6-DOF cone beam, a common scale) leaves projections invariant. Gauge constraints select a unique representative along the supplied nullspace directions ([gauge uniqueness](../formal/README.md#joint-alignment-elimination-and-gauge-uniqueness)); remove one common rigid transform before comparing pose tables.
- **Fixed encoder angles:** `"rotations"` fits the two wobble components of the rotation axis while keeping each view's recorded encoder angle fixed.
- **Obstructions crossing the field of view:** On densely sampled scans, the joint fit automatically downweights column-wide changes shared across distant detector rows so a rig or strut crossing the beam stays out of the pose fit. On sparser scans, inspect views flagged in `result.info["disturbed_views"]` and pass confirmed intervals to `AlignConfig(exclude_views=...)`. Pose increments are interpolated across excluded gaps. See [inspect an object crossing the field of view](align-a-scan.md#inspect-an-object-crossing-the-field-of-view).
- **Parallel half-turn tilt and periodic samples:** In parallel-beam tomography, axis tilt is weakly separated from translations—use `fit="translations"` (and `"roll"` for height-dependent blur) rather than adding `"tilt"`. On periodic samples such as TEM grids, avoid unnecessary `"rotations"` degrees of freedom.
- **Laminography free tilt on featureless wide plates:** Fitting `"tilt"` relies on texture or edges inside the working depth range. On a smooth plate wider than the field with no texture or edge in view, declare the known instrument tilt in the geometry and omit `"tilt"` from `fit`, or pass an explicit `grid=` spanning the plate's depth.
- **Cone-beam calibration scope:** Joint alignment fits detector center (`u`, `v`), detector roll, and shared axis tilt. Source distances, detector pitch/yaw, and detector warp stay fixed at their declared values.
- **Offset parallel full turns:** Direct full-turn center finding requires angle-dependent sample structure in the shared overlap strip (for example, 31.5 px of overlap placed the axis within 0.18 px in 2,560-column porous-cylinder simulations). If the rotation axis lies outside the detector, no view measures the central disk (`central_gap_px` in `inspect`). Direct center finding requires an unrolled detector.
- **Direct vs joint vs pair-only center finding:** `fit="center"` uses the direct full-width estimator on unposed, unrolled, well-sampled axial parallel scans (and warns if full-turn opposing-ray `agreement < 0.5`, such as a laminography scan opened as parallel). Other geometries and multi-parameter fits dispatch automatically to the joint solver; pass `method="joint"` for a center-only fit with custom grid or solver settings, or `method="opposite-views"` for a fast pair-only check on clean axial parallel scans. Ensure the inspected row band contains transmitted sample signal, and run `RejectViews()` or `Rings()` beforehand on damaged or heavily ringed scans.

## Ring correction

- **Bracketing flat sets (`flat_weights="views"`):** Multi-frame bracketing flat sets default to view-weighted blending, which improves or matches position interpolation in **92%** of simulated flat-fault acquisitions (973 of 1,056 cases) and halves RMS error on stage-shadowed DIAD flats. When a shadow covers *both* flat sets with no open-beam views, `flat_moved_by_views > 1%` emits a warning naming both fixes: borrow clean flats from a matching scan with `flats=` / `--flats`, or switch to `flat_weights="position"`.
- **Stationary column model:** `Rings()` corrects additive offsets and transmission-dependent responses fixed to detector columns. Angle-varying artifacts (flux drops, angular swirls) are separate: use `RejectViews()` for abrupt flux drops, and flat/dark calibration interpolates bracketed dead pixels automatically.
- **Opposite-view mirror scope:** Same-row opposite-view mirror comparisons apply to unrolled stationary parallel-beam scans (`detector_roll == 0`). Rolled parallel detectors and cone-beam scans use the single-side column model because reflected same-row columns sample different heights ([opposite-view geometry](../formal/README.md#opposite-views)).
- **Axis symmetry:** A rotationally symmetric object centered exactly on the rotation axis produces the same parallel-beam projections as a symmetric detector offset, so projection-only correction cannot distinguish them within ~15 px of the axis.
- **Differentiation:** Full-turn `Rings` runs tiled CUDA kernels in `float32` without AD; CPU and `float64` run the JAX path.

## Performance, memory, and derivatives

- **Detector finer than the voxel grid:** Ray-driven exact-transpose cone projection traces one ray per detector pixel. When the detector (divided by magnification) is ≥2× finer than your reconstruction grid, bin with `scan.binned(...)` first (2×2 binning cut unbinned Walnut 1 iterative runtime by 3.5× at matching accuracy).
- **Solver VRAM and host-slab scope:** Direct solvers (`fourier`, `fbp`, FDK) and iterative `cgls`, `sirt`, `mlem`, and unmasked ordinary CUDA Joseph `fista` stream volumes automatically in host slabs when a volume exceeds GPU memory. `spdhg` keeps its working volumes resident on the GPU (5 volumes with TV, 2 with `tv_weight=0`; e.g., ~19.5 GiB for 1014³ with TV). Passing an explicit fine `grid=` to `tj.align` disables automatic working-grid coarsening. See [large scans and several GPUs](large-scans.md).
- **Multi-GPU scope:** Multi-GPU execution runs within one process on one machine (no multi-node distribution). Direct solvers share output slabs across visible GPUs by default; iterative view-sharded `devices=` (`project`, `backproject`, `cgls`, `fista`) requires device-resident volumes (cannot combine with host streaming).
- **CUDA derivatives and cubic interpolation:** CUDA Joseph kernels support first-order volume and pose AD (`jax.grad`, `jvp`, `vjp`, `vmap`); use the JAX backend for higher-order AD. Linear interpolation knots and dominant-axis switches are piecewise smooth ([pose derivatives](../formal/README.md#pose-derivatives)); `interpolation="cubic"` gives continuous first coordinate derivatives across knots using a 4 × 4 stencil with negative lobes.
- **CUDA 12 requirement:** GPU kernels require `tomojax[cuda12]` and a Volta (compute capability 7.0) or newer NVIDIA GPU with a working system driver. Without CuPy, cone-beam kernels fall back to the JAX reference. A lost CUDA context (`RuntimeError("The CUDA context is lost. Restart the process.")`) requires restarting the Python process or worker.
- **Checkpoint and resume scope:** `checkpoint=` is supported on `tj.reconstruct`, `tj.align`, CLI `reconstruct` and `align`, worker/MCP `reconstruct` and `align`, and Studio jobs (automatic on detached `process`/`slurm` jobs). Direct expert functions in `tomojax.recon.*` and direct axial center fits have no checkpoint loop. Resumed runs match bit for bit on the same GPU model and build, except for floating-point reduction order across different GPU models/counts, changed slab partitions, or cone-beam CUDA pose `atomicAdd`. See [resume a run after a kill](large-scans.md#resume-a-run-after-a-kill).

## Interfaces and parity

- **Undeclared HDF5 geometry:** `inspect` reports `valid: true` for raw HDF5 files whose frames sit outside standard projection paths (`loading["geometry"] == "not_recorded"`), because dataset integrity checks pass. Open and correct the frames, then declare `geometry=` (`--geometry`) before aligning or reconstructing.
- **Worker wire form in MCP checkpoints and `describe`:** Saved worker/MCP checkpoints and `describe` schemas use tagged source objects (`{"type": "path", "path": ...}`), while MCP workflow tools accept `source` directly as a path string or handle ID.
- **Canceling a blocking MCP call:** Clients supporting the MCP tasks extension cancel long calls directly; other clients read the job ID from `status` and call `control(action="cancel")`.

## File formats and external data

- **Geometry and physics scope:** Models circular cone orbits (no helical trajectories), flat detectors, and single-material beam-hardening curves (no X-ray scatter modeling).
- **Saved Zeiss scans:** Saved scans store effective detector centers and poses, so `apply_poses=False` applies only when loading the original `.txrm` acquisition; call `scan.with_poses(None)` on a saved scan to clear rigid poses while keeping calibrated detector centers.
- **Vendor metadata:** Nikon `OffsetX/Y/Z` ROI offsets and vendor beam-hardening parameters (Nikon, Zeiss, Bruker) are preserved in metadata without being applied automatically.
- **PyHST `.par`:** Supports raw single-image axial parallel EDFs (multi-frame, cone, helical, binning, and distortion modes are outside scope). Large file-owned grids survive detector cropping; pass `grid=` or `slices=` when memory is tight.
- **Strict missing-data checks:** Missing external HDF5 backing files and missing interior Zeiss image streams raise explicit errors rather than silently zero-filling.
- **Custom benchmark layouts:** Raw complex MATLAB ptychography (`stack_object`) and 2DeteCT folders use explicit preparation scripts ([examples/README.md](../examples/README.md)).

## Interchange calibration

Bio-Formats opens BigTIFF with voxel size while dropping ImageJ value calibration and origin. Export `float32` to preserve physical values in all viewers ([export a reconstruction](export.md)).
