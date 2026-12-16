# tomojax.recon

`tomojax.recon` provides the reconstruction routines behind
`tj.reconstruct(scan, method)`:

- `fbp` and `fdk` (cone beams), with `fbp_host` and `fdk_host` for volumes
  kept in host memory
- `fourier`
- `cgls`
- `cgls_multires`
- `fista`
- `spdhg`
- `sirt` (SIRT, OS-SART and SART)
- `mlem`, with ordered subsets in `MLEMConfig`

Each method's settings are a configuration class: `FBPConfig` (FBP and FDK),
`FourierConfig`, `CGLSConfig`, `FISTAConfig`, `SPDHGConfig`, `SIRTConfig` and
`MLEMConfig`. Pass one as
`tj.reconstruct(scan, "fista", config=FISTAConfig(regularizer="huber_tv"))`;
keywords such as `iterations=` replace the fields of the same name. The same
fields are the keys of a `tomojax reconstruct --config` TOML file
(`tomojax reconstruct --method NAME --config-keys` lists them).

Checkpoint and resume (`checkpoint=DIR` on `tj.reconstruct`, `--checkpoint DIR` on `tomojax reconstruct`, or `checkpoint` on
the worker's and MCP server's `reconstruct`) covers
the iterative solvers (`cgls`, `fista`, `sirt`, `spdhg`, `mlem`) and the host-slab
and direct-band loops (`fbp`, `fdk`, `fourier`, `sirt`, `mlem`). Calling the lower-level
functions in `tomojax.recon` directly (`cgls`, `cgls_multires`, `fista`, `fbp_host`,
`fdk_host`, `fourier`, and the others) does not expose `checkpoint=`. See
[Resume a run after a kill](../../../docs/large-scans.md#resume-a-run-after-a-kill).

## Choosing a solver

Call `tj.reconstruct(scan)` to use the geometry and poses already attached to the scan.
The default chooses Fourier inversion for well-sampled axial parallel half or full turns,
including scans with axial rotations. It chooses CGLS for multi-orbit cone scans,
cone arcs shorter than 180° plus the fan angle, and offset full turns without FDK coverage.
Other scans use FBP (FDK for cone beams). Inspect `result.info["automatic"]` for the
reason, or choose a solver explicitly to set its filter, iterations or TV weight.

For an iterative reconstruction, `warm_start=True` starts with FBP or FDK.
`result.info` records the solver configuration and stopping reason. The
[large-scan guide](../../../docs/large-scans.md) explains selected planes,
output arrays and checkpoint resume. The [storage table](../../../docs/support-matrix.md#reconstruction-storage-by-method)
shows which methods write the whole volume into caller-owned storage.

## Stopping rules across iterative solvers

| Solver | Default when budget is omitted | Fixed-budget or manual control |
| --- | --- | --- |
| `fista` | Proximal-gradient noise-score stop (`tv_weight=None`, `tolerance=None`), cap 200 updates | Pass explicit `tv_weight` or `tolerance=0` to disable noise-score stopping (`iterations=N` alone sets a ceiling while keeping noise-score stopping active when `tv_weight` and `tolerance` are `None`) |
| `cgls` | Held-out stop on two halves of the views (at least 2 views, unpenalized, `tolerance=None`), cap 50 updates per half; numerical checks also apply | Pass `iterations=N`, explicit `tolerance` (including `0.0`), or positive `absolute_tolerance` / `damping` / `gradient_damping` |
| `sirt` (`subsets=1`) | Projection-discrepancy stop, cap 50 sweeps; momentum on unless `relaxation` is set above 1 | Pass `iterations=N` (plain sweeps; add `acceleration=True` for momentum) or `SIRTConfig(acceleration=False)` for plain automatic SIRT |
| `sirt` (`subsets > 1`) | Fixed budget of 50 sweeps (no momentum) | Pass `iterations=N` |
| `mlem` | Fixed budget of 50 sweeps | Pass `iterations=N` |
| `spdhg` | One block per update, with ceil(600 × √B) updates for B blocks | Pass `iterations=N` |
| `cgls_multires` | Explicit per-level budgets (`iterations_per_level=(32, 16)`), numerical stopping per level | Pass `iterations_per_level=(...)` and `config=CGLSConfig(tolerance=...)` |

## Data terms

CGLS, FISTA and SPDHG default to `data_term="absolute"`, fitting the line integrals after the configured exterior correction.
`data_term="per_view_contrast"` profiles one constant per complete detector view in the
residual, not just in the input data; the projector and its exact transpose are
unchanged. Absolute background density is then not recoverable. This option is
explicit: no geometry or reconstruction method silently selects it. Profiling
can lose genuine broad density even for a contained object.

## FISTA weights and stopping

With `lipschitz=None`, power iteration starts from the backprojected data.
Both TV and Huber-TV use the resulting data term bound. The automatic
weight depends on the RMS signal over the support, so padding the volume
can change it. When comparing methods on phase-contrast data, apply the
same alignment poses first. TV can smooth propagation fringes into bands
that remain distinct in FBP.

FISTA's `tv_weight` is dimensionless. An explicit value's effective weight for
the summed data loss is `alpha * s * W * dV / (L * h)`: `s` is the global
per-view-centered RMS of measured data, `W` the number of detector samples,
`dV` the voxel volume, `h = dV**(1/3)`, and `L` the geometric mean detector
width in the object plane. Differences use `h / voxel_pitch` along each axis (with terminal boundary edges
masked so discrete divergence is the exact negative adjoint of the scaled
gradient, including on singleton axes; see [TV differences](../../../formal/README.md#tv-differences)).
This is physical TV integrated over the ROI, so changing length units, signal
amplitude, or empty padding does not change this fixed-strength prior. Huber's
`huber_delta` is likewise dimensionless. Both priors are solved in the proximal
step, controlled by `tv_prox_iterations`; the outer step uses only the data
operator's Lipschitz scale. Huber smoothing does not add a large global curvature
penalty to that outer step.

With `tv_weight=None` (the default), FISTA estimates a detector error scale from
Haar-MAD measurement noise and the RMS linear interpolation error implied by
detector curvature, including both the mean error in a detector cell and the
variation within the cell. A centered Gaussian backprojection propagates that
scale into the data gradient to estimate the voxel noise-score SD
(`noise_score_rms`). On multiple GPUs (`devices=`), each device generates its
own noise-probe views from their global indices and sums the partial
backprojections across devices. Comparing the expected largest absolute noise
score over supported voxels with the TV cost of a unit impulse in the flat
interior sets the weight. Coverage variation, detector correlations, and model
bias limit this approximation, and coherent artifacts such as rings should be
removed beforehand. SPDHG uses the same noise-calibrated penalty. With weighted
data, the calibration uses observed pixels and the weighted score. Both solvers
accept an explicit dimensionless weight, including zero to disable TV.

On multiple CUDA GPUs, when the resident `float32` volume is at least 64 MiB and
partitioning its longest axis gives each device an interior of at least
`2 * tv_prox_iterations` voxels and a haloed slab smaller than the axis, FISTA
reduces per-device view gradients directly into overlapping slabs
(`psum_scatter`) with a `tv_prox_iterations` halo per side, runs the CUDA TV
proximal on each device's slab using the full grid's step size, and gathers the
disjoint updated interiors (`all_gather`). Both parallel-beam and cone-beam
FISTA use this path. Smaller volumes, non-CUDA devices, or large
`tv_prox_iterations` fall back to all-reducing the gradient and running TV on
each device.

With `tv_weight=None` and `tolerance=None`, FISTA stops when the largest
absolute component of the proximal gradient mapping falls below one estimated
noise-score SD, or after `iterations` updates (default `200`). The mapping uses
the configured finite proximal solve. With an explicit `tv_weight`, or with
`tolerance=0`, FISTA runs to the `iterations` cap; positive `tolerance` with
positive `patience` selects relative objective-change stopping. `info` reports
`resolved_tv_weight` (dimensionless), `effective_tv_weight` (in the units of
the objective), `noise_score_rms` (in data-gradient units, or `None` with an explicit weight),
`effective_iterations`, `early_stop` (`True` for early stopping, `False`
when the budget was exhausted), and `termination` (`"noise_score"`,
`"objective_tolerance"`, or `"iteration_limit"`). The expert array solver can replay an automatic run with
`resolved_tv_weight` and `effective_iterations`.

### Depth bands for laminography and parallel scans

On a complete circular laminography orbit, default FISTA-TV models the coarse
attenuation along each oblique ray, then solves for native-resolution structure
in the requested depth bands. Each native-resolution band extends sideways by
the distance a ray travels across it (up to the edge of the coarse model) and
writes only the requested field, keeping fine structure just outside the output
out of neighboring slice edges. Each band fits the same data and uses the same
stopping rule in a trial and a whole volume. See [FISTA slice trials](../../../docs/large-scans.md#stream-raw-frames-directly-into-slabs).

For an unposed, unrolled axial parallel scan whose detector rows and grid
planes coincide, `tj.reconstruct` with `data_term="absolute"` estimates the
automatic TV weight from native detector neighborhoods. It samples up to 256 evenly spaced views, each with
four groups of four adjacent rows across all columns (all rows on shorter panels).
The groups shift between views to cover up to 64 detector rows. The noise
statistic uses native neighbors on corrected data before the exterior fit.
The mean over sampled rows starts the step-size bound on the common
in-plane operator at all angles. The 3D TV solve and stopping test operate on
32-plane bands anchored at the middle of the grid, folding outer fragments
shorter than 16 planes into the neighboring band. Each band carries
`tv_prox_iterations` extra planes per side where available. Keeping only the
interiors approximates the global TV coupling near internal boundaries. A trial
solves only bands containing requested planes. Whole and trial runs use the
same calibration, neighbors and stopping rule for each shared band.
On dense scans, a device-resident band can reuse the full-data gradient for up
to eight updates by projecting image changes onto rotating angle groups; the
stopping score and final budgeted update always evaluate every view, and
`loss_full_view_interval` reports the interval between full measurements.
`slab_stopping` records the context, count and termination of each band.

An explicit TV weight with fixed iterations samples the midpoints of up to
16 row and 256 view intervals. Its trial holds the selected span with a halo
of `iterations * tv_prox_iterations` rows per side (zero with TV off). An
explicit weight with objective-tolerance stopping, per-view contrast, posed
views, rolled detectors, nonmatching axial grids, cone beam and laminography
solve on the full grid before selecting planes.

## CGLS held-out stopping

Unpenalized least-squares solvers have no image-space regularizer: running them
for hundreds of updates continues to lower the fitted projection residual while
amplifying measurement noise and discretization error, so where they stop acts
as regularization.

With no iteration budget, unpenalized CGLS solves the even and the odd views
apart. Each half holds out every eighth view of the other half (a sixteenth of
the scan) and, before each update, computes how the update would change the
squared residual of those views; it stops before the first update that would
increase it, capped at 50 updates. The result is the mean of the two halves.
The held-out views carry unmodeled errors such as correlated detector noise,
motion, and scatter, so no separate noise estimate is needed. Projecting
the held-out views adds a sixteenth of a forward projection to each update; the
first half's volume waits in host memory while the second solves.
`termination="held_out_prediction"` records that stop, `effective_iterations`
counts the updates of both halves, and `info["halves"]` holds each half's record.
A single-view scan takes the all-view numerical path even with every default.

![Even and odd CGLS training views, the monitored subset of each opposite half, and the final average of the two independently stopped volumes.](../../../docs/images/cgls-halves.svg)

## SIRT stopping and acceleration

With no iteration budget, full-data SIRT stops when the projection residual RMS
reaches an estimated discrepancy, capped at 50 sweeps. The discrepancy estimate
combines detector noise, the mean over detector patches of each patch's MAD
noise power in second differences (which a locally linear profile does not
reach), with the signal power that detector sampling resolves more finely than
the voxel grid. Within the voxel Nyquist band it includes linear interpolation's
variation with subvoxel phase (for cubic interpolation or an explicit detector
grid, only the measurement noise term is used; a one-pixel detector has no
spatial noise statistic and falls back to the 50-sweep cap). The calculation
uses bounded detector patches (up to 65,536 pixels) and magnification at
isocenter. Motion, scatter, calibration bias, and correlated detector errors can
leave the true projection residual above this local estimate, so on real scans
the 50-sweep cap often ends the run. The stopping test uses the RMS over
measured rays. At that point a weak fine feature can still gain contrast with
more iterations, while noise in the same frequency band also grows.

Read SIRT's `info["termination"]`, `effective_iterations`, `early_stop`,
`projection_error_rms`, `measurement_noise_rms`, and `pre_update_residual_rms`
together; the last is the residual at the point SIRT projected for its last
sweep (for accelerated SIRT that point includes momentum, while the returned
volume completes the sweep and respects its bounds and support).
`termination="projection_discrepancy"` records a crossing and
`termination="iteration_limit"` records an exhausted budget; CGLS also reports
its numerical reasons (`converged`, `roundoff_limit`, `numerical_breakdown`).
On independent axial SIRT slabs, each slab estimates its own discrepancy and can
stop at a different sweep; `info["slab_stopping"]` lists each slab's `start`,
`stop`, sweep count, and residual, top-level `effective_iterations` is the
largest sweep count across slabs, `termination` is `iteration_limit` if any slab
hit the cap, and `early_stop` is `True` only when every slab stopped early.

Full-data SIRT uses FISTA momentum by default when `iterations=None`, unless
`relaxation` is set above 1. Pass `SIRTConfig(acceleration=False)` for plain SIRT with the
same discrepancy stop. Passing an explicit `iterations` (or in CGLS, an explicit
relative `tolerance` including `0.0`, or a positive `absolute_tolerance`,
`damping`, or `gradient_damping`; explicit `0.0` for those last three preserves
held-out stopping) disables automatic stopping: CGLS solves all views together
with its numerical tests up to that budget, and SIRT runs that many plain sweeps
unless `acceleration=True` is also set.
Ordered-subset SIRT (`subsets > 1`), MLEM/OSEM, and SPDHG run without early stopping
and report `termination="iteration_limit"` and `early_stop=False`: each subset or
block updates a different iterate, MLEM accepts nonnegative measurements in
arbitrary units without count calibration, and SPDHG's sampled block loss does
not evaluate full-data optimality. SPDHG scales its default budget to
`ceil(600 × √B)` updates for `B` measured-data blocks (an explicit `iterations`
fixes the budget), and scales its automatic step sizes with block selection
probability (proved for nonnegative linear operators and checked conditionally
under FP32 rounding, including short final blocks; see
[automatic](../../../formal/README.md#automatic-spdhg-step-sizes) and
[rounded SPDHG steps](../../../formal/README.md#rounded-spdhg-steps)). To replay a coupled whole-volume automatic run with a fixed budget, pass
`iterations=info["effective_iterations"]` and `acceleration` from `info` for
SIRT, or `resolved_tv_weight` and `effective_iterations` from `info` for FISTA
(on multi-slab SIRT or banded FISTA, `effective_iterations` is the maximum
across independently stopped bands and oblique FISTA `resolved_tv_weight` is
the median across bands, so a single global budget/weight does not reproduce
bands that stopped with different counts or weights; `slab_stopping` records
each band).

![The central slice of FIPS walnut 1 and an enlarged region, reconstructed by FDK, CGLS, plain SIRT and the default SIRT with momentum, each after 50 updates. Plain SIRT is still blurred; SIRT with momentum is as sharp as CGLS and FDK.](../../../docs/images/sirt-momentum.png)

FIPS walnut 1 (Der Sarkissian et al. 2019, Zenodo 2686726): all 1200 views of the middle
cone orbit, the detector binned 2 × 2, on the authors' 501³ grid of 0.1 mm,
with `region="cyl"`. Default CGLS and default SIRT both reached the 50-update
cap on this scan; plain SIRT ran the same 50 updates with
`tj.reconstruct(scan, "sirt", iterations=50)`. All panels share one gray range.

```bash
uv run python examples/gallery/sirt_momentum.py Walnut1 sirt-momentum.png
```

SIRT uses the exact matched projector pair with row and column normalization;
`SIRTConfig()` defaults to `exterior="cylinder", iterations=None, subsets=1, relaxation=None, acceleration=None, lower_bound=None, upper_bound=None, support=None`.
Pass `lower_bound=0` for nonnegativity. Plain full-data sweeps take a relaxation
of 1.75 unless one is given: the step reaches the error of 50 unit-step sweeps in
about 30, with the same smallest error against truth. Momentum and ordered subsets
take 1.
More subsets select interleaved OS-SART, with one full sweep per iteration;
one view per subset gives SART. Bounds apply after every subset update, and
voxels outside the support stay zero. Ordered subsets can cycle on inconsistent
data; reduce their number or relaxation for final refinement. Large axial
Joseph scans with detector rows on voxel planes run in exact independent
slabs when needed, returning a host NumPy volume.

CUDA cone CGLS, SIRT/OS-SART and MLEM/OSEM keep device-resident iterates in
private z-contiguous storage. Warm starts and support masks enter as public
`(z, y, x)` arrays; a tiled permutation packs them at the solve boundary and
restores the public output without changing the physical grid or the matched
forward/transpose pair. This also applies to CGLS with streamed projections
and a resident volume, and to single-device CUDA `tj.project`, `tj.backproject`,
and `tj.Projector` calls (parallel, laminography, and cone beam, including
inside `jax.jit` and autodiff traces; eager calls fall back to bands or
in-place kernels when the compiled program's working memory does not fit).
Host-slab solvers and CPU execution use public storage;
the private layout is not a user option or a different reconstruction model.

## Truncated scans and exterior attenuation

All reconstruction method configs accept
`exterior="cylinder"` (default) or `exterior="zero"` to select the model beyond
the detector. With the cylinder, `fbp`, FDK and `fourier` continue each measured
detector row past both detector edges before filtering (`_continuation.py`):
each side as the projection of a uniform cylinder about the rotation axis,
`c sqrt(R² - s²)` at distance `s` from the axis. A detector row has one radius
`R`, a least-squares fit of `p²` against `s²` over the outermost sixteenth of
the row at both edges and up to 256 evenly spaced views; each view's two
continuations take their amplitudes from that view's own edge values. The
continuation ends within one detector width, and a row that reaches its edges
at zero continues as zero, so a contained object reconstructs as before.
`fourier` averages the amplitudes over a sixteenth of the half turn, because
its Cartesian resampling takes only two views at each low frequency. On an
offset-detector full turn (parallel or cone FDK), an inner edge covered by
opposing views continues as zero, so only the outer edge is continued. On a
rolled detector, the fit and truncation record use the endpoints of measured
horizontal chords. Filtered rows are kept as far as
the output grid projects, in FDK as in parallel `fbp`, so voxels outside the
detector's inscribed field of view hold the reconstruction of the continued
scan (`region="cyl"` masks them). On CUDA, `fourier` transforms measured
columns at ordinary length and two unit exterior profiles per slice at three
times that length, combining them during polar interpolation; separable FBP and
shared-cosine FDK precompute the filtered exterior profiles across views. The
absolute interior level is only as accurate as the cylinder model, and
non-cylindrical exteriors (such as a square bar) retain partial cupping and rim
error. `info["truncation"]` records `edge_ratio`, `outside_fraction`,
`interior_shift`, `radius` and `field_of_view_radius` (the nearer edge, or the
far edge on an offset axial parallel full turn, and the median over sampled
horizontal chords on a rolled detector).

The numerical primitives fit the data they receive, and `tj.reconstruct` handles a scan extending beyond the detector.

For iterative reconstruction, a coarse 20-iteration fit to the completed rows
estimates the exterior contribution to each measured ray (skipped when the
detector edges are zero or every extended ray intersects the grid). TomoJAX
keeps that coarse fit in memory for the session and reuses it on later solves
of the same pixels and geometry, refitting automatically if the pixels or
geometry change. One gain per
fitted volume scales that estimate to the attenuation measured on the continued
rays (one for a coupled cone-beam fit, and one per plane where axial planes are
fitted independently, so a trial on a few planes matches the whole volume). With
few views, the fit can put a lattice into this exterior estimate. Before
projecting it onto the measured rays, TomoJAX averages the exterior attenuation
at the in-plane resolution set by the spacing of the fitted views. Material
moves only between exterior cells in the same plane, preserving their total
attenuation. CGLS, SIRT, FISTA, and SPDHG
subtract only this calibrated exterior projection from private measurements,
leaving material inside the grid to the fine solver (joint alignment separately
removes the coarse residual its working volume does not explain). MLEM includes
the nonnegative background in its Poisson mean; its subset update uses the share of
that mean produced inside the grid to minimize a separable likelihood bound.
Both treatments keep the measured scan and the matched projector pair, and an
FBP or FDK warm start uses the same `exterior` setting. In `info["truncation"]`,
`outside_grid` gives the signed sum of the modeled background divided by the sum
of the measurements, `data_model` records `"continued_exterior"` or
`"measured"`, and `background_treatment` records `"subtracted"`,
`"additive_poisson"`, or `"none"`.

## Filtered backprojection and FDK

Direct FBP pads, filters and backprojects one view batch at a time. On a rolled
detector, FBP and FDK filter along physical horizontal detector lines (quarter
turns permute rows and columns with no interpolation; other roll angles use
cubic resampling onto horizontal lines before weighting, continuation, and
filtering), fitting each horizontal line's exterior cylinder once from all views
and reusing that fit across streamed view batches. On a stationary axial parallel
full turn with an offset detector,
FBP and Fourier weight conjugate rays smoothly across the overlap before
filtering (per horizontal line when rolled). FDK computes angular weights,
repeated-view grouping, and short-scan coverage from the effective source
position in the object frame, so per-view axial rotations supplied through
`Scan.with_poses` act identically to corrected encoder angles. An internal
512 MiB FFT-workspace estimate selects a power-of-two batch for large stacks;
small stacks stay in one batch. This estimate is not a hard process-memory cap:
input projections, output/accumulator volumes, compiler workspaces and runtime
caches remain additional costs. The final partial batch counts each view once.
Given a NumPy array or memmap, `fbp` streams view batches from host memory, so
only the volume and one batch occupy the device. On axial parallel scans with
aligned rows, the CUDA FBP gather packs four contiguous detector rows per
vectorized load with identical output.

`tj.reconstruct` switches `fbp` to `fbp_host`, and FDK to `fdk_host`, when the
volume would take more than 40% of the free device memory on the first device;
`out=` forces it. `fbp_host` keeps the volume in host memory, for scans whose
volume does not fit on the device. Projections already on the device stay
there and are sliced in place. Built-in parallel geometry without out-of-plane rotations or detector roll is
processed in axial slabs that read only the detector rows they need;
laminography, rolled detectors, and posed oblique geometries run in slabs that
read each native view batch once per slab (with multiple GPUs sharing views for
the same slab when selected). With `slices_per_batch=None`, non-parallel slabs
are sized to about half of the free device memory, so a volume that fits takes
one pass:

```python
from tomojax.recon import FBPHostConfig, fbp_host

volume = fbp_host(
    geometry, grid, detector, projections_numpy,
    config=FBPHostConfig(slices_per_batch=16, views_per_batch=32),
    out=output_memmap,  # optional writable FP32 array, shape (grid.nz, grid.ny, grid.nx)
)
```

Each slab uses the same compiled shape, including a final partial slab. Smaller
slabs reduce device storage but increase transfer and dispatch costs. This API
is not differentiable.
Input and output must not overlap, including separate mappings of the same file.
Completed slabs are written immediately, so a later exception can leave partial
output. Callers own memmap flushing. Device workspace and runtime caches remain
additional costs; batch dimensions are not a hard process-memory cap.

## Fourier inversion

`fourier` (`tj.reconstruct(scan, "fourier")`, and the automatic choice for
well-sampled axial half-turn and full-turn scans with angles recorded directly
or as axial pose rotations) is a
Fourier-slice inverse for axial parallel half-turn and full-turn scans, including
nonuniform encoder angles, rejected views, offset-detector full turns (weighting
conjugate rays across the overlap), and an inclusive 0 to 180 or 0 to 360 degree
range; views of one direction share an angular cell and are averaged. It accepts
reordered, reversed and opposing views, offset detectors, anisotropic spacing
and cropped output grids. Axial pose rotations determine the view directions and per-view translations shift the detector samples. Out-of-plane rotations mix axial slices and require a different inverse. Projection FFTs use six-point Kaiser–Bessel radial
interpolation, linear interpolation in the measured angle (periodic over a half
turn) and a padded Cartesian inverse FFT. The padding covers both the output grid and the
acquired detector field to avoid wrapping an object outside a cropped ROI back
into it. With the default `exterior="cylinder"`, each row is continued past its
outer edges before transforming; set `FourierConfig(exterior="zero")` to
assume zero attenuation beyond the detector.

```python
from tomojax.recon import FourierConfig, fourier

volume = fourier(
    geometry, grid, detector, projections_numpy,
    config=FourierConfig(),  # backend and slab depth selected automatically
    out=output_memmap,  # optional writable FP32 host storage
)
```

With `filter=None` (the default), Fourier cuts off at detector Nyquist. That
native response resolves sharper edges than FBP on clean data while passing
more high-frequency noise. Set `FourierConfig(filter="ramp")` (or pass
`filter="ramp"` to `tj.reconstruct`, or `--method fourier --filter ramp` on the
CLI) to match default FBP's detector response at the same speed and GPU memory.
The filter applies FBP's linear detector-interpolation response
(`sinc²(f) * |s| / f`, where `s` is the folded detector frequency) and folds
radial replicas inside the Cartesian frequency grid. `hann` and `shepp-logan`
add the corresponding FBP windows. On a rolled detector, FBP and Fourier inversion use horizontal detector lines.
Quarter turns exchange array axes exactly. Other angles require interpolation. Fourier
also interpolates linearly in angle and retains only the Cartesian frequency
rectangle, so noisy or sparsely sampled scans still differ from discrete
backprojection.

Install `tomojax[fourier-cuda12]` for the optional CuPy implementation on a host
with a working CUDA 12 runtime/toolkit and NVIDIA driver. The default
`backend="auto"` uses CuPy when its current CUDA device is among the GPUs
selected for reconstruction. The direct `fourier` call uses one device.
`tj.reconstruct` can split the output planes across all selected GPUs; on CUDA
with a raw scan (`tj.load` or `Frames.corrected(...)`) or a device-resident JAX
array on an unrolled detector, each GPU has a worker that keeps its forward and
inverse cuFFT plans across slabs and reconstructions, compiles kernels on zeros
while the first rows are read on first use, and reads its next slab's rows
directly on the GPU while the previous slab computes and is written. As in FBP,
workers deliver no reader progress; the calling thread reports each finished
slab, and an observer exception (including an out-of-memory exception raised by
the observer) ends the run without triggering a slab-depth retry.
With no matching CUDA device, it uses NumPy's double-precision FFT. CUDA uses single-precision
FFTs and a real inverse FFT to store only half the
Cartesian spectrum. Angular interpolation fractions retain double-precision
coordinates before FP32 accumulation. Both return FP32 host arrays and process fixed axial
slabs, including a padded final batch. The same storage lifetime, nonoverlap and
partial-output rules as `fbp_host` apply. No amplitude fitting or clipping is
performed. Large CUDA jobs overlap bounded host work and transfers on reused
device queues and check each slab for non-finite values on the GPU compute
stream before download. CUDA chooses one to sixteen slices per slab. Its budget for padded FP32 planes
is the smaller of 512 MiB and one thirty-second of free device memory. NumPy
defaults to sixteen slices.
An explicit integer `slices_per_batch` overrides this choice. Additional buffers
and FFT workspaces need more memory, so CUDA exhaustion still halves the depth.
This API is not differentiable and rejects tilted/custom geometry. Large
missing angular sectors are interpolated, not recovered, and the angular
interpolation can introduce artifacts on sharp or undersampled scans; see
[full-volume speed](../../../docs/measurements.md#full-volume-speed-on-a-synchrotron-scan)
and [Fourier accuracy](../../../docs/measurements.md#fourier-inverse-and-filtered-backprojection)
for speed, memory, and agreement with FBP and analytic truth.

## CGLS and multiresolution initialization

`cgls` solves unconstrained least squares with a matched discrete adjoint and
optional scalar damping and quadratic smoothness. It supports JAX and CUDA execution. Iteration
budgets are dynamic, so changing the budget reuses compiled code. Use FISTA or
SPDHG for TV regularization and nonnegativity constraints.

```python
from tomojax.recon import CGLSConfig, cgls

# Omit iterations and tolerance for the automatic held-out stop (cap 50 per half):
volume, info = cgls(geometry, grid, detector, projections)
# Pass an explicit budget or tolerance for numerical stopping alone:
volume, info = cgls(
    geometry, grid, detector, projections,
    config=CGLSConfig(iterations=50, tolerance=1e-6, damping=0.0),
)
```

`info` reports the actual backend, effective iterations, normal-residual norm,
and termination reason. Unmodified matched CGLS steps cannot increase the fitted
residual norm in exact arithmetic ([formal CGLS check](../../../formal/README.md#cgls)). Before reporting convergence, the solver recomputes `y - A x` and
its normal gradient. It restarts the direction if recursive residual drift
would otherwise indicate premature convergence. `roundoff_limit` indicates
voxelwise update stagnation or a componentwise FP32 cancellation estimate
before the requested normal-residual tolerance was met. The last valid volume is retained and `converged` stays `False`. The public
CGLS routine is not a differentiable reconstruction layer.

With both penalties disabled, zero-start CGLS converges toward the minimum
Euclidean-norm least-squares solution. If you supply `init_x`, its component
that produces zero projection signal is retained, up to floating-point error.
Measurements cannot determine those image features. In sparse or tilted scans,
different initial volumes can therefore give different images with equally
small data residuals. This also applies to the initialization passed between
multiresolution levels.

`CGLSConfig(gradient_damping=...)` adds squared physical first differences to
the objective:
`||A x - y||² + damping² ||x||² + gradient_damping² ||D x||²`.
`D` divides adjacent voxel differences by their physical spacing. Only edges
inside the volume contribute; constant volumes have zero smoothness penalty,
including at the boundary. This option defaults to zero and adds no operator
work when disabled. Both weights act on an unnormalized data sum, so changing
the number of views can require choosing new weights. `info` reports both
weights, and multiresolution applies the same settings on each physical grid.
Use `gradient_damping` when you want smooth quadratic regularization (prefer `fista` with TV for edge-preserving regularization).

`cgls_multires` uses coarse CGLS solutions to initialize progressively finer
solves. The final factor must be 1, so the final solve uses every original
measurement. Explicit per-level budgets override `config.iterations`:

```python
from tomojax.recon import cgls_multires

volume, info = cgls_multires(
    geometry, grid, detector, projections,
    factors=(4, 2, 1), iterations_per_level=(40, 20, 20),
    config=CGLSConfig(tolerance=1e-6),
)
```

`info["levels"]` records every level's physical grid, detector, requested and
effective iterations, and termination. `effective_iterations` counts all
levels; `fine_effective_iterations` counts only the final level. Coarsening preserves physical
volume faces and selects actual measured rays at uniform detector strides. It
does not average detector pixels or rescale attenuation. This accelerates
smooth low-frequency convergence while sampling a subset of rays on the coarse levels; tune `factors` and `iterations_per_level` for sharp or noisy data.
Each new level shape can require compilation. A numerical breakdown at any
level raises `FloatingPointError`.

## CUDA FISTA storage

With `stream=None`, FISTA streams host projections in batches when they
would occupy more than 40% of free device memory. Set `stream=True` to
stream host arrays regardless of size. Streaming requires batched operators
and can be slower than keeping the volume in host slabs. Multi-device FISTA
requires batched operators with resident projections. For unmasked,
nonnegative Joseph volumes larger than the data, the resident solver reuses
two buffers. This can change the order of float32 sums.

CUDA Joseph `fista` uses host slabs automatically when resident state
would exceed device memory; its `out=` argument explicitly selects host output.
The host route supports ordinary TV and box constraints without a support mask.
It uses the same global power estimate, automatic noise-score calibration,
clipped momentum, stopping rule and finite-step TV proximal, not independent
slice solves. Three host volumes move to unlinked temporary files in `TMPDIR`
when their aggregate exceeds half of available host RAM. The output owns its
file until released. Projections and a haloed TV tile still need device space;
the exact halo grows with `tv_prox_iterations`. Host execution is not a
differentiable layer.

## Projector interpolation

Every solver projects with one model: bilinear voxel-center plane integration
(Joseph) for parallel beams and laminography, with CUDA kernels on CUDA, and
its cone-beam counterpart for cone beams. The matched CUDA transpose gathers
into voxels without scattered atomic writes, and JAX provides an independently
differentiated reference transpose. An explicit detector grid must be affine
(a shifted, rolled lattice); its plane coefficients carry it. Poses must be
rigid and homogeneous, with finite grid and detector placement. The matching
public forward API exposes first-order pose differentiation; the solvers return
host diagnostics and are not differentiable layers.

Set `interpolation="cubic"` on parallel or laminography scans to use Keys cubic
convolution (`a=-1/2`) and its matched transpose on either backend (cone-beam
CGLS rejects `"cubic"` on both backends). The default is `"linear"`.
Cubic uses a 4-by-4 transverse stencil, including negative weights, and costs
more than bilinear sampling. It matches `project_joseph(interpolation="cubic")`;
select the same interpolation in a reconstruction and its pose objective. It
also applies at every level
of `cgls_multires`, with its value retained in each level's diagnostics.


## CGLS residual checks

`normal_residual_is_recomputed` distinguishes directly evaluated diagnostics
from the recursively updated norm at an iteration limit. `residual_recomputations`
counts additional checks beyond initialization. Small global updates trigger
a check, but cannot alone stop a solve: a bright, already-correct region must
not set the precision limit for an independent weak region. The cancellation
estimate is `8 * eps32 * (abs(A).T @ (abs(y) + abs(Ax)) + damping**2 * abs(x))`;
for nonnegative linear weights `abs(A)` is `A`. Cubic uses an explicit
absolute-weight transpose so its negative lobes cannot cancel this bound.
With quadratic smoothness, the estimate also includes
`8 * eps32 * gradient_damping**2 * abs(D.T @ D) @ abs(x)`;
it diagnoses numerical stagnation without relaxing `tolerance` or `absolute_tolerance`. A large residual
gap or an apparent stop restarts the conjugate direction. These checks add operator work near
stopping, while ordinary fixed-budget updates retain the existing operator pair.
Near the FP32 precision floor, checks run every 16 iterations. A direction
restart gets a follow-up check on the next small residual, while an accurate
periodic check resumes the 16-update cadence so long runs keep a steady cost per
update. The componentwise cancellation test and requested convergence tolerance
remain unchanged; a precision-limited result is still reported as
`roundoff_limit`.

## Cone-beam slab reconstruction

Cone-beam CGLS, SIRT and MLEM switch to slab sweeps when the solver's working
set would not fit on the device, or when `out=` is given. Each z slab of the
volume is projected onto, and transposed from, the band of detector rows its
rays can reach, with one set of per-view coefficients, so the slabs sum to the
exact matched projector pair and the results match the device-resident solvers
to FP32 rounding ([slab geometry](../../../formal/README.md#cone-beam-slab-geometry),
[assembly](../../../formal/README.md#slab-assembly), and
[ring-buffer scheduling](../../../formal/README.md#cone-beam-slab-ring-buffer)).
When rounding could change whether the z component dominates in voxel units,
CUDA [selects the axis per ray](../../../formal/README.md#cone-axis-and-footprint)
so the forward and transpose kernels agree on the last detector row.

A sweep projects the slabs in order into a ring of those rows
on the device and transposes each slab as soon as every slab reaching its rows
has been projected; no projection-sized array is stored. CGLS then solves the
normal equations with four host volumes (iterate, normal residual, direction
and its normal image), reading the measurements only for its initial and
recomputed residuals. SIRT, OS-SART and OSEM update one volume a slab at a
time, once per subset: it stays on the device when it fits there beside the
sweep (the result is then a JAX array), and otherwise in host memory. Host
results are C-ordered `(z, y, x)` NumPy volumes, or `out` itself:

```python
import numpy as np
from tomojax.recon import SIRTConfig, sirt

out = np.lib.format.open_memmap(
    "volume.npy", "w+", np.float32, (grid.nz, grid.ny, grid.nx)
)
volume, info = sirt(
    geometry, grid, detector, projections, config=SIRTConfig(subsets=8), out=out
)
```

With a memory-mapped `out`, CGLS keeps its three work volumes in temporary
files in the same directory, and pages of mapped volumes are released after
each slab so they do not stay resident. SIRT from a zero start never reads
what `out` held: its first sweep overwrites it. The ring holds every view of a sweep
over the tallest band of rows a slab reaches; when it cannot fit on the
device even for one-plane slabs, the solve raises `MemoryError` and more SIRT
subsets reduce it. `info` records `slices_per_batch` and the bytes moved to
and from the device.

## MLEM and OSEM

`mlem` models nonnegative linear Poisson measurements, not raw transmission
counts. `MLEMConfig(subsets=1)` is MLEM; larger values give angle-interleaved
OSEM, with `iterations` counting full passes through the views. OSEM can cycle
near convergence. The boolean `support` mask fixes excluded voxels to zero;
initial zeros are absorbing under multiplicative updates. `warm_start=True`
starts from FBP/FDK clipped to nonnegative values, retaining its zero set.

## Parallel and laminographic CGLS beyond device memory

CUDA linear Joseph solves (single-GPU, multi-GPU, and host-slab CGLS and FISTA)
use the separable axial CUDA Joseph projector pair on axial parallel scans (with
four-row aligned forward loads when voxel planes align with detector rows, and
backprojection threads scheduled along the middle view's dominant plane axis so
contiguous view groups take matching time across devices with identical voxel
sums), and the matched 3-D pair on tilted or nonseparable geometries.

CUDA linear Joseph CGLS streams z slabs automatically when its working volumes
do not fit on the GPU. Slab forward projections are summed before the residual,
and each slab uses the matched transpose; tilted scans are not reconstructed
as independent slices.

If the four host volumes exceed half of available host memory, the result and
work volumes use automatically removed temporary files. Set the standard
`TMPDIR` environment variable to a fast local disk with space for four FP32
volumes. The returned NumPy memmap owns its file until released. Supplying
`out=` preserves that array and puts work files beside it when it is a memmap.
