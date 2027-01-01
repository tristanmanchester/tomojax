# Numerical and performance benchmarks

The scripts in `bench/` compare TomoJAX with ASTRA and TIGRE on speed and
physical accuracy. They run from a source checkout and are excluded from
the `tomojax` package.

The [phantom generators](phantoms/README.md) use the MIT License. You can
redistribute their synthetic meshes, volumes and projections under CC0 1.0.

See [measurements](../docs/measurements.md) for the published comparisons
and the [rc20 benchmark report](https://github.com/tristanmanchester/tomojax-benchmarks/blob/1ac267267437768b57f09364e65a1f2b94b0fdcd/results/rc20/report.md)
for individual runs and reproduction commands.

The complete reconstruction comparison loads fixtures through the lightweight
`physical_case` container, so external workers do not import JAX or CUDA
to read scan metadata or build ASTRA geometry. Each worker records its
loaded solver modules for auditing.

Methods that miss the fixed quality gate retain seven warm attempts at their
last tested budget, reporting attempted latency and quality with undefined
time-to-quality.

## Repeat the single-GPU checks

Start at the root of a clean checkout of the revision under review. Use Linux x86-64 with an NVIDIA GPU, a CUDA 12 driver, Python 3.12, and `uv`. The inputs are synthetic. No beamline files or cluster access are needed.

```bash
git rev-parse HEAD
uv sync --locked --python 3.12 --extra cuda12 --group benchmark --dev
./tools/qualify_gpu.sh
```

The script requires a GPU. It writes the following files under `.artifacts/gpu-qualification/`.

| File | What to check |
| --- | --- |
| `tests.xml` | Check for failures and skips. The tests cover the two rounded row crossings, the projector and its transpose, a CGLS solve, and pose derivatives. |
| `fbp.json` | Compare the reconstructed volume with the analytic Gaussian. The maximum relative L2 error is 0.02. |
| `projectors.json` | Compare TomoJAX and ASTRA with analytic line integrals for parallel, tilted, and anisotropic cases. The maximum relative L2 error is 0.06. |

Both JSON files record the revision, working tree status, software versions, and GPU. Check that `failed` is false and that the revision matches. Where the driver compares CUDA with JAX, the relative L2 limit is 0.00005. Report the individual timing samples and compare like scopes. A host-to-host measurement includes transfers that a device-resident measurement omits.

These small cases check the installation and numerical behavior. To repeat a published speed comparison, use the hardware, data, and quality criteria in the [benchmark report](https://github.com/tristanmanchester/tomojax-benchmarks/blob/1ac267267437768b57f09364e65a1f2b94b0fdcd/README.md#rebuild-the-tables-and-plots-on-cpu). Rebuilding a table from saved measurements only checks the analysis.

## Pipeline speed on synthetic raw scans

`synthetic_scan.py` writes a raw scan with known motion, and `pipeline_speed.py`
times each stage of processing it and scores every answer against the truth.
Use them to measure loading, correction, center finding, each `fit=` setting of
`tj.align`, reconstruction and saving at any size up to a full DIAD scan.

### Generate a dataset

```bash
python bench/synthetic_scan.py DATA/beads-full --size full --scene beads+rig \
  --motion mixed --detector typical --seed 1
```

The output directory holds `beads-full.nxs`, the counts in
`beads-full/beads-full-imaging.h5`, and `truth.json` and `truth.npz`. The files
are laid out as K11 writes a scan: uint16 counts with 100 flats and 100 darks
before and after the views, one HDF5 chunk per frame, linked from a NeXus file
that `tj.load_frames` reads without options. The truth files hold the settings,
the true center, tilt and roll, and the true pose of every view. The same
settings and seed always give the same files.

| Option | Values |
| --- | --- |
| `--size` | `xs` 160 × 135 × 500, `s` 320 × 270 × 1,000, `m` 640 × 540 × 2,000, `l` 1,280 × 1,080 × 4,000, `full` 2,560 × 2,160 × 8,000 (columns × rows × views). `--detector-size NU NV` and `--views` override it. |
| `--geometry` | `parallel` (a half turn), `lamino` (30° tilt, full turn) or `cone` (source 4 and detector 6 detector widths from the axis, full turn). `--turn` sets the angular range. |
| `--scene` | Parts joined by `+`, listed below. |
| `--motion` | Presets joined by `+`, or a JSON mapping of axis to terms. |
| `--detector` | `clean` (Poisson noise only), `typical` or `harsh`. |

Each scene is a set of analytic objects whose line integrals are evaluated in
closed form along the true ray of every pixel, so the data never pass through
TomoJAX's projector. Densities scale with the detector width, so every size
sees the same transmission.

| Scene | What it tests |
| --- | --- |
| `beads` | About 2,000 sharp glass beads packed in a tube: dense, high contrast |
| `blobs` | Sparse low-contrast Gaussians with no sharp edge |
| `foam` | A solid wider than the field of view full of sharp pores: truncated, low contrast |
| `fibres` | Thin dense fibres at random angles in a weak matrix |
| `particles` | A few small dense particles in a smooth weak matrix |
| `haze` | Broad faint Gaussians reaching past the field of view, the weakest signal |
| `rig` | Two dense poles on the stage, far off axis, crossing the beam near 80° and 100° as on `k11-52544` |
| `passing` | A dense sphere fixed in the lab that crosses the beam once during the scan |

The motion is motion of the object. Per-view axes are lab translations `x`, `z`
(and `y` for cone beams) in pixels, and the rotation-axis wobble `alpha` and
`beta` in degrees. Global axes are `center_u`, `center_v` (pixels), `tilt` and
`roll` (degrees). Each axis takes any number of terms: `sine` (amplitude,
cycles per scan, phase in degrees; the same phase on several axes gives
synchronous motion), `drift`, `jump`, `slips` (seeded random jumps), `jitter`
and, for the global axes, `offset`. Pixel amounts are given for a 2,560-column
detector and scale with the detector. Per-view tracks have zero mean, since a
constant translation is a center offset. The presets are `none`, `jumps`,
`drift`, `sync-sine`, `async-sine`, `jitter`, `setup` (a 12.5-pixel center
offset, 0.3° tilt and 0.25° roll) and `mixed` (all of them together):

```bash
python bench/synthetic_scan.py DATA/sine --size s \
  --motion '{"x": [{"type": "sine", "amplitude": 8, "cycles": 2, "phase": 0}],
             "z": [{"type": "sine", "amplitude": 4, "cycles": 2, "phase": 90}]}'
```

The detector presets add, beyond Poisson noise, columns whose gain changes
after the flats are taken (rings), dead and hot pixels, beam intensity
fluctuation, and drift of the beam's intensity and vertical profile between
the opening and closing flats.

Every visible GPU renders a share of the views, and the counts are written
straight into preallocated HDF5 chunks while the next block renders.

### Time the stages

```bash
python bench/pipeline_speed.py DATA/beads-full --gpus 1 2 4 --path python job \
  --scratch SCRATCH --output rows.jsonl
```

For each GPU count and path the driver starts a fresh process that runs the
stages in order: `load` (`tj.load_frames`), `correct` (`Frames.corrected()`),
`center` (`tj.align(scan, fit="center")`), `align` (each further `--fit`
setting; the default fits `translations`, `translations+rotations` and
`center+tilt+roll`), `reconstruct` (the last fit on `--rows` central detector
rows) and `save` (`tj.save` of the last fit). `--repeats 2` (the default) runs
the stages twice in the same process: the first run is cold and includes
compilation, the second is warm and finds the file in the page cache. `--path
job` runs the same stages through `tomojax serve`, the executor behind Studio
and MCP jobs, and saves each fit to score it.

Each row gives the stage time, the process's peak host memory and the largest
device allocator peak so far. Rows of stages that return a geometry also give
`pose_rms_px` and `worst_view_px`: the error of 27 landmarks over the central
60% of the sample box, projected through the fitted and the true rays, in
detector pixels after the one rigid motion no scan can observe. This error
includes the center and roll. A `declared` row scores the geometry before any
fit. Center, tilt and roll fits also report their error against the truth. The
driver prints a Markdown table of the rows at the end.

## Alignment fit settings

`fit_alignment.py` checks the public `fit=` settings against independent continuous Gaussian
line integrals. Each command runs one alignment, with 60 views, a 48 × 48 detector and a 24³
working grid by default. Truth is used only to render observations and score the completed fit;
it is never supplied to the solver. Use a timeout for a bounded CPU check:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 300s \
  .venv/bin/python bench/fit_alignment.py --case center
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 300s \
  .venv/bin/python bench/fit_alignment.py --case translations --geometry lamino
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 300s \
  .venv/bin/python bench/fit_alignment.py --case roll
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 300s \
  .venv/bin/python bench/fit_alignment.py --case tilt --geometry lamino
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 300s \
  .venv/bin/python bench/fit_alignment.py --case rotations --geometry lamino
```

`--case setup` fits translations, tilt and roll together. `--case center --geometry cone`
checks both cone detector-center coordinates. `--fit translations` on a roll or tilt case gives a
comparison with a model that cannot represent the injected angle. `--case clean` checks false
motion. `--size 64 --views 90 --grid-size 32` is a somewhat finer small check; the working grid
can be set independently of detector sampling. `--output bench/results/NAME.json` retains the
record and refuses an existing path.

The record reports the cold public-call time, detector-space RMS and worst-view landmark error
after one common rigid gauge, fitted calibration, and image relative error against the analytic
phantom. The detector-space score includes center offsets and roll; subtracting pose tables alone
would miss them. Image comparison evaluates the continuous density in the fitted rigid gauge
without rescaling its amplitude. Because the analytic phantom is smooth, pair
this model check with sharp-object, Poisson, and real-scan benchmarks when
evaluating full alignment accuracy.

### Qualification matrix

`qualify_alignment.py` runs every row twice, each in a fresh process: from the declared geometry,
and from the true geometry, which must be a fixed point. Rows are the seven analytic cases in
parallel, laminography and cone beam at two sizes (60 views of 48² on 24³, 180 views of 96² on
48³), the two run-17 watch laminography cases (scored in native pixels), and the gVXR spark plug
with roll, tilt and a 2-pixel center offset. Each record holds the nominal error, the fitted error,
the pose error after every outer step (local-only fits outside cone beam), cold seconds, peak GPU
memory, level statuses, the largest CG relative residual per level, the first proposed pose step
and the fitted calibration. Truth only renders and scores: the true
geometry reaches the solver only as the second run's starting point.

```bash
.venv/bin/python bench/qualify_alignment.py --list
.venv/bin/python bench/qualify_alignment.py --rows 'analytic/*/small' --output /tmp/qualify.jsonl
.venv/bin/python bench/qualify_alignment.py --row watch/rotations --start truth
```

The watch and plug rows read their data from the lab board (`PACK` at the top of the script).
Keep the JSON lines out of the repository.

## Joseph first-order differentiation

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python bench/joseph_derivatives.py \
  --sizes 32 64 128 256 --views 60 --repeats 7 \
  --output bench/results/joseph-derivatives.json
```

The fixed `joseph-derivatives-v3` suite measures resident-input components:
projection, ordinary CUDA reverse AD, and fused raw least squares with both
volume and matrix-pose gradients. Geometry preparation and output
synchronization are included; imports, host transfers, reconstruction and
alignment are excluded. Each case reports compilation, first execution, at least 200 ms of synchronized
warmup for every method, and all seven warm samples. Compiler argument, output,
and temporary byte counts are compiler estimates rather than process peak VRAM.
CUDA outputs are compared with full JAX reverse AD at sizes 32 and 64, and with
a JAX directional derivative at every size. Directions include a signed volume
perturbation and tangent vectors to rigid poses. Gates require finite outputs,
relative L2 errors below `2e-4` for loss/gradient comparisons, and norm-scaled
directional error below `2e-5`.

Each completed case is written atomically; failed checks stay in the record,
and an existing output file is never replaced implicitly. Run timings without
simultaneous GPU work.

`bench/joseph_gradient_memory.py` separately samples whole-process GPU memory
with fresh serial workers and per-PID `nvidia-smi` accounting requested every
10 ms. Its default fixed probe covers both JAX reverse AD and fused CUDA at
64 cubed, plus fused CUDA at 256 cubed, all three geometries and 60 views.
Imports, preparation, compilation and repeated calls are included in the peak;
brief allocations can be missed. It checks finite outputs, while derivative
accuracy is established by the comparison above and the numerical tests.

## Reproduce the comparisons

Use Python 3.12 on Linux with a CUDA-capable NVIDIA GPU:

```bash
uv sync --locked --extra cuda12 --dev --group benchmark --group examples
uv run --no-sync python bench/compare_projectors.py \
  --sizes 32,64,128,256 --views 60 --repeats 7 \
  --geometries parallel,lamino,anisotropic --libraries tomojax,astra
uv run --no-sync python bench/reconstruction_benchmark.py \
  --sizes 32,64,128,256 --views 180 --repeats 7
```

The optional `benchmark` dependency group installs ASTRA 2.5 and CuPy 14.2
for the GPU-filtered external FBP baseline. The comparison
also supports CERN TIGRE. Install it from its source repository with a compatible
CUDA toolkit and C++ compiler; the similarly named PyPI package is unrelated:

```bash
git clone https://github.com/CERN/TIGRE.git .artifacts/TIGRE
git -C .artifacts/TIGRE checkout 6b0951a8a88aa88a7db5b2a95181a33a95aa8b28
uv pip install --python .venv/bin/python .artifacts/TIGRE
uv run --no-sync python bench/compare_projectors.py \
  --sizes 32,64,128,256 --views 60 --repeats 7 \
  --libraries tomojax,astra,tigre
```

`--no-sync` preserves the locally built TIGRE installation. Each script accepts
`--output path.json`; default outputs go to ignored `bench/results/`. Small CPU
accuracy runs are available through `just benchmark-smoke` and run in CI.
Use `--libraries tomojax` to run without external tomography libraries.

## What is measured

`compare_projectors.py` samples two asymmetric Gaussian ellipsoids. Their exact
infinite-ray integrals provide an independent reference, including amplitude;
the script does not fit a scale factor. The ellipsoids decay near the volume
boundaries. Finite support and interpolation contribute to the reported error.

The cases cover isotropic parallel scans, 30-degree laminography, and non-cubic
anisotropic volumes with detector offsets and odd detector dimensions. All use
60 uniformly spaced views over a half turn by default. TomoJAX projects with its Joseph plane-sampling model on the JAX and CUDA
backends; this script times forward projection kernels directly (`project_joseph`,
ASTRA `direct_FP`, and TIGRE `Ax`).

ASTRA uses `parallel3d_vec`: ray, detector origin, and detector basis vectors are
transformed from each TomoJAX pose. Volume bounds describe the same physical voxel
centers. Its native array orders are handled explicitly. TIGRE uses parallel
geometry, interpolated integration with `accuracy=1`, and Siddon integration.
The TIGRE adapter validates centered isotropic parallel scans and records other
cases as `unsupported_comparison`. Because each library uses a different
discretization, accuracy is scored against the analytic reference.

Timing records distinguish:

- `device_resident`: inputs already reside on the device. ASTRA consumes JAX
  buffers through DLPack and reuses its output allocation. Each call is explicitly
  synchronized, including ASTRA's external CUDA work.
- `host_to_host`: host arrays are uploaded, projected, and downloaded. Arrays are
  prepared in each library's native order before timing; geometry setup and array
  order conversion are excluded. TIGRE is compared only in this scope.

The first call is recorded separately as `cold_ms`, followed by two warmups and
individual synchronized samples. Cold calls can reuse compilation from previous
scopes and are not a measurement of fresh-process startup. Steady-state medians
exclude compilation, phantom generation, and geometry setup. Device timings are
not compared to host-to-host timings. `XLA_PYTHON_CLIENT_PREALLOCATE=false` leaves
memory for the external libraries. Laptop clock, thermal, and power variation
remain sources of noise; inspect the samples and rerun on your target machine.

`reconstruction_benchmark.py` reconstructs an analytic Gaussian from independent
sinograms with a detector covering the diagonal field of view. It reports both
the filter/backprojection operation and the public `fbp()` call, with inputs
already on the device. The public call includes geometry preparation and the
final angular scaling. It compares TomoJAX backends, not ASTRA/TIGRE reconstructions.


## Accuracy gates and diagnostics

Both scripts return a nonzero exit status on a failed accuracy gate.
The default relative L2 limits are 6% for the small forward-phantom matrix and
2% for FBP. CUDA must also
agree with the JAX reference within `5e-5`. Thresholds can be tightened with
`--max-relative-error`. Coarse grids or too few reconstruction angles may fail
legitimately. Requested but unavailable libraries and runtime failures fail the
projector comparison rather than being counted as successful measurements.

For actual GPU regressions and memory safety:

```bash
just test-cuda-full
XLA_PYTHON_CLIENT_PREALLOCATE=false compute-sanitizer \
  --tool memcheck --error-exitcode=99 \
  .venv/bin/python -m pytest -q -m gpu \
  tests/test_joseph_projector.py tests/test_fbp_accuracy.py
```

## Public workflow measurements

```bash
uv run --no-sync python bench/workflow_benchmark.py \
  --sizes 32 64 --geometries parallel lamino anisotropic \
  --methods fista spdhg align_gn --repeats 3
```

This runner times entire public calls with resident inputs: validation, geometry
preparation, automatic norm estimation when enabled, compilation, reconstruction,
alignment, and diagnostic conversion. It records the cold call separately from
repeated calls, all configurations, per-outer alignment statistics, finite output,
and analytic volume NRMSE. `--auto-norm` enables automatic FISTA norm estimation;
SPDHG always uses it here. `--batch`, `--views`, iteration budgets, and size lists allow larger and
irregular workloads. The default 0.6 NRMSE smoke limit catches failed or empty
reconstructions; raise iterations and pass a tighter `--max-nrmse` for
time-to-quality studies. Alignment starts with small sinusoidal pose errors
against analytically generated data.

## Fixed-quality complete reconstruction comparison

This compares complete reconstructions against fixed full-volume quality gates;
the `gaussian-v1` suite and its acceptance thresholds are defined in
`compare_reconstructions.py`. Run:

```bash
uv run --no-sync python bench/compare_reconstructions.py \
  --sizes 64 128 256 --views 180 --repeats 7 \
  --methods tomojax_fista tomojax_cgls_jax tomojax_cgls_cuda astra_cgls astra_sirt tigre_cgls \
  --output bench/results/gaussian-quality.json
```

Each method/case runs in an isolated process using identical host inputs. Data
are generated separately from exact Gaussian line integrals. Complete solves
include geometry, layout conversions, norm estimation where applicable,
compilation, transfers, diagnostics, and full-volume quality verification.
No amplitude fitting, positivity, or regularization is applied. FISTA uses zero
regularization weight. Discrete integration models still differ across libraries.

To continue an interrupted sweep, repeat the same command with `--resume` and
the same output path. Resumption requires identical source hash, environment,
case lists, budgets, repeat count and timeout. Completed failures are retained
and skipped just like completed successes; resumption never selects a better
retry. Only missing comparisons run, and fully completed fixtures are skipped.
An ordinary run refuses to overwrite an existing output. Result writes use
atomic replacement so an interrupted write preserves the preceding record.
If source or hardware changed, use a new output file and keep the old evidence.

Each candidate starts at zero and runs one uninterrupted solve with a fixed
budget of 1, 2, 4, 8, 16, 32, 64, 128, or 256 iterations. This matters because
[ASTRA CGLS resets its state on each `run` call](https://astra-toolbox.com/docs/algs/CGLS3D_CUDA.html).
The first accepted budget is repeated seven times. `cold_search_verified_ms`
includes process startup, fixture loading, and all smaller failed candidates.
`selected_budget_warm_verified_median_ms` measures repeated full solves at the
selected budget (excluding offline budget selection). Individual samples and all
rejected candidates are retained.

Peak process GPU memory is sampled by `nvidia-smi` at a 10 ms interval,
filtering by worker PID. It covers imports, budget search, and repeated solves,
including allocator and context overhead (`null` means no sample was captured,
never zero memory). Failed execution, timeouts, quality failures, and
unsupported adapter comparisons are recorded explicitly and return a nonzero
exit. The TIGRE adapter supports centered parallel scans.

The optional `tomojax_multires_cgls_cuda` method uses the fixed two-level
policy in the goal document, counts both levels within the same total iteration
budget, and includes preprocessing and interpolation in each complete solve.
That policy was developed on Gaussian phantoms; use the separate structured
datasets to check its limitations without changing the policy:

```bash
uv run --no-sync python bench/compare_reconstructions.py \
  --suite structured-v1 --sizes 64 128 256 --batch 180 --repeats 7 \
  --methods tomojax_cgls_cuda tomojax_multires_cgls_cuda astra_cgls \
  --output bench/results/structured-quality.json
uv run --no-sync python bench/compare_reconstructions.py \
  --suite structured-noisy-v1 --sizes 64 128 256 --batch 180 --repeats 7 \
  --methods tomojax_cgls_cuda tomojax_multires_cgls_cuda astra_cgls \
  --output bench/results/structured-noisy-quality.json
```

These suites use analytic chord lengths through five fixed ellipsoids. The noisy
version adds reproducible 1%-RMS Gaussian measurement noise. Quality is measured
against voxel-center density. Budget selection consults truth offline across a
doubling grid, quantizing the crossing iteration. Serial worker ordering runs
cases sequentially on the host.

## References

- [JAX benchmarking guidance](https://docs.jax.dev/en/latest/benchmarking.html)
- [ASTRA 3D geometry conventions](https://astra-toolbox.com/docs/geom3d.html)
- [ASTRA 3D projector and direct API](https://astra-toolbox.com/docs/proj3d.html)
- [CERN TIGRE source and installation](https://github.com/CERN/TIGRE)

- [JAX compilation caching and function identity](https://docs.jax.dev/en/latest/jit-compilation.html)

## Plane-sampled CGLS model

CGLS samples voxel-center planes with bilinear interpolation and a matched
transpose. The CUDA transpose gathers contributions into each voxel without
atomic writes. Compare analytic accuracy and complete reconstruction quality,
not just kernel throughput:

```bash
uv run --no-sync python bench/compare_reconstructions.py --sizes 64 128 \
  --batch 180 --repeats 7 --suite structured-v1 \
  --methods tomojax_cgls_cuda tomojax_multires_cgls_cuda astra_cgls \
  --output bench/results/joseph-structured-quality.json
```

Complete solve comparisons keep frozen budgets and acceptance gates. Repeat
with `gaussian-v1` and `structured-noisy-v1`; failed gates remain failures.

## Independent material projections with gVXR

Install the optional simulator separately from the solver environment:

```bash
uv venv --python .venv/bin/python .artifacts/gvxr-env
uv pip install --python .artifacts/gvxr-env/bin/python gvxr==2.1.0 numpy==2.5.3
.artifacts/gvxr-env/bin/python bench/gvxr_dataset.py \
  --size 64 --views 180 --tilt 0 --output bench/results/gvxr-parallel-64.npz
.artifacts/gvxr-env/bin/python bench/gvxr_dataset.py \
  --size 64 --views 180 --tilt 30 --output bench/results/gvxr-tilted-64.npz
uv run --no-sync python bench/check_gvxr_reconstruction.py \
  bench/results/gvxr-parallel-64.npz bench/results/gvxr-tilted-64.npz \
  --iterations 32 --output bench/results/gvxr-reconstruction.json
```

Headless EGL rendering was verified on the NVIDIA test machine. gVXR is used
only by the generator. Its [official tutorials](https://github.com/TomographicImaging/gVXR-Tutorials)
cover the simulator API and additional mesh/material options.

`gvxr-materials-v1` contains three disjoint water, aluminum and PMMA cuboids,
physical detector offsets, translated rigid poses and optional 30-degree tilt.
The NPZ stores poses, material attenuation truth at 80 keV, raw expected photon
counts, normalized mono/poly projections, and a reproducible noisy poly channel.
The JSON sidecar records materials, spectrum, units, versions, hashes and checks.
Geometric lengths use mm; gVXR attenuation tables use cm^-1 and are converted to
mm^-1 before forming volume truth. Detector images use `(view, v, u)` order.

Monochromatic 80 keV data test the linear attenuation model. The synthetic
40/60/80/100/120 keV photon spectrum has fractions 0.12/0.26/0.30/0.22/0.10;
it is not a calibrated scanner spectrum. Both use 100,000 incident photons per
pixel by default. The detector is ideal photon-counting, without blur or
scatter. Noise uses NumPy PCG64 seed 128904 and independent Poisson draws from
gVXR's expected poly counts. Flat normalization uses the known noiseless incident
count; zero observed counts receive an explicit 0.5-photon floor before logging.
Noise is added by NumPy, not gVXR's internal noise generator.

Every generated projection stack must agree with independent analytic box-ray
lengths and the supplied material coefficients within `1e-4` relative L2,
verifying units, ray geometry, orientation, and spectral summation. Rendering
at 5× detector resolution and selecting pixel centers satisfies this check at
small tilted sizes.

The reconstruction script uses the exact saved poses and runs TomoJAX CUDA CGLS
and ASTRA CGLS for a fixed budget, reporting physical-scale volume error and
material biases and rejecting non-finite results or solver breakdown. On
polychromatic data, error against 80 keV truth combines beam-hardening mismatch
with finite-iteration error (and measurement noise on the noisy channel). Run
simulation separately from timed solvers to avoid GPU contention.

## Beam hardening validation

[`beam_hardening/`](beam_hardening/README.md) scores beam hardening
corrections against references they never see: gVXR-rendered polychromatic
phantoms in cone-beam CT and laminography, 2DeteCT's 60 kV scans against the
90 kV filtered scans of the same slices, the 40 kV walnut and monochromatic
synchrotron scans. One command per family:

```bash
uv run --no-sync python bench/beam_hardening/run.py simulation --split dev --methods none,oracle,spectrum
```


## Cone-beam comparison

[`compare_cone.py`](compare_cone.py) times TomoJAX's cone-beam projector, its
exact transpose and FDK against ASTRA (`cone_vec`, `FDK_CUDA`) and TIGRE (`Ax`,
`Atb`, `fdk`) on one circular scan of five ellipsoids, with errors against
exact analytic line integrals and the voxelized phantom, and times both
projectors again with the rotation axis tilted by `--tilt` (default 0.5°),
which TomoJAX handles with its general-geometry kernels. TIGRE runs in a child
process, since it refuses a GPU on which JAX holds memory.

```bash
uv run --no-sync python bench/compare_cone.py --size 256 --views 360 \
  --output bench/results/cone-256.json
```

### Full-view iterative frontiers

[`cone_matrix.py`](cone_matrix.py) measures one solver configuration per fresh
process, then repeats it warm. It includes initialization, normalization and
host transfers. `cold_with_loading` starts before numerical-library imports;
compilation caches are private and the filesystem cache is not cleared. Quality
scoring is outside the solver timer.

| Case | Input | Detector binning | Output grid |
|---|---|---:|---|
| `walnut1` | FIPS Walnut1 directory, orbit 2 | 2 | 501³, 0.1 mm |
| `walnut3` | Same walnut, all three orbits | 2 | 501³, 0.1 mm |
| `nikon` | Nikon seeds `47209 testscan korn01_recon.xtekct` | 2 | 500³, 0.1880371266 mm |
| `zeiss` | Zeiss HDTomo `.txrm` | 2 | 512³, 0.0833853988647461 mm |
| `cuo` | Zeiss CuO `.txrm` | 4 | Recorded field of view, fourfold grid binning |

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
uv run --no-sync python bench/cone_matrix.py walnut3 ~/data/walnuts/Walnut1 \
  --library astra --method ossart --iterations 1 --subsets 16 \
  --norms recompute --output bench/results/walnut3-astra-os.json
uv run --no-sync python bench/cone_matrix.py walnut3 ~/data/walnuts/Walnut1 \
  --library tomojax --method ossart --iterations 1 --subsets 17 \
  --output bench/results/walnut3-tomojax-os.json
uv run --no-sync python bench/cone_matrix.py cuo /path/to/scan.txrm \
  --library astra --method cgls --iterations 3 --storage host \
  --output bench/results/cuo-astra-cgls.json
```

Vary iterations, subsets and starts on both sides; compare the fastest points
that meet the same quality target, not equal iteration counts. Walnut targets
must pass both full-volume and reference-support errors against the authors'
reconstruction. Nikon, Zeiss and CuO use one calibrated ASTRA forward projector
for data residuals. `--save-volume temporary.npy` and `--compare-to temporary.npy` add a
full-volume image difference between runs; delete the temporary volume after
the pair.

ASTRA `--storage native` uses its named CGLS/SIRT algorithms; `--storage host`
CGLS uses an explicit FP32 recurrence with residuals and search projections on
the host. `--storage device-residual` keeps residuals on the GPU and only search
projections on the host; use `--batch 128` for the three-orbit walnut. OS-SART
and OSEM are explicit normalized updates over ASTRA's native forward and
backprojectors. `--norms resident`, `host` and `recompute` change only
column-normalization storage; include the fastest fitting policy in the
frontier. OSEM clips solve inputs at zero but scores the original log data;
`--start default` uses a positive uniform volume. Three-orbit ASTRA FDK starts
average the three physical orbits. The records include ASTRA iterative view
counts and host/device payload bytes for explicit recurrences.

NVTX ranges `cone-solve-0`, `cone-solve-1`, etc. identify individual solves in
Nsight Systems. For example, prefix a benchmark command with
`nsys profile --trace=cuda,nvtx -o cone` and extract its first warm solve with:

```bash
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_size_sum \
  --filter-nvtx cone-solve-1 cone.nsys-rep
```

Use profiles to count work and attribute costs; measure latency without the profiler.

## Several GPUs

[`scaling.py`](scaling.py) times TomoJAX, ASTRA and TIGRE on one GPU and on
several, from host arrays to host arrays: the cone projector and its
transpose, FDK, and CGLS from zero, the one iterative solver all three have,
on `compare_cone.py`'s ellipsoids. Each library and GPU count runs in a child
process of its own. TomoJAX shares the views (`devices=`), ASTRA takes the GPUs
from `set_gpu_index` and TIGRE from `gpuids`; an operation a library cannot
spread over several GPUs still reports its time. `walnut.py --gpus N --libraries
tomojax astra` does the same for FDK and non-negative least squares on a FIPS
walnut, and `walnut_alignment.py --gpus N` times aligning its three orbits.

[`modal_benchmarks.py`](modal_benchmarks.py) runs both on one Modal machine
for each GPU count, with ASTRA from PyPI and TIGRE built from a pinned commit,
and fetches walnut 1 from Zenodo into a Modal volume on its first run. Modal
bills by GPU time; start with a small `--size`.

```bash
uv run --no-sync python bench/scaling.py --size 256 --views 360 --gpus 1 \
  --output bench/results/scaling-256.json
modal run bench/modal_benchmarks.py --gpu H100:4 --gpus 1,2,4 --sizes 512,1024
```

The Modal run needs a clean checkout: it builds the wheel from HEAD, pins every
package to `uv.lock`, runs the multi-device tests on the machine before any
timing, and saves each result as it is measured, with every step's log and the
run's commit, hashes and command. ASTRA's CGLS3D_CUDA uses one GPU whatever
`set_gpu_index` names; TIGRE's CGLS projects with Siddon, twice per iteration,
and may stop early, which its record shows.

## FIPS walnuts (real lab cone-beam CT)

The FIPS collection (Der Sarkissian et al., Scientific Data 6, 215, 2019; CC BY
4.0; Zenodo records 2686726 onwards) scans 42 walnuts in three source orbits
each, with the scanner's recorded geometry and the authors' corrected one.

- [`walnut.py`](walnut.py) reconstructs one walnut (FDK or iterative, any
  orbits) and compares it with ASTRA and the published reference.
- [`walnut_alignment.py`](walnut_alignment.py) aligns one walnut's three orbits
  from the recorded geometry and compares the recovered orbit heights and
  reconstructions with the authors' correction (the figures in
  [the measurements](../docs/measurements.md#known-pose-twins-and-real-scans)).
- [`walnut_collection.py`](walnut_collection.py) does that for every walnut
  without storing the 6 GB downloads: it reads only the files it uses (about
  1.6 GB a walnut) from each zip on Zenodo by HTTP range requests, decodes them
  in memory, and fetches the next walnut while the GPU aligns this one. It
  writes one JSON line per walnut and each reconstruction's central slices,
  and resumes after the walnuts already recorded.

```bash
uv run --no-sync python bench/walnut.py ~/data/walnuts/Walnut1 --orbits 2 --method fbp
uv run --no-sync python bench/walnut_alignment.py ~/data/walnuts/Walnut1 --figures out/
cd bench && uv run --no-sync python walnut_collection.py --out ../.artifacts/walnuts --previews
```

The first full run (2026-10-08, one laptop RTX 4070, every 4th view, 2×2 binned
detector, alignment levels 4 and 2, 20 non-negative FISTA iterations; about 17
minutes a walnut, set by the paced download) recovered every walnut's orbit
heights from the recorded geometry:

| All 42 walnuts | Orbit 2 | Orbit 3 |
| --- | --- | --- |
| Authors' height change | −0.298 to −0.397 mm | −0.645 to −0.794 mm |
| Size of TomoJAX minus authors, median (largest) | 0.014 (0.067) mm | 0.022 (0.095) mm |
| TomoJAX minus authors, mean | +0.011 mm | +0.020 mm |

On the 0.1 mm grid, those per-orbit median disagreements are 0.14 and 0.22 voxels;
TomoJAX's heights vary about half as much between walnuts as the authors' do.
Against each walnut's published reference the median relative error inside
the walnut is 0.276 with the recorded geometry, 0.159 with the aligned one and
0.157 with the corrected one. Walnut 41's reference is itself blurred, so its
errors (about 1.4 for all three) say nothing about the geometry.

In walnuts 4, 6, 26 and 29 the aligned reconstruction is the corrected one
moved 1 to 1.25 voxels along x (aligned against corrected: about 0.10 before
moving it back, 0.025 after, as for the other walnuts). Moving the object
sideways needs the along-beam `dy` in some views, which the default pose
parameters leave out, so the least-motion estimate keeps the position the
solve reached; the data fix it only weakly through magnification. The script
now records that shift and both comparisons with it removed
(`aligned_shift_voxels`, `aligned_vs_corrected_registered`).

## Multi-material chip-package phantom

The [TXJ100 generator](phantoms/bga100/README.md) builds a 5 mm wire-bonded
package with 100 solder balls, an editable Blender scene and a 960-view
laminography scan. The same meshes supply the model and the X-ray paths.
An independent gVXR check compares attenuation and phase at two angles.

Give the analyst only `inspection/L0042.nxs`. The simulation keeps the
rotation center, specimen motion and cavity sizes in `truth/`. The
[gallery](../docs/gallery.md#laminography-alignment-of-a-chip-package)
compares the wire bonds before and after each fit and shows how the
segmentation threshold changes the number of enclosed voids.

## Watch-movement phantom

[`phantoms/watch_blender.py`](phantoms/watch_blender.py) models a 29 mm
hand-wound movement with a pin-wheel escapement at 18,000 beats per hour.
The titanium main plate and four bridges carry a brass barrel with an
84-tooth drum and a 16-coil Nivaflex mainspring. Brass wheels with filleted
crossings drive steel pinions. A 20-pin silicon wheel meets two ruby pallets.
The Glucydur balance carries twelve gold timing screws and a 12.5-turn
Nivarox hairspring. The winding stem drives a pair of mitre gears, the
crown wheel and the barrel arbor. The plate and bridges are outlined by
smooth unions of two-dimensional distance fields. Blender's Manifold booleans
fuse the parts of each material into a closed mesh. The exporter measures
the radius and height range from the vertices, including protruding screws,
and writes them to `watch.json`.

```bash
# Blender 4.5 LTS from https://download.blender.org/release/Blender4.5/,
# unpacked under .artifacts/tools/blender, and gVXR in its own environment
uv venv --python .venv/bin/python .artifacts/gvxr-env
uv pip install --python .artifacts/gvxr-env/bin/python gvxr==2.1.0 numpy==2.5.3
.artifacts/tools/blender/blender-4.5.14-linux-x64/blender -b --factory-startup \
  -P bench/phantoms/watch_blender.py -- /tmp/watch
```

[`phantoms/gvxr_transmission.py`](phantoms/gvxr_transmission.py) runs in the
gVXR environment and returns the meshes' pixel-averaged transmission for any
TomoJAX poses and detector: gVXR traces each mesh's path length on a detector
supersampled 2 × 2, and the attenuations are applied before the sub-pixels are
averaged. The [README figures](../examples/README.md#reproduce-the-readme-figures)
drive both scripts and voxelize their truth with
[`phantoms/mesh_voxels.py`](phantoms/mesh_voxels.py), which adds each surface
crossing's share of every voxel in vectorized form: the whole movement takes
about 4 s on a 512 × 512 × 107 grid. On 48 nominal views, TomoJAX's Joseph
projection of a 77 µm voxel truth differs from gVXR's line integrals by 0.099
relative L2, least at zero detector offset, from the partial volume of thin
steel and gold parts and from averaging transmission over each pixel.

### Calibre 11.5 wristwatch

[`watch_case_blender.py`](phantoms/watch_case_blender.py) fits the movement
in a 36.4 mm case. Under the dial, the centre arbor drives the minute
hand directly and the hour hand through two reductions. An idler takes the
fourth wheel's rotation to the outer seconds pipe. Two cranks turn once a
day to advance the 31-slot date ring and the 59-slot disc carrying two moons.
The calendar advances gradually during engagement. It holds position between
engagements by assumption.

The builder saves the individual parts in `watch.blend` before fusing the
watch head into 14 material STLs for gVXR. Allow 52 mm across for the lugs.
The [Cycles renderer](phantoms/watch_render_blender.py) adds the bracelet
and surface finishes. These stay out of the scan.

```bash
blender=.artifacts/tools/blender/blender-4.5.14-linux-x64/blender
out=.artifacts/calibre-115
"$blender" -b --factory-startup --python-exit-code 1 \
  -P bench/phantoms/watch_case_blender.py -- "$out/head"
"$blender" -b --factory-startup --python-exit-code 1 \
  -P bench/phantoms/watch_render_blender.py -- "$out/head" "$out/dial.png" dial 96
"$blender" -b --factory-startup --python-exit-code 1 \
  -P bench/phantoms/watch_render_blender.py -- "$out/head" "$out/Exploded.blend" exploded
"$blender" -b --factory-startup --python-exit-code 1 \
  -P bench/phantoms/watch_render_blender.py -- "$out/head" "$out/Running.blend" running
```

Choose `dial`, `top`, `back`, `macro`, `movement`, `section`, `exploded` or
`running`. A PNG captures the view and a `.blend` file keeps the camera,
lights and editable parts. The exploded view separates ten assemblies.
Frame 78 shows the full spread.

The running cutaway plays two seconds at one tenth speed. Timeline markers
locate the alternating releases. [The simulation](phantoms/watch_mechanics.py)
prescribes a 235° balance amplitude at 2.5 Hz. It solves the lever position
from the roller, advances the train under an assumed 1.5 mN·m barrel torque
and 80% efficiency, and limits travel at each pallet contact. The winding
train stays locked during playback. Spring shapes preserve strip length.
This model omits friction at individual contacts, elastic tooth deflection,
manufacturing tolerances and feedback from the escapement to the balance.

Run `uv run pytest -q tests/test_watch_mechanics.py` for tooth contact,
both releases, shaft ratios, spring constraints and calendar indexing.
The Blender test in `tests/test_mesh_voxels.py` also checks the static
material meshes when `blender` is on the path.

## Procedural documentation phantoms

Three NumPy/SciPy phantoms in [`phantoms/`](phantoms) are recognizable
samples with sharp edges, fine features and several materials. Each function
returns an `(n, n, n)` volume of attenuation in mm^-1 in `(z, y, x)` order and
a metadata dict with the voxel size, field of view, energy, materials and
seed. The object is fixed in mm, so `n` only sets the voxel size and a 2n grid
gives the same object at twice the resolution. Edges are antialiased by
supersampling occupancy near boundaries; foils and cracks thinner than a voxel
are integrated analytically. Attenuation coefficients come from xraylib 4.3
(`CS_Total_CP`) at the stated energy and are listed in each module.

- `porous_rock.porous_rock`: a 1 mm sandstone core at 30 keV, 4.3 µm voxels
  at n = 256 (parallel-beam synchrotron). About 1300 sub-angular quartz,
  K-feldspar and zircon grains, partly dissolved feldspars, clay seams and
  pendular clay at contacts, a calcite-cemented patch, pyrite framboids and
  cubes, intragranular cracks and a microfracture; 19% porosity, 99% of it
  in one connected pore network.
- `battery.battery`: a scaled 18650 cell, 8.5 mm across, at 80 keV, 35 µm
  voxels (lab cone-beam or high-energy synchrotron). A nine-turn Archimedean
  jelly roll of graphite on copper, separators and particulate NMC811 on
  aluminum, with aluminum and nickel tabs, a split center pin, a beaded can
  and a crimped header; a stainless-steel particle across a separator and a
  delaminated cathode coating near z = 0.
- `lattice_part.lattice_part`: a 10 mm Ti-6Al-4V powder-bed part at 100 keV,
  47 µm voxels (lab cone-beam). An octet-truss lattice inside a shell with
  drain holes, adhered powder and surface waviness, gas and contour pores, a
  lack-of-fusion flaw holding unmelted powder, a broken strut, a tungsten
  inclusion and loose powder trapped in one corner.

```bash
python bench/phantoms/porous_rock.py --n 256 --preview /tmp/porous_rock.png
python bench/phantoms/battery.py --n 256 --preview /tmp/battery.png --save /tmp/battery.npz
python bench/phantoms/lattice_part.py --n 256 --preview /tmp/lattice_part.png
```

The preview shows the central xy and xz slices and one zoomed detail. On the
laptop CPU a 256^3 volume takes about 75–95 s for the rock, 15 s for the
battery and 55–65 s for the lattice part.
`tests/test_procedural_phantoms.py` builds each at n = 24 and 32.

## External direct reconstruction baselines

The same fixed-quality runner also supports single-pass methods:

```bash
uv run --no-sync python bench/compare_reconstructions.py --sizes 64 128 \
  --batch 180 --repeats 7 --suite structured-v1 \
  --methods tomojax_fbp_cuda astra_fbp3d_cupy astra_fbp2d tigre_fbp \
  --output bench/results/direct-structured-quality.json
```

`astra_fbp3d_cupy` combines a CuPy/cuFFT discrete Ram-Lak filter with ASTRA's
voxel-driven `accumulate_BP`. Detector area / voxel volume cancels ASTRA's native
backprojection weighting, then `pi/n_views` supplies half-turn angular
quadrature. This scale is derived from geometry and independently tested under
changes of physical length units; it is not fitted to reference data. The
adapter includes uploads, filtering, layout conversion, geometry construction,
backprojection, synchronization, download and cleanup in each complete call.
Large stacks are filtered/uploaded in bounded view batches and accumulated into
a linked GPU volume. The batch uses a 512 MiB FFT-workspace estimate, separately
implemented from TomoJAX's policy. The record reports the selected batch size;
the estimate excludes volume buffers, allocators and library workspaces.
Single-batch cases retain ASTRA's cheaper `direct_BP` call without registered
data handles; only multi-batch cases need `accumulate_BP`.
The CuPy allocator and FFT plan caches retain normal repeated-call behavior;
the memory sampler includes their process allocations.

`astra_fbp2d` runs native `FBP_CUDA` on individual axial slices. `tigre_fbp`
calls CERN TIGRE's public `fbp` with its default Ram-Lak filter. These two
adapters currently support centered isotropic parallel fixtures only. Their
orientation and physical scaling are checked using an off-center Gaussian on
non-square axial slices. The TomoJAX CUDA FBP API also handles the shifted,
anisotropic parallel fixture, but does not expose a tilted voxel-driven FBP.
The filtered ASTRA BP can run tilted scans, where it is an approximate
initializer whose reconstruction error is still subject to the full gate.

`tomojax_fbp_host_cuda` calls the public `fbp_host` API with a fixed policy of
16 output slices and 32 filtering views per batch. Input and output stay in
host memory; transfers, slab assembly and output writes are included in every
call. The same policy applies to all sizes, suites and supported geometries.
The final partial slab uses the same compiled shape. Tilted geometry is recorded
as unsupported, and no case-specific slab tuning is performed in these records.

`tomojax_fourier_cupy` calls the opt-in public `tomojax.recon.fourier` API with
16 output slices per batch for every case. It uses six-point Kaiser–Bessel
radial interpolation, linear angular interpolation and a detector-Nyquist disk
cutoff. Host slab assembly, FFT/interpolation work, transfers, output writes and
the same full-volume physical quality check are included. The NumPy reference
is tested independently; the timed backend is explicitly CuPy CUDA. Tilted scans
are unsupported. The reconstruction is an approximate Fourier-slice inverse,
so both successful and failed quality gates are retained alongside FBP results.

Single-pass methods are evaluated once and repeated only if accepted. Their
records carry `budget_kind="single_pass"`; the legacy `iterations=1` field
means one whole call, not a CGLS iteration. A failed direct method is never
repeated at larger iteration budgets. Unsupported comparisons and failed
quality gates remain failures. Native/library filter differences can affect
errors, so always inspect physical-scale quality alongside time.

The direct adapters zero-extend raw rows to cover projected volume corners
before filtering, matching TomoJAX parallel FBP. The external helper computes
support from physical volume corners and saved poses, and padding is included
in every timed call, including native ASTRA and TIGRE FBP. Raw zero extension
assumes the object fits inside the detector.


`tomojax_fbp_joseph_cgls_cuda` and `astra_fbp_cgls` also compose FBP with a
subsequent CGLS solve. Each budget and repeat starts by recomputing FBP, so its
cost and transfers are included. TomoJAX's initializer stays on the GPU; native
ASTRA CGLS requires the host handoff even though its direct BP accepts GPU data.
The TomoJAX composition supports parallel and shifted anisotropic cases; tilted
CUDA FBP is recorded as unsupported. CGLS budget fields count refinement
updates and the record explicitly identifies FBP initialization. These
compositions do not change the default public solver or the acceptance gates.

## CGLS numerical stability

```bash
uv run --no-sync python bench/cgls_stability.py \
  --output bench/results/cgls-stability.json
```

The fixed 120-case experiment uses 20 signed datasets, three damping values,
two backends, and amplitudes from `1e-3` to `1e3`. A separately assembled forward
matrix and FP64 dense least-squares solve check the volume and stationarity.

## Large reconstruction check

```bash
uv run --no-sync python bench/compare_reconstructions.py \
  --suite gaussian-v1 --sizes 256 512 --views 720 --geometries parallel \
  --repeats 7 --methods tomojax_fbp_host_cuda tomojax_fbp_cuda astra_fbp3d_cupy astra_fbp2d tigre_fbp \
  --output bench/results/large-fbp.json
```

The full-volume error threshold is 0.03. Large phantom truth and analytic
projections are generated in bounded FP64 chunks, preserving component order
and casting each output element once to FP32.


## Known-volume pose recovery

`pose_recovery.py` fits independent analytic Gaussian measurements with the
public Joseph projector for a known object volume. It records truth, initial
and estimated per-view parameters, subpixel/angle errors, every iteration, cold
workflow time, and repeated workflow times (including transfers, integer FFT
correlation, and output transfer; fixture generation and error diagnostics are
outside the timer).

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python bench/pose_recovery.py \
  --sizes 64 128 256 --views 30 --interpolation cubic --noise .005 \
  --output bench/results/known-volume-cubic.json
```

The default case has three independent initial rotation errors within +/-3
degrees and two translation errors within +/-10 native detector pixels.
Rotations are right-composed with nominal poses; translations are in detector/
world x,z coordinates. The physical volume margin samples the same continuous
object beyond the detector-sized grid to bound omitted Gaussian tails.
Noise is independent Gaussian with sigma 0.005 times clean-data RMS by default.
The gate counts a view when its rotation-vector norm is <=0.01 degrees and its
two-dimensional translation norm is <=0.05 pixels, requiring >=99% accepted views.
Weakly observable noisy cases stay in the output, and the script exits 1 when
any case misses the gate.

`joseph_derivatives.py --interpolation cubic` benchmarks the cubic component.
Ordinary JAX reverse AD is limited to size 32 for cubic (64 for linear) to bound
its sample tape; larger cases compare against independent ordinary-JAX JVPs.


`joseph_pose_normals.py` compares the public fused pose-normal-equation operation
with an explicit Jacobian using the same CUDA projector, and checks a separate
ordinary-JAX directional gradient and quadratic form at every size. Both methods
return residuals and include geometry preparation, reporting compiler storage
estimates separately from process peak memory.

`pose_recovery.py` accepts `--normal-method explicit|fused` (default `fused`)
and `--line-search streamed|stacked` (default `streamed`). Both normal-equation
paths retain the current residual for line search and evaluate four nonzero
candidates plus a zero step, using the same damping, clipping, initialization,
and error gates. Streaming retains only the current candidate image and selected
per-view parameters/loss while preserving candidate order and tie behavior.
`--phantom nine-gaussian --initialization nominal --margin 0` tests nine fixed
asymmetric, noncoplanar smooth blobs with true perturbations within +/-3 degrees
and +/-10 native pixels starting from nominal poses (`--seeds 9345 128904 61937 --repeats 7`).

## Quality-verification buffers

Complete reconstruction timings include the same full-volume physical relative
L2 check for every method, converting and reducing bounded chunks in FP64
instead of allocating multiple full FP64 volumes, rejecting shape mismatches
and checking every chunk for nonfinite values.

Pose-fixture generation constructs the scan geometry directly and evaluates
analytic Gaussian integrals and noise in bounded view batches in FP64 before
casting to FP32; fixture generation runs outside the timed interval.

### Independent mesh corpus

`phantoms/corpus.py` separates CPU preparation/packaging from gVXR rendering.
`prepare CONFIG.json CASE_DIR` voxelizes closed material meshes on the stated
physical grid and writes six renderer plans: contained, contained motion, exterior, known motion,
and the exterior alone at nominal and moving poses. `pack CASE_DIR` applies
Poisson counts at four incident photon levels and writes self-contained NPZs
with voxel truth, true/nominal world-from-object matrices, geometry, a frozen
held-out split, material/source hashes and noise metadata. Photon-counting
spectra average transmission over energies and detector sub-rays before noise;
reference attenuation truth remains defined at `reference_energy_keV`.

Configurations explicitly supply `geometry` (`kind`, `grid`, `detector`,
`angles_deg`, and tilt or cone distances), `meshes`, `interior_meshes`,
`exterior_meshes`, `materials` (name and reference `mu_mm`),
`reference_energy_keV`, and `seed`. Spectral configurations also supply
`energies_keV`, `photon_fractions`, and each material's `mu_spectrum`.
Optional `save_energy_transmission` retains per-energy pixel transmissions for
CPU spectral recombination without repeating GPU path-length rendering.
Geometry dictionaries follow `Grid.to_dict()` and `Detector.to_dict()`.
Lengths are mm, volumes ZYX, projections view-v-u. The renderer supports square
pixels and a centered, untilted cone camera; sample laminography tilt is allowed.
Run preparation with `JAX_PLATFORMS=cpu`; run the separate renderer in the gVXR
installation, then package on CPU. The module docstring lists the commands.

`phantoms/partition_meshes_blender.py` partitions a closed mesh directory at
an explicit physical box into closed interior/exterior STLs. Its docstring
gives the Blender command. The partition box must equal the reconstruction
grid's cell boundaries. Exterior-only logs are stored separately: subtracting
pixel-averaged or polychromatic logs does not recover an exterior line integral.
Known motion combines a fixed axis error, detector offset, smooth drift, and
jumps; pose comparisons must first match rigid gauges.

For bounded native-size output batches, `corpus.py pack CASE_DIR --scenarios clean`
packages only the selected scenario; omitting the option packages all four.

### Closed sandstone meshes for independent projection

`phantoms/rock_mesh.py` samples the sandstone's mineral labels and writes one
closed STL per material, plus `rock.json` with compounds, densities, 30 keV
attenuations and mesh provenance. Install the optional mesh dependency in a
separate environment:

```bash
uv venv .artifacts/rock-env
uv pip install --python .artifacts/rock-env/bin/python numpy scipy trimesh
.artifacts/rock-env/bin/python bench/phantoms/rock_mesh.py \
  .artifacts/rock-meshes --n 192 --seed 0
```

Every cube uses the same six-tetrahedron partition for all materials. Its
linearly interpolated one-hot fields are contoured just above half occupancy,
so material interiors cannot overlap. Unlike the procedural voxel phantom,
this mesh object is discretized at the chosen build resolution and omits the
separately applied subvoxel cracks. Keep the meshes fixed across reconstruction
resolutions; obtain truth from `mesh_voxels.occupancy`, not by sampling the
original procedural object again. The meshes can be rendered with
`gvxr_transmission.py` using the coefficients in `rock.json`.

## Pretrained RAM 2 on 2DeteCT

[deepinv_ram.py](deepinv_ram.py) runs the same [Blur Labs RAM 2](https://huggingface.co/blurlabs/ram2)
checkpoint with TomoJAX and DeepInverse's `TomographyWithAstra`. Request
access to the weights and run `hf auth login`, or pass `--weights /path/to/ram2.pth`.
Use a CUDA PyTorch environment with TomoJAX, ASTRA Toolbox, DeepInverse and
[blurlabs](https://github.com/BlurLabsAI/blurlabs) installed. The tested
versions are PyTorch 2.10.0, ASTRA 2.5.0, DeepInverse
`79efc850` and blurlabs `0c965c86`.

Use the [2DeteCT](https://www.nature.com/articles/s41597-023-02484-6) [reader](beam_hardening/detect2.py) layout under
`~/data/2detect`. Place the mode 2 sinogram, dark and flats in
`raw/sliceNNNNN/mode2/` and the corresponding
published reconstruction in `reference/sliceNNNNN/mode2/`. From the project root, run each backend in a
separate process on an otherwise idle GPU.

```sh
python -m bench.deepinv_ram astra /tmp/ram2
python -m bench.deepinv_ram tomojax /tmp/ram2
```

Both runs use 360 views, either every tenth view over a full turn or every
third view over the first 108 degrees. The single detector row is as tall as
the voxel depth so ASTRA's 3D backprojector has the correct 2D scale. The
source and all ray centres stay fixed. The benchmark records the ratio of
the two inner products on the reference and the measured data as a scale check.

RAM 2 uses its default iteration budget, a fixed noise estimate of 0.008 in
line-integral units and an image scale of 0.025 mm⁻¹. Each JSON file records
three warm, synchronised model calls with the same seed, ten calls per
projection direction, and the peak **PyTorch** allocation. JAX and ASTRA
allocate outside PyTorch as well. Loading and compilation are excluded.
The NPZ files contain the final output and the area-averaged full-view
reconstruction for comparison. This reference shares data with the input
and is not independent ground truth.
