# Changelog

## Unreleased

- Fixed the sign of the vertical detector offset for SkyScan acquisitions with an off-center optical axis. Reload the original log and TIFFs to get the corrected geometry. Previously saved scans keep their stored geometry.
- PyTorch projectors and their adjoints accept a differentiable `poses=` table with one row per view. DeepInverse can share the table across a reconstruction.
- CUDA fan-beam projection and its matched transpose now process detector columns together for scans with one detector row and one slice. The new path uses up to 256 MiB for two accumulator planes. Larger slices use the existing tiled kernels.
- `tomojax.torch.Projector.as_deepinv()` wraps a CUDA projector and its matched transpose as a batched DeepInverse linear operator.
- `Grid.from_shape(shape=..., spacing=...)` takes both triples in NumPy `(z, y, x)` order. The `Grid` constructor keeps its physical `(x, y, z)` order.
- `Reconstruction.automatic` explains automatic method selection. `Alignment.diagnostics` exposes center measurements. Both read the existing `info` records, including after reload.

## 1.0.0 (2026-12-13)

TomoJAX 1.0 is the first stable release of the Python library, command line and TomoJAX Studio. Reconstruct parallel-beam, cone-beam and laminography scans, fit the scan geometry and save results with their acquisition settings. Studio can run jobs locally or over SSH and reopen a project to compare reconstructions.

[Install TomoJAX](https://tomojax.dev/installation/) · [Reconstruct a scan](https://tomojax.dev/quickstart/) · [Open a project in Studio](https://tomojax.dev/studio/)

### Migrating from the release candidates

- If you pin JAX to CUDA, use `JAX_PLATFORMS=cuda,cpu`. This requires CUDA and keeps the CPU available for streamed reconstruction and joint alignment.
- `slices=5` and `--slices 5` now select the single zero-based plane 5. The volume keeps its leading axis, with shape `(1, ny, nx)`. To keep the old stride of five, use `slices=slice(None, None, 5)` or `--slices ::5`.
- `tj.align(scan, fit="center")` still chooses a direct measurement on eligible axial parallel scans and a joint fit elsewhere. For a center-only fit with a grid, region, shape or solver settings, specify `method="joint"` or `--method joint`. Use `method="direct"` to require a direct measurement. Alignment records now identify these methods as `direct` and `joint` in place of `sinogram-focus` and `joint_volume_pose`. Read the direct estimator from `info["diagnostics"]["estimator"]` and the working grid from `result.grid`.
- `tj.reconstruct` and `tj.align` accept `shape=(nz, ny, nx)` with `region=` to change sampling within the selected field of view. The CLI takes `--grid NX NY NZ`. Geometry declarations now reject fields the chosen geometry cannot use.
- Cone-beam FBP records `result.method == "fbp"` and `result.info["solver"] == "fdk"`. Read reconstruction settings as `result.info["config"]["exterior"]`, for example, both before and after saving. Direct file output records the same source details as Python. Lazy inputs leave `views_sha256` unset (`null`) to avoid reading extra projections.
- `--config-keys` prints reusable TOML. Select a method to include its settings. Pass Paganin parameters as `--paganin 100 0.1 25 6.5e-7` or `paganin = [100, 0.1, 25, 6.5e-7]` in TOML. This replaces the comma-separated flag and separate `paganin_*` keys.
- `tomojax export` prints a readable summary. For scripts, use `--progress json` and read `info.summary` in the final result. For transfer checks, set `TOMOJAX_TRANSFER_GUARD` in the environment. The `simulate --transfer-guard` flag has been removed.

### Fixed

- `Rings` skips same-row mirror comparisons on rolled full-turn scans. Mirrored columns can sample different heights.
- Cone-beam views near an axis tie now use per-ray axis selection. Rounding the last detector row in a different order could make the CUDA backprojector skip a ray.
- The worker schema now distinguishes feature requests from feature results. Clients can validate masks registered from Python without changing the messages they send.

### Verification

The [formal verification guide](https://tomojax.dev/formal-verification/) describes which properties of the projectors, pose derivatives, iterative methods and multi-device reductions are proved, which depend on rounding assumptions and which are tested against the implementation.

## 1.0.0rc21 (2026-12-10)

- HDF5 calibration donors now supply the requested flat or dark frames. Pitchless NXtomo scans keep pixel units through unit-pitch detector or center overrides and save/reload.
- Studio replays trials with their recorded scan-opening settings. MCP preview dry runs validate requests without rendering images or publishing handles.
- Reconstruction preflight accounts for direct file output and selected planes when choosing resident or slabbed storage. Studio Overview marks unmade results with a dot and retains the status in the accessibility tree.
- Indexing on-demand projections pairs detector columns with the requested views just as it does on a held scan, including reversed row selections.
- SIRT rejects bounds that exclude finite voxel values. Enabling `nonnegative` preserves a stricter lower bound on SIRT, FISTA and SPDHG.
- A CLI watch-image or optional reconstruction PNG write failure emits a warning. A completed volume or alignment still exits successfully and lists the files written. A named preview and a watch image must have separate destinations.
- Studio delivers Stop even while Codex is starting a turn. It marks unfinished tool calls as failed when their agent stops or the project reopens. It records picture-write errors in the conversation. If Start over fails to save, the previous conversation and its pictures stay available.
- Independent axial SIRT and MLEM now spill host-slab output to a temporary file above half of available host RAM. Parallel and laminography FBP now use host slabs for rolled detectors when the output exceeds 40% of free device memory. Cone MLEM reports host-slab placement under `info["host_slabs"]`, replacing `info["host_volume"]`.

## 1.0.0rc20 (2026-12-08)

- On CUDA, the ramp filter of FBP and FDK runs as one kernel for transforms of up to 8192 points (detector rows up to about 3,000 pixels plus their exterior): it pads, transforms, filters and keeps the needed columns of two rows at a time, instead of separate padding, FFT, multiply, scaling and cropping passes. Filtering 16 rows of the 8,000 views of K11 52544 takes 29 ms instead of 61 ms on a V100S (Nabu: 33 ms) and 8.8 ms instead of 16.4 ms on Blackwell. The filtered rows agree with a double-precision filter at least as closely as before. Longer transforms keep the previous path.
- Plain full-data SIRT (an explicit `iterations`, or `acceleration=False`) takes an over-relaxed step of 1.75 by default instead of 1. It reaches the error of 50 unit-step sweeps in about 30 sweeps on parallel, cone and laminography scans and on the FIPS walnut, with the same smallest error against truth; with noisy data that smallest error comes sooner, so stop earlier. After 50 sweeps the error against truth of the equivalence check's scans falls from 0.135 to 0.108 (parallel), 0.145 to 0.118 (cone) and 0.483 to 0.456 (laminography). SIRT with momentum and ordered subsets keep a step of 1. `SIRTConfig.relaxation` now defaults to None, and `SIRTConfig.step` gives the step a solve takes; pass `relaxation=1.0` for the previous plain SIRT. ASTRA's SIRT3D_CUDA takes the same step through its `Relaxation` option and TIGRE's `SIRT` through `lmbda`; both default to 1.
- Paired cone transposes, used by host-slab solves of volumes too large for the GPU, `backproject_pair` and MLEM with a background, run the faster separable kernel once for each image instead of a separate paired kernel. On the 512³ cone scan the paired transpose takes 0.28 s instead of 0.38 s on Blackwell and, for host slabs, 1.31 s instead of 1.45 s on a V100S; resident volumes on a V100S take 0.93 s instead of 0.89 s. The results are bit-identical.
- CGLS no longer computes a transpose that it would only report: the update that spends the iteration budget skips the normal-equation residual, saving one transpose in each solve (one in 21 for 20 iterations). A solve that ends on its budget now reports `normal_residual_norm` as it stood before that last update, and the progress record of the last update carries no `normal_residual_norm`. Reconstructions are unchanged.
- On densely sampled scans, joint alignment updates every view's pose against the fitted image by the same comparison the image fit uses: each view less its offset and row ramp. The previous edge filter kept mostly the finest detail, which an image fitted on a sample of views resolves least, and it pulled even the sampled views off their fitted poses. The parallel twin (3,001 views) aligns to 0.37 px RMS instead of 1.56 px and the cone twin (3,201 views) to 0.31 px instead of 1.22 px, against 0.93 and 0.62 px before view sampling. Residuals in that comparison are weighed by Tukey's biweight, which gives no weight to what the image cannot explain at all, such as a rig crossing views the image was not fitted on; the small beads-and-rig control's worst view stays at 0.15 px (0.14 px before, 1.30 px without the biweight). On the 8,000-view beads-and-rig control the worst view falls from 1.95 to 1.69 px at the same RMS; truncated haze is within 3% (3.04 against 2.96 px RMS).
- The full-turn centre fit (`tj.align(scan, fit="center")` on a 360° scan) matches the fine-detail bands of opposite views by the envelope of their correlation, taken on the detector columns both views share. Half-acquisition scans, whose opposite views share only a strip of columns, keep their centre: on a 64-column test scan with 13.5 shared columns the axis is within 0.01 px. A detector that smears signal along its rows mirrors that smear between views half a turn apart, which moved the old match by pixels. On Diamond I13 scan 159815 the centre is now +119.4 px, against +123.4 px before and +120.0 px in the beamline's own processing, and its crops agree within 0.18 px instead of 0.66 px. On the 28 synthetic full turns of the held-out set the centre moves by at most 0.023 px.
- Automatic CGLS (no `iterations`, tolerance or damping) stops on views it does not fit, instead of on an estimate of the photon noise. It solves the even and the odd views apart; each half holds out every eighth view of the other half and declines the first update that would predict those views worse, and the result is the mean of the two halves. The noise estimate read noise low behind dense material, so CGLS ran on into the noise. On a V100S, against the previous default: the 512³ cone scan reaches an error of 0.073 in 21.2 s instead of 0.105 in 24.3 s, the 1024³ cone scan 0.070 in 351 s instead of 0.174 in 526 s (still on the GPU), 512 laminography 0.317 in 15.9 s instead of 0.328 in 26.2 s, and the FIPS walnut 0.135 in 106 s instead of 0.179 in 144 s. The 512² parallel scan ends at the same error (0.0647 against 0.0649) and takes 1.21 s instead of 0.94 s. The halves run one after the other, so peak GPU memory falls: 8.4 GB instead of 10.4 GB on the 512³ cone scan and the walnut, 2.6 GB instead of 4.0 GB on laminography. On truncated scans the error falls or holds, except on a 64-pixel cropped cone phantom (0.051 against 0.044) and the level of a truncated parallel cylinder (0.0169 against 0.0162). Results report `termination="held_out_prediction"`, count both halves in `effective_iterations` and give each half's record in `info["halves"]`; CGLS no longer reports `measurement_noise_rms` or `projection_error_rms`. Streamed CGLS updates the gradient before the iterate so the gradient overwrites the residual in place.
- The default SIRT stop measures photon noise as the mean of each detector patch's noise power over 1,024 patches tiled across the scan, instead of one median over 64 patches. Noise is larger behind dense material, so the median read the noise 9–21% low and the solve ran on into the noise. Each patch's noise comes from second differences, which a locally linear profile does not reach, so a smooth profile on a one-row detector is not taken for noise. The estimate takes about 0.3 s.
- `tomojax reconstruct -o volume.nxs`, and Studio and agent runs that save a NeXus volume, no longer measure the flat-field calibration of the whole detector before reconstructing. A band is calibrated from its own rows, as `tj.reconstruct` does, and the saved corrections record describes the calibration the reconstruction used. The command also no longer loads the alignment code. A 256-row band of K11 52544 saved as NeXus takes 11.8 s instead of 17.5 s on one V100S and 8.5 s instead of 9.7 s on one Blackwell GPU, within about 1 s of `tj.reconstruct` writing into an `out=` array. The reconstructed volumes are unchanged.
- CUDA FDK backprojection samples one layered, block-linear texture per view batch, holds up to 512 MiB of views per batch (up from 64 MiB), uploads the next batch on its own stream while the current batch computes, and builds segmented cone poses as one host stack. On a V100S, warm FDK takes 0.61 s at 512³ (down from 0.75 s), 5.66 s at 1024³ (down from 8.3 s), and 1.41 s on the FIPS walnut (down from 2.26 s), at the same error.
- Streamed CGLS replaces the gradient recurrence in place during verification (five working volumes instead of six), and unwatched solver programs claim their compiled working memory in one GPU pool region so large workspaces do not fragment the pool. On a 32 GB V100S, 20 CGLS iterations on a 1024³ cone scan stay on the GPU and take 307 s instead of 723 s streaming through host memory (298.5 s with the faster separable transpose below), at the same error. Native CuPy CGLS and the exterior solve also transpose their results on the GPU instead of on the host, taking 20-iteration 512 laminography CGLS from 12.1 s to 11.6–11.8 s.
- SIRT keeps projections on the GPU whenever they fit beside its four working volumes (five with momentum), recomputing each batch's row weights when projections and row weights do not fit together, and streams from the host only when the projections themselves do not fit. On a 32 GB V100S, 50 iterations of plain SIRT on a 1024³ cone scan (which previously ran out of memory) now keep projections on the GPU and finish in 747.3 s at 18.2 GB peak VRAM (matching ASTRA's 0.101 error in 854.7 s), and 50 iterations of laminography SIRT at 1024 × 1024 × 256 drop from 574 s to 361 s.
- The exact separable cone-beam transpose computes bit-identical weights with fewer instructions per tap, cutting transpose time by 10–11% on a V100S (512³: 0.519 s to 0.463 s; 1024³: 8.15 s to 7.36 s) and 21–22% on Blackwell (512³: 0.180 s to 0.140 s; 1024³: 2.58 s to 2.05 s). End-to-end on a V100S, 20-iteration cone CGLS drops from 19.5 s to 18.9 s at 512³ and from 313.5 s to 298.5 s at 1024³, and 50-iteration cone SIRT at 512³ drops from 47.3 s to 45.0 s.
- Single-device CUDA `tj.project`, `tj.backproject`, and `tj.Projector` calls use the z-contiguous volume layout on cone beams and inside `jax.jit` and autodiff traces, falling back to bands or in-place kernels on eager calls only when the compiled program's working memory does not fit. On a V100S, traced laminography forward projection at 1024 × 1024 × 256 drops from 48.6 s to 2.66 s, `jax.jit(jax.value_and_grad(...))` through `tj.Projector` drops from 52.8 s to 6.80 s (matching an explicit forward and transpose pair), and cone 1024³ `tj.backproject` drops from 16.0 s to 8.75 s (forward from 8.4–8.8 s to 6.0–6.3 s).
- Both parallel-beam CUDA backprojection kernels assign each block a 16 × 8 voxel patch over a run of z planes instead of a strip along x for better L1 reuse, with bit-identical outputs. On 16 slices of K11 52544 (2,560², 8,000 views) on the GPU, backprojection drops from 2.33 s to 1.45 s on a V100S and from 0.89 s to 0.39 s on Blackwell (FBP from 1.91 s to 1.56 s and from 0.60 s to 0.415 s; with detector rows off the slices on V100S, backprojection drops from 6.46 s to 2.90 s).
- Passing a device-resident JAX array to `tj.reconstruct(scan, "fourier")` on an unrolled detector checks finiteness and reads rows directly on the GPU instead of copying the stack to the host, and CUDA Fourier keeps forward and inverse cuFFT plans per device queue across reconstructions. On 16 slices of K11 52544 on the GPU, Fourier reconstruction drops from 1.39 s to 0.304 s on a V100S and from 0.188 s to 0.109 s on Blackwell.
- `tj.load` and `tj.load_frames` start the CUDA driver and open JAX's GPUs (only those in `jax_cuda_visible_devices` when it is set) on a background thread while reading a scan, CUDA Fourier workers claim their first slab and compile kernels on zeros while the first rows are read (with one GPU compiling and the rest loading from CuPy's cache), and large direct file writes on Linux split blocks over 16 MiB into parallel writes through separate file descriptors. On a 256-row band of K11 52544 through `out=` with fresh caches, Fourier reconstruction drops from 8.13 s to 5.17 s on one Blackwell GPU and from 10.08 s to 7.39 s on eight (against LEAP FBP's 8.19 s).

## 1.0.0rc19 (2026-12-07)

- Full-volume FBP of a raw scan starts sooner and keeps every GPU busy. Slabs of at most 8 slices stream through two workers per GPU, each slab fits its cylinder exterior from its own rows, and several GPUs take the next slab as each finishes. On Diamond K11 scan 52544 (8,000 views of 2,160 × 2,560), the whole volume takes 61 s instead of 94 s on one Blackwell GPU, 28 s instead of 42 s on eight, and 68 s instead of 131 s on four V100S.
- Reconstructing a band of rows from a raw scan measures the flat and dark fields and the view-weighted flat blend only on the rows the band needs and the 144 rows either side that the blend depends on; the corrected rows equal those of a whole-detector calibration, and the calibration record describes those rows. The blend's fit sends sampled views to the GPU in batches. A 256-row band of K11 52544 takes 12.3 s instead of 18.9 s on one Blackwell GPU and 17.3 s instead of 28.5 s on four V100S.
- Fourier reconstruction of a raw scan on CUDA gives each GPU a worker that reads its next slab's corrected rows while the previous slab is computed and written. The whole volume of K11 52544 takes 22.8 s instead of 27.6 s on eight Blackwell GPUs and 47 s instead of 50 s on four V100S. On GPFS, writing into a memory-mapped `out=` file runs at about 1.7 GiB/s, so a 57 GB volume takes at least 30 s to save that way; a NeXus output path writes without the mapping.
- Correcting a band of rows of a raw scan reads the band and measures its calibration once. On a V100S node, correcting 200 views of a 256-row band of K11 52544 takes 4.9 s instead of 10.8 s. A whole-detector calibration is measured 768 rows at a time, so the first rows can be corrected before the rest are measured.

## 1.0.0rc18 (2026-12-07)

- Studio says "Estimating time left…" until a run's pace settles, then counts down to the saved result; a step before the last says "left in this step" in the status line and in Activity. On a whole-scan Fourier run on four GPUs, the first figure now appears about a quarter of the way in and stays within a quarter of the true time.
- **Save as** sits above the save button of a result and lists every format with what it writes, such as "One .ome.tif file". Exporting a saved result runs on CPU without starting a GPU session or re-checking the scan, and each result keeps its own export destination.
- In Activity, a finished run's last slices stay under that run, not above the next run that is starting.
- Joint alignment on full-turn laminography scans measures the specimen's depth from texture and from where opposite views line up, sizing the working grid to hold wide meshes, plates, and smooth deep material such as bubble walls without specifying a grid. This brings both wire families of a tilted mesh into focus, keeps a free tilt fit on Diamond K11 scan 54013 (a ruby sphere beside a bubble) at −35.17° for an instrument value of −35.2° without doubling the bubble's edge, and records the motion reference and uncertainty in pixels when independent layers leave a detector shift ambiguous.
- Joint alignment damps each step's image solve by the noise variance left after the residual filter over signal power, without changing the objective. Laminography tilt fits starting 2° off no longer stall at the edges of the field and finish within 0.06° of the true tilt across the synthetic tilt checks (half the previous worst error), and truncated hazy and obstructed scans recover poses with lower worst-view error.
- Iterative reconstructions with the default cylinder exterior fit material beyond the detector in about half the time, reuse that fit on later solves of the same pixels and geometry in the session, and subtract only the calibrated exterior, leaving interior material to the fine solver. On the three-orbit walnut, 10-iteration CGLS error against the authors' reference falls from 0.105 to 0.067 (from 0.068 to 0.037 inside the walnut), and truncated cone-beam scans reconstruct with lower error inside the field of view. On one Blackwell GPU, the exterior adds 4.5 s to the first walnut solve and 2.2 s to later ones instead of 6.4 s to each; a 64³ lab-CT preview on a CPU takes 92 s instead of 196 s.
- When Studio cannot read a project's agent conversation file (`conversation.json`), it moves the file aside as `conversation.unreadable.json` instead of overwriting it and opens a fresh conversation with a note naming where the earlier file was kept; if the file cannot be moved, the panel says so and leaves the file untouched.
- Studio and the worker report errors that were previously silent: unreadable connection settings or job defaults (with where to fix them), unreadable live previews, TomoJAX's last error line when the worker exits unexpectedly, Slurm partitions that give no session size, damaged checkpoint records, unparseable Slurm session options, and failures to open the window's agent control file (exiting in `--no-window` mode). Canceling a file copy or upload waits for room on a busy connection instead of being dropped, and verification scenes show a failed setup step in the banner.
- A full-turn center fit (`tj.align(scan, fit="center")`, Studio's centre step) records how well rays half a turn apart agree at the fitted center as `agreement` and warns when it is below 0.5. A laminography scan opened as parallel gave a confident, wrong center (column 485 of 640 on a K11 ruby whose axis is at 322) with no sign of trouble; it now says the center does not describe the scan and asks for the laminography geometry and its tilt.
- Checkpointed reconstructions that write directly to NeXus flush the completed slab before recording it. Other GPUs can keep writing their slabs at the same time.
- FISTA on one CUDA GPU keeps its iterates in projector order when it starts from an image. This speeds up the native bands of aligned laminography scans. Output and checkpoint axes stay in sample coordinates.
- The exact cone-beam backprojector cuts per-sample work by about 14% while keeping the exact transpose of the forward projector. On the three-orbit walnut on one Blackwell GPU, a CGLS or SIRT iteration takes 1.30 s against ASTRA's 1.28 s (whose backprojector is approximate), and 16-subset OS-SART and OSEM sweeps take 1.39 s and 1.34 s against ASTRA's 2.10 s and 1.83 s.
- Reading FleX-ray projections logs nothing about their empty color map tag, which grayscale frames never use.
- `tj.load_reconstruction` reads a reconstruction saved without its scan, the default output of `tomojax reconstruct`, without a warning; its `scan` is None and `info["source"]` names the projections.
- `tomojax align` and MCP `align` mention objects crossing the field of view only when views are flagged, or when there are too few views to check.
- A scan or frames whose geometry has no views is refused with a message asking for at least one angle. Aligning a single view says alignment needs two or more.
- An angle file with more than one value on a line, such as an index before the angle, is refused with the line number; an angle file holds one column, the angle in degrees.
- `tj.load` and `tj.load_frames` take a declared geometry for a file that does not record one, as `tomojax correct --geometry` and worker `open` do: `geometry="parallel"` for an axial Data Exchange or NeXus scan, or `tj.DeclaredGeometry("lamino", tilt=35)` with the tilt or cone distances. The TOMCAT and Elettra recipes declare it.
- After a joint alignment, FBP reads each native view batch once per output slab. Several GPUs can filter different views for the same slices. On a rolled detector, FBP fits the exterior cylinder once using all views.
- Calibrating axial FISTA on raw HDF5 scans reads separated detector rows together in groups sized for available host memory. Large samples with ring correction need fewer passes through the scan.
- `tomojax export` and `tj.export` refuse a destination whose ending no format uses, such as `slice.png`, and list the endings. A trailing `/` names a slice directory, even one with a dot in its name.
- `tomojax inspect` says a file needs the arguments under **Issues** when it does, such as darks a Zeiss scan does not hold. It shows the pixel size a file records without a whole detector.
- Loading a FleX-ray orbit with a missing or extra projection names the file, such as `scan_000019.tif`.
- `tj.load` and `tj.load_frames` read a SkyScan scan's detector from its log (camera pixel, binning and optical-axis line) and start the horizontal center at the detector middle, as for other formats that do not record it. A log without a resize line needs no `detector=`.
- Large raw reconstructions transfer detector-row bands to CUDA GPUs faster. The CPU gathers rows from different views while the GPU receives the previous group.
- In full-turn laminography, default FISTA-TV extends each native-resolution band sideways by the distance a ray travels across it. Fine structure just outside the output stays out of neighboring slice edges.
- Studio, the CLI, and worker or MCP reconstructions with a NeXus output path write FBP, FDK, and Fourier volumes without mapping the file first. This speeds up saving large reconstructions on cluster filesystems such as GPFS.
- `tj.load` and `tj.load_frames` open CWI FleX-ray cone-vector scans directly (an orbit folder, a `.geom` file, or a parent directory holding all three source heights of a FIPS walnut, with per-orbit flat and dark fields). `tj.inspect` lists the geometry tables, omitted closing views, grid source, and calibration frame counts. `Scan.from_astra` uses ASTRA's default volume window bounds when `vol_geom` omits them.
- Axial FBP reads raw scans in detector-row blocks shared across output slabs and keeps a corrected band on the GPU when it fits. FBP and FDK check streamed samples for non-finite values during reconstruction instead of reading the scan twice.
- When `out=` is a writable C-ordered memmap of a named file on Linux, FBP, FDK, Fourier, and host-slab iterative output bands write contiguous axial slabs straight to the file without faulting old pages in as each GPU writes its result.
- After a row-fitted correction such as `Rings()`, joint alignment reads each detector row once to form all working resolutions and collect the noise samples.
- Joint alignment (`tj.align` and Studio's joint recipe) fits the working image from an evenly spaced subset of views along each arc, keeping motion between sampled views within about one working detector pixel, then updates every individual view's pose across the allocated GPUs. It measures neighbor shifts directly, accounts for attenuation outside the working grid on truncated scans, and handles a rig or other object crossing the beam without pulling poses. On a real 8,000-view scan, the Studio joint fit finishes in under 7 minutes instead of about 53 minutes. `result.info["image_view_count"]` reports how many views entered the image fit and `result.info["measured_poses"]` records the final per-view pose pass.
- Center fitting on a half turn accounts for attenuation at both detector edges. A smooth specimen that extends beyond the field of view does not pull the fitted axis toward the detector edge.
- Default FISTA-TV on full circular laminography scans fits a coarse background across the depth of the specimen and refines the requested slices at native resolution, so trials match the corresponding whole-volume slices. The fit accounts for disagreement between views when setting the TV weight and stopping, reducing broad bright and dark artifacts on truncated samples.
- Studio names a new result by what differs when the scan already has a result with the same recipe name and extent (such as `Usual treatment · with Suppress rings`, `Usual treatment · Joint alignment`, or `Usual treatment · centre at column 150`, or numbered when no step differs). Result file names omit spaces and middle dots (`Usual-treatment_20-slices.nxs`).
- Adding a scan in Studio runs TomoJAX's full read automatically after the quick header read so angles and geometry the header misses appear without asking; the scan shows **Reading** while either read runs, and the raw-frame slider labels each frame by kind (`Flat 3 / 38`, `Projection 12 / 1441`).
- A result's full record (**View everything that made this**) replaces the short **Settings that made it** list, shows the fitted rotation center under **Found for this scan** as a detector column, and omits the duplicate **File** readout. Write estimates on full-turn parallel scans widen with the known center's distance from the detector middle and say "at least" before any run finds it.
- To sweep candidate rotation centers in Studio, pin each detector column in turn under **Centre of rotation** and run a trial; each result is named by its column so **Flip through** in **Compare** distinguishes them.
- **Export** selects its destination folder in Studio's own file browser (**Choose destination…**, then **Use this folder**) on local and remote projects alike, including headless sessions, and labels its file count **Writes**.
- Connection states share one color and plain wording across the location chip, **Connections**, and a project-wide banner offering the next step (**Log in…**, **Set up TomoJAX…**, **Retry now**, or **Choose results folder…**). Remote setup shows elapsed time while checking or installing; the connection editor keeps **Save connection** / **Connect** and two-step **Remove connection…** in a footer; SSH prompts use plain field labels (**Password**, **Passphrase for the key …**) and show the new fingerprint and `ssh-keygen` command on a changed host key. Slurm time limits are entered in hours, refused fields are outlined in the resource form, and the form locks while the session restarts.
- In Studio, an expired login, a closed connection, or a results folder still to choose appears in the project banner as a next step (`status`), reserving connection failure (`alert`) for a refused or lost connection or a TomoJAX version mismatch. When SSH asks for a password or verification code again, Studio displays SSH's own reason as soon as it arrives while keeping any text you have already typed.
- In the Studio viewer, display window limits apply on Enter or when focus leaves **Minimum** / **Maximum** (with **Auto** beside them) and mark the window on the histogram; volumes without a recorded pixel size omit `1 px` from the heading.
- On **Recipes**, removing a step or way or deleting a recipe offers **Undo**, **Add a step** lists only operations not already in the recipe, and method choices include a one-line explanation; on **Scans**, the recipe menu offers **New recipe…**.
- **Add scans** selects multiple picked files, hides dotfiles, dims non-scan files, and labels Nikon and Zeiss scans by format; **Show in folder** highlights the copied file; **New project** on **This computer** accepts a blank results folder (using the suggested project folder in the placeholder) and offers **Choose…**; selecting a TIFF stack on **Scans** shows its images and **What do these images hold?**.
- Narrow **Results** tables (under 560 px) stack extent and step under the name; **Series** review steps forward and back through flagged scans; the command palette navigates with Up/Down while keeping search focused; status-bar cancel buttons name what they stop (**Cancel start**, **Cancel job**, **Stop reading**); closing a project restarts local TomoJAX so **Try a demo project** works without restarting Studio.
- **Clear ticks** leaves nothing ticked while keeping the open result on screen, so the next two results you tick are compared on their own.
- **What was read** displays the pixel size recorded in a raw scan's file (for example, `0.54 µm` for a DIAD scan) and shows **Not recorded in the file** when none is recorded. A center pinned on a scan with a recorded pixel size is placed in the units TomoJAX loads the scan in.
- Opening a project reads every scan's file headers again, so a scan added by an earlier Studio shows what this Studio reads from it, such as the pixel size a DIAD scan records. A read that finds nothing new leaves the views and measurements as they were.
- **Auto** in a comparison sets a display window that spans each compared result's own automatic window, keeping results with a wider range than the first unclipped.
- In a comparison, the histogram under the display window spans every compared result on one range so the window's edges fall on it.
- `tj.inspect` reports `loading.length_unit` as `"mm"` for a raw acquisition that records its pixel size, matching the unit it loads in.
- An agent's click takes focus like a pointer click, so closing a step after naming one of its ways drops focus instead of leaving a keyboard focus ring on **Add a step**.
- **Activity** and the status line translate every stage TomoJAX reports into plain words, from correcting the frames to preparing the GPU code, calibrating FISTA, and each alignment resolution and update ("Fitting the centre, shifts and tilt", "At half resolution", "Update 5"), instead of showing internal engine names.
- A run you stop reads **You stopped this run**, reserving "Slurm cancelled the job" for cancellations you did not make.
- Worker and CLI progress names each correction pass, solver setup, compilation, and first computation in progress, so clients can distinguish holding projections from fitting flat weights and planning a Fourier transform from running it.

## 1.0.0rc17 (2026-12-06)

- Time left counts each part still to come at the time a part typically takes, once every GPU a task runs on has made its first part. A GPU warming up or a part waiting on a read no longer stretches every part to come: a full-scan Fourier run on four GPUs that said 3 minutes with 51 s to go now says about 31 s.
- On reopening a project, Activity lists a remote run it has not yet heard from under **Last seen**, says Studio is checking it, and shows none of its earlier stage or progress until TomoJAX answers.
- Ring correction uses opposed measurements in a partial parallel scan to recover isolated detector errors that can leave an arc through the specimen.

- Iterative reconstruction with few views now limits the detail in its estimate of material outside the grid. This removes a diagonal lattice that obscured pores in FISTA-TV reconstructions.

- Concurrent reconstruction slabs writing to a NumPy memmap on Linux now identify the open output file reliably, including after a rename.

- Studio replaces **Process** and **Explore** with three top-bar workspaces: **Scans**, **Recipes**, and **Overview**. Results open on their own page under **Scans** (which also lists results made outside the scan's recipe, such as from **One operation**). Studio uses "run" for what you start and watch and keeps "job" for the queue's own unit; the full **Activity** page (**View all activity** from **Activity**) replaces **Jobs**.
- **Recipes** lets you build a list of steps from TomoJAX's catalogue, switch a step off, move it within its group, keep its output, or run it more than one way (including **Add a way that skips it**). Multiple ways appear side by side in a table with differing settings marked, and Studio warns when two ways are identical before a run makes duplicate results. A new way takes its name from what it does (such as **FISTA**) until you type one, and a closed step shows its settings as "name: value". **Vary** turns a list of numbers into one way per value, and **What a run makes** lets you tick individual combinations on or off.
- On a scan's page under **Scans**, a run reads as a sentence: recipe, how much of the scan (middle slices, every nth slice, a range, or the whole scan), how far through the recipe, and whether it runs in the session or in the queue. Clicking any bold word opens its choices in a menu below the word with a line explaining each option, without pushing the page down. **Run** reports how many results it will make and how many already exist, making only the new ones; each result is named by its ways and carries a record of what made it. The results table shows extent, how far each result went (**Whole recipe** when every step ran), when it was made (**Made** stays empty until created), size, and state. A failed run says why on the scan's run card with **Details** opening it in **Activity**, and a run that made nothing leaves no row. A new project's **Scans** page offers **Add scans** and **Add a folder as a series**.
- **What was read** shows the frames, recorded metadata, geometry to use where the file is silent, and a centre of rotation you can pin so runs stop fitting it. A raw scan whose frames are outside TomoJAX's recognized projection layouts (even under another name) shows **Not recorded** however it was read, including on a remote connection before a session starts, and Studio asks for its geometry before any run that aligns or reconstructs. A later read does not silently choose Parallel, and a run that fails because no geometry was set says why in plain words. Studio reports a centre as found only after an alignment finds one (no longer from the detector middle on open) and formats centres to a hundredth of a column.
- A result's page reads from the file's own record (extent, how far it went, when and where it ran, run duration up to job finish, and every step and way that made it), with **View everything that made this** for full settings, found values, version, and file. From there, **Run the whole scan like this** queues the full scan with those exact settings, **Use these settings as the recipe** sets them as the scan's recipe, and **Delete** removes the result and its file (on a remote computer, deleted by its TomoJAX and only inside the project's results folder). A result added from another project or folder shows what made it and which scan it came from.
- Tick results in the list to compare up to eight side by side, or tick scans to compare one result across them; ticking the open result and another compares both instead of removing the open one. Panes share one slice, zoom, and display window, lining up a partial trial with the whole volume at the same place in the scan. **Flip through** steps through results one at a time with a strip and **Play**, and **Difference** subtracts one result from another with a scale. **Split** is removed.
- **Overview** lists every scan against every result its recipe makes, matching columns by what made each result so an earlier trial stays in its column if a column is renamed. Cells show **Ready**, progress, **Waiting**, **Failed** with the reason, partial trial coverage, or **Not made**, beside when each scan was added and its centre. One sentence runs everything not yet made on the whole scan as a single Slurm array. While a session is open, **Overview** shows host and single-GPU memory needed by the largest scan and warns when a queued job requests less. Scans whose run failed, stopped early, covered less angle than their neighbours, or fitted an outlier centre are flagged **Needs a look**, and each series is listed with its folder watch and **Review**.
- Studio adds an agent panel. **Ask about this** in the top bar opens a project conversation with your installed Claude Code or Codex beside the page, starting from what is on screen. Studio starts the program on your own sign-in with only Studio's window tools: it cannot run commands or change files, and every window action waits for **Approve** or **Decline**. Messages arrive whole, each tool call opens to show its answer and pictures, `tomojax-studio://` links to scans, results, recipes, and runs open in Studio, `@` inserts a reference, and **Stop** ends a turn. The conversation stays in the project and shows its cost or token count so far.
- Agents driving Studio gain `studio_items` (listing the project's scans, results, recipes, and runs with `tomojax-studio://` links) and `studio_open` (opening a link at its view or reporting when it has been deleted). `studio_wait` with a key waits for text inside that control, `studio_snapshot` can limit output to one control and show long labels in full, result rows are keyed by name, and window pictures no longer come back as a single colour while the 3D view is timed.
- Export's **Crop** uses a from–to pair per axis and **Value range** uses low and high fields instead of JSON text.
- Queued runs show live slices (**Latest slices**) in **Activity** during alignment and reconstruction, progress uses Studio's own wording ("Correcting the frames", "0 / 8 parts") with accurate step names until completion, and local jobs show where they run. Studio spells **Grey** for the greyscale colour map and "centre" across its screens.
- Studio reads acquisition files without taking HDF5's file lock, so a detector file still held for writing or a lock inherited by a started process no longer makes parts of it unreadable. Choosing an HDF5 file to add as a scan names any parts that cannot be opened yet.
- Studio starts a session only when something asks to compute (**Run** in the session, which starts one and waits for it, or opening **One operation**); reopening a project holds no GPU. Processing settings no longer preview as you edit them (run the middle slices in the session instead), and **One operation** removes **Slice preview**, **Centre sweep**, **Correction preview**, **Object extent**, and **Keep result** (use **Vary** on the centre with **Flip through** for a centre sweep).
- Accepting a checked Python or launcher in **Set up TomoJAX…** takes effect immediately on **Start session** without reopening Studio, and the setup review describes the connection's own launcher rather than the site default. The **Scans** page shows how long the last matching run took, and both it and the job resource form warn when the time limit is too short. Workspace tabs stay put when the device name appears, raw-scan frame sliders count frames, times display in the local time zone, **Recent** lists remote projects by name, typed paths stay intact while a folder loads in the file browser, and **Import** names the chosen file or reads **Import this folder**.
- Studio opens version 3 projects as version 4, turning each scan's distinct settings into a recipe and each variant into its scan with that recipe while keeping provenance on old results. Version 2 and earlier projects are no longer opened.
- Default FISTA (`tv_weight=None`) slice trials on matching unposed, unrolled axial parallel scans calibrate TV noise on native detector neighborhoods (before exterior fitting) from a fixed acquisition-wide sample and solve only the overlapping 32-plane bands containing the requested slices. Whole-volume runs use the same calibration, bands, TV neighbors, and stopping updates so a trial slice matches the full volume. On dense scans, resident bands reuse full-data gradients across rotating angle groups between full-view updates (`loss_full_view_interval`), checking the stopping score and final budgeted step on every view.
- Raw HDF5 acquisitions whose selected frames are outside TomoJAX's recognized projection layouts (`data/projections`, `projections`, or `instrument/detector/data`, including links to the same dataset) report an unrecorded geometry (`loading.geometry = "not_recorded"`) even when the file contains angles or detector pixel sizes. Open and correct the frames as usual, and declare the geometry before aligning or reconstructing them.
- Joint alignment compiles its projection linearization, small pose solves, image curvature, and refinement anchor before placing the scan on the GPU, keeping first-time compilation within the alignment memory plan. It also bins raw projections on the device as they are corrected, reuses the working volume across view batches on CUDA fits, distributes cubic backprojection by voxel slab on larger fits, and can use a second GPU during linearization, line search, and pose refinement.
- Worker jobs can keep flat calibrations, per-row ring fits, rejected views, and fitted alignments across runs (`open.fit_directory`), letting trials and whole-volume runs share fits through their last common step. Recipe results record their scan, steps, selected slices, alignment findings, devices, resources, and run times under `made` in the file metadata. `plan` supports multi-branch recipes, reporting per-branch and peak host and single-GPU memory directly from acquisition headers without reading detector pixels.
- Worker `submit` accepts `session: true` to run a job in the session executor, and script lines marked `"publish": true` publish separate results listed under `results` in the receipt. Studio jobs pass their reserved GPUs to FISTA and CGLS (keeping explicit device choices) and write side views for large published volumes.
- **Overview**'s **Run** in the queue sends scans that belong to no series; before, every such run failed at once with "invalid type: null, expected a string".
- **Overview** shows a dash where a scan's recipe makes no result of that column, counts each scan's results from its own recipe, and says when what is left is still being made.
- Lengths read in the prefix people use: voxels of 0.54 µm, a 20 µm scale bar and slice positions in the pixels' unit, in place of 5.400e-4 mm.
- Before TomoJAX has read a scan's file, **What was read** says the geometry in the file is not read yet and selects no geometry, and a geometry shown there is never saved as your choice. Before, a new remote project could save Parallel for a file that records none, and **Run** started without asking.
- **Retry job** on a failed run resubmits the run's whole recipe under the new job. Before, it sent the recipe's run with no steps, and the worker refused it.
- Disk estimates on **Overview** and a result's **Run the whole scan like this** count the recipe's binning, crop and view selection: an 8×-binned whole scan of 2560 × 2160 frames is about 111 MB, not 57 GB.
- An export on a remote connection with no session starts one to plan its files, as **One operation** does. When the session was stopped or failed to start, the export and **One operation** forms say so with **Start session** beside them, in place of "Waiting for TomoJAX".
- A run that has finished at Slurm while its result files have yet to show names the machine they will show on. Reopening a project shows a remote run as **Last seen running** (or queued) in the status line, **Activity** and **Overview** until Studio has heard from the connection, with no stale time left.
- The ring fit's `views` setting reads **Angle groups for the fit**: every view is still corrected and kept.
- Time left counts from the pace a task keeps after its first part, and shows once two more parts have set that pace. Setup before the first part, such as compiling, no longer stretches the estimate: a 74 s Fourier reconstruction no longer starts at 16 min.
- A run's status line no longer repeats a step's words ("Aligning · Aligning").
- `tomojax-studio --no-window` takes `--size` and `--scale` as `--snap` does, so agents' pictures come at the size asked.

## 1.0.0rc16 (2026-12-01)

- Fourier slab reads on CUDA deliver progress to the calling thread. An exception raised by the observer stops the reconstruction, including an out-of-memory exception.

- A full Fourier reconstruction through Studio now reuses each GPU's FFT plan across slabs and reads corrected rows as it goes. Checking a raw scan for checkpoint reuse no longer triggers a full detector-row fit.

- Fixed-iteration axial FISTA with an explicit TV weight calibrates whole volumes and trial slices from the same acquisition-wide sample. A trial holds only its contributing band of detector rows and TV neighbors.

- A Slurm job stopped before its work began, while it still waited for TomoJAX to start, runs again when Slurm requeues it. Before, it ended with the message about raising the time limit, which applies only to a job stopped after it began without saving progress.

- An agent driving Studio's window sends Studio's shortcuts as `mod+k`: ⌘K on macOS and Ctrl+K elsewhere. A letter key types its small letter unless Shift is held. Before, `ctrl+k` was the documented example, which on a Mac is Control+K and does not open the command palette.

- On macOS, the CLI and Studio can again reconstruct directly into a NeXus file. They identify the output from its open file descriptor when checking it against live inputs.

- Select axial planes with `tj.reconstruct(scan, slices=...)`, the CLI flag
  `tomojax reconstruct --slices`, or `slices` on worker and MCP `reconstruct`.
  FBP, FDK, and Fourier read only the contributing detector rows and distribute
  output bands over visible GPUs. Fixed-budget axial FISTA solves only the
  planes reachable by its updates; other iterative solvers solve on the full
  grid before selecting planes. Worker and MCP `reconstruct` can write a NeXus
  volume directly with `path` (and `force`), and `save` accepts `slices` for
  selected detector rows of a scan. This replaces the `reconstruct_slabs`
  Python function and worker operation.

- Raw scans loaded with `tj.load` or `Frames.corrected(...)` now correct
  projections on demand. Alignment, direct reconstruction, backprojection, and
  saving read detector bands or view batches directly. An iterative
  reconstruction holds the corrected input once. Use `scan.held().projections`
  in Python when you need a full array.

- Studio validates reconstruction settings against the selected scan. Ring correction previews reuse the detector rows read for a new fit.

- Published the worker contract for slice selection, durable result records, fit reuse and memory estimates for recipe runs. Fit reuse and result records are reserved in the schema and rejected by the current executor.

- Changing only a run's time limit keeps **Takes** and the warning that Slurm would stop the run before it finishes. Before, a shorter limit hid both, as the last run like this was looked up by the whole resource request.

- A Slurm job stopped at its time limit runs again only when it saved progress in that attempt; one that saved nothing ends and says to raise the time limit. Before, a job with a one-minute limit requeued itself until cancelled, holding a GPU each time. Slurm's warning before the limit is now a fifth of a short limit rather than five minutes, so a short job is no longer stopped as it starts.

- A session that stops before TomoJAX is ready, as when a saved connection's Python is missing, is no longer started again and again: the location chip reads **session did not start**, gives the cause, and offers **Set up TomoJAX…** and **Start session**. A session that was running and then ended still restarts by itself.

- A queued job reads as waiting: **Activity** lists it under **Waiting to start**, its button counts it as queued, and the recipe steps of a queued run say **Queued** instead of **Running**.

- After **Connect to a computer** checks a new connection, the **New project** dialog lists that connection among the locations, chosen, instead of naming it only in the results folder's label.

- An agent can drive Studio. A running Studio serves MCP tools on a local port that read the window as a screen reader does (`studio_snapshot`), act on a control by its key (`studio_act`), wait for text or a control (`studio_wait`) and return a picture (`studio_picture`), with a token per session and a connection file only your account can read. `tomojax-studio control` calls the same tools from a shell, and `tomojax-studio --no-window` runs Studio with no screen for agents and tests.

- **Install matching TomoJAX** works on a login host without `uv` on its path and with a small home quota, as at Diamond: Studio loads `uv` from an environment module or fetches it with the host's `python3`, installs into the folder chosen under **Install in** with uv's cache and any downloaded Python kept there too, and says plainly when that folder runs out of room. The connection remembers the folder for the next version.

- On a Slurm connection the interactive session starts when something first needs to compute (a step's settings or previews, or an agent's tool), not on connecting, so browsing and viewing hold nothing on the cluster. A new connection's session is a small share of one GPU node rather than one CPU core and 2 GB. The location chip shows the session as the job it is, with its size, time limit and **Stop session**, and the setup screen says in words what it found ("wilson can queue jobs on Slurm and has no GPU itself. Studio asks the queue for a small session (…) the first time you try a setting").

- An agent can set up or repair a connection. `tomojax mcp` adds `connection_probe` (platform, GPUs, Slurm partitions the account may use, Python, TomoJAX, `uv` and room on the first host), `connection_try`, `connection_run` (a command on the far host), `connection_test_job` (a tiny job that imports TomoJAX on a compute node and reports what it saw) and `connection_save`, each also a `tomojax-worker connect NAME` option. None starts a login; an expired one comes back as `login_needed`.

- **Ask an agent** opens your own Claude Code or Codex in a terminal with Studio's window tools and TomoJAX's data, job and connection tools for that session, and a first message saying what you were doing and what went wrong. It is on the connection screens, beside a connection failure, on a failed job and in the command palette (Ctrl+Shift+A). Studio reads whether each agent is installed and signed in from its files and runs neither to find out. **Copy prompt** gives the same message with how to add the tools to another agent.

## 1.0.0rc15 (2026-12-01)

- Studio stops a connection whose Python environment has another TomoJAX than Studio before anything runs there. The location chip reads **needs TomoJAX 1.0.0rc…**, the message names the environment and both versions, and **Set up TomoJAX…** checks the computer again and offers **Install matching TomoJAX** or another environment. Before, Studio 1.0.0rc14 ran a job with a 1.0.0rc13 environment, which failed with "Object contains unknown field `alignment`". The worker serves files at once and asks its interpreter for its TomoJAX in the background; it starts no executor and accepts no job until the interpreter answers, and when the version differs from its own or there is none it says why in an `executor` event in the new state `refused`.
- A job that is expected to run past its Slurm time limit says so: **Activity** and **Jobs** show "About 20 h left, but Slurm stops this job at its 1.0 h time limit in about 58 min", the status bar adds "past its time limit", and the Run panel warns before a run when the last run like it took longer than the time limit asked for.
- A queued Slurm job expected to start more than a day ahead shows the date and time ("likely to start on 4 Dec at 14:20"), and Slurm's reasons read without repeated words ("the nodes it asked for are busy").
- Connecting through a gateway that can reach the next host by itself, as Diamond's login host reaches wilson, no longer asks for a second login when the connection is new. Saved connections already worked this way.
- On Linux without the X11 keyboard library, Studio says which library and package to install and exits, instead of panicking with "Library libxkbcommon-x11.so could not be loaded".
- The sagittal plane of a full-size remote volume opens in about 0.1 s instead of 27 s. A run that writes a volume of 1 GiB or more then writes its side views beside it (the volume averaged over 2 × 2 × 2 and 4 × 4 × 4 voxels, stored so that a sagittal plane is one read), which took about 75 s for a 2160 × 2560 × 2560 volume at Diamond after the result was already open. A sagittal plane at overview resolution comes from them and the probe says it shows the mean of the voxels there; zooming in reads stored voxels.
- A run on a Slurm connection with no job options of its own asks for one GPU's share of a GPU node (its cores and memory divided by its GPUs) on the partition the interactive session uses, with at least the memory TomoJAX's plan asks for, instead of one CPU core and 2 GB on the first partition listed, where a full scan could not run. At Diamond a full raw DIAD scan (8,000 views of 2160 × 2560) ran on k11 this way, with 1 GPU, 10 cores and the plan's 272 GB, in about 3 minutes.

## 1.0.0rc14 (2026-11-30)

- A corrected scan path clears its error in the import browser. Project and connection settings, resource requests, TIFF stack imports, and export destinations also clear their errors when corrected.

- **Explore** reads remote 3D previews in overlapping slabs and shows the size and loading percentage of each sharper view. Switching between **3D** and **Both** reuses a read when the panes need the same sampling grid.

- **Correct** and **Align** fetch both sides of a before/after preview together at the displayed resolution. The worker reads sampled rows from NumPy files in parallel and reuses native detector rows when reconstructing the before and after slices.
- Removed **Check against data** from **Explore**, including view flagging, flagged-view exclusion variants, and omitted-view scoring, along with the corresponding worker and MCP preview operations. Held-out evaluation stays available through Python (`tomojax.evaluation`), the worker, and MCP.
- A finished recipe run opens its volume in **Explore** when its input scan is still selected, and **Activity** lists completed jobs under **Finished**. The worker retries stale file handles when reading job status, reads recovery checkpoints only for stopped jobs, and Studio clears a temporary job progress error after the next successful poll.
- When creating a remote project, typing a results folder treats it as the parent of a new project subfolder, like choosing a folder in the browser. A folder error clears once Studio accepts the folder.
- Banded reconstructions report completed slabs, the expected total, and estimated time left as each slab finishes.
- The worker can fit the axial centre from sampled detector rows and stream a corrected reconstruction directly into its final NeXus volume (`reconstruct_slabs` writes checkpoint bands into `volume.nxs` and hard-links the finished file on the same filesystem). The saved file records its ordered corrections, including ring suppression. Single-frame, sinogram, and axial-slice previews reuse the opened acquisition's flat and dark calibration.
- Studio runs supported raw-scan recipes in detector bands without writing a full intermediate corrected stack. Every reconstruction run saves its volume once, without the corrected projections.
- In **Correct**, **Frames** shows the whole detector for one sample frame with per-frame corrections applied (noting when ring suppression or view rejection is omitted), while **Sinogram** and **Slice** read only the rows they need. In **Align**, the centre slider reads only the rows needed for one preview plane. The status bar shows the active request with its progress count, time left, and **Cancel** (including canceling pending interactive session startup while keeping file operations and detached jobs available), with **+N more** opening the other active requests in **Activity**.
- A scan whose corrected data is held in a temporary file, as a run does when the scan is larger than half the job's memory, now reconstructs without stalling on a parallel file system such as Diamond's GPFS. Fourier and FBP read the file in many parallel pieces, and Fourier serves several slabs from each band of detector rows. With 120 GB, `k11-52567` (8,000 views, 177 GB corrected) now runs load, **Correct**, the centre fit and a Fourier reconstruction in about 15 minutes, giving the same values as with the scan held in memory. Before, the reconstruction's input check alone ran for more than 20 minutes without finishing.
- **Preview on a binned copy** in the **Align** step works on a raw scan: the worker corrects and bins the frames with the **Correct** step's settings before the fit, where it stopped with "This needs a corrected scan". The worker's `align_preview` takes `corrections`, `epsilon` and `flat_weights` as `slice` does.

## 1.0.0rc13 (2026-11-30)

- A run of a raw scan no longer fails at once with `unknown geometry ''`, and **Load** no longer shows "Choose what the file contains." with nothing to choose.
- **Load** counts a raw stack's views apart from its flat and dark fields: `k11-52567` reads as 8,000 projections with 200 flat and 200 dark fields, not 8,400 projections and no calibration.
- **Align** and **Reconstruct** preview a raw scan. The preview corrects only the detector rows around its slice with the **Correct** step's settings, so the centre of `k11-52567` previews in about 17 s. The worker's `slice` and `center_sweep` take raw frames with `corrections`, `epsilon` and `flat_weights`, and validating a reconstruction of raw frames checks it against the corrected scan's layout.
- **Restart session** restarts the session even when its resources are unchanged, and saving a new Python interpreter, launcher or job options for the project's connection reconnects it, so the location chip shows the TomoJAX version in use.
- **Change** beside **Runs on** runs the scan's recipe on the resources you choose (**Run on k11 · 4 GPUs**) instead of stopping with "A run needs at least one step".
- A Slurm run that fails within seconds shows **Failed** with its own reason in **Activity**, instead of "Interrupted · The Slurm job failed".
- **Process** in a project with no scans asks for a scan instead of showing the old **Open & calibrate** form, selecting a result opens it in **Explore**, and the inspector's heading reads **Process** like its tab.
- **Session resources…** and the job resources open with the connection's own partition, cores, memory and time from the moment a project opens, instead of one core, 2 GB and an hour or an empty form.
- A queued Slurm job says why it waits in words ("other jobs are ahead of it") and when Slurm expects it to start, instead of "((Priority))".
- A run of several steps says which step it is on (**Correcting**, **Aligning**, **Reconstructing**) and the task within it in **Activity** and **Jobs**, instead of only where it runs.
- A volume opens on its middle slices, also when it is chosen while a step's preview is showing, and the side planes of a large reconstruction on a network file system appear in about a second instead of over a minute: the worker reads a plane across a contiguous volume in parallel.
- A raw scan's view count leaves out its flats and darks above the image and on a volume's recipe strip.

## 1.0.0rc12 (2026-11-29)

- Studio now centers each scan on a five-step recipe (**Load**, **Correct**, **Align**, **Reconstruct**, and **Export**) in **Process** instead of separate Prepare and Reconstruct forms. Each step shows its status and summary on the step strip, previews its own settings in the viewer with a folded **Display** line above the settings, and keeps edits on the scan until you open the **Recipe** menu to revert, save a new recipe, update the shared recipe across scans that use it, or switch recipes. One run executes the whole recipe as a single job, with a Run panel estimating output size from the planned grid and run time from the last matching run.
- In the **Load** step, Studio displays what TomoJAX read from the file and lets you choose or edit the geometry (**Parallel**, **Cone**, or **Laminography**). A scan missing a required value (such as a laminography tilt or cone-beam source distances) is marked on the step strip and cannot run until you enter it.
- In the **Correct** step, choose **Slice**, **Sinogram**, or **Frames** and drag the curtain to compare before and after corrections. **Slice** reconstructs the middle plane on both sides, using flat- and dark-field calibration for the uncorrected side of raw frames.
- In the **Align** step, choose **Centre only**, **Centre and drift**, or **Everything**, or expand **Customise** to toggle individual shared and per-view terms. Centre-only fits preview as a detector column and **Use this centre for the scan** keeps that column in the scan's **Load** settings for later runs. Fits beyond the centre run on demand with **Preview on a binned copy**, showing one plane before and after alongside the fitted centre column, largest shift, and largest wobble, and marking the preview out of date when settings change.
- Selecting a volume in **Explore** switches between **Planes** (one large zoomable plane beside the other two linked panes, with axis-colored crosshairs, scale bars, **Values in the box**, and a **Cursor** readout in physical units and voxels), **3D** (three-point opacity curve, **Full** or **Brightest along the ray** rendering, **Lighting**, and **Show only the box**), **Both** (all three planes and 3D together), and **Check against data**. Clicking any step on a volume's provenance strip opens that recorded recipe as a separate editable variant without changing the original volume.
- **Check against data** projects a reconstructed volume back onto its measured views, showing **Measured**, **Predicted**, and **Measured − predicted** beside the **Difference by view** angle plot. Jump to the worst view, flag views to leave out as a new variant, or run **Score on held-out views** to score omitted views or refit the recorded recipe with every fifth view held back.
- Add a folder of scans as a series in Studio to run one recipe across all of them, submitting as one Slurm job array with adjustable concurrency on a Slurm connection. The series view shows progress counts, a per-scan chart (**Centre**, **Angular coverage**, or **Views** relative to the series median), a contact sheet tagging failed runs, partial scans, fewer views, and centres that differ from nearby scans, and worst-first review (**Pin to the neighbours' centre**, **Leave out**, **Accept as it is**, and **Rerun changed scans**). **Watch the folder** (off by default) processes new scans as they appear while the project is open.
- Opening a TIFF file or folder of TIFFs in Studio asks once whether the images hold **Projections** (with angles and optional flats and darks) or **Slices of a volume** (with slice order, voxel size, and value units).
- Studio uses Atkinson Hyperlegible Next for interface text, Azeret Mono for numbers, paths, and the wordmark, and IBM Carbon icons; the documentation site (`tomojax.dev`) uses the same two typefaces. The top bar holds the **Project** menu (**New project…**, **Open project…**, **Recent**, **Project settings…**, **Show project folder**, **Close project**), a location chip showing where the project runs and opening its connection and **Interactive session** panel, and an **Activity** popover separating running jobs from jobs that need attention. **New project** and **Project settings** let you name a project, choose **This computer** or a saved connection, and set the results folder.
- Studio adds keyboard navigation for recipe steps (`1`–`5`), sidebar rows (`[` and `]`), running a recipe (`Ctrl+Enter` / `⌘Enter`), dismissing popovers (`Esc`), moving the cursor or panning on a focused image (`I`, `J`, `K`, `L`, with `Shift` to pan and `Enter` to set measurement endpoints), and stepping through scans or views on the series chart and difference-by-view plot with arrow keys.
- The worker protocol and MCP `preview` tool add `align_preview`, `check_volume`, `score_omitted`, and `reconstruct_slice` / `paired` modes on `correction_preview`. The native worker adds `read_image_stack` for TIFF stacks and `stage_array_task`, `submit_array`, and `series_control` for Slurm job arrays.
- Ring correction of `k11-52567` (8,000 views, 177 GB corrected) on four V100S takes 103 s, down from 159 s in 1.0.0rc11, with the same corrected values. A corrected scan larger than memory is written to its temporary file before the file is mapped, because Diamond's GPFS writes a file that the same process maps at less than half speed (165 GiB took 47.5 s unmapped and 106–108 s mapped). Each GPU runs four batches at a time, so uploads, downloads and file writes overlap.
- `Zingers()` followed by `Rings()` is fitted and applied in the same two passes over the raw file as `Rings()` alone, instead of writing the uncorrected stack and reading it back twice. A step says how many neighboring rows it reads with `Step.row_reach`.
- `RejectViews` computes its statistic on every GPU and copies the kept views on eight threads into a new temporary file rather than into memory. `Rings(), RejectViews()` on `k11-52567` took 295 s instead of 481 s. `Scan.corrected` copies its input into a temporary file the same way when it is larger than memory.
- `tj.save` and `tomojax correct -o` write a large scan or volume into its NeXus file with eight parallel writes at the dataset's position, reading a scan held in a temporary file directly. Saving the corrected 177 GB `k11-52567` took 38–42 s instead of 296 s.
- Corrections on the CPU run one batch at a time. An FFT in XLA's CPU runtime waits for parallel work from the same thread pool, so `Paganin` batches running on every thread of that pool at once never finished; with four CPU devices `Frames.corrected(Paganin(...))` could hang.
- `bench/synthetic_scan.py` writes a raw scan of any size up to a full DIAD scan (2,560 × 2,160 pixels, 8,000 views) with known motion, laid out as K11 writes one: uint16 counts with flats and darks before and after the views, in an HDF5 file linked from a NeXus file that `tj.load_frames` reads without options. Scenes of sharp and smooth, dense and sparse, and truncated objects, poles that cross the beam for part of the scan, per-view translations and axis wobble with jumps, drift, sinusoids and jitter, a center offset, tilt and roll, and detector rings, dead pixels and flat drift are each chosen by name and seed. Line integrals are evaluated in closed form along the true rays, never through TomoJAX's projector. A full-size scan takes about 4.5 minutes on one V100S and 81 s on three.
- `bench/pipeline_speed.py` times loading, correction, center finding, each `fit=` setting of `tj.align`, reconstruction and saving on such a scan, cold and warm, by GPU count, through Python or through `tomojax serve` as Studio and MCP jobs do. Each row gives the pose error against the truth beside the time.
- `bench/fit_alignment.py` renders its analytic phantoms with the same closed-form renderer.
- `tj.align(scan, fit="center")` on a half turn images all its trial centers together on JAX's default device, a GPU when there is one. On a corrected scan the size of a DIAD scan the fit takes 1.3 s, or 3.5 s in a fresh process, where it took 5.2 s and 6.7 s; the fitted center is unchanged.

## 1.0.0rc11 (2026-11-29)

- Ring correction of a raw scan reads the file in large blocks. With `Rings()`, the 8,000-view DIAD scan `k11-52567` (88 GB of counts, 177 GB of corrected line integrals) took about 20 hours as a Studio job on four V100S; it now takes 159 s in Python with the same settings, and the corrected values are unchanged. Steps that need every view of a detector row fit what they need on blocks of rows, read a megabyte or more of each view at a time, and then correct the scan view by view.
- Corrections run on every GPU of the run, two batches at a time on each.
- A corrected scan larger than memory is kept in a temporary file written and read directly rather than through a memory map. On Diamond's parallel file system, writes through the map ran at about 0.4 GB/s and direct writes of whole views at about 5 GB/s.
- Corrections write the stack in batches of 256 MiB, about 11 views of a 2160 × 2560 detector, instead of one view at a time.
- `Step` has `fit` and `apply_fit` for steps that need whole rows: `fit` sees every view of a slab of rows, and `apply_fit` corrects any views of those rows. `Rings` implements both, and `apply` on such a step applies its own fit. A custom whole-row step now implements `fit` and `apply_fit` instead of `apply`.
- Studio's text is in plain words. Every operation setting has its own label, help line and named choices, an empty required setting says what to choose, and status, job, connection and error messages say what happened and what to do. Export's choices are menus.
- TomoJAX's loading errors name the parameter to pass. The CLI shows the matching flag, and Studio shows the message under the matching setting.
- In a project on another computer, adding scans before the results folder is chosen leads to choosing it. A message about a state clears when the state does, a form with nothing selected shows no errors, and closing a banner no longer animates the page.
- A single Studio connection serves CPU and GPU jobs across a site’s Slurm partitions. Choose a partition, GPUs, cores, memory and time when queueing. Each operation remembers its last request on that connection, and the worker records the resources with the job.
- The MCP `jobs` tool no longer fails when the job it reports has just finished and the interactive session is moving onto the freed GPU.
- Change the interactive Slurm allocation from the connection chip while files and submitted jobs stay available. MCP agents can inspect the same site limits with `status` and choose resources with `submit`.
- Studio's 3D view is no longer capped at 192 voxels a side. It arrives at about 80 a side, then refines to as many as the pane has pixels, up to 64 million voxels. A 2000 × 2000 × 256 volume shows at 1:25 in 0.2 s and 1:3 in 10 s on this computer; through a 1.2 MB/s link it shows at 1:25 in 0.4 s and keeps refining while slices still arrive. On a GPU too slow to turn the fine volume at the pane's size, such as a laptop's integrated one, turning draws from the 1:11 pass and the fine one returns when the hand stops.
- Each scan and result in Studio keeps its own zoom and pan, saved with the project; one opened for the first time is fitted.
- Studio shows the pixel value under the pointer in every 2D pane, with any tool chosen. Over a coarse overview the readout says that it shows one stored pixel in several.
- Studio has keys for zoom in and out (= and −), ten images back and on (Page Up and Page Down), the first and last image (Home and End), and turning the 3D view (Shift with the arrow keys), all listed in **Keyboard shortcuts**. Keys without Cmd or Ctrl leave a focused text field alone.
- `WGPU_POWER_PREF=high` draws Studio on a laptop's discrete GPU; the Studio README gives its power cost.
- Turning, panning or zooming Studio's 3D view keeps each frame within the display's refresh: the moving picture gets the GPU time the rest of the window leaves. On a laptop's integrated GPU at 3200 × 2000 a turn now reaches the screen as fast as a slice step (45 ms instead of 57 ms on this laptop's Intel UHD), drawn at about half the pixels a side while it moves; the still picture is unchanged. A discrete GPU keeps the full moving picture.
- On a slow connection, stepping back to a slice whose exact pixels have not yet arrived shows its quick preview at once instead of fetching it again: through a 1.2 MB/s link, back-and-forth slice steps on a 2000-pixel image took about 75 ms each and now take under a millisecond.
- `TOMOJAX_STUDIO_LATENCY=FILE` makes Studio log, for each scroll, drag, zoom or view key, the time from the input to the compositor's report that the frame showing its result reached the screen.

## 1.0.0rc10 (2026-11-29)

- After logging in to another computer, Studio groups what it found there as TomoJAX, Jobs and Results. Slurm partitions and the choice of CPU or GPU are single-choice rows, a long partition list scrolls inside itself with the chosen partition in view, and long paths wrap.
- A connection step that fails shows which step it was, the computer's own message and what to do next.
- A rejected verification code shows the server's message when the server is Ubuntu's OpenSSH.

## 1.0.0rc9 (2026-11-28)

- Studio connects to another computer from one form: type its address and, where the site has one, its SSH gateway. Each computer's questions (first-time host key, password, verification code, key passphrase) appear in Studio's window. Studio then reports what it found there: Slurm partitions the account may use, whether a GPU is available, and whether a matching TomoJAX is installed, which it can install. The connection is saved under the host's name. A data host runs Linux on x86-64 or Arm64.
- Reopening a remote project after its SSH login expires shows **Log in…** in the status bar. Signing in reconnects the project. If the data host stops answering during setup, Studio retries discovery.
- The connection form opens with the address field focused. Cancelling an SSH prompt takes you back to the addresses you entered. On the first connection to a host, **Cancel** has a visible focus ring and Return cancels.
- When a data host’s worker is too old for discovery, Studio reports the worker version, the version it needs and how to update it.
- `tomojax-studio` has a wheel for macOS 13 or later on Apple silicon. Studio on a Mac works on projects whose data is on a Linux machine, and with `tomojax[cpu]` on local projects.
- In the 2D panes, the wheel moves one image per notch and a trackpad one image per 8 points of travel, Ctrl or Cmd with the wheel and a pinch zoom about the pointer, the left and right arrow keys step whatever the pane shows, a zoomed image fills its pane, and panning cannot move the image out of view.
- Closing Studio while a job runs in the session keeps the window open and responsive, says whether a checkpoint is being saved or the job is being stopped, and offers **Quit now**.
- Studio uses Rune 911058d7.
- Studio and the MCP server start TomoJAX's Python with `-P`, so a file in the working directory named like a Python module (`queue.py`, `json.py`) no longer stops it.
- In Studio's 3D view, dragging turns the volume with the pointer, each wheel notch zooms by 1.2×, the same step as the toolbar, and middle-drag or Shift-drag pans. The view draws at the pane's full resolution when still and as sharp as the GPU allows while turning.
- A connection to a host whose name resolves to several addresses waits for the one that answers, and Studio shows which address SSH is trying.
- Studio and the worker build on macOS. When the data host runs another platform, Studio sends it the matching worker: one beside its own, a cached copy, or the worker from the same-version `tomojax-studio` wheel on PyPI, checked against the index's SHA-256. `TOMOJAX_WORKER_INDEX` names another package index.
- `tj.inspect` reduces native detector blocks directly in NumPy, computing projection statistics faster and using less memory on integer detector stacks. Studio displays and probes the first TIFF or vendor projection before those statistics finish. On remote HDF5 data, held scrolling through compressed side planes reuses decoded chunks across moving and exact grids, moving panes wait for sustained fast delivery before enlarging, and long sinograms overlap more row reads.
- Closing MCP or quitting Studio gives a checkpointed inline solve up to 120 seconds to save on the connected machine. Reopen the Studio project and select **Resume**, or repeat the MCP call with the same input, settings and checkpoint directory.

- Raw axial FBP and Fourier reconstruction distribute output slabs across the visible
  CUDA devices in one process. Each GPU uses the flat weights fitted to the same acquisition.
  Python and MCP `reconstruct_slabs` and plain `tomojax reconstruct raw.nxs -o volume.nxs`
  runs choose the devices and slab depth. The CLI dry run reads acquisition metadata
  and estimates the raw blocks and slabs held on the host and each active GPU.
  The CLI and MCP write disjoint NeXus slabs concurrently. In Python,
  `slabs.write_to(target)` fills a writable volume with the same bounded queue.
  On Linux, contiguous writable float32 NumPy memory maps use positional writes
  to their backing file.
  Flat/dark correction loads beam-hardening, distortion and phase-filter dependencies
  when those optional steps run.

## 1.0.0rc8 (2026-11-28)

- TomoJAX datasets and feature masks use NeXus format 2 only. A saved mask includes its recipe, coordinates, and sparse bounding box. CLI and worker outputs embed their command, resolved settings, and provenance; read a saved record with `tomojax inspect FILE --json`. The separate manifest file, `--manifest` option, rc6 reader, and `.npz` dataset container have been removed. Obsolete rc6 files report migration instructions before listing HDF5 datasets. To migrate rc6 files, install TomoJAX 1.0.0rc7 with `python -m pip install "tomojax[cpu]==1.0.0rc7"` and follow the [saved-object instructions](docs/support-matrix.md#saved-objects). Saved alignments register their reported detector-frame poses.
- `tomojax mcp` (and `tomojax mcp --connection NAME`) starts the Rust MCP server through `tomojax-worker` on a local or named connection. Install the matching `tomojax-studio` wheel on the client; the Python MCP server and `mcp` extra have been removed. An agent can run Python on the connected machine, submit durable jobs, reconnect to read results, read native masks, and upload or download files.
- `tomojax-worker connect NAME --install` installs the matching CUDA 12 Python executor through the first SSH host and prints the `python =` line for the connection.
- Remote sessions and cluster fixes:
  - The Rust worker discovers nested `NXtomo` entries (such as GDA's `/entry/tomo_entry`) the same way the Python loader does, and inspects HDF5 files through external links.
  - Uploaded files use the target umask and directory ACLs instead of `0600`, so files written into shared visit folders remain readable by collaborators.
  - Session launchers such as `srun` receive the executor's environment (`TMPDIR`) inside the launched task as well as outside it, keeping session directories visible to the submit-host worker.
  - `tomojax-worker connect NAME --check` streams executor startup messages (such as queued allocations or import errors), reports an early exit as a refusal with its reason, and reports job and preview state on timeout.
  - On a lagging shared filesystem, a finished Slurm job stays **Running** until its result is visible on the submit host.
  - While a connection's executor starts or queues, MCP reports `unavailable` for scientific tools and continues to serve files, jobs, and transfers. MCP calls longer than two minutes send heartbeats to keep their worker alive.
- Faster remote viewing and opening:
  - Studio shows the first projection of a raw scan (including mixed sample, flat, and dark frames) before numerical inspection finishes, gives the chosen pane the first read before background 3D volume fetches, and reads bounded regions from NPY and HDF5 files before decimation so a 2560³ volume opens under an 8 GB memory limit.
  - Zooming into a slice fetches finer registered crops for the visible region; the pixel probe uses those samples once they arrive.
  - On slow connections, moving previews size themselves from measured delivery time with optimized grayscale JPEG tables and exact integer detector planes compress in transit. The packaged worker uses runtime-dispatched `zlib-ng`, decompresses independent transverse HDF5 chunks concurrently, reuses neighboring samples from compressed chunks, and pages the remote file picker before reading file signatures.
- Studio interface updates: connections list machines with their state and next step; the job launcher is chosen from three described options; Activity and Jobs describe scheduler states in plain sentences and draw interrupted and unknown jobs in the attention tone; panes keep their pictures when TomoJAX stops; slice positions appear once in plain units without "unspecified" units or plural "1 views"; and plans name devices and placements and state what a check covers.

## 1.0.0rc7 (2026-11-28)

- Studio projects can use scans and results on an SSH workstation or Slurm cluster via `~/.config/tomojax/connections.toml` and `tomojax-worker connect NAME --login` / `--check`. A project on the laptop remembers its remote results folder, browses remote files, streams pixel planes, copies individual files up to 100 MiB with SHA-256 verification, and recovers or resumes queued, running, and checkpointed jobs when reopened.
- Studio ships the Rust worker (`tomojax-worker`) alongside `tomojax-studio` in the release wheels and tarballs. It serves image planes and file metadata, manages file transfers, supervises the Python executor, and submits durable process or Slurm jobs.
- On an offset axial parallel full turn, iterative reconstruction continues only the far detector edge. The coarse fit uses physical line integrals along each measured horizontal chord, including on a rolled panel. FBP, Fourier inversion and the truncation record use the same edge selection.
- Studio Explore lists the available export formats and their options. Choose a destination to preview the file count, payload size and reader calibration before queueing the export.
- Interrupted TIFF slice directories, raw files and MetaImage exports can resume from synced slabs when the input file and options match. The CLI, Python, worker and MCP use the same journal and destination lock.
- Export scan projections or sinograms with their measured angles, poses and acquisition positions. Select detector windows and views before export through Python, the CLI, the worker or MCP.
- FDK, parallel FBP, and Fourier inversion filter rolled measurements along physical horizontal detector lines. Quarter turns exchange rows and columns without interpolation.
- FDK computes angular weights, repeated-view grouping, and short-scan coverage from the effective source orbit, including pose-carried angles. Fourier inversion accepts per-view axial rotations about `z`.
- NXtomo files written by GDA with a SmarAct ψ or z-rotation command load their projection angles when the NXtomo entry omits them, warning and reading degrees if the command carries a millimeter unit label.
- Parallel half-acquisition scans use their full-turn overlap for the rotation-center fit, detector-derived volume size, and direct reconstruction. A saved scan records whether its grid was derived from the detector or stated by the file or caller, so a corrected scan saved before the center fit (or binned and reopened) retains automatic grid sizing when reopened while a stated grid keeps its extent. Older files that record only grid dimensions and pitches keep their saved extent. Inspection reports the complete field and overlap when the axis is known.
- Worker, MCP, and CLI `--progress json` replies include the scan's ordered correction history in `corrections` (`info.summary.corrections` in the worker and CLI; `structuredContent.corrections` in MCP, with bulk arrays externalized under `/corrections/...` in `info.arrays`). Worker and MCP `save` replies return the written dataset and manifest paths in `paths`.
- File writers protect the files behind live scans, including linked HDF5 detector data,
  vendor frame files and separate calibration. The worker, MCP, CLI and Python reject
  output names and checkpoint directories that would replace an input, including aliases.
  Validation releases its input files on return or error.
- Export a registered array to a NeXus NXdata signal at a chosen HDF5 path, or export a volume to an OME-Zarr 0.5 pyramid with `tomojax[zarr]`. Both preserve the physical coordinates of the written axes.
- OME-Zarr exports write one chunk at a time at each pyramid level, bounding codec memory when many CPU workers are available or the stack axis changes.
- `tj.save` writes NeXus format 2 with read-only, memory-mappable arrays,
  physical coordinate vectors and a processing record at `/entry/record`.
  TomoJAX 1.0.0rc6 cannot read format 2. Use this release to convert rc6 files
  to new paths. Choose the line for the kind of object being migrated.

  ```python
  tj.save("new-scan.nxs", tj.load("old-scan.nxs"))
  result = tj.load_reconstruction("old-recon.nxs")
  tj.save("new-recon.nxs", result, include_scan=result.scan is not None)
  tj.save("new-alignment.nxs", tj.load_alignment("old-alignment.nxs"))
  tj.save("new-simulation.nxs", tj.load_simulation("old-simulation.nxs"))
  ```

- Feature bands, overlays, grid comparisons, and registered solver inputs report mismatched physical coordinates before combining samples. Matching grids can be reused across handles and saved files.
- Loading uses explicit HDF5 projection, frame-label and angle paths in saved scans.
  Explicit flat and dark calibration corrects unlabeled counts in integer and
  floating-point storage. Geometry overrides retain acquisition gaps and restarts
  used by alignment. Unsupported dataset paths and calibration arguments raise errors.
- Inner feature bands include the rim at volume faces, edges and corners. A full 10 × 10 × 10 box has 488 voxels in its one-voxel inner rim.
- Reloading a saved scan with its stored detector preserves its fitted poses and rays,
  including after selecting views or binning. A detector override on a segmented cone
  scan changes the common sampling and moves each panel by the same physical offset.
  Passing `apply_poses=False` on a saved scan that incorporated Zeiss corrections raises
  `ValueError`; load the original `.txrm` acquisition with `apply_poses=False` for nominal
  geometry, or call `scan.with_poses(None)` to clear rigid poses.
- Joint alignment reports possible objects crossing the field of view in
  `info["disturbed_views"]` with per-view scores, half-open index ranges, angle spans,
  and a review message. Review the flagged projections, then pass confirmed ranges to
  `AlignConfig(exclude_views=...)` (or `exclude_views` in CLI TOML, worker, and MCP
  configs). Excluded views stay in `result.scan` with pose increments interpolated in
  acquisition time within each trajectory, and `info["fit_views"]` lists the retained
  input indices. `tomojax.alignment.api.disturbed_views` screens the coarsest binned
  measurements before a fit.
- `AlignConfig.detector_columns` (`"none"`, `"fixed"`, `"transient"`, or `"both"`,
  default `"none"`) models stationary detector stripes, changing column shadows, or both
  on the working projections during joint alignment, carrying transient column variance
  into the image and pose weights. `AlignConfig.image_tv_weight="coverage"` (default
  `0.0`) weights local total variation on the working volume by faint-ray noise and
  changes in detector-footprint coverage between neighboring voxels. Both options are
  available in Python, CLI `--config` TOML, worker, and MCP `align`.
- The general cone transpose reuses each detector footprint when all views in a launch
  fit in one 32-view tile batch. On the three-orbit FIPS walnut translation fit, the
  second fine step fell from 26.09 to 25.13 s on V100S and from 7.80 to 7.59 s on RTX
  PRO 6000 Blackwell, with bit-identical fitted images and poses.
- Two GPU tests account for FP32 reduction order across XLA builds: the Joseph projector
  test checks both sets of ray coordinates against the physical ray matrix and compares
  CUDA entry points on identical coordinates, and the ring correction test allows two
  FP32 epsilons at the sinogram peak when restoring view order.
- `SPDHGConfig.iterations` now defaults to `None`, scaling the update budget to
  `ceil(600 × √B)` for `B` measured-data blocks (an explicit integer still fixes the
  budget). SPDHG's automatic `tv_weight=None` uses the same isolated-voxel noise
  calibration as FISTA, and its stochastic step sizes scale with block selection
  probability.
- Export a registered volume as ImageJ TIFF, OME-TIFF, TIFF slices, raw binary,
  MetaImage, or AmiraMesh through `tj.export`, `tomojax export`, worker, and MCP.
  All interfaces accept `crop`, `binning`, `axis`, `dtype`, `range`, and format-specific
  `compress`; dry runs report files, axes, value mapping, and space estimates, and
  `tj.inspect` reads exported records back. A slice directory names its slices and owns
  its contents. The `prefix` option is removed.
- Bracketing flat sets taken before and after a scan are weighted by what a sample of
  the scan's views (about 1 in 64, at least 64) shows of each set, separating common
  row gain (estimated from columns with stable texture using local flat noise and
  interpolated by position, even when only a narrow strip stays stable) from local
  texture weights (`flat_weights="views"`, the default). A set taken with something in
  the beam is left out where the other set matches the views, a region where both sets
  carry different shadows keeps a fixed blend so `Rings()` can remove its fine part, and
  flat level stays continuous across one-sided edges. Views brighter than the inferred
  beam can raise its common level over each 16-row band, and pixels at or below the dark
  count are masked before taking logarithms so opaque regions do not produce nonfinite
  flat fits. Sets of one frame and sets that differ only by noise, level, or smooth row
  variation are interpolated by position. Pass `flat_weights="position"` in Python
  (`Frames.corrected`, `tj.reconstruct_slabs`, `tomojax.interactive.correction_preview`,
  `correct_frames`, `corrected_row_source`), `--flat-weights position` (or
  `flat_weights = "position"` in `--config`) on `tomojax correct`, or
  `flat_weights: "position"` on worker and MCP `correct`, `reconstruct_slabs`, and
  `correction_preview` to blend by position alone. The `flat_dark` record stores
  `flat_weights`, `flat_weights_from_views`, `later_flat_weight`,
  `flat_structure_unmatched`, and `flat_moved_by_views` (the detector fraction where
  views move the flat by more than 1%); above 1% of the detector, a warning reports the
  shift, explains that a shadow covering both flat sets with no open-beam views leaves
  the incident intensity uncertain, and names both remedies (`flats=` from a matching
  scan or `flat_weights="position"`; [flat fields](src/tomojax/corrections/README.md#flat-fields)).
- `flats=` and `darks=` given another scan's file (`--flats`, `--darks` on the CLI;
  `flats` and `darks` on worker and MCP `open`) use that file's flat or dark frames.
  Previously every frame in the file was averaged.
- Raw slab reconstruction saves whole-scan truncation and iterative stopping
  diagnostics in the output volume (`volume.reconstruction_info` in `inspect`) and
  returns them in worker and MCP summaries. Python callers collect the same record
  with `tj.reconstruct_slabs(..., info=info)`.
- Fourier reconstruction uploads a view-group table only when angles repeat, removing
  an empty CUDA upload that preceded context loss during a later FBP on a shared GPU.
  Reconstruction no longer retries an unspecified cuFFT plan failure as out of memory
  and raises `RuntimeError("The CUDA context is lost. Restart the process.")` when a
  lost context is confirmed. `just test-cuda` caps shared-GPU workers at the available
  CPU count as well as GPU memory.

- Scans of an object larger than the field of view reconstruct without the bright rim and
  bowl: `fourier`, `fbp`, and cone-beam FDK continue each detector row past both detector
  edges before filtering, as the projection of a uniform cylinder about the rotation axis.
  Each detector row gets one cylinder radius, fitted to its views' fall toward both edges,
  and each view's two continuations take their amplitudes from its own edge values; a row
  that ends at zero continues as zero, so contained objects reconstruct as before. On four
  simulated truncated scans (a tube around a contained sample, a wide plate, and bodies
  1.15 and 3 times the field of view), the interior level error fell from 4 to 99% of the
  body's attenuation to 0.1 to 6%, the bowl across the field fell from 18 to 210% to 0.3
  to 4%, and the rim fell from 60 to 770% to 0.3 to 6%. Edges, contrast between
  neighboring regions, and fine detail do not depend on the continuation; the absolute
  level is only as accurate as the cylinder model, and non-cylindrical shapes such as a
  square bar retain partial cupping and rim error. Voxels outside the field of view hold
  the reconstruction of the continued scan (`region="cyl"` masks them), and FDK keeps its
  filtered rows as far as the grid projects, as parallel FBP does. Set `exterior="zero"`
  in `FBPConfig`, `FourierConfig`, or `FDKConfig` (or `exterior = "zero"` in a CLI
  `--config` TOML file with an explicit `--method`, or `"exterior": "zero"` in worker and
  MCP method configs) to assume zero attenuation beyond the detector. Across medians of
  three runs per build and card on Tesla V100S 32 GB and RTX PRO 6000 Blackwell 96 GB
  GPUs, full-volume DIAD k11-52567 (8,000 views, `2,160 × 2,560²`) Fourier took 31.60 s
  on V100S and 12.60 s on Blackwell (versus 33.10 s and 12.00 s before continuation) and
  FBP took 324.40 s and 55.80 s (versus 338.40 s and 56.00 s). On a contained parallel
  cylinder (1,600 views, `1,024² × 512`) in a fresh process, continuation added 0.76 s on
  V100S and 0.39 s on Blackwell for Fourier, and 0.72 s and 0.48 s for FBP; on a
  truncated sphere cone scan (1,200 views, `384³`), it added 0.67 s on V100S and 0.33 s
  on Blackwell to FDK. Every reconstruction's `info["truncation"]` records `edge_ratio`,
  `outside_fraction`, `interior_shift`, `radius`, and `field_of_view_radius`; each slab
  of `tj.reconstruct_slabs` carries the record of its own rows, and `tomojax reconstruct`
  and MCP `reconstruct` append the share of attenuation beyond the detector when it
  rounds to at least 1%.
- Iterative reconstruction (`cgls`, `sirt`, `fista`, `spdhg`, and `mlem`) models material
  beyond the detector by default (`exterior="cylinder"`) through Python, CLI `--config`
  files, the worker, and MCP, including `reconstruct_slabs` (`sirt` and `mlem`) and
  checkpoints. A coarse fit to the cylinder-continued rows estimates the contribution from
  outside the reconstruction grid (skipped when detector edges are zero or every extended
  ray hits the grid); CGLS, SIRT, FISTA, and SPDHG subtract it once before the fine solve,
  and MLEM adds its nonnegative estimate to predicted counts at every update. Set
  `exterior="zero"` in the method configuration to fit the original data directly; an FBP
  or FDK warm start uses the same setting, and the choice is saved in `info["config"]`.
  The iterative truncation record adds `outside_grid`, `data_model`
  (`"continued_exterior"` or `"measured"`), and `background_treatment` (`"subtracted"`,
  `"additive_poisson"`, or `"none"`), and `tomojax reconstruct` and MCP summaries append
  the background treatment when an exterior fit ran.
- Multi-GPU iterative reconstruction scales faster on CUDA (`devices=` on `cgls` and `fista`).
  The axial parallel-beam CUDA backprojector now schedules neighboring threads along the middle
  view's dominant plane axis, evening backprojection time across contiguous angular ranges on
  multiple GPUs and cutting single-card time with bit-identical voxel sums. Multi-GPU FISTA
  shares automatic TV-weight noise-probe backprojection across devices (each device generates
  its own views from global indices and sums partial backprojections) and, for resident
  `float32` CUDA volumes of at least 64 MiB where the longest axis splits into slabs with a
  `tv_prox_iterations` halo per side, reduces view gradients directly into overlapping slabs
  (`psum_scatter`), runs the CUDA TV proximal per slab with the full grid's step size, and
  gathers the disjoint interiors (`all_gather`) instead of replicating TV on every device. Both
  parallel-beam and cone-beam FISTA use these paths. On Diamond K11-52567 (2,000 views,
  `64 × 2560 × 2560`, 50 warm iterations on four PCIe Tesla V100S 32 GB GPUs), CGLS drops from
  255.07 / 139.42 / 89.68 s to 223.19 / 122.17 / 73.70 s on 1 / 2 / 4 GPUs (3.03× on 4 cards,
  17.8% faster), and nonnegative FISTA-TV drops from 283.15 / 170.86 / 115.27 s to
  249.14 / 145.20 / 86.06 s (2.89× on 4 cards, 25.3% faster).
- `tj.align` reads and bins native projections on the host faster with bit-identical output
  images and pose tables. Slabs with all-finite pixels skip per-block pixel counting and
  precision-array allocation, summing contiguous rows in `float64` before reducing column
  blocks; slabs with non-finite pixels still average observed samples and allocate
  observed-fraction weights on first use. On Diamond K11-52544 (8,000 views of `2160 × 2560`,
  44.2 billion native samples, default `resolution=320`), `fit="translations"` drops from
  24.0 to 17.9 minutes on one Tesla V100S 32 GiB (read and bin 455.0 to 133.0 s) and
  `fit=("translations", "rotations")` drops from 20.0 to 16.0 minutes on one RTX PRO 6000
  Blackwell 96 GB (read and bin 277.7 to 51.0 s).
- Stopped-early scans at the standard NXtomo detector path now load the same
  frames as scans discovered by NeXus structure. Loading keeps the prefix
  covered by the detector, frame labels and angles. Inspection reports the
  original counts in `loading.frame_records`.

- Checkpoint and resume work through the worker and the MCP server. `reconstruct`,
  `reconstruct_slabs` and `align` take `checkpoint` (a directory, relative paths against the
  project directory). A checkpointed run that is canceled (`control` cancel, Ctrl-C on the
  CLI, `Control.cancel()` in Python) or sent `SIGTERM` saves at its next work boundary
  before stopping; `tomojax serve` now handles `SIGTERM` by shutting down that way, and
  `tomojax mcp` gives a worker running a checkpointed job up to two minutes to save when
  stopped (an MCP client must stop its server when signaled by a scheduler). The
  stopped run's error names its directory: `tomojax.errors.Canceled.checkpoint`, a
  `checkpoint` field on the CLI's JSON `error` record, the worker's `error` and the MCP tool
  error, whose `next` says how to resume. A checkpoint records what run it holds, how it was
  started (the command line and working directory, or the worker operation and its inputs'
  provenance), and when it was created and last saved; `tj.inspect(DIR)["checkpoint"]`,
  `tomojax inspect DIR` and the MCP `inspect` tool report it, and the MCP `inspect` of a
  directory lists the checkpoints in it. A worker slab reconstruction keeps finished slabs
  in `DIR/volume.npy` until it completes. `tomojax reconstruct --help` lists `--checkpoint`;
  `--seed` moves to the expert options.

- Every surface reports what the reader found and how a solve ended. `tj.inspect` (and
  `tomojax inspect`, the worker's `inspect` and the MCP `inspect` tool) adds `loading`: the
  length unit, where the rotation center comes from, whether the geometry is recorded, the
  frame counts a stopped scan was cut to, or the message naming the argument a file needs.
  Worker and MCP results add `detector_center_status`, `geometry_status` and `frame_records`
  to their `geometry`. MCP results carry every scalar the solver reports (`early_stop`,
  `termination`, `resolved_tv_weight`, `noise_score_rms`, `measurement_noise_rms`, ...) and
  an alignment's `diagnostics`; their text and `tomojax reconstruct`'s last line say how an
  iterative solve ended, as in "78 updates, stopped at the estimated noise level; automatic
  TV weight 4.75e-05". FISTA's `info` adds `termination` (`"noise_score"`,
  `"objective_tolerance"` or `"iteration_limit"`), as the other iterative methods report.
- Loading a file that records no rotation axis or pixel scale warns that the geometry must be
  declared, and reconstruction and alignment of such a scan say how to declare it from
  Python, the command line and the worker or MCP server. A log message repeated within one
  operation (such as a stopped scan's warning, once per reader) is reported once.

- "Checkpoint" now means saved state only. The points where a running job can pause or
  cancel are work boundaries everywhere: `progress.Control.checkpoint()` is now
  `Control.boundary()`, the CLI prints "canceling at the next work boundary", the
  protocol schema describes `advanced`, `paused`, `resumed` and `preview` records at work
  boundaries, and Studio's live solver frames are previews (`live::LivePreviews`).

- Unpenalized CGLS and full-data SIRT now stop when the projection residual RMS reaches
  an estimate of detector noise plus sampling error, capped at 50 updates
  (`CGLSConfig.iterations`, `CGLSConfig.tolerance`, `SIRTConfig.iterations`, and
  `SIRTConfig.acceleration` now default to `None`). Full-data SIRT enables FISTA momentum
  by default when `iterations=None` and `relaxation <= 1`; pass
  `SIRTConfig(acceleration=False)` for plain automatic SIRT. Passing an explicit
  `iterations=`, tolerance, or penalty to CGLS uses numerical stopping alone, and passing
  `iterations=` to SIRT runs that many plain sweeps unless `acceleration=True` is also
  requested. Ordered-subset SIRT (`subsets > 1`, 50 sweeps), MLEM/OSEM (50 sweeps),
  SPDHG (600 block updates), and `cgls_multires` (per-level budgets) keep fixed work
  budgets. Solver `info` reports `termination`, `early_stop`, `effective_iterations`,
  `measurement_noise_rms`, `projection_error_rms`, and `residual_rms` (CGLS) or
  `pre_update_residual_rms`, `acceleration`, and `slab_stopping` (SIRT). Checkpoints
  save stopping state and independent axial SIRT slab partitions.
- CGLS continues its conjugate recurrence after a periodic FP32 check finds it
  accurate, resuming the 16-update cadence instead of re-verifying every late iteration.
  Long solves still verify convergence and check a restarted direction on the next small
  residual.

- Long runs resume after a kill: `checkpoint=` on `tj.reconstruct`, `tj.reconstruct_slabs`,
  and `tj.align` (`--checkpoint DIR` on `tomojax reconstruct` and `tomojax align`) saves
  solver state, finished slabs, and finished alignment levels in a directory. Periodic saves
  run at loop boundaries once 10 minutes and 20 save durations have passed (capping save
  overhead at 5% of the run), after each finished slab, and on `SIGTERM` after the current
  iteration, slab, or step (exiting `130` on the CLI). Rerunning the same call with the same
  directory continues to the uninterrupted result and deletes the directory on completion;
  another run's checkpoint is refused. See
  [Resume a run after a kill](docs/large-scans.md#resume-a-run-after-a-kill).
- `tj.align(scan, fit="center")` (and `tomojax align --fit center`) now measures
  the rotation axis directly from the projections on unposed, unrolled, well-sampled
  axial parallel half-turns, without reconstructing a working volume (`result.image`
  and `result.grid` are `None`). Over up to 401 views it combines Fourier-slice edge
  sharpness, half-turn Fourier parity, and the sinusoidal first projection moment,
  then refines the center to fractions of a native pixel with up to 16 opposing view
  pairs (including endpoint-exclusive half-turns, narrow detectors, and large offsets)
  while accounting for stationary detector structure and linear flat-field drift.
  Passing `method="joint"`, a grid or region, joint solver settings, a multi-parameter
  `fit`, or another geometry still runs the joint solver, which now initializes axial
  parallel center fits from the measured center. `tomojax align --dry-run`, the worker
  `plan` command (`sinogram_focus_plan`), and Studio report this plan.
- `Rings()` (and `tomojax correct --rings`) is the single ring-artifact correction and
  estimates fine and wide detector offsets without a width parameter on half-turn and
  full-turn scans. `Stripes`, `--stripes WIDTH`, and `stripes_varying` have been removed
  from Python, the CLI, the wire schema, and Studio; replace `Stripes(...)` with `Rings()`
  and `--stripes WIDTH` with `--rings`.
- Fourier reconstruction accepts `filter="ramp"`, `"hann"`, or `"shepp-logan"`
  in `tj.reconstruct`, `tj.reconstruct_slabs` (via `FourierConfig(filter=...)`),
  the CLI (`--filter`), and wire options. Passing a filter applies FBP's linear
  detector-interpolation response and radial replicas inside the Cartesian
  frequency grid, giving resolution and noise close to FBP at Fourier's speed;
  omitting `filter` keeps the sharper, noisier native response.
- FISTA calibrates automatic TV (`tv_weight=None`) from Haar-MAD detector noise
  and the RMS linear interpolation error implied by detector curvature (both cell
  mean and within-cell variation), propagated through the matched backprojector,
  and stops when the largest proximal gradient component falls below the estimated
  noise-score SD (`noise_score_rms`). The default iteration cap is 200 (was 50).
  `info` reports `resolved_tv_weight`, `effective_tv_weight`, `noise_score_rms`,
  `effective_iterations`, and `early_stop`. Explicit `tv_weight` values keep
  their physical-TV normalization and run to the iteration cap.
- The JAX reference Joseph transpose recomputes interpolation indices and
  weights per plane (`jax.checkpoint`) with sparse detector indices instead of
  saving them across every ray and plane, keeping its transpose workspace below
  one float per ray per plane.
- Cone-beam CUDA kernels reduce tile maxima with warp shuffles instead of
  `__reduce_max_sync`, so they compile and run on Volta and Turing GPUs (V100, T4,
  RTX 20xx) as well as Ampere and newer cards.
- `tj.align` applies its refinement Gaussian filter as separable weighted slices instead
  of a cuDNN convolution, so alignment runs on Volta GPUs with stock CUDA 12 and cuDNN
  wheels. Results match previous runs on parallel beam and agree within one float32 ULP on
  cone beam and laminography.
- Reading and correcting uncompressed HDF5 scans is several times faster with
  bit-identical outputs. Unfiltered chunked or contiguous stacks (including behind
  external links) are read at their stored byte offsets with up to 32 parallel positional
  reads and cached chunk offsets. `Frames.corrected()` reads in blocks of at least
  256 MiB, runs calibration moments and host output copies on up to 8 CPU threads, and
  keeps active bracketing flat sets on the device while consecutive batches share them.
- `tj.reconstruct_slabs` sizes raw row blocks to 1 MiB per view (at least 1 GiB, capped at
  1/24 of available host memory per block, holding at most three blocks), prefetches the
  first block during calibration, and uploads slabs as views with one pitched copy.
  Streamed CUDA Fourier slabs check finiteness on the GPU compute stream before download.
  On an 8,000-view 2160 × 2560 scan (93 GB uncompressed, one V100S, parallel file system),
  file-to-volume Fourier reconstruction runs in 83.3 s cold (39.5 s warm, 24 GiB peak host
  RAM) and `Frames.corrected()` in 141.3 s (down from 434 s).
- Axial CUDA FBP packs four contiguous aligned detector rows per vectorized load, with
  bit-identical outputs. On a scan of 8,000 views and 2560 columns, warm one-GPU
  `fbp_host` on 64 rows runs 1.47× faster on a V100S and 1.56× faster on a Blackwell GPU,
  and raw-frame `tj.reconstruct_slabs` on 32 rows runs 1.82× and 3.45× faster.
- Single-GPU native CUDA CGLS and host-slab CUDA CGLS and FISTA use the separable axial
  Joseph projector pair on axial parallel scans (keeping the matched 3-D pair for tilted
  or nonseparable geometries), with byte-identical results. On one
  V100S, warm per-iteration time drops from 2.66 s to 0.58 s on 16 rows × 1,000 views
  (4.6×) and from 20.03 s to 4.90 s on 64 rows × 2,000 views (4.1×); host-slab CGLS and
  FISTA run about 2× faster per iteration.
- `tj.load_frames` reads NeXus scan files by their structure: frames from the default
  plot (`@default` to an `NXdata` `@signal`), `image_key` from the `NXdetector` holding
  them, and rotation angles from the plotted `NXdata` coordinate with angular units (its
  own, or matching units recorded on same-named positioner fields in the same entry,
  stored in `angle_units_path`). Parallel scans with no recorded pixel size load in pixel
  units (`length_unit: "pixel"`). Diamond DIAD (K11) scans with flats, darks, and an
  `image_key` load with no path arguments even when their NXtomo entry records no angles.
- Scans stopped early now load: when an `image_key` or angle dataset paired by path or
  structure is longer or shorter than the frame stack, TomoJAX reads the common prefix
  covered by all records from frame 0, logs a warning, and stores the counts in
  `frame_records` (previously a mismatched key raised an error). Records matched only by
  name must still match the stack length.

## 1.0.0rc6 (2026-11-26)

- Spelling is US English everywhere, with no aliases for the old names. Renamed:
  `tj.simulate(artifacts=)`, `SimConfig.artifacts` and `datasets.SimulationArtifacts`
  (were `artefacts`); `interactive.center_sweep(centers=)` and the worker's `center_sweep`
  operation (were `centre_sweep`); `progress.Canceled`, `Control.canceled`,
  `check_canceled()` and the `"canceled"` status and error kind (were `cancelled`); the
  Skill reference `find-the-center`. A saved simulation records `simulation_artifacts`;
  files written before this keep their data and poses but load without that record.
- The MCP server lets an agent point: `view` draws marks (points, arrows, boxes, circles,
  polygons, text) given as array indices of the source, on every plane they reach, with
  index ticks, and reports each mark's pixel and the value under it. A new `feature` tool
  turns an agreed location into a named mask (box, sphere, cylinder, prism, a region grown
  from seeds, or a band around another feature) that `view` outlines on any volume on the
  same grid. The `python` tool adds `register_feature`, `view` and marks on `show`,
  accepts `ID.member` in `handles`, summarizes large arrays in its result and reports
  errors by the lines of your code (`traceback=true` for the full trace).
- A `view` point or arrow that lands on flat ground, with no peak, trough or edge within 2
  samples, is reported with a `warning` and the `nearest` structure's array indices,
  distance, value and percentile, so a mark beside a thin shell says where the shell is.
  `tools/eval_mcp_imaging.py` runs the MCP imaging workflow on thin-shell, shifted-center
  and drifted-pose phantoms and scores Dice, center and pose error against the truth.
- The TomoJAX Agent Skill ships in the package: what TomoJAX is for, when to use the MCP
  server, checking and tuning a result without ground truth, agreeing a feature with the
  user, and reporting bugs, with the workflow guides as its references and a
  `feature_scores.py` script. `tomojax skill` prints where it is; `tomojax skill -o DIR`
  installs it for an agent.
- Automatic reconstruction of a cone-beam arc shorter than 180° plus the fan angle uses
  CGLS: it used to select FDK, which refuses such arcs, so `tj.reconstruct(scan)` failed.
- `method="opposite-views"` on a scan without an unposed axial parallel beam is refused
  as an invalid `method`, so the worker and MCP report the parameter.
- `fit` now defaults to the method's own fit: `tj.align(scan, method="opposite-views")`,
  `tomojax align --method opposite-views` and the worker's `align` operation fit the center
  without `fit="center"`; joint alignment still defaults to `"translations"`.
- Studio's source is a Cargo workspace of two crates: `studio-core` (projects, the worker
  protocol, jobs and previews, with no window, GPU or HDF5 dependency) and `tomojax-studio`
  (native I/O, rendering, views and the binary). A static-HDF5 build names the package:
  `cargo build --release --manifest-path studio/Cargo.toml -p tomojax-studio --features
  static-hdf5`. `cargo test --manifest-path studio/Cargo.toml -p studio-core` runs the
  protocol, manifest and state-machine tests without building the native libraries.
- In Studio, an untouched display-window field follows the image on screen even while
  the other field holds an edit, so **Apply window** no longer commits a limit left over
  from the previous plane, slice or relinked file.

## 1.0.0rc5 (2026-11-25)

Synthetic scans support random per-view translations (`translation_sigma`,
`--translation-sigma`), and `Simulation.true_poses` keeps the applied shifts through
saving, view selection and view rejection. `tomojax align` reports the size of the
fitted corrections and why the fit stopped. Automatic reconstruction checks half-turn
coverage for plain and posed parallel scans alike, along each view's rays: poses alone
no longer cause a warning, and a scan whose views leave gaps in the half turn or
measure fewer than 16 directions is reported as limited, with `method='fista'` and
`nonnegative=True` recommended.

TomoJAX Studio has a demo project (**Try a demo project**, or `tomojax studio --demo`)
and opens any operation from the command palette, keeping the draft of the one already
open. Activity keeps a failed job listed with its error until you close it. Display
window fields round for reading and still apply the exact window, a blank field shows
the value TomoJAX will use (including one set through `config`), unit labels read
`detector px` and `scan unit`, and Opposite Views alignment shows and sends only the
settings it takes. A new project is created in the folder the Save dialog names, and
a project folder named `project.tomojax.json` reopens.

## 1.0.0rc4 (2026-11-25)

Fixes the PEP 639 `License-File` metadata path in the `tomojax-studio` wheel
(`License-File: LICENSE` instead of `licenses/LICENSE`) so PyPI accepts the
prebuilt Linux `x86_64` `tomojax-studio` wheel alongside `tomojax` and completes
the GitHub Release with the Studio wheel and standalone tarball.

## 1.0.0rc3 (2026-11-25)

Publishes the first prebuilt Linux `x86_64` `tomojax-studio` wheel (with statically
linked HDF5) on PyPI alongside `tomojax`, and attaches the wheel and standalone tarball
to the GitHub Release. The `1.0.0rc2` release workflow built the Studio wheel cleanly
but failed during PyPI upload when `dist-studio/` also contained the standalone tarball;
PyPI uploads now stage only the `.whl`. Install both with
`uv pip install --prerelease=allow "tomojax[cuda12]" tomojax-studio` (or `cpu`).

## 1.0.0rc2 (2026-11-25)

`tomojax mcp` runs a Model Context Protocol server over stdio, so an AI agent such
as Claude Code can inspect, open, correct, align, reconstruct, simulate, evaluate
and export scans, see results as labeled slice panels, and run Python against the
loaded data. Install it with the `mcp` extra. See [Use TomoJAX from an AI
agent](docs/mcp.md).

`tomojax studio` opens TomoJAX Studio, a native workspace for tomography projects that
runs every operation through the worker and shows slices, sinograms and volume renderings
while jobs run. On Linux `x86_64`, install the prebuilt `tomojax-studio` wheel (with
statically linked HDF5) alongside `tomojax`, download the release tarball, or build from
`studio/` with Rust; see [studio/README.md](studio/README.md).

The `tomojax` command prints short usage errors with hints, nested live progress, and a
one-line plan as `reconstruct` and `align` start. `--dry-run` prints the plan as text (JSON
with `--progress json`), and `--watch-dir DIR` rewrites PNGs of the central planes at each
checkpoint of a solve. `inspect --preview-dir` reconstructs a scan's slices (`--slice
AXIS=INDEX`, written as `slice_z_200.png`) and sweeps the detector center (`--centers`);
`correct --preview` draws a row band's sinograms before and after the steps;
`--detector-center` moves every detector of a segmented scan alike.
`tj.interactive.reconstruct_slices` makes several planes, sharing one full reconstruction
when any plane needs it.

New TomoJAX NPZ files store metadata as JSON. For safety, the reader rejects
pickled object arrays, so it can no longer open older NPZ files with pickled
metadata. To convert one, load it with the previous TomoJAX release and save
it again as NeXus, for example with `tj.save("scan.nxs", tj.load("scan.npz"))`.

Loading, correction, reconstruction, and alignment report completed work through
`tomojax.progress.watch`. A `progress.Control` token pauses, resumes, or cancels an
operation at its next work boundary. All six data commands (`inspect`, `correct`,
`reconstruct`, `align`, `export`, and `simulate`) support `--progress auto|bar|json|none`
and cooperative interruption.

The watch replaces the FISTA and SPDHG `callback=` argument, the tqdm
`progress` extra, and the `TOMOJAX_PROGRESS` and `TOMOJAX_PROGRESS_LEAVE`
environment variables. Use `--progress bar` in place of the former boolean CLI
flag. Python and CLI examples are in the [quickstart](docs/quickstart.md#watch-a-python-operation).

A joint fit of center, tilt or roll alone no longer attaches an all-zero per-view pose
table to `result.scan`: the scan keeps the poses it had, or none. A parallel scan after
`tj.align(scan, fit="center")` is therefore unposed, and `tj.reconstruct` with
`method="auto"` selects Fourier inversion for it, as it does for the input scan, instead of
FBP. `result.poses` is still a complete table, zero where nothing moved.

## 1.0.0rc1 (2026-11-22)

### CGLS on the GPU holds only its own state

The CUDA CGLS solve keeps only its iterate, direction and gradients on the device and gives
its memory back to the driver when it returns. A 768³ projection followed by CGLS at 512³
in one process ran out of memory on an 8 GB card before; it now completes, and a 512³ solve
is 7% faster.

### Zeiss and SkyScan scans load with the geometry they record

Before this release, a Zeiss scan that records a center shift (`AutoRecon/CenterShift`)
loaded with the wrong center, off by twice the recorded shift, and a SkyScan scan recorded
with counter-clockwise rotation loaded with its rotation reversed. The Zeiss numbers on the
measurements page are remeasured with the corrected center.

A Zeiss scan also loaded as the mirror image of the sample. The reader now reverses the
stored detector columns and takes each view's angle as 180° less the recorded one, so a
reconstruction matches Xradia's own volume of the same scan voxel for voxel, and a scanned
snail shell coils the way the shell does. Reconstruction error is unchanged; volumes and
figures made from Zeiss scans before this release are mirrored.

### Wide ring corrections run on an 8 GB card

`Stripes(width)` takes windows wider than nine columns coarse to fine, so a wide window
costs the time and memory of a narrow one. On four full-width Diamond I13 rows (3001 views
of 2560 columns), `Stripes(201)` needs 88 MiB of working memory where it needed 10.2 GiB,
and takes 0.06 s where it took 2.1 s; before, an 8 GB card ran out of memory from 101
columns. It removes the I13 scan's broad rings. Windows of up to nine columns give the same result as before.
`Stripes(width, varying=True)` keeps its exact median and holds at most about 1 GiB at
any width.

### Alignment follows each view's own motion by default

`tj.align` takes `motion="independent"` (the default) or `motion="smooth"`, also as an
`AlignConfig` field and `tomojax align --motion`. Independent leaves every view free of its
neighbors, so a stage that jitters from view to view is followed: on the README's watch
scan the shifts come out at 0.07 / 0.05 px RMS against 0.47 / 0.29 px before. Smooth is the
previous default, unchanged, for a steady stage, where per-view error that is not motion
should not be followed. `AlignConfig(innovation_scale=)` is now `slip_scale=` and applies
under `motion="smooth"` only.

### Alignment drift and acquisition gaps

The per-view motion prior in `tj.align` now takes linear storage and work as
the number of views grows. Across wide acquisition gaps it fits drift only
in directions supported by the sampled spline. Previously, an empty or
dependent spline column could make an additional motion direction penalty-free.

### One vocabulary across the API, the shell and saved files

Every public name, flag, `info` key and saved-file key now uses one vocabulary:
- American spelling in identifiers (prose stays British);
- no unit suffix on angles, which are all in degrees;
- one word for each concept.

There are no aliases. Each old name is gone, and files saved before this release do not load
(the reader reads only the new keys). `tests/test_vocabulary.py` keeps the vocabulary.

| Old | New |
|---|---|
| `fit="center"`, `--fit center`, `info["calibration"]["center"]` | `fit="center"`, `--fit center`, `info["calibration"]["center"]` |
| `regularizer=` (FISTA, SPDHG) | `regularizer=` |
| `tilt_deg` (geometries, saved files), `--tilt-deg` | `tilt`, `--tilt` |
| `detector_roll_deg`, `detector_pitch_deg`, `detector_yaw_deg` | `detector_roll`, `detector_pitch`, `detector_yaw` |
| `info["rotation_prior_sigma_deg"]` | `info["rotation_prior_sigma"]` |
| `tomojax simulate --rotation-deg` | `--rotation` |
| `Scan.corrected(batch_views=)`, `Frames.corrected(batch_views=)` | `views_per_batch=` |
| `tomojax preprocess --select-views` | `--views` |
| `Scan.positions()` | `Scan.view_positions` |
| `Scan.binned(factor)` | `Scan.binned(binning)` |
| `stream_projections=` (FISTA, SPDHG and CGLS configs), SIRT's `info["stream_projections"]` | `stream=`, `info["stream"]` |
| `CGLSConfig(joseph_interpolation=)` | `interpolation=` |
| `FistaConfig`, `fista_tv`, `spdhg_tv`, `fourier_reconstruct` | `FISTAConfig`, `fista`, `spdhg`, `fourier` (`SPDHGConfig.views_per_block`, `lower_bound`) |
| `FISTAConfig(recon_rel_tol=, recon_patience=)` | `tolerance=`, `patience=` |
| `FBPHostConfig(filter=, scale=, backend=)` | `FBPHostConfig(fbp=FBPConfig(...))` |
| `ConeGeometry(axis_unit_lab=)`, `RotationAxisGeometry(axis_unit_lab=)` | `axis_unit=`, and `.rotation_axis()` across all geometries |
| `Grid.resampled((nx, ny, nz))` | `Grid.resampled(shape=(nz, ny, nx))` (matching `Grid.shape`) |
| `geometry.pose_for_view(i)` | `geometry.pose_matrix(i)` |
| `ConeGeometry.poses()` | `ConeGeometry.pose_matrices()` |
| `Alignment.volume` (the fit's working image) | `Alignment.image` |
| `tj.load(poses=)`, `--poses` / `--no-poses` | `apply_poses=`, `--apply-poses` / `--no-apply-poses` (on `tj.load_frames` too) |
| `CGLSConfig(rtol=, atol=)` | `tolerance=`, `absolute_tolerance=` |
| `info["calibration"][name]` (the value) and `info["corrections"][name]` (the change) | `info["calibration"][name] = {"value": ..., "change": ...}` |
| `info["report"]["corrections"] = {"global": ..., "per_view": ...}` | `info["report"]["calibration"]`, `info["report"]["poses"]` |
| `info["pose_dofs"]`, columns `dx`, `dz`, `dy` (also the report's and saved table's) | `info["pose_columns"]`, columns `x`, `z`, `y` |
| saved `angle_offset_deg` | `angle_offset` |
| `Reconstruction(volume, scan, method, info)` | `Reconstruction(volume, geometry, method, info, scan=None)` |
| `AlignConfig(innovation_scale=)` | `motion=` (`"independent"` by default, or `"smooth"`), and `slip_scale=` under `motion="smooth"` |
| `tj.estimate_center(scan)` | `tj.align(scan, fit="center", method="opposite-views").scan` |
| `--roi` (`recon`, `align`) | `--region`, and `region=` on `tj.reconstruct` and `tj.align` (defaulting to the scan's grid in both) |
| `info["levels"][i]["budget"] = {outer, inner, init_iterations, lm_initial}` | `info["levels"][i]["iterations"]`, `["image_iterations"]`, `["initial_image_iterations"]` |
| `info["report"]["levels"][i]["steps"]` (a count) | `info["report"]["levels"][i]["iterations"]` |
| `Alignment(volume, grid, scan, poses, info)` | `Alignment(scan, info, image=None, grid=None)`, with `poses` a property |
| `tomojax recon` | `tomojax reconstruct` |
| `tomojax import`, `tomojax preprocess` | `tomojax correct` (single import, conversion, and correction command) |
| `tomojax inspect --preview DIR` | `tomojax inspect --preview-dir DIR` |
| `preprocess --config` keys `binning` and `[detector]`; `import --config` keys `detector_center`, `tilt`, `tilt_about`, `detector_roll`, `detector_pitch`, `detector_yaw` | `--binning`, `--pixel-size`, `--detector-center`, `--tilt`, `--tilt-about`, `--detector-roll`, `--detector-pitch`, `--detector-yaw` (and `tomojax correct --config`) |
| `tomojax inspect --json` angle keys `min_deg`, `max_deg`, `coverage_deg` | `min`, `max`, `coverage` |
| `Scan.poses`, `Scan.with_poses`, `Alignment.poses`: rotations (alpha, beta, phi) in radians | the same columns in degrees |
| `info["lever_px_per_radian"]` (the alignment record) | `info["lever"]`, native pixels per degree |
| `tomojax.datasets.SimConfig` `rotation_deg`, `max_rot_deg`; the phantoms' `max_rot_degrees` | `rotation`, `max_rotation`; and in `tomojax simulate --config` |
| `result = tj.simulate(...)`, a `Reconstruction` (`result.scan`, `result.volume`) | `Simulation(scan, phantom)` (`NamedTuple`: unpacks as `scan, phantom = tj.simulate(...)` and saves with `tj.save`) |

### One projector model

Every solver, `tj.project` and the simulator project with the Joseph plane-sampling model
(its cone-beam counterpart for cone beams), whose backprojector is its exact transpose. A
rolled or shifted detector grid is carried in its plane coefficients, so FISTA and SPDHG on a
rolled detector now use it too (they used the ray march). FISTA and SPDHG interpolate
linearly: their cubic option was `ray_integrator="joseph_cubic"`. Simulated parallel and
laminography data now come from `tj.project`, so they differ slightly from earlier releases.

Removed, with no replacement:
- the trilinear ray march (JAX and CUDA) and the exact trilinear path;
- the config fields `projector_model`, `ray_integrator`, `gather_dtype`, `projector_unroll`,
  `checkpoint_projector` and `grad_mode` (CGLS, SIRT, MLEM, FISTA and SPDHG), and
  `info["projector_model"]`;
- `tomojax.backends.estimate_views_per_batch`, `estimate_views_per_batch_info`,
  `ViewsPerBatchEstimate`, `CudaModuleCapability`, `resolve_cuda_module` and
  `resolve_cuda_callable`;
- `tomojax.forward.project_parallel_reference_from_input`, `ProjectionArrayGeometryInput`,
  `ProjectionOperatorName`, `PROJECTION_OPERATOR`, `CoreProjectionGeometry`,
  `core_projection_geometry_from_input`, `core_projection_geometry_from_state` and
  `nominal_axis_unit_from_geometry`.

### The commands use the API's verbs, and each has its API function

- **`tomojax correct INPUT -o OUTPUT`** imports, converts, or corrects any input
  `tj.load` reads (raw frames or line integrals), with `--flats`, `--darks`,
  `--angles`, `--pixel-size`, `--detector-center`, `--geometry`, `--tilt`,
  `--views`, `--crop`, `--binning`, optional correction steps, and `--config`.
  On raw frames every step runs; on a saved scan of line integrals only
  line-integral steps run, and transmission steps are refused with what to run
  instead.
- **New functions:**
  - `tj.inspect(path)`: the report `tomojax inspect --json` prints, with `valid` and
    `issues`;
  - `tj.load_alignment(path)`: reloads a saved `Alignment`, keeping `scan.grid` and
    working `grid` distinct (and supporting image-free alignments);
  - `tj.export(path, item, ...)`: TIFF slices or one raw file for a
    `Reconstruction`, `Alignment`, or `Simulation`;
  - `tj.simulate(...)`: returns `Simulation(scan, phantom)` (unpackable and directly
    saveable with `tj.save`);
  - `tj.load_simulation(path)`: reloads a saved `Simulation`, as written by `tj.save` or
    `tomojax simulate`.
- **Writes moved on whole:** the export's files, the manifest, the motion table and
  the preview PNGs are written beside their name and moved onto it whole, so a failure
  leaves no partial file.
- **TIFF line integrals:** a TIFF stack is read as raw frames. A stack of line
  integrals, which `tomojax import` packaged, is built into a `tj.Scan` in Python.

### `tj.align` takes its settings

`tj.align(scan, fit=..., *, grid, region, method, motion, iterations, image_iterations, tolerance,
interpolation, resolution, config)`. The everyday settings are keywords;
`tomojax.alignment.AlignConfig` holds every setting with its default, all numbers the fit used to fix in
code: levels, iteration counts, stopping rule, working resolution, the motion prior's scales,
the robust loss and the refinement. A keyword replaces the config's field, and
`info["config"]` records what a call used. `tomojax align` takes the same keywords as flags
and the rest from `--config`. `method="opposite-views"` replaces `tj.estimate_center`. It fits
`fit="center"` alone, from near-opposite views and without an image, so its `Alignment` has
`image` None. `region=` is new on both `tj.align` and `tj.reconstruct`, defaulting to the
scan's grid (`None`) in both Python and the CLI; `region="cyl"` masks outside the seen
cylinder after solving without constraining the solver support.

### A saved reconstruction names its projections instead of holding them

`tj.save` used to write a reconstruction with its whole scan, so every file held its
projections. Now it holds the volume, its geometry and the full record, and
`info["source"]` names the projections it came from: their path, shape, size and a hash
of three views. `tj.save(path, recon, include_scan=True)` (or
`tomojax reconstruct --include-scan`) keeps the scan as well.

`tj.load_reconstruction` reattaches the scan when the file holds it. Otherwise it returns
the reconstruction with `scan` None and warns that the scan is missing; it does not look
for the projections. `tj.load` refuses such a file and names `tj.load_reconstruction`.
`tomojax inspect --preview-dir` shows the volume's central slices when a file has no
projections. A saved alignment is still its corrected scan with its poses.

### A scan records how it was cut down

`selected`, `cropped` and binning (`Scan.binned`, `Frames.corrected(binning=)`) now each
leave a record in `scan.corrections`, saved with the scan:
- `selected` records `views`, the views kept;
- `cropped` records `rows` and `cols`, the window as `[start, stop)`;
- binning records `binning`.

Before, two scans from one file could differ in views, field and resolution with nothing
saying so.

### `tj.align` fits full-size synchrotron scans on an 8 GB card

The alignment made its stack-sized arrays (the data, the residual, the IRLS weights, the pose
columns and the weighted projections) afresh at every linearization and matvec, and a 4000-view
K11 scan or a 3001-view I13 scan ran out of device memory. Each level now plans, at its setup,
which of its stacks stay on the device and which are held on the host, from the device's room
less the level's other arrays and the motion prior's; allocates them once, in the order of who
most needs the device; reads and writes them a batch at a time; and releases them when it ends.
The result does not depend on where the stacks live. `info["levels"][i]["stacks"]` (and the
refinement's) reports each stack's placement, the plan, any misprediction, the room and the
reserve, beside the level's time. On an RTX 4070 Laptop (8 GB): K11 67208 (4000 views) aligns
in 1384 s, I13 159815 (3001 views) in 1253 s after its load, from Python and from the shell;
K11 54013 runs as before (365 s) with its peak device memory down from 4.0 to 3.0 GiB.

### One GPU memory policy for Python and the shell

Importing TomoJAX let JAX's pool grow on demand to JAX's own 75% ceiling in Python, while the
`tomojax` commands set 90% and `tomojax align` used the releasing `platform` allocator, 14%
slower (K11 54013, 401 s against 353 s). The same work had two memory budgets and two speeds.
Importing TomoJAX now sets one policy everywhere: the pool, grown on demand, to JAX's 75%
ceiling. The shell's commands lose the larger pool they had: `tomojax recon` and
`tomojax simulate` may stream projections or use host slabs a little sooner than before. An
explicit `XLA_CLIENT_MEM_FRACTION` (or `XLA_PYTHON_CLIENT_MEM_FRACTION`) still wins.

### One cone orbit with per-view detector offsets reconstructs with FDK

The automatic choice sent every segmented cone scan to matched CGLS. A scan whose per-view
detector offsets make the segments (a Zeiss scan's recorded shifts) is one circular orbit with
one source and detector arrangement, which FDK weights and backprojects view by view exactly; it
now gets FDK, as every circular scan does. Several trajectories, or arrangements that differ (a
source at several heights, the FIPS walnut's three orbits), keep CGLS and its reason.

### A Zeiss or SkyScan grid derived from the detector follows binning

The Zeiss and SkyScan readers built a grid from the detector's size and the voxel the file
states, and put it on the record as if the file stated the grid, so `corrected(binning=)` kept
the full-size grid: CuO_2 loaded with `binning=4` still reconstructed 2028^3 voxels. They now
record the stated voxel and `grid_status` "derived", as the Nikon reader does; an unbinned load
gives the same grid as before, and binning gives a quarter the samples at four times the voxel.
`Scan.binned` now follows the same rule: binning averages detector pixels, a grid derived from
the detector follows it and a grid the file or the caller stated is kept, so `tj.load(path).binned(4)`
and `corrected(binning=4)` give the same grid. For a fine grid from a binned detector, pass `grid=`.

### A save that fails leaves the file it was replacing, and no partial file

`tj.save` (and every NXtomo or NPZ write under it) opened its final name for writing. A save
that failed part-way, a full disk for instance, left a truncated file under that name, and
saving over a good file emptied it before the first byte of the new one was written. Writes now
go to a temporary file in the same directory, reach the disk, and replace the file in one step
when complete; on any failure the temporary file is removed and the old file is untouched. A
full disk raises a plain error with the bytes written, the room left and the size of each part
being written (volume, projections).

### Simulated data are projected in float32 on every device

`tomojax simulate` and `tomojax.datasets.simulate` projected with a bfloat16 gather on GPUs
(chosen by `tomojax.backends.default_gather_dtype`). Against float32 that put a repeatable
error of 8.4e-4 relative RMS into noise-free simulated projections (a 64^3 Shepp phantom,
parallel and laminography alike), where float32 rounding is 1e-7: **data simulated on a GPU
before this change carry that error**, which matters wherever a method is scored against them
at better than 1e-3. They are now projected in float32, as every reconstruction projects;
on a 256^3, 720-view simulation that takes about 10-20% longer. `default_gather_dtype`, which
nothing else used, is removed.

### An interrupted Zeiss scan loads its stored views

An interrupted acquisition records its angles and exposures for the views it stored but its
shift tables at the planned length (CuO_6 tomo-B: 201 planned, 2 stored), and the reader
failed on a NumPy broadcast. The shift tables now follow the stored views, the first ones
of the plan, and the record keeps both counts; a shift table of any other length is refused
with a message saying what the file holds.

### The correction record reports counts above the camera's stated linear range

A Zeiss file states the top of its camera's linear range (`MaxLinearRange`, 45 000 on
every scan here) and holds its references inside it, but not its views: 21 of the 84 scans
on disk have view counts above it, and 8 have saturated air, which corrects to a false
absorption (about 0.33 on CuO_2). The `flat_dark` record now gives the range, where the file
states it, the fraction of counts above it and the line integral where it ends, counted in
the batches the correction already runs, and `tj.load` warns when any count lies above it.
No value changes. `Frames` gains `linear_limit` for it.

### A Zeiss scan whose camera removed the dark loads without `darks=`

Every Zeiss scan on disk here (84 of 84) records
`AcquisitionSettings/CameraStaticBackground` = 1: the camera subtracted its static
background, the dark, before writing the counts, and no dark is stored. `tj.load` asked for
`darks=` all the same. The reader now declares it: the dark is zero, the `flat_dark`
correction record gives `darks=0` and `dark_removed_by` naming the stream, and the result is
the same as with `darks=0`. A file without that statement still asks for `darks=`, and a
`darks=` given by the user replaces the declaration.

### A Zeiss scan without a reconstruction setup loads with the file's pixel size

Only a Zeiss reconstruction setup writes `AutoRecon/CenterShift`, so a raw scan often
lacks it (42 of the 84 unique scans on disk here, CuO_2 among them). The reader then built
no detector, and `tj.load` asked for the pixel size the file records. It now builds the
detector from the recorded pitch with the center at the middle, applies the recorded
per-view shifts from there, and records `detector_center_status` "not_recorded", as every
other format does since loading stopped estimating centers; `tj.align(scan, fit="center")`
finds the center. A file with the center shift loads exactly as before. A file whose rotation
axis cannot be placed now says so before asking for pixel sizes.

### `tj.load` holds a stack larger than memory in a temporary file

A bare `tj.load` on a full-size synchrotron scan filled an in-memory stack: I13 159815
(3301 frames of 2560 x 2160, 73 GB corrected) on a 30 GB machine, and the kernel killed
the process with no message. The corrected stack now follows the rule the solvers'
volumes already followed: more than half of available host memory, and it is an unlinked
temporary file in `TMPDIR`, returned as a memmap; `tj.load` logs where. A scan that fits
loads as before.

Any such file is now created only when its directory has room for all of it. Before, a
solver's work volume on a `TMPDIR` without room (a small RAM disk) ended the process with
a bus error once the disk filled; now a `MemoryError` gives the size, the memory and free
space, and the ways out (`TMPDIR`, `binning=`, `load_frames(...).selected(...)`).

A reconstruction's volume follows the same rule. FBP, FDK and Fourier wrote their host
slabs into anonymous memory, and FDK and MLEM into `np.empty`, whatever the size, so a
volume larger than memory (I13 159815's is about 56 GB) was killed the same way. Every
automatic output now comes from the one rule, counting the work volumes a solver keeps
beside it (accelerated SIRT's work volume also followed the caller's `out=`, so it stayed
in memory beside a file-backed iterate). `info["temporary_file"]` names the directory of
the unnamed file when the volume is in one; a supplied `out=` is unchanged.

### `tj.reconstruct(scan)` reconstructs a laminography scan with FBP

The automatic choice for laminography and tilted-axis scans was nonnegative least
squares with an ordered-subset start and one FISTA step. On a real scan it failed:
on K11 54013 (1441 views, a 704 x 704 x 234 grid) on an 8 GB card the start needed the
projections held on the device, which sent the volume to the host path, and that path
refused the start, so `tj.reconstruct(scan)` raised. It was also unregularized least
squares that worked only by stopping early: run to convergence it got worse.

The default is now FBP, as for every geometry: 5.5 s on that scan. `info["automatic"]`
names it and says that FBP leaves the missing cone empty. For a better image ask for
`method="fista"`: on two simulated laminography scans it halves FBP's error on the
measured frequencies (0.079 against 0.165 and 0.163) and fills part of the cone, at
about 12 s an iteration on K11. Its default 50 iterations are not converged there; raise
`iterations` (docs/measurements.md has the table).

`FistaConfig.initial_epochs` and `initial_subsets` are removed with the ordered-subset
start they configured, and the `info` keys `initial_epochs` and `initial_updates` with
them.

### Alignment no longer adds view-to-view motion that is not in the scan

The motion prior's weight is a threshold: how hard it holds a view against that
view's own error. It took that error from the photon noise, so on a real scan, where
each view also carries model error of its own, the default call followed the error
as if it were motion. On K11 54013, scored against an independent track of a ruby
sphere in the projections, the default call (inner count 16, the refinement on)
added view-to-view motion the sphere did not have:

| working px, u / v | all | 2-10 cycles a turn | 11-100 | 101 and up |
|---|---|---|---|---|
| before | 0.180 / 0.122 | 0.036 / 0.060 | 0.125 / 0.079 | 0.125 / 0.071 |
| now | 0.108 / 0.095 | 0.036 / 0.044 | 0.087 / 0.069 | 0.053 / 0.049 |

The weight now takes that error from the views themselves: each view's own step,
from the score and Gram matrix the solver already forms, and the spread of its
second differences along the views, where real motion is smooth or rare and error is
not. On clean data this comes out near the photon value, and alignment results on
clean simulated scans are unchanged to within the stop tolerance (0.01 px): at most
0.004 px worse, on cone and laminography rows already near 0.005 px. The Student-t
innovations are also set so that their largest restoring force is the weight
itself; before, it was half of it.

A real slip is still followed, a little less closely where a scan's own error is
large: on the noisy rock's half turn a 0.95 px slip is followed 16% short, where it
was 9% short; on the other simulated rows within 9%. The refinement stage
stays: at this weight it no longer puts motion back on the real scan and it improves
several simulated rows. Rotation increments keep the photon-scaled weight.

The error scale is formed one view batch at a time: as first written it made a unit
precision the size of the whole stack for a scan that has none. This does not make K11
67208 (4000 views) align on an 8 GB card, as an earlier version of this entry said: the
working stacks the alignment holds on the device do not fit there, and a full-size
synchrotron scan above roughly 2500-3000 views still runs out of device memory.

### Alignment forms its shared level one view batch at a time

The level the views share (5502a625) and the line search's value at unchanged poses
were formed from the whole stack of views at once: a full precision array for a scan
that has none, then float64 copies of it and of the residual, each the size of the
level's data. On K11 54013 (1153 views at 320 x 270) the first linearization ran out of
an 8 GB card's memory at 765 MiB each, before the fit had started. Both are now summed
over the same view batches the score and Gram matrix already stream through, so no array
the size of the stack is made for them; the values are unchanged.

### Alignment compares model and data through [1, 2, 1] / 4

At the Nyquist frequency a sampled model cannot be right at all: the alias of an
edge there is as large as the signal. The alignment's objective asked for it
anyway, and on sharp objects the fit moved the poses to chase it. It now compares
the model and the data through K = [1, 2, 1] / 4 along the detector's rows and
columns, at every level: the shortest zero-phase filter with unit gain at zero
frequency and a zero at Nyquist. A projection alternating pixel to pixel costs
nothing, a linear trend is unchanged away from the edge, and the smooth pose
derivatives keep their size, so the pose priors need no correction. K is part of
the objective, not of the binning. A filtered sample mixes its 3 x 3
neighborhood, so it is unknown, and carries no weight, wherever one of those
pixels was not measured.

On the noisy corpus at 1e4 the watch rows fit to 0.02-0.04 px where they were
0.05-0.17, and three thin plates (0.5-0.8 voxels) on a half turn fit to 0.10 px
of landmark error where they were 0.49. Three things are worse:

- Three rock rows regress by up to 0.02 px (the full turn's translations and tilt,
  and laminography tilt and tilt-roll by 0.002). The rock sits on a sapphire sheet
  cut by the grid: at the true poses its three detector rows hold 74% of the
  residual's power, an error of a truncated object that the filter does not
  describe and the plain comparison happened to tolerate better.
- The fit's own image carries more texture at the grid's finest scale than the
  object has (2-10 times its near-Nyquist energy on the watch), since nothing
  constrains that band any more. `Alignment.volume` is the fit's working image,
  not a reconstruction; reconstruct `Alignment.scan` for that.
- On thick flat plates the tilt can be worse on some seeds, by up to 0.08 px at
  the plate's edge.

### An alignment level stops when its poses stop moving, whatever the damping

A level stopped after two successive steps proposing a pose change under
0.01 px, but only if the damping was back at its initial value. Clipping the
image step at zero can hold the damping high long after the poses have settled
(on one case 185 of 200 proposals were under 0.01 px and the damping returned to
its initial value once), so such a fit was never reported converged. The rule
is now stated on the proposal itself: a small damped proposal is checked again
at the initial damping, from the same linearization, and that decides, since
damping alone could hide a step the fit still wants to take. The step budget is
unchanged.

### Alignment keeps the level the views share

Since 45f9932d (on this branch, not on main) the alignment step profiled out every
view's offset and row ramp, including the part all views share. An image can produce
exactly that part: a faint disc, brightest at its rim, whose every view is one
constant (and one ramp, with its amplitude linear in z). With nothing holding it, a
fit under model mismatch filled the disc, and its rim at the detector's edge pulled
each view's shift back toward nominal. On the watch half turn of the fine-truth tier
the fitted u error was -0.41 times the true motion and the image held 1.7 times the
object's mass in empty slices; the landmark error was 0.244 px, and is 0.049 px now.
Before 45f9932d the per-view refit kept the views' mean background in the image, so
main was not affected.

Each view's offset and ramp are now profiled out relative to the level the views
share, which stays with the data: the objective adds the squared size of the
residual's shared offset and ramp, carried through Gauss-Newton as two more residual
rows. They couple every view, so the pose block is solved by Woodbury. Views whose
ramp the profile cannot separate from their offset (one measured row) are left whole
as before and do not enter the shared level. `info["offsets"]` now reports each
view's deviation from the shared level; a common offset in the data is no longer
reported as every view's own.

### Zeiss's recorded shifts follow `poses=`

A Zeiss file's per-view image shifts and `CenterShift` are the vendor's own
corrections. They are still applied by default, because the file records them,
and `tj.load(path, poses=False)` now gives the nominal geometry without them, the
same switch that leaves out saved TomoJAX poses. The record's `vendor_corrections`
names the source and fields and whether they were applied; without them the center
status is `"nominal"`.

### A parallel file without a pixel size loads in pixel units; `pixel_size=`

A parallel-beam file that records no pixel size (TomoBank 00031, 00086 and 00069,
generic HDF5 frames, GDA files) used to refuse to load until a whole
`tj.Detector`, shape and center included, was built by hand. It now loads with a
pitch of one pixel, and its record says `detector_pixel_size_status:
"not_recorded"` and `length_unit: "pixel"`: lengths, poses and the center are in
pixels and attenuation is per pixel (a reconstruction is the same image, scaled).
`tj.load(path, pixel_size=0.65)` (also `(du, dv)`, and on `tj.load_frames`) gives
the pixel size in the geometry's length unit, the shape from the frames and the
center from the file or the middle; with `detector=` or `geometry=` it raises. A
cone-beam file still needs its pixel size, since its distances fix the unit. Pitches
a file records without a whole detector (partial NXtomo and NPZ records, Zeiss files
without CenterShift) are now used, with the middle center, instead of refused.
`ProjectionDataset.with_recorded_pitches` is now `with_parallel_detector`.

### Newer Diamond K11 exports load their angles

Newer GDA exports (K11 67208) describe the frames twice: GDA's own layout, whose
rotation command has the angles, and an NXtomo entry for the same frames with
none. Loading read the NXtomo entry and asked for `angles=`. When an NXtomo entry
has no angles, the file's GDA layout is recognized, both describe the same frames
dataset and the GDA command has one angle per frame, the command's angles now
complete the entry, and the record says the NXtomo entry recorded none
(`nxtomo_angles: "not_recorded"`). Otherwise loading still asks for `angles=`.

### Older Diamond K11 (DIAD) scans load their angles

Older GDA exports (DIAD, K11 54013 and 54286) write the rotation command
`imaging_sum/smaract_zrot` with no unit label, and loading discarded it as a
unitless motor, so `tj.load` asked for `angles=`. In a recognized GDA layout the
paired rotation command is now read in degrees, and the record keeps
`angle_units_recorded: ""` beside the angle and key paths it came from. The
laminography tilt is in no K11 file: pass `geometry=`.

### tj.load takes the metadata a file does not record

`tj.load` accepted only `poses=`, yet when a file lacked angles, a pixel size,
flats or a rotation axis it told the user to "pass angles=..." or "pass
detector=..." (or to switch to `tj.load_frames`), and passing them raised
`TypeError`. `tj.load` now takes `flats`, `darks`, `angles`, `detector`,
`grid`, `geometry`, `exposure_times`, `flat_exposure_times`, `data_path`,
`image_key_path` and `angles_path` with `tj.load_frames`'s meaning and corrects
with the standard chain, so `tj.load` is the one call that gives a scan;
`tj.load_frames` is for the raw frames and a correction chain of your own. Every
error on the `tj.load` path names an argument `tj.load` takes (and, where the
command line can supply it, the `tomojax preprocess` option). A file with no
stack of frames raises `KeyError` naming `data_path`.

### A saved volume must record its axis order

Loading a saved volume without its `volume_axes_order` attribute guessed the
order from the volume's shape against the grid (and refused only when the shape
fit more than one order, as a cube does). It now refuses with a message naming
the attribute. TomoJAX has written the attribute with every volume since
September 2025, so only older files are affected; set the attribute on them.
`saved_volume_axes` takes the attribute and the path and returns the order.

### Loading no longer estimates a rotation center

`tj.load` and `tj.load_frames` estimated the rotation center of every parallel
file that records the pixel size but not the center (external NXtomo and Data
Exchange, ESRF Bliss and EDF), and raised when the estimate failed. Such a file
now loads with the center at the middle of the detector, and its record keeps
`detector_center_status` "not_recorded" (also through save and load). Estimate
the center when you want one: `tj.estimate_center(scan)`, or
`tj.align(scan, fit="center")` / `tomojax align --fit center`. `tj.reconstruct`
records the file's center status in `info["automatic"]["center_status"]` and
`tomojax recon` says when the file recorded none. A file without pixel sizes
still raises. `ProjectionDataset.prepare_center_seed` is now
`with_recorded_pitches`.

### tj.reconstruct no longer estimates a center

`tj.reconstruct(scan)` estimated the rotation center when it chose Fourier
inversion for a scan whose record said the center was not recorded. It now
reconstructs with the center the scan carries; `tj.estimate_center` or
`tj.align(fit="center")` estimates one when asked. No file reached that branch:
a record without a center does not load as a scan.

### Fitting tilt or roll with per-view rotations keeps the shared angles

A shared axis tilt or detector roll and a per-view rotation pattern give the
same projections, and nothing but the rotations' size prior decided between
them, so `fit=("translations", "tilt", "roll", "rotations")` could hand the
shared angle to the per-view poses: on a 48-pixel, 60-view synthetic scan with
a 0.25 degree roll the fit returned 10.4 degrees of roll. The shared parameter
now owns that pattern (it joins the fit's gauge, as a constant shift already
does for the center) and the same scan returns 0.248 degrees of roll and -0.343
of tilt against -0.35.

### Fixed: tj.reconstruct no longer aligns a laminography scan behind your back

`tj.reconstruct(scan)` on a laminography or tilted-axis scan without pose
corrections used to run a full pose alignment (`tj.align`'s fit) and return
the fit's image: on the working grid, binned up to 8x per axis, with method
`joint_volume_pose`, and ten times slower (206 s against 21 s on a 64-cubed,
180-view scan on the CPU). It now reconstructs with the geometry it is given,
on the scan's grid, by the same nonnegative least squares it already used for
scans with poses. To fit poses, call `tj.align` and reconstruct its scan.
`info["automatic"]["geometry"]` is now `"preserved"` for every route.

### Fixed: reconstructing an aligned scan gave a binned volume

`tj.align(scan).scan` used to carry the alignment's bounded working grid in
place of the scan's own, so `tj.reconstruct(tj.align(scan).scan)`, as the
`tj.align` example shows, returned a volume binned to the fit's working scale:
4x coarser per axis than the scan's grid for a 672-pixel detector, 8x for a
2560-pixel one, unless `grid=` was passed. A saved alignment reloaded the same
way. `result.scan` now keeps the scan's grid (or the `grid=` given to
`tj.align`), so reconstructing it gives the image at the scan's resolution.
The fit's own image is still `result.volume`, and the new `Alignment.grid`
says which grid it is on; a saved alignment records that grid, and
`tj.load_reconstruction` returns the image on it. `tj.Alignment` now takes
`grid`.

### Fixed: a laminography scan with poses could not be reconstructed

Since 79912dc9 (2026-11-01), `tj.reconstruct` on any laminography scan that
carries pose corrections, such as an alignment result saved and loaded again,
raised `ValueError: initial_epochs requires unmasked nonnegative least
squares`, so align-then-reconstruct failed for every laminography user. The
automatic route asks FISTA for the ordered-subset start, which needs a
nonnegative image; the rewrite in 79912dc9 dropped the request. It now asks
for one, as the alignment's own image already is.

### A rolled detector is projected by the same model as an unrolled one

`tj.project`, `tj.Projector`, `tj.backproject` and CGLS now project a rolled
detector with Joseph planes, as the joint fit already did, instead of
switching to the trilinear ray march: on a GPU they now use the CUDA kernels
too. Rolled-detector projections change by about 1%, the difference between
the two models (0.25% at a 0.25 degree roll against the fit's model; images
reconstructed from either agree to 0.0874 against 0.0876 relative error). An
arbitrary, non-affine detector grid still uses the ray march, and
`projector_model="joseph"` now rejects one instead of projecting onto the
lattice through its corners. FISTA-TV and SPDHG-TV keep their explicit-grid
route for now.

### Two unused public functions are removed

`tomojax.forward.project_parallel_reference` and
`tomojax.recon.api.run_parallel_fbp_direct_cuda` are gone. Nothing in TomoJAX
called either: the first was a thin wrapper over
`project_parallel_reference_from_input`, which remains; the second was an
unscaled z-parallel FBP entry point superseded by `fbp`. Use those instead.

### Per-view rotations are tied to their neighbors

`fit="rotations"` gave each view's wobble only a size prior, so nothing tied
one view's rotation to the next. A broken frame could take a rotation of
several degrees, and on axial scans the rotations wandered between views. They
now also pay Gaussian increments between neighboring views, priced as a
translation step of the same edge displacement, with no free drift and no
heavy tail. On the 24 simulated corpus rows the fit improves on 19 (a
full-turn axial scan from 0.214 to 0.090 px landmark error), and on real K11
scans fitted with the tilt and roll, a broken frame and diffraction flashes no
longer pull the wobble. Two
laminography rows end 0.011-0.015 px worse: a constant tilt of the axis is a
once-per-turn wobble that the increments charge a little; fitting `tilt`
alongside removes it.

### Rotations are the wobble of the rotation axis

`fit="rotations"` now fits each view's two wobble components of the rotation
axis and takes each view's angle about the axis as recorded: stage encoders
give that angle, and errors in it are rare on real stages. The pose table keeps
its six columns; the fitted correction in the angle column (phi) is zero.
Fitting the angle as well was the parameter the data determined worst: on
axial scans it took a grid-locked per-view error of 1-2 degrees, and most
axial corpus rows ended worse than a translations-only fit. With the angle held,
analytic scans with axis wobble end below both nominal and translations-only in
parallel, laminography and cone geometry, and the tilted corpus rows end well
below translations-only. On the 13 axial corpus scans, with rotations tied to
their neighbors (below), 7 end better than translations-only and 5 up to 27%
worse; the report's advisory states this. The analytic `rotations` benchmark case now draws wobble
only.

### RejectViews finds events by their steps

`RejectViews` judged each view's median against a local trend, with a floor
of 5% of the typical median. On a scan whose detector is mostly empty or a
container, the median sat in that region: a container turning edge-on raised
it fast enough to reject 99 good views of I13 159815 (two blocks, half a turn
apart), while a 30-view beam loss was rejected only at its edges. It now
follows the mean line integral and rejects the views of an abrupt event: a step,
a step back, and a constant shift between. A smooth change of the object is
kept however fast, a level change that never returns keeps its views, and a
failed first or last view is still rejected. Every threshold comes from the
scan's own spread. `neighbors` and `min_jump` are gone; the record's
`robust_scale` is now `step_limit`.

### Scans keep when each view was taken

`Scan` carries `view_positions`, as `Frames` already did: each view's place in
acquisition time, by default view i at i + 1/2. Selecting views, `RejectViews`,
binning, combining and saving keep them. `tj.align`'s motion prior and its
report's neighbor tests follow them: a gap left by dropped views is charged
as the steps it hides (exactly the full chain with those views integrated
out), and positions that restart, as in `Scan.combine`, begin a new
acquisition with no link to the one before. Before, a dropped view silently
made its neighbors adjacent. A scan with consecutive or regularly selected
views aligns exactly as before. The positions are the time order, not the
angle order, so an interlaced scan's follow when each view was taken.
### Zeiss raw scans keep their recorded shifts

A Zeiss acquisition without `AutoRecon/CenterShift` (a raw scan that no Zeiss
reconstruction has set up) was refused unless `geometry=` was passed, and that
silently dropped the file's per-view image shifts. `detector=` now supplies the
missing center and the shifts are added to it, giving the same geometry as a
file that records the center; a `detector=` passed for a file that does record it
also keeps the shifts. `geometry=` is still used as given, with a warning naming
how many views carried shifts.

### Cone detector roll sign

`ConeBeam.detector_roll_deg` now follows the documented convention: positive
roll turns detector u towards v, as for a parallel detector roll and as
`tj.align` reports a fitted `roll`. Before, a cone roll of +r turned u away from
v, so a calibration reported by `tj.align` had to be negated before it could be
passed back to `ConeBeam`. Saved files now mark the convention; a file saved
with a non-zero cone roll by TomoJAX 0.3 or earlier is refused with a message
giving the negated value to pass with `geometry=`.

### Parallel detector roll on the geometry

`ParallelGeometry`, `LaminographyGeometry` and `RotationAxisGeometry` take
`detector_roll_deg`, with the same sign as `ConeBeam`. A roll fitted by
`tj.align` on parallel or laminography data is now held there rather than in a
private wrapper, and a fitted tilt of a parallel or laminography (`tilt_about="x"`)
axis returns a `LaminographyGeometry` with the final tilt. Every value in
`info["calibration"]` therefore passes straight to a public constructor. Saved
files keep the same `detector_roll_deg` key and load as before; a cone file with
that key at the top level, rather than in its `cone_beam`, is refused. `tomojax
import` now applies `detector_roll_deg` to parallel and laminography stacks, and
refuses `detector_pitch_deg` or `detector_yaw_deg` for them instead of ignoring
them.

### Alignment consolidation

`tj.align(scan, fit="translations", grid=None)` uses one joint Gauss–Newton/Schur
solver for parallel, laminography and cone data. `fit` selects center, tilt,
roll, per-view translations and per-view rotations. Shared global columns are
fitted in the same linear system as the image and per-view corrections.
Unselected parameters are held; per-view rotations have a prior on their size
in physical angular units. The result carries calibrated geometry and reports
final globals under the same names in `info["calibration"]`.

The CLI uses `--fit`. Alignment modes, quality presets, levels, frozen parameter
lists, expert configuration, checkpoints and device selection are removed,
along with the coupled engine, translation-only engine, projection-matching
configuration, cone-axis search and orbit-height initializer. `estimate_center`
remains a projection-only preview. See [align a scan](docs/align-a-scan.md).

The entries below record earlier development. Their retired alignment APIs and
measurements are superseded by this interface; full qualification of the new
solver is pending.

### Earlier development

The legacy projection-only `spectral_motion` alignment stage and its bounded
Fourier-line motion refinement are removed. Per-view motion uses the joint
image/pose fit instead; `projection_consistency` schedules accept setup geometry
parameters only.

Automatic parallel and laminography alignment uses a new joint fit of the image
and per-view detector translations. Its motion prior leaves a cubic spline with
knots every ten views free and penalizes view-to-view jumps of the remainder
with a Huber prior, so slips are tracked instead of being smoothed over; the
previous route fitted twelve spline knots in all. The data term is robust
(quadratic core, logarithmic tail), the image prior is anisotropic physical
Huber TV, poses are eliminated exactly over all views, and a final fixed-image
stage refines translations on edge-filtered residuals. The working scale is
bounded as before (16 M voxels, 320 detector pixels) but keeps every cell face,
so unequal pitches are allowed; an explicit `grid=` is still used as given. On
an independently rendered watch laminography scan with drift and five slips the
pose error falls from 0.506 to 0.010 detector pixels and the image matches the
true-pose image; see [measurements](docs/measurements.md). Rotations still need
an explicit pose mode. `plane_weighted_diagonal` in `tomojax.core.joseph` adds
the Jacobi diagonal of the linear plane projector (CPU scatter, CUDA gather).

SPDHG uses the direct weighted quadratic dual proximal and ordinary autodiff.
The exponent-balanced arithmetic for near-overflow/underflow inputs is removed;
zero-weight observations remain masked. Use sensible physical units.

Alignment schedules no longer advertise the unimplemented `all_data_bilevel`
objective; setup refinement uses held-out `bilevel_cv`. Removed the unused
legacy geometry-calibration state; runtime setup state and checkpoint exports
are unchanged.

CUDA ring correction materializes adaptive polynomial fits before regression to
avoid oversized fused kernels; all correction stages and CPU execution are unchanged.
Full-turn parity thresholds use direct indexing into the same uniform lookup table.

Automatic axial parallel alignment now fits the same bounded smooth detector-frame
translations as laminography, rather than stopping at detector-center estimation.
The declared detector and rotation axis are preserved. Automatic reconstruction
without alignment is unchanged; rotations still require an explicit pose mode.

Alignment no longer accepts `tv_weight`, `regularizer` or `huber_delta`.
Its volume updates are unregularized, retaining positivity and increment damping.
Apply TV or Huber-TV in the final `tj.reconstruct` call instead; reconstruction
regularization is unchanged.
- Joint alignment now uses pose elimination only; remove the redundant `gn_joint_solver` selection.
Alignment pose stages now always solve volume and poses jointly. The alternate
fixed-volume GN route, its Huber projection loss, and the `gn_coupling` option
are removed; smooth trajectories, setup calibration and reconstruction refreshes
remain. Expert alignment defaults use unregularized volumes and fp32 gathers.
The fixed-image stationarity test is replaced by joint image/pose recovery
against independent FP64 cell-split voxel integrals, retaining its pose-error
and stationarity thresholds and checking the image too.

Automatic unposed laminography now fits a smooth detector-frame trajectory on a
bounded coarse grid, preserving declared geometry, physical support and native
projections. It no longer guesses the axis, infers support, selects per-view
motion candidates or forces native-grid refinement. Missing geometry needs an
explicit setup or supplied geometry. Explicit `grid=` fixes output sampling.
The coupled pose preset now uses detector-frame translations, matching the
public pose mode; explicit object-frame trajectories remain available.

Joint Gauss–Newton alignment now fits polynomial and spline pose trajectories
directly, on resident and host-staged paths. Smooth steps respect pose bounds
without per-view clipping; checkpoints retain their trajectory coefficients.
Alignment checkpoints require six-column pose tables; five-column legacy tables
are no longer padded on load or accepted for resume.
Pose inputs and saved geometry use exactly six columns: `(alpha, beta, phi, dx, dz, dy)`.
Set `dy=0` explicitly when beam-direction motion is frozen; five-column legacy tables
and extra unnamed columns are no longer accepted by alignment, parameter export, or
saved-geometry loading.
CUDA linear Joseph CGLS now reconstructs parallel and laminographic volumes
in host slabs automatically when its working state exceeds GPU memory.
Large host states use owned temporary files (`TMPDIR`), without an `out=` or
streaming flag; the matched projector and global CGLS recurrence are unchanged.

CUDA Joseph FISTA can keep its three volume states in host memory or automatic
temporary files when they exceed device memory. Ordinary TV uses exact
finite-iteration halo tiles, retaining the resident solver's global norm,
objective and momentum. Support masks, Huber-TV and ordered initialization
remain resident-only. `reconstruct(..., "fista", out=...)` selects caller-owned
host output, as does direct `fista_tv(out=...)`.

`Rings` fits its responses on the means of about 512 contiguous angular bins
of views (`views=512`, the new default) and corrects every view with them,
several times faster than fitting every view; scans without a mirror axis fit
once, full turns keep all their stages. Corrected values change.
`Rings(views=None)` fits every view, as before. Full-turn parity scales are
evaluated together, retaining the same prior and scale accumulation order.
Response inversion uses three Halley updates instead of six Newton updates.
The complete step, including view ordering, is compiled as one call.

Cone-axis calibration refines detector roll to a voxel-scaled numerical tolerance
instead of stopping after a fixed two refits. It warns if twelve updates do not
converge; reported slab offsets correspond to the returned roll.

A setup stage's validation-LM fit returns a volume reconstructed with the
level's pose corrections, the same reconstruction its folds use over every
view. It previously ignored them, so in `mode="full"` the finer level's pose
fit started from a volume blurred by the motion found at the coarser level.

Projection matching no longer reports uncalibrated vertical uncertainty or
horizontal disagreement diagnostics. The fitted translations are unchanged.

Joseph and cone projection, transpose and pose-column calls use their JAX
reference when executed on a CPU, even on a CUDA host. Explicit Projector
devices now place the input volume before compiling its forward operation.

CUDA parallel-beam and laminography alignment use private z-contiguous volumes
inside their Joseph pose steps, including the fixed-volume objective. Inputs,
outputs, observers and checkpoints remain public `(z, y, x)` arrays; backend
provenance identifies the CUDA objective and its analytic pose derivatives.
Fixed-volume steps reuse an unchanged entry volume rather than duplicating it.
A joint update staged on the host releases the private volume while its Krylov
solve runs, when every view's pose columns are cached and neither TV nor a
refinement ramp reads it; the volume's bytes wait on the host and return before
the line search.

Fresh axial CUDA backprojections write their first view chunk directly, without
zero-filling the output first. Later chunks and supplied initial volumes retain
the same accumulation order.

Host-slab CUDA cone solvers accumulate forward projections directly into their
circular detector-row buffer, without temporary projection batches. The ray
product is rounded before accumulation, preserving the separate-step arithmetic.

CUDA cone transposes accumulate their shared-memory tiles in exact two-word
fixed point with native integer atomics, instead of compare-and-swap float
atomics. Each block bounds its cells' sums from the views' peak weighted
magnitudes and rays per cell, so every cell holds the exact sum of its float
additions and rounds once when written; results no longer depend on thread
order.

CUDA cone transposes walk all of a call's views in one launch per kernel and
add each tile to the volume once, rather than once per 32 views; private
z-contiguous launches order planes first, so concurrent blocks share detector
footprints.

Resident CUDA cone CGLS, SIRT/OS-SART and MLEM/OSEM use private z-contiguous
iterates while preserving public `(z, y, x)` inputs and outputs. Bounded tiled
boundary permutations avoid volume-sized compiler-autotuning buffers; the
forward projector and its exact transpose share the internal representation.

Parallel-beam and laminography CUDA projections read volumes z-contiguous, as
before the `(z, y, x)` layout. Resident CUDA Joseph SIRT, CGLS, MLEM and FISTA-TV
keep private z-contiguous iterates, converted once at entry and exit. A
standalone projection of a `(z, y, x)` array stages 32-plane z-contiguous bands
for aligned axial forwards and for linear transposes, with the same bits as
z-contiguous storage; other forwards take a z-contiguous copy when one more
volume fits in free memory, else z-contiguous bands as deep as fit, and other
transposes a copy when it fits, with the same bits any way. `tj.project` and
`tj.backproject` reuse one compiled projector across calls with equal
arguments outside a trace.

Cone-axis alignment respects frozen offset and detector-roll parameters. Roll-only
calibration fits slab offsets with the supplied axis offset held fixed.

Fixed-volume alignment compiles its Gauss-Newton step and objective once per
problem shape and configuration. New scans of the same shape reuse them instead
of retracing and recompiling on every `align` call; results are unchanged.

CUDA parallel-beam and laminography transposes of long scans split their views
into chunks that fit the axial kernels' scratch, rather than falling back to
the generic gather for every view.

`alignment.api` exposes user-facing configuration, schedules, losses, geometry
helpers and execution. Internal state, checkpoint plumbing and normalization
helpers are no longer exported there; checkpoint files remain supported by
`tomojax.align` and the CLI.

The API reference and docstring checks include `tomojax.datasets`,
`tomojax.forward` and `tomojax.forward.api`. Their simulation, projection and
residual helpers document parameters, return shapes and units.

Alignment data losses are reduced to `L2LossSpec`, `L2OtsuLossSpec` and
`HuberLossSpec`; other loss specifications and names are removed. L2 and Otsu
weighting are unchanged. Fixed-volume Huber uses the true robust objective for
line search and weights both residuals and pose derivatives in its IRLS model;
joint alignment does not support Huber. Injected-outlier tests showed improved
relative robustness, not qualified absolute motion-recovery accuracy. The
alignment defaults are unchanged.

Center estimation accepts `views=` for train-only calibration without copying
the full projection stack. Pair interpolation excludes unselected observations;
reports retain original contributor indices and the eligible view subset.
The returned scan keeps all original views.

Center reports expose their median opposing-pair mean-shift-zero gauge and
correlated pair-mean shift constraints. The physical center is explicitly
unresolved without a motion assumption; these fields do not recover per-view
poses or turn local matching intervals into calibrated center uncertainty.
Center estimates and automatic workflow decisions are unchanged.

The alignment schedule presets `pose_only`, `pose_phi_only`,
`pose_dx_dz_after_phi`, `detector_roll`, `axis_direction` and `lamino_tilt` are
removed; no mode selected them. `optimize_dofs` names the same parameters
directly, for example `("dx", "dz")` or `("detector_roll_deg",)`.

`tomojax simulate` takes phantom details and detector artifacts (other than
`--poisson-scale`) only from a `--config` TOML file, as `align` and `recon` take
their expert settings; the command has 19 options instead of 45.

Alignment no longer offers L-BFGS or gradient-descent pose optimization:
`opt_method`, `lr_rot`, `lr_trans` and the `lbfgs_*` settings are removed, and
TOML configs naming them fail with a "removed" error. Gauss-Newton is the pose
solver for every loss; Optax is no longer a dependency.

The README's figures image a simulated 29 mm mechanical watch movement,
modeled in Blender (`bench/phantoms/watch_blender.py`) and projected by gVXR,
so no figure's data come from TomoJAX's projector: a volume rendering of a
reconstruction, FBP against FISTA-TV on a few-view noisy scan, and
`cor-then-pose` alignment of a scan with per-view motion. They replace a
matched-model Shepp-Logan reconstruction and a Gaussian-blob alignment.
`bench/phantoms/mesh_voxels.py` voxelizes meshes with vectorized signed
crossings, giving the same occupancies.

Out-of-core CGLS releases each device slab after its last use, lowering peak GPU
memory for a 1300³ host-slab solve from 6476 MiB to 3998 MiB with identical results.

`Rings` no longer imputes detector columns from low angular variation, which
can also be produced by object structure. Calibration-backed gap interpolation
remains in raw-frame correction; post-log stuck columns are not repaired.

Cone acquisition trajectories are recorded independently of calibration segments.
Zeiss per-view arrangements form one acquisition trajectory; ring correction
retains angular neighbors across those arrangements without joining separate scans.
Trajectory groups survive scan selection, cropping, poses and NXtomo persistence.

Center-estimation failures explain the angular-neighbor requirement when
near-opposite views need interpolation, including sparsely sampled previews.

Flat/dark correction reports missing illumination when no detector pixel has
a resolved calibration, rather than returning a finite zero-attenuation scan.
Partially illuminated detector margins and interior gaps keep their correction.

Python imports default to JAX's growing GPU memory pool, preserving explicit
allocator settings, so CUDA libraries can initialize without a 75% eager
reservation. Automatic reconstruction recognizes both `Rings` and `Stripes`
correction records when reporting unassessed detector artifacts.

Ring-response fits are constrained after regularization to have a stable
inverse for every observed value. Monotone-branch Newton initialization
replaces the three-step inverse that could return arbitrary finite values
when a fitted response had no real inverse.

Recognized raw-acquisition validation reports missing geometry and intensity
references instead of declaring every readable acquisition valid. Missing-input
errors include applicable CLI preprocessing options. Inspection and loading
share axial-center seed preparation through `ProjectionDataset.prepare_center_seed`:
a center awaiting data-driven inference is not reported as missing external input.
Loading a metadata-only file requests an acquisition containing projections.

`tomojax.evaluation` provides frozen interleaved-view, angular-block and
detector-block splits, guarded training masks and additive held-out scores
from caller-supplied matched predictions.

Raw NXtomo loading discovers nested entries and external detector links, accepts
exact integer-valued floating-point frame labels, and treats missing pixel
calibration as requiring an explicit detector.

`tomojax.datasets.DetectorModel` calibrates a count-domain Poisson/read-noise model
from repeated flats and darks, simulates finite calibration references and explicit
gain/offset changes, and returns conditional systematic-error truth. Calibration
propagates flux normalization through shot, read and shared dark-reference noise.

Host-staged joint alignment can reuse exact FP32 pose columns between Krylov
products when host memory permits, without retaining the full cache on the GPU.
When only part fits, complete view batches are cached and the rest are recomputed.

HDF5 dispatch accepts `.nx` containers. When no detector frames are readable,
unresolved external root links report the files and datasets to restore.

Zeiss loading uses recorded image streams instead of the planned frame count,
supporting consistent interrupted acquisitions. Missing image streams report
the required complete acquisition file instead of exposing an iterator failure.

Native-texture joint alignment profiles detector backgrounds with per-pixel
statistical weights, including excluded observations, in both resident and
host-streamed solves.

Removed `BeamHardening.recorded` and `--beam-hardening recorded`: vendor settings
are retained unapplied; use `BeamHardening.from_polynomial` for an explicit curve.

Breaking: all volume arrays and saved volumes use `(z, y, x)` order, including
reconstructions, projectors, support masks and warm starts. Migrate an existing
Python volume with `volume.transpose(2, 1, 0)`. `Grid(nx, ny, nz)` arguments and
projection order `(view, v, u)` are unchanged. Volume output-order options and
the expert volume-axis conversion helpers have been removed; external files
with declared axis orders are normalized by their readers.

Reusable `tj.Projector` caches matched forward/adjoint programs and accepts
squeezed `(ny, nx)` volumes and `(view, u)` sinograms for single slices. `Scan`
and file loading accept sinograms and keep a singleton detector-row axis.

Lossless slab stores can share a bounded CUDA byte pool with host-memory
fallback. Snapshots retain their payloads, and streamed FISTA keeps the
caller-selected storage for its image and momentum.

The projector backend is selected by one field everywhere: `backend` replaces
`FBPConfig.backprojector`, `FBPHostConfig.backprojector` and the `projector_backend`
field of `CGLSConfig`, `SIRTConfig`, `MLEMConfig`, `FistaConfig`, `SPDHGConfig`,
`AlignConfig` and the alignment profiles; the core projector functions take
`backend=` as well. `FistaCoreConfig` keeps `forward_projector` and `backprojector`,
which name its two operators.

Center estimation spreads opposing view pairs across the scan instead of
concentrating them in one sector because of small encoder-angle variations.
A one-pixel derivative bandwidth suppresses near-Nyquist noise, and the
correlation is Fourier-interpolated before selecting its global peak, rather
than refining only the largest integer-lag sample.
Center reports retain opposing-view constraints, local detector-band matching
uncertainty, alternative matches and row-center trends. Global interval coverage
is explicitly uncalibrated in runtime reports, including a single pair without
a disagreement test. Fits use overlapping support; automatic alignment reports
both this limitation and inconsistent pair centers rather than one unqualified
calibration, and loading warns when it infers the center.

Whole-row transmission corrections run before the logarithm in batched and
streamed-row workflows; detector binning averages the corrected line integrals.

`Rings(geometry)`, also available as `preprocess --rings`, fits each detector
column's offset and transmission-dependent response. Stationary parallel full
turns use unsorted adaptive references with cyclic independent-view instruments,
correct large stripes (Vo, Atwood and Drakopoulos 2018) and broad rings, and use
local reflection-aware multiscale statistics to retain the mirror-symmetric
response supported by its antisymmetric part. Other scans use unsorted local
references with independent-view instruments and spectral regularization by
angular covariance and object power, reducing the bias on ring-free scans.
Built-in angular geometries supply ordering and interpolation within each
trajectory; output view order is preserved. Stuck-column fitting centers measured
variation without inventing variance in view-constant data.

Breaking: Nikon scans load in the right-handed frame CIL's Nikon reader uses
(panel origin top-right, angles `180 - InitialAngle - AngularStep * view`), so
reconstructions are no longer mirror images. Angles come from `InitialAngle` and
`AngularStep` only; `.ang` and `_ctdata.txt` files are not read, and measured
angles are passed as `angles=`. The scan keeps the full `.xtekct` parameters and
CT Pro's beam hardening coefficients, `Scale` and `Scaling`, unapplied.

Bliss scans take each view's angle from the measured rotation series rather
than a scalar motor position. PyHST EDF scans read their geometry and input
series from the `.par` file. An HDF5 dataset holding one sinogram loads lazily
as a one-row stack.

Flat-field correction interpolates statistically unmeasured interior pixels in
transmission from the same view's neighboring columns, instead of inserting air
stripes. Stable low-gain pixels and unilluminated detector margins are unchanged.

Host-volume upload buffers remain independent of caller arrays on CPU.
Host-slab uploads share JAX's CUDA allocation pool without retaining full-sized
pinned host copies or competing CuPy allocations. Device volume slabs are
assembled from bounded host windows, including masked inputs.

The checkpoint helper supports single-resolution alignment and preserves
early stopping when resuming a completed run. Loading checkpoint metadata
does not allocate its volume; arrays are read when accessed.
Checkpoint writes read the reconstruction in bounded z windows.

Cone-beam CGLS, SIRT/OS-SART and MLEM/OSEM reconstruct volumes larger than
the GPU: the volumes stay in host memory, or in memory-mapped files given as
`out=`, and are streamed through the device in z slabs, each projected onto
and transposed from the detector rows it reaches. The projector pair stays
the exact transpose, and results match the device-resident solvers to FP32
rounding. `cgls`, `sirt`, `mlem` and `tj.reconstruct` accept `out=` for cone
beams. Memory-mapped volumes are read and written a whole slab at a time and
leave the page cache behind them, so a volume larger than memory on a slow
disk cannot fill it. Host FDK slabs, used for large FBP volumes and warm
starts, no longer take twice their size on the device while being copied out.

`tj.load_frames` takes the open-beam level as `flats=<level>`, as the command line
does; the `white_level=` keyword is gone.

`FBPConfig` loses `projector_unroll`, `checkpoint_projector` and `gather_dtype`; the
explicit-detector-grid path always used their defaults.

Command-line options are named after the Python objects they build:
`tomojax preprocess --stripes WIDTH` is the `Stripes` step and `--reject-views [Z]`
the `RejectViews` step (the option that dropped listed views is gone; `--select-views`
keeps the others); `tomojax simulate --n-views`, `--rotation-deg` and `--tilt-deg` are
the `SimConfig` fields; `tomojax import` reads `detector_roll_deg`, `detector_pitch_deg`
and `detector_yaw_deg`, as `ConeBeam` names them.

`tomojax.core.cuda_projector` projects one view as a pose stack of one view: the
single-view cached-state entry points (`bind_forward_project_view_T_cuda`,
`prepare_forward_project_view_T_cuda_state`, `forward_project_view_T_cuda_with_state`,
`block_forward_project_view_T_cuda_state`, `BoundForwardProjectViewTCuda`,
`CudaForwardProjectorTraversalState`, `cuda_projector_actual_variant_metadata`) are gone;
the `views` forms take a stack of one. `forward_project_view_T_cuda` and
`cuda_projector_unsupported_reason` remain.

`tomojax.recon.api.method_config` takes `warm_start=` and rejects it for the direct
methods, so every entry point checks a method's options in one place.

The `.api` modules hold only expert helpers: `tomojax.geometry.api`,
`tomojax.recon.api` and `tomojax.io.api` no longer repeat the names their
package roots export, and `tomojax.datasets.api` is removed (`tomojax.datasets`
has everything). Names nothing used are gone: the geometry JSON/CSV readers,
calibration objective cards and axis-index constants, `tomojax.io.load_nikon_xtekct`
(`tj.load` reads `.xtekct`), `load_projection_payload`/`save_projection_payload`
(use `load_dataset`/`save_nxtomo`) and the unused real-laminography loader.

Parallel-beam poses retain encoder-angle precision through trigonometry,
allowing translation-corrected full-turn scans with float32 angles in Fourier reconstruction.

Half-data FSC benchmarking releases each reconstructed spatial volume before
forming its Fourier spectrum, reducing host memory without changing the score.

OSEM balances view batches within each subset to reduce repeated projection work.
MLEM/OSEM gather resident measurements one view batch at a time rather than
allocating a copy of the whole subset.

The full-view cone benchmark reports matched-grid image diagnostics, ASTRA
iterative work counts, and memory-bounded CGLS and ordered-subset baselines.
Each bounded ASTRA solve releases its idle GPU workspace before the next initializer.

Exporting host cone geometry to ASTRA does not start a JAX device runtime.

Host-managed Joseph projection and FISTA copy directly into caller-owned host
buffers. CUDA downloads with different layouts or dtypes use bounded scratch.

`BeamHardening` corrects single-material beam hardening with the physical
class of curves, a positive mixture of exponentials in declared units, instead
of a free polynomial; `BeamHardening(coefficients=...)` and
`tomojax preprocess --beam-hardening C1,C2,...` are removed. Its curve is
converted from an explicit polynomial or computed from a
tube spectrum and xraylib attenuation (`tube_spectrum`,
`BeamHardening.from_spectrum`, the `spectra` extra), and is only as good as the
stated tube settings and material: nothing fits it to the scan, since on real
multi-material scans self-calibration and a joint image-and-curve fit erased
objects and amplified streaks. Nikon, Zeiss and Bruker beam hardening settings
and tube settings are recorded with loaded scans.

Joint alignment keeps inactive image coordinates fixed when its solver uses a
nonlocal preconditioner.

Projection matching fits a band-limited projection model matched to the
detector sampling. Large motion in noisy scans is recovered more accurately, and
the PSI nanotomography workflow takes about 40% less time.

FDK sizes its view batches for the detector rows each slab reads, so streamed
cone-beam reconstruction of full-size detectors is about 20% faster.

Automatic laminography accepts an explicit `grid=` region, retaining its physical
faces and final voxel sampling while estimating setup and motion.

Projection matching now weights vertical mass profiles by learned correlated
noise and reports conditional vertical standard deviations in detector length
units; horizontal uncertainties and capture failures are not covered.

CUDA kernels replace the deprecated Pallas/Triton backend; select `backend="cuda"`
(or `projector_backend`/`backprojector="cuda"`) instead of `"pallas"`. The JAX
upper version pin is removed.

`tj.reconstruct_slabs(frames, "fbp")` reconstructs cone-beam scans with FDK,
correcting only the detector rows each output slab needs, so neither the
corrected stack nor the volume has to fit in host memory.

Zeiss `.txrm` loading reads calibration images and detector rows lazily and
supports embedded `MultiReferenceData` references. Flat fields are normalized by
exposure time and multiple references are interpolated at their timestamps;
`load_frames` and `correct_frames` take `exposure_times=` and
`flat_exposure_times=` for calibration arrays. Large Zeiss containers open
faster.

CGLS stops at its precision limit only when consecutive checks agree, which
prevents multiresolution CGLS from diverging on weakly determined regions.

Importing TomoJAX and running `tomojax --help` no longer load the accelerator
libraries.

Container conversion preserves missing angles/center calibration rather than
creating measurements; saved NXtomo rotation axes now reflect the recorded tilt.
Nikon loading no longer invents a full-turn angle schedule or a 16-bit white
level, and an incomplete measured angle sidecar requires explicit angles.

External NXtomo/Data Exchange raw exports are recognized by file content,
including arbitrary NXtomo entry names; recorded physical pixel sizes and
source labels are retained without inventing a detector center.

NXtomo and generic frame loading no longer invent detector pixel sizes/center
or zero view angles; laminography loading no longer supplies a 30° tilt. Errors
name the `load_frames` override to supply; CLI preprocessing accepts a detector
table in `--config`.

CUDA cone projection supports first-order pose and volume autodiff, including
prepared volume layouts. Bilinear-cell derivatives now preserve constants at
interpolation knots and include the entering edge of zero-extended support.

Native projection matching refines correlation and first-moment starts against
one likelihood, profiling detector backgrounds without discarding low-frequency
motion information.

FDK and iterative FDK starts retain per-view cone arrangements, with angular
weights across the whole scan rather than requiring every segment to span an arc.
Full-turn redundancy follows the conjugate view's detector coverage when panels change.

The ptychography example also accepts PSI MATLAB v5 simulations, with detector
binning and iteration controls for CPU previews and explicit output units.

`tj.reconstruct_slabs` now supports SIRT/OSEM on matching axial Joseph planes,
including optional FBP initialization, without retaining the full output volume.

`tomojax.io.api.read_hdf5_array` reads explicit HDF5 crops with bounded parallel
gzip decoding, preserving dtype and falling back for other filters and selections.

Laminography region estimation keeps the physical survey fixed while coarsening
to fit memory, avoiding unbounded grid growth for shallow oblique axes.

Inspection, previews and dataset validation share raw-frame HDF5 discovery,
including APS Data Exchange and Diamond/GDA. Missing optional NXtomo labels
no longer reject an otherwise readable acquisition; `validate_nxtomo` stays strict.

Breaking: `tomojax recon/align --grid NX NY NZ` now changes resolution while
preserving the physical field of view selected by `--roi`; it no longer crops
by keeping voxel spacing fixed. Python shares this operation as
`grid.resampled((nx, ny, nz))`. Cylindrical ROI support remains active when
resampling its grid.

Axial geometry loaded with a recorded zero tilt or vertical axis keeps the
parallel-beam model. Center-only alignment no longer turns axial data into
laminography and selects an unsuitable automatic reconstruction.

`tomojax preprocess --config` accepts `binning`, matching
`Frames.corrected(binning=...)` without materializing unbinned projections.

Generic CUDA cone backprojection keeps inverse corner bounds conservative at
FP32 pixel boundaries, retaining positive forward weights in its transpose.

`tj.reconstruct(scan, "sirt")` adds matched SIRT and ordered-subset SART,
with per-update lower/upper bounds and a reconstruction support mask. Axial
Joseph solves share their exact two-dimensional normalization across rows
and use host slabs when the workspace is too large. Full-data SIRT can opt
into fixed FISTA acceleration with `SIRTConfig(acceleration=True)`.
Large host projection stacks stream in batches with exact row normalization.
Uniform-support cone row sums count fully supported planes while retaining the
ordinary interpolation weights at volume boundaries.
Uniform-support Joseph row sums avoid volume reads, and bounded SIRT placement
can stream data and rows to retain reusable exact subset columns.

`mlem` adds matched MLEM/OSEM reconstruction for nonnegative linear Poisson
measurements, with angular subsets, a reconstruction support mask, and optional
nonnegative FBP/FDK warm starts.
Oversized cone MLEM/OSEM volumes and their FDK starts automatically use host-owned
slabs, summing every slab's projection before each coupled matched update.

Axial Joseph projection and its exact transpose use separable CUDA kernels with
bounded workspace, including smaller axial volumes; general and tilted geometries
retain their existing kernels.
Conservative axial footprints preserve nonzero interpolation weights at rounded boundaries.

`tomojax.torch.Projector` provides optional CUDA PyTorch autograd operations
for projection and its exact transpose, exchanging tensors with JAX through DLPack.

`ProjectionMatchingConfig` selects native-texture translation matching for
unposed axial parallel scans through `tj.align`; convergence is not a
subpixel-accuracy guarantee.

It just works (end of the sixth lab run): `tj.reconstruct(scan)` now defaults
to `method="auto"` and `tj.align(scan)` to `mode="auto"`, choosing the method,
workflow and Fourier backend from the scan and saying in the result when a
scan's geometry limits what can be recovered; the CLI follows. `tj.load_frames`
discovers paired Diamond GDA imaging acquisitions (both K11 layouts) with no
data, key or angle paths, keeps detector-center provenance (absent, recorded,
provided or inferred) and infers a missing axial center. Automatic laminography
workflows validate broad-region motion seeds on held-out views; host binning
and integer-view Fourier sampling are vectorized. Cone-beam alignment computes
analytic pose columns in one CUDA traversal and uses shorter coupled updates:
the FIPS walnut's three-orbit alignment takes about 106 s, down from 223 s, at
the same height and reconstruction error. Sparse detector-response fitting
makes the whole-scan raw-count FBP about 10% faster (about 36-40 s for the
Diamond I12 scan), and `tj.reconstruct_slabs` now takes FBP as well as
Fourier. Fixes: rotation-axis pose precision across saved-scan replay,
resolution-limit reasons kept through checkpoints, and joint-update memory
rechecked after an intervening reconstruction.

Rotation-axis poses use the same angle precision before and after saving a scan.

Sixth lab run, second merge: laminography alignment gains `tj.estimate_region`
(the reconstruction region from projection data, with its uncertainty), a
projection-only motion initialization stage, bounded smooth-motion refinement
and `Scan.with_poses`; docs/real-laminography.md gives a recipe that starts
from the file's nominal geometry (all 4000 views of the DIAD K11 TEM-grid scan
in about 60 s, and 46 s on a second scan). `tj.reconstruct_slabs` streams a
Fourier reconstruction from raw frames slab by slab. Whole-scan parallel FBP
consumes corrected detector rows directly in bounded slabs, caches filtered
rows for one CUDA gather, shares lateral coordinates across rows and writes
host output slab-contiguously: the full Diamond I12 scan from raw counts takes
about 78 s, against tomocupy's 167 s. FISTA reuses owned buffers and bounds
memory with initialized volumes, and volume upsampling uses sparse linear
interpolation.

FP32/FP64 volume upsampling uses sparse linear interpolation with the same
half-pixel centers and edge extension, avoiding dense resize setup.

Resident unmasked nonnegative parallel/laminographic Joseph FISTA reuses two
owned volume buffers for zero or ordered starts when the volume is larger
than the measured data, without changing global allocator settings.

Laminography alignment on real data (sixth lab run): `tj.align(mode="full")`
now improves a real DIAD (Diamond K11) TEM-grid laminography scan instead of
degrading it, starting from the file's nominal geometry: setup is seeded from
translation-invariant Fourier common lines (axis tilt on either beam-facing
side, center and smooth motion), the detector roll supplied is preserved, an
unsettled global shift search falls back to bounded phase motion, and seeds
stay within stable calibration bounds. On 4000 views it reaches 3.5x lower
held-out projection error than center-only alignment in about 51 s from raw
counts. FISTA has an opt-in ordered-subset start (`initial_epochs`,
`initial_subsets`). docs/real-laminography.md has the recipe.

Synchrotron parallel beam: intensity-dependent detector stripes are corrected
without altering unselected features, wide stripe windows use median-only
networks, HDF5 count and calibration paths load lazily and row-local
corrections read unfiltered HDF5 windows directly; axial FBP amortizes pose
loads over larger CUDA tiles, shares lateral coordinates across aligned detector
rows, and overlaps bounded downloads with host writes in
the caller's storage order, and Fourier CUDA output is written plane-contiguous.
The whole Diamond I12 scan (2160 rows, 1801 views) goes from raw counts to a
saved volume in about 158 s against tomocupy's 167 s, with lower error against
the authors' reconstruction.

`Stripes(varying=True)` detects and fits intensity-dependent detector responses
without correcting unselected pixels; constant-offset correction remains the default.

Synchrotron data (fifth lab run): `tj.reconstruct(scan, "fourier")` and
`tomojax recon --method fourier` expose the Fourier-slice inverse, now with
measured-angle interpolation for uneven, repeated and opposing views (on a
full-resolution 1801-view slab of a Diamond I12 scan, raw counts to volume in
2.3 s against tomocupy's 6.3 s); `tj.reconstruct(..., out=)` writes FBP, FDK and
Fourier volumes into a caller's memory map; oversized parallel FBP switches to
host slabs automatically; `tj.estimate_center` estimates a parallel scan's
center from its projections without reconstructing, with fixes for uneven and
repeated angles and narrow detectors and about 6x less time on large sinograms;
the `RadialDistortion` step corrects calibrated lens distortion;
`Frames.corrected(binning=)` bins while correcting; flats, darks and TIFF stacks
are read lazily through crops; flat-field pixels that are not reliably above
the dark take no absorption; Paganin pads by its filter's range; FBP weights
handle irregular full and half turns; volumes are saved in tiles.

Faster: exact-ray projection loads each cell corner once and integrates one
spatial derivative for every pose direction (about 2.4x forward and 3x
gradient on the CPU at 48³); the CUDA cone transpose weights, reorders and
bounds detector images in one tiled pass; host Fourier reconstruction uses a
half-plane transform (about 2.5x) and CUDA Fourier fuses its launches;
streamed CGLS no longer projects its zero starting volume; sparse HDF5 frame
reads go run by run (about 45x); pose-model setup and Gauss-Newton candidate
smoothing are linear in the number of views (3000 views: 25 s to 0.1 s and
8 s to 0.03 s).

Reconstruction fixes: FBP and FDK treat a direction measured twice, such as
theta and theta + 360, as one, which removes about 3% image error from scans
that repeat a turn; FDK short scans longer than the minimum arc use every
view; SPDHG follows the published stochastic primal-dual algorithm, with
steps aware of each block's selection probability, and is far closer to
converged after the same number of iterations; FISTA solves TV jointly with
box and nonnegativity bounds and steps by the exact finite-grid gradient norm;
differentiable FISTA stays consistent with traced detectors and poses and has
finite derivatives at zero view weights; `cgls_multires` keeps host data on
the host; Joseph gather transposes skip off-detector pixels and handle one-row
or one-column detector grids.

Alignment fixes: gradient-descent pose steps backtrack instead of accepting a
higher loss; fixed-volume Gauss-Newton includes the curvature prior; the
per-view shift search normalizes its correlation over the overlap and fits the
peak in both axes at once (the old search was off by up to 15 px on large or
cropped objects); the reprojection center score is no longer biased towards
shifts that clip views, and works on segmented cone scans; mutual-information
losses keep the mass of samples outside the histogram range; a gain and offset
fit gives a constant prediction zero gain.

Data fixes: NXtomo angles at `/entry/sample/rotation_angle` are read (they
loaded as zeros), with radians converted; `tj.load` leaves out frames that
`image_key` marks as flats or darks; flats and darks stored beside the frames
are used when `image_key` marks none; big-endian counts are corrected; Nikon
import reads its own `_ctdata.txt`; nested pose updates survive saving and
loading; `RejectViews` can reject the first and last views; even-width stripe
removal no longer shifts by half a pixel; ASTRA import gives multi-orbit
scans one pixel pitch and keeps magnified pose corrections, and ASTRA export
works for aligned multi-orbit scans; `Grid` and `Detector` hold plain Python
numbers, so NumPy metadata cannot wrap or promote; default FP32 code runs with
`jax_enable_x64` on.

Faster: parallel FBP computes each fractional detector row once (host FBP
on a real APS scan 1.06 s to 0.51 s), uses compact GPU tiles for small working
sets (22-23% faster) and balances host slabs; Fourier reconstruction samples
detector rows on the GPU and skips padded output slices (2.6x faster at 384²);
the tilted-axis cone adjoint is 9% faster (wider tiles, tighter footprints);
zinger and stripe medians use a median-only network, Gaussian residual
filters are separable, Paganin uses a real FFT and alignment's gauge
resampling runs on the GPU (about 14x faster on large volumes). Orbit heights
batch their epipolar lines (about 2x), and cone pose columns are batched in
one launch.

Less memory: Paganin batches count their padded FFTs (peak 1.4 GB to 0.24 GB
on the APS scan), TIFF folders decode into one preallocated stack, flat and
dark means no longer copy the whole stack to float64, and CUDA Fourier
reconstruction retries with smaller slabs when the GPU runs out of memory.

Alignment fixes: the sinogram center-of-rotation seed no longer counts the
detector center twice; cone pose proposals are scored with cone rays and keep
nominal per-view poses; translation seeds use each view's physical detector
frame; reduced-precision GPU matrix products no longer make setup poses
non-rigid; reversed rotation axes keep a smooth object frame; a stalled L-BFGS
line search is no longer reported as converged; bounded parameters near their
limits keep finite gradients; the gauge SVD no longer allocates a views-by-views
matrix; orbit heights stay at zero when the data cannot decide them.

Reconstruction fixes: operator-norm estimates and FISTA and SPDHG steps drop
fixed floors that silently shrank steps for fine voxels in meters; SPDHG
skips TV work when TV is off, masks zero-weight (dead) pixels before
arithmetic, starts inside its positivity and support constraints, keeps
whole cone orbits in minibatches, and a failed streamed solve no longer
poisons the next; multi-orbit scans can warm-start from per-orbit FDK; parallel
FBP finds a missing arc before unwrapping angles, shares angular measure
among repeated exposures and keeps sub-pixel detector positions across
padding; CUDA FDK no longer depends on buffer alignment.

Data fixes: cropping and binning keep the rays of rotated cone detectors;
grid overrides keep the original rays and poses; saved pose tables are
normalized before cone orbits are split; requested angle offsets that are
malformed fail instead of being ignored; lazy HDF5 frames accept negative
indices; multipage and color TIFFs are read correctly; one NaN view no
longer makes RejectViews reject every view; NaN or infinite correction
settings, and NumPy scalar flat and dark levels, are handled; detector
field-of-view crops no longer depend on the length unit; masked pixels are
excluded before residual arithmetic; pseudo-Huber loss is accurate for small
residuals.

FDK gives the same weights and reconstruction however the angles are
labeled: wrapping at 360 degrees or adding whole turns used to change them,
and a wrapped short scan could get full-turn or negative weights (image error
0.77, now 0.12, matching the unwrapped scan).

Processed NXtomo files with angles in radians are read correctly; they were
taken as degrees. Unknown units, wrong-shaped or nonfinite angles, and bad
`image_key` labels, in NXtomo or other HDF5 layouts, now fail instead of
changing the geometry or treating calibration frames as views.

The CUDA cone backprojector is the exact transpose of the forward projector
in three more places: where a ray is nearly tied between two axes (both now
round its coordinates identically; it differed by up to 1.6%), where a tile's
projection passes through infinity near a projection pole, and for detectors
whose rows run in reverse. Adjoints are about 1.5% slower; forward projections
are unchanged.

TV and Huber-TV in FISTA and SPDHG, and SPDHG's weighted data term, no longer
clamp to fixed numerical floors, so data at very small or large scales is
regularized as asked. SPDHG rejects negative or nonfinite data weights; zero
still masks a sample. Parallel `fbp_host` moves views to the device one batch
at a time, as `views_per_batch` says, not a whole row slab at once.

The CUDA FDK no longer prints `cudaErrorNotPermitted` texture errors: its
textures are freed once their kernel's event completes, never in a stream
callback.

Mistakes now fail early with a clear message rather than giving wrong results:
a reversed `scan.selected(...)` of a multi-orbit scan (which paired views with
the wrong orbit's geometry), invalid `batch_views`, `epsilon`, `white_level` or
flat and view positions in corrections, invalid FISTA and SPDHG settings, and
invalid `fdk_host` slab depths or output arrays. SPDHG now honors `tau`,
`sigma_data` or `sigma_tv` given alone, both solvers accept zero iterations,
and `fdk_host` returns zeros for slabs the detector does not see.

This release adds lab cone-beam CT (geometry, FDK, Nikon import, axis
calibration, ASTRA conversion and multi-orbit `ConeSegments` scans) and a
workflow API at the package root: `tj.load`, `tj.reconstruct`, `tj.align` and
`tj.save`. Alignment now corrects scans that already carry poses and brings
the orbits of multi-orbit scans into register, with the coupled pose solver and
Joseph projection as its defaults. Reconstruction (FBP, FDK, CGLS, FISTA)
and pose alignment share a scan's views among several GPUs (`devices=`), the
solvers stream large scans from host memory,
and most of them need much less device memory. The command line is now a thin
layer over the Python API and every option has one name, so most 0.3 scripts,
config files and command lines need changes; see Migrating from 0.3.

### Migrating from 0.3

A renamed `--config` key fails with its new name ("config key 'lambda_tv' ...
was renamed 'tv_weight'"); a removed key fails with the list of valid keys. A
renamed Python keyword raises `TypeError`.

**Python names**

| 0.3 | Now |
|---|---|
| `tomojax.align` (the package) | `tomojax.alignment`; `tomojax.align` is now the function `tj.align` |
| `tomojax.align.AlignConfig`, `align_multires` | `tomojax.alignment.AlignConfig`, `align_multires` |
| `tomojax.align.align` | `tomojax.alignment.api.align`, or `tj.align(scan)` |
| `align(init_params5=...)`, `se3_from_5d` | `init_pose_params=`, `se3_from_pose_params` |
| `AlignResumeState.params5` and `.L`; `AlignMultiresResumeState`'s `*_outer_iters_*` fields | `.pose_params`, `.lipschitz`; `*_outer_iterations_*` |
| `ReconstructionAlgorithmOptions`, `ReconstructionAlgorithmRequest`, `ReconstructionResult`, `run_reconstruction_algorithm` (`tomojax.recon.api`) | `tj.reconstruct`; on arrays, `tomojax.recon.api.method_config` and `reconstruct_arrays` |
| `thetas_deg=` on `ParallelGeometry`, `LaminographyGeometry`, `RotationAxisGeometry` | `angles=` (degrees) |
| `ProjectionDataset.angles_deg`, `load_tiff_stack(angles_deg=)` | `angles` |
| `NXTomoMetadata.thetas_deg`, `RealLaminographyInput.thetas_deg`, `simulate(cfg)["thetas_deg"]` | `angles` |
| `Detector(det_center=...)`, `Detector.det_center` | `center` (`tomojax inspect` reports `center`; `Detector.from_dict` reads `to_dict`'s output) |
| `build_geometry_from_dataset_metadata(apply_saved_alignment=)` | `poses=` |
| `cgls_multires(iters_per_level=)` | `iterations_per_level=` |
| Configuration fields given by position; `sphere`, `cube` and `blobs` options (`size`, `value`, `seed`, `n_blobs`); `preprocess_nxtomo`'s `config` | keywords only |

**Solver configuration fields** (`FistaConfig`, `SPDHGConfig`, `CGLSConfig`,
`FBPConfig`, `FBPHostConfig`; also saved reconstruction `info`)

| 0.3 | Now |
|---|---|
| `iters` | `iterations` |
| `lambda_tv` | `tv_weight` |
| `positivity` | `nonnegative` |
| `L` | `lipschitz` |
| `tv_prox_iters`, `power_iters` | `tv_prox_iterations`, `power_iterations` |
| `filter_name` | `filter` |

**`AlignConfig` fields** (also the `tomojax align` `--config` keys)

| 0.3 | Now |
|---|---|
| `align_profile="lightning"` / `"tortoise"` | `quality="fast"` / `"reference"` |
| `outer_iters` | `outer_iterations` |
| `recon_iters` | `iterations` |
| `recon_algo` (`fista_tv`, `spdhg_tv`, ...) | `reconstruction` (`"fista"` or `"spdhg"`) |
| `lambda_tv`, `tv_prox_iters` | `tv_weight`, `tv_prox_iterations` |
| `recon_positivity` | `nonnegative` |
| `spdhg_seed` | `seed` |
| `recon_L` | `lipschitz` |
| `gn_joint_iters` | `gn_joint_iterations` |
| `freeze_dofs` | `freeze` |
| `gauge_fix` | removed; alignment returns the least-motion estimate (see New) |
| `quality_tier`, `fallback_policy`, `fold_rigid_detector_grid` | removed (they echoed the profile or were always on) |

Each setting takes one spelling. Removed: `opt_method` values `lbfgsb`,
`l_bfgs` and `l_bfgs_b`; hyphenated `gauge_policy` values (`anchor-mean`,
`prior-required`, `diagnose-only`); `pose_model="per-view"`; hyphenated or
upper-case schedule names. Alignment `info` uses the new names
(`reconstruction`, `lipschitz`, `quality`, `completed_outer_iterations`,
`total_outer_iterations`, and per outer iteration `lipschitz_measured` and
`lipschitz_next`).

`AlignConfig()` keeps its own defaults (object-frame translations, the
alternating solver), and `tj.align(config=...)` uses a config as given. To
change one setting of what a mode runs, start from the mode's configuration:
`replace(alignment_plan("pose", scan.grid).config, ray_integrator="exact")`.

**Exports.** Package roots export what users call. Names no longer at a root
are in that package's `.api` module: from `tomojax.recon`, `Regularizer`,
`clear_filter_caches`, `default_fbp_scale` and `run_parallel_fbp_direct_pallas`;
from `tomojax.geometry`, the axis constants, calibration and gauge helpers,
`axes_to_perm`, `transpose_volume`, `read_geometry_json` and
`read_pose_params_csv`; from `tomojax.io`, `NXTomoMetadata`, `LoadedNXTomo`,
`convert_dataset`, `load_nxtomo`, `save_nxtomo`, `validate_nxtomo` and the
payload and JSON helpers. Removed, as nothing used them: `VolumeSupportKind`,
`centered_volume_support`, `sum_backproject_views_chunked` and
`supports_parallel_fbp_z_integer` (recon); `build_calibration_manifest`,
`canonicalize_geometry_gauges`, `write_geometry_json`, `write_pose_params_csv`,
`write_pose_decomposition_csv` and the detector-grid transform helpers
(geometry); `write_json_object`, `spatial_bin`, `pad_to_multiples`,
`volume_chunks`, `flat_dark_to_transmission`, `transmission_to_absorption`,
`flat_dark_to_absorption` and `absorption_to_transmission` (io; `tj.load_frames`
and `Frames.corrected` correct frames, `np.exp(-p)` is transmission);
`preprocess_nxtomo`, `preprocess_tiff_stack`, `PreprocessConfig` and
`PreprocessResult` (io; `tj.load_frames(path, ...).corrected(*steps)` and
`tj.save`, with `PreprocessConfig`'s settings as `load_frames` keywords,
`Frames.selected`, `Frames.cropped` and steps); the profile, fallback and gauge-fix types, `schedule_preset`,
`level_detector_grid`, `build_loss_adapter`, `ScheduleResumeState`,
`normalize_schedule_resume_state`, and
`build_alignment_checkpoint_metadata_from_input` with its input classes
(alignment, replaced by `tomojax.alignment.api.AlignmentRun`), among others;
and the synthetic-sidecar helpers in `tomojax.datasets.api`.

**Commands.** Every command is `tomojax <command> INPUT -o OUTPUT` and refuses
an existing output unless `--force`. Exit status is 0 for success, 1 for
failure and 2 for a usage error. `--help` lists the options most runs need;
expert settings are `--config` keys, listed by `--config-keys`.

| 0.3 | Now |
|---|---|
| `--data IN --out OUT`; `preprocess IN OUT`; `convert --in IN --out OUT` | `IN -o OUT`; `import IN -o OUT` converts `.npz` and `.nxs` |
| `tomojax ingest` | `tomojax import` |
| `tomojax validate` | `tomojax inspect` (exits 1 for an invalid dataset; `--json`) |
| `tomojax slices` | `tomojax inspect --preview DIR` |
| `--quicklook`, `--save-preview` | `--preview` |
| `--save-manifest` | `--manifest` |
| `--volume-axes`, `--transfer-guard` (`recon`, `align`) | removed; volumes are saved as `tj.save` saves them (`tomojax export` writes other layouts), and JAX's own `jax.transfer_guard` |
| `ingest --du --dv` | `import --pixel-size SIZE [SIZE_V]` |
| `ingest --sample-name` | `import --name` |
| `ingest --det-center-u/-v`, `--grid`, `--voxel-size` | removed; `tomojax align --mode cor` estimates the center, and `recon --grid` or `tj.reconstruct(grid=...)` sets the grid |
| `preprocess --format`, `--domain`, `--log`, `--transmission`, `--dtype`, `--clip-min` | removed: `preprocess` writes a float32 scan of line integrals, bounded below by `--epsilon` |
| `preprocess --assume-flat-field V`, `--assume-dark-field V` | `--flats V`, `--darks V` (a level for every pixel) |
| `preprocess --auto-reject`, `--outlier-z-threshold Z` | `--reject-outliers [Z]` (views that jump from their neighbors; non-finite values are set to zero and counted) |
| `preprocess --select-views-file`, `--reject-views-file` | `--select-views`, `--reject-views` with the ranges |
| `simulate --nx --ny --nz`, `--nu --nv`, `--n-views` | `--size N` (or the `grid` and `detector` keys), `--views` |
| `simulate --rotation-deg`, `--tilt-deg` | `--rotation`, `--tilt` |

**`tomojax recon`** takes `--method`, `--filter`, `--iterations`,
`--tv-weight`, `--nonnegative`, `--warm-start`, `--seed`, `--grid`, `--roi`,
`--poses`/`--no-poses`, `--preview`, `--manifest` and `--progress`. Expert
settings are fields of the method's configuration class (`FBPConfig`, also for
FDK, `CGLSConfig`, `FistaConfig`, `SPDHGConfig`); a setting the method does not
take fails, naming the ones it does.

| 0.3 | Now |
|---|---|
| `--algo` | `--method` (`fbp`, `cgls`, `fista`, `spdhg`) |
| `--iters`, `--lambda-tv`, `--spdhg-seed` | `--iterations`, `--tv-weight`, `--seed` |
| `--positivity` / `--no-positivity` | `--nonnegative` (off by default) |
| `--warm-start fbp` | `--warm-start` |
| `--apply-saved-alignment` / `--ignore-saved-alignment` | `--poses` (now the default) / `--no-poses` |
| `--mask-vol cyl` | `--roi cyl`: the `auto` crop, the volume zeroed outside the cylinder every view sees, and that cylinder as FISTA's and SPDHG's `support` |
| `--regularizer`, `--huber-delta`, `--lower-bound`, `--upper-bound`, `--theta`, `--views-per-batch`, `--gather-dtype` | `--config` keys of the same names (`views_per_batch` has no `auto`) |
| `--tv-prox-iters`, `--L` | keys `tv_prox_iterations`, `lipschitz` |
| `--spdhg-tau`, `--spdhg-sigma-data`, `--spdhg-sigma-tv` | keys `tau`, `sigma_data`, `sigma_tv` |
| `--no-checkpoint-projector` | `checkpoint_projector = false` |
| `--det-u-px`, `--det-v-px` | removed; `tomojax align --mode cor`, or shift `scan.detector.center` in Python |
| `--frame` | removed (it only labeled the file) |

The manifest records `method` (was `algorithm`), the resolved configuration
and the solver's record under `reconstruction` (was `algorithm_config`), and
an `roi` block.

**`tomojax align`** takes `--mode`, `--quality`, `--levels`, `--freeze`,
`--roi`, `--grid`, `--checkpoint`, `--poses`/`--no-poses`, `--manifest`,
`--progress` and `--dry-run`. Expert settings are `AlignConfig` fields, each
replacing that field of the configuration the mode and quality give (which
`--dry-run` prints).

| 0.3 | Now |
|---|---|
| `--mode auto` | `--mode full` |
| `--mode max` | `--mode full --quality reference` |
| `--mode cor_then_pose`, `tj.align(mode="cor_then_pose")` and other spellings | `cor-then-pose`: each mode has one spelling, the same in Python and the CLI |
| `--quality` aliases `normal`, `full`; `--align-profile` | `--quality fast` or `reference` |
| `--freeze-dofs` | `--freeze` |
| `--print-plan-json` | `--dry-run` |
| `--resume PATH`, `--checkpoint-every N` | `--checkpoint PATH`: written after every outer iteration, resumed by itself |
| `--save-params-json`, `--save-params-csv` | `save_alignment_params_json` and `save_alignment_params_csv` in `tomojax.alignment.api`, on `tj.load("aligned.nxs").poses` |
| `--loss`, `--loss-param`, `--loss-schedule` | the `loss` key: a name (`"huber"`), a table (`{ name = "huber", delta = 1.0 }`) or a level schedule (`"4:phasecorr,2:ssim,1:l2_otsu"`) |
| `--outer-iters`, `--recon-iters`, `--recon-algo`, `--lambda-tv`, `--tv-prox-iters`, `--recon-positivity`, `--spdhg-seed`, `--recon-L`, `--early-stop-rel` | keys `outer_iterations`, `iterations`, `reconstruction`, `tv_weight`, `tv_prox_iterations`, `nonnegative`, `seed`, `lipschitz`, `early_stop_rel_impr` |
| The other expert flags (`--regularizer`, `--views-per-batch`, `--gather-dtype`, `--opt-method`, `--gn-damping`, `--lbfgs-*`, `--lr-rot`, `--w-rot`, `--optimize-dofs`, `--schedule`, `--bounds`, `--gauge-policy`, `--pose-model`, `--seed-translations`, `--early-stop`, `--mask-vol`, `--log-summary`, ...) | `--config` keys of the same names |
| `--gauge-fix` | removed |

The aligned file holds six-column, detector-frame poses. The manifest gives
the run's inputs and settings with the alignment's record (losses, gauge,
calibrated setup geometry) under `alignment`.

**Changed behavior and defaults**

- `tj.load` corrects a file of raw detector frames (an NXtomo `image_key`
  marking flats or darks) to line integrals, as `load_frames(path).corrected()`;
  it used to return the flats and darks as projections, in counts. A file of
  integer counts without flats, or a TIFF stack, raises and points to
  `tj.load_frames`. A Nikon scan's line integrals are `-log(I / WhiteLevel)`
  as before, with `I` no longer clipped to 1 first.
- `tomojax recon` applies the poses saved in its input unless `--no-poses`
  (0.3 ignored them unless `--apply-saved-alignment`).
- `tomojax align` corrects on top of the poses saved in its input, as
  `tj.align(tj.load(path))` does; 0.3 started from the nominal geometry and
  replaced them. `--no-poses` starts from the nominal geometry. A posed input
  takes only `--mode pose`.
- `tomojax align --mode pose` (and `cor-then-pose`) runs the coupled
  volume-and-pose solver: Joseph projection, least squares without TV, fp32
  gathers, up to 30 early-stopped outer iterations, detector-frame
  translations, a global shift search first, and coarse-to-fine levels that
  keep at least 32 voxels on the grid's shortest axis (4, 2, 1 from 128).
  `gn_coupling = "fixed_volume"` gives the alternating scheme. Every mode uses
  Joseph projection.
- Pose translations are in the detector frame by default
  (`pose_translation_frame = "object"` restores the 0.3 tables): object-frame
  translations cannot shift the image sideways where the sample's x axis lies
  along the beam.
- Alignment returns the estimate with the least per-view motion, so its poses
  and volume can differ from 0.3's by a rigid motion.
- `spdhg` runs 400 iterations in `tomojax recon` too (was 50), each one block
  of views, and does not clip at zero unless `nonnegative`
  (`SPDHGConfig.nonnegative` defaults to False, was True).
- `gather_dtype` is `fp32` on every device (0.3's `tomojax recon` used `bf16`
  on GPUs).
- CGLS, FISTA and SPDHG project with `projector_model="auto"`: Joseph plane
  sampling, with Pallas kernels on CUDA (CGLS used the ray model).
  `projector_model="ray"` restores it; explicit detector grids and exact
  integration keep the ray model.
- `FistaConfig.views_per_batch` defaults to None: 64 views with batched
  operators, one on the ray-model path (was 1). `power_iterations` is 3 (was
  5), started from the backprojected data. FISTA's loss history and early
  stopping follow the extrapolated point.
- `AlignConfig.views_per_batch` defaults to 0, which sizes batches from free
  GPU memory (was 1).
- `warm_start` is a bool and starts `cgls`, `fista` and `spdhg`.
- `FBPHostConfig.slices_per_batch` defaults to None, sized to free device
  memory (was 16).
- FBP weights every circular parallel-beam scan exactly, and backprojects
  voxel by voxel in every geometry (see Fixed). Tilted, partial-turn,
  irregular, laminography and anisotropic FBP volumes change; an explicit
  `FBPConfig.scale` keeps the old uniform weighting.
- Compiled JAX programs are cached on disk (`TOMOJAX_JAX_CACHE=off` disables
  it, `TOMOJAX_JAX_CACHE_DIR` moves it; an existing JAX cache setting wins).
  The command line sets `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` unless it is set.

**Checkpoints.** Alignment checkpoints are schema 4. Checkpoints from 0.3 do
not resume ("schema version 1 predates this version of TomoJAX"); restart the
alignment. A run is identified by its mode, `AlignConfig`, levels, grid,
detector and a fingerprint of its projections and geometry; a checkpoint of
other settings is refused, naming the difference. `CheckpointError` is a
`ValueError`.

**Saved files.** Files from 0.3 still load. `.nxs` files keep
`rotation_angle`, `.npz` files their `thetas_deg` key, and detector metadata
its `det_center` key. Five-column pose tables load with `dy = 0`. Poses saved
without a translation frame (0.3's) are read as object-frame poses, and
`Scan.poses` reports them in the detector frame.

### New

- **Workflow API.** `tj.Scan` holds projections and the geometry that made
  them. `tj.load` reads TomoJAX datasets and Nikon `.xtekct` scans, with their
  saved poses unless `poses=False`. `tj.reconstruct(scan, method)` runs `fbp`
  (FDK for cone beams, in host slabs when the volume is too large for the
  device), `cgls`, `fista` or `spdhg`; `config=` takes the method's
  configuration class (another method's class raises `ValueError`), keywords
  replace its fields, and `result.info` holds the resolved config and the
  solver's record. `tj.align(scan, mode=...)` returns an `Alignment` of
  `(volume, scan, poses, info)` whose `scan` carries the corrections.
  `tj.save` writes scans, reconstructions and alignments, and
  `tj.load_reconstruction` reads a reconstruction with its `info`.
  `tj.project` and `tj.backproject` work on every geometry. `import tomojax`
  does not import JAX.
- **Geometry from data consistency.** `tomojax.alignment.api.orbit_heights`
  places each orbit of a multi-orbit cone-beam scan relative to the first
  without reconstructing: any plane through two views' sources must have the
  same plane-integral derivative in both views' data (Grangeat), so a wrong
  height makes them disagree. On the FIPS walnut, from its uncorrected
  geometry, it finds +0.37 and +0.74 mm in 23 s (pose alignment: +0.38 and
  +0.76 in about 250 s; held-out views favor about +0.39 and +0.76). It is
  good to about half a pixel at the axis. `tomojax.geometry.api.view_frames`
  gives each view's source and detector frame.
- **Corrections.** `tj.load_frames(path)` reads detector frames as `tj.Frames`:
  the sample frames of an NXtomo file (read from the file only as they are
  corrected), its flats and darks by `image_key`, a Nikon scan with its white
  level, or a TIFF stack with `angles=` (and `flats=`/`darks=` as arrays or
  TIFFs). `Frames.corrected(*steps)` makes the scan of line integrals
  `-log((I - D) / (F - D))` on the device, a batch of views at a time, each
  view's flat interpolated between the flat sets taken around it; steps from
  `tomojax.corrections` run on counts, transmission or line integrals:
  `Stripes(width)` removes rings (sorting-based, on the GPU a detector row at
  a time), `RejectViews(z)` drops views whose median is an outlier (and their
  geometry), `Zingers` replaces bright specks with their neighbors'
  median, `Paganin` retrieves single-material phase from propagation-based
  phase contrast, and `BeamHardening` linearizes with a polynomial.
  `Scan.corrected` runs line-integral steps on a scan; `selected` and
  `cropped` (on `Scan` and `Frames`) keep some views or a detector block with
  their geometry (each view's flat still interpolated at its place in the
  scan; a lazily read file reads only the block). `load_frames` finds frames,
  `image_key` and angles (radians converted) in other HDF5 layouts or at
  `data_path=`..., takes NXtomo pixel sizes, and a whole `geometry=`. APS
  Data Exchange files (`exchange/data` with `data_white`, `data_dark` and
  `theta`; TomoPy's and tomocupy's layout) load and correct as they are. `Scan.corrections` records
  what was done, and is saved with the scan.
- **Cone-beam CT.** `tomojax.geometry.ConeGeometry` with a `ConeBeam` source
  and a flat detector (offsets, roll, pitch and yaw; turntable, tilted or any
  rotation axis; per-view poses). Rays are sampled on voxel planes (Joseph)
  with an exact matched transpose, in JAX (differentiable in the volume and
  the poses) and as CUDA kernels. CGLS, FISTA and SPDHG reconstruct cone
  scans. `tomojax.recon.fdk` (and `fbp` on cone data) reconstructs full turns,
  Parker-weighted short scans and offset detectors (Wang's weights: a
  detector covering 5.5 columns on one side of the axis reconstructs a 32³
  phantom with error 0.071, against 0.075 for a centered detector twice as
  wide). `fdk_host` reconstructs scans larger than device memory in z-slabs,
  from and into memmaps. Cone datasets without a grid get one voxel per
  detector pixel at the rotation axis. `tomojax simulate --geometry cone` and
  `tomojax import --geometry cone --source-to-axis ... --source-to-detector ...`
  make cone datasets.
- **Lab CT import.** `tomojax import scan.xtekct -o scan.nxs`, `tj.load` and
  `tomojax.io.load_nikon_xtekct` read Nikon (X-Tek) scans: distances, detector
  pixels and offsets, volume, white level and angles (from `_ctdata.txt` when
  present), converted to absorption. A [lab cone-beam CT guide](docs/lab-ct.md)
  covers import, calibration, FDK, iterative reconstruction and motion
  correction.
- **Cone axis calibration.** `ConeBeam.axis_offset` places the rotation axis
  laterally, and `tomojax.recon.calibrate_cone_axis` estimates it and the
  detector roll from the sharpness of thin FDK slabs at three heights.
  `tomojax align --mode cor` runs it on cone data, and `cor-then-pose` and
  `full` run it before their pose stages. On 128³ and 256³ blob scans it
  recovers offsets of up to 11 voxels to 0.08 voxels and rolls of up to 1.2°
  to 0.04°, in about 4 s at 256³.
- **Multi-orbit scans.** `tomojax.geometry.ConeSegments` holds scans whose
  source and detector arrangement changes partway (several orbits, stacked
  sections of a tall sample): one arrangement per run of views, reconstructed
  together by CGLS, FISTA and SPDHG and saved like any scan. `tj.Scan.combine`
  joins scans. Segments with detectors of different pixel pitch are refused.
  `tomojax.geometry.ScanGeometry` names what every scan geometry provides.
- **ASTRA Toolbox conversion.** `tj.Scan.from_astra(data, proj_geom,
  vol_geom)` reads `cone` and `cone_vec` geometries as a fitted circular orbit
  plus per-view pose corrections, splitting into segments where the
  arrangement changes; `scan.to_astra()` goes back. Converted scans project
  like ASTRA to 0.03% on tilted, offset and jittered vector geometries.
- **Aligning posed and multi-orbit scans.** `tj.align` corrects scans that
  already carry poses (ASTRA imports, earlier alignments) on top of them, and
  aligns `ConeSegments` scans as one, bringing their orbits into register.
  From the FIPS walnut's uncorrected record it recovers the authors' orbit
  heights (orbit 2 -0.381 mm against -0.397, orbit 3 -0.755 against -0.794),
  and the reconstruction then matches the corrected one (error 0.155 against
  0.154; 0.280 uncorrected); see `bench/walnut_alignment.py`,
  `examples/align_walnut_orbits.py` and docs/lab-ct.md. `cor`,
  `cor-then-pose` and `full` refuse posed and segmented scans.
- **Six-parameter poses.** Pose tables (`pose_params`) have a sixth column,
  `dy` along the beam, which changes cone-beam magnification and stays zero
  for parallel beams. Alignment estimates it with the other five and anchors
  its mean; `--freeze dy` keeps it fixed.
- **Alignment.** Modes are `pose`, `cor`, `cor-then-pose` and `full`, planned
  by `tomojax.alignment.alignment_plan` for Python and the command line alike.
  - The coupled solver recovers five of the six free-voxel pilot cells
    (rotations to 0.0006–0.008°), where the alternating scheme left 0.1–4°.
  - Joseph plane sampling (`ray_integrator="joseph"` or `"joseph_cubic"`)
    with a matched gather transpose: on analytic 128³ scans pose alignment
    recovers parallel and laminography rotations to 0.0061° and 0.0024° (in
    41 and 45 s; see Performance), where exact integration took 588 and
    1044 s for 0.0059° and 0.0016°. Joseph coefficients accept calibrated
    (offset and rolled) detectors.
  - A global per-view shift search seeds pose alignment (`seed_translations`,
    on in `pose` mode): on 64³ scans with ±0.5° tilts and ±15 px shifts,
    rotation errors fall from 7.7° and 12.6° to 0.034° and 0.012° (parallel,
    laminography). Coarse to fine, ±3° motion is recovered in 64³
    laminography, where one level stopped at 0.037°.
  - The least-motion estimate. Rotating or shifting the object, and every
    pose the opposite way, predicts the same data; alignment now returns the
    estimate with the least per-view motion and moves the volume to match
    (volume errors 0.26 to 0.0037 on a 64³ cone scan, 0.55 to 0.019 on a
    half-turn parallel scan with a detector offset). `info["gauge"]` records
    the motion removed; `tomojax.alignment.api.least_motion_estimate` moves
    any volume and pose table, a truth say, to the same estimate.
  - `cor-then-pose` on parallel data runs the pose solver and saves the
    constant part of the detector-u shifts as the detector center. With a
    +3.7 px offset and ±0.5°/±8 px motion on analytic 128³ scans, rotation
    errors fall from 0.23–0.26° to 0.005–0.006°; on the gVXR chip phantom a
    3.2 px offset is recovered as 3.18 px. The mode used to search for the
    offset before correcting any motion, which biased it.
  - `cor` mode on parallel and laminography data starts from the detector-u
    offset whose FBP reprojects most consistently, which needs no opposite
    views. With a +3.7 px offset on analytic 128³ scans it recovers 3.693 and
    3.677 px in 41 and 84 s, where it previously reached 3.50 and 3.59 px in
    about 380 s.
  - `tj.align(scan, grid=...)` aligns on another grid than the scan's.
    `tj.align(scan, checkpoint=path)` saves progress after each outer
    iteration and resumes a checkpoint of the same alignment (a finished one
    returns at once); a checkpoint of another alignment raises `ValueError`
    naming what differs, and is left untouched.
  - `result.info` holds the resolved `config` and, for pose alignment of
    parallel and laminography scans, `implied_detector_u_px`, the
    detector-center offset the translations hold, which `tomojax align` logs
    (`tomojax.alignment.api.implied_detector_offset` computes it).
  - `tomojax.alignment.api.coupled_pose_config(**overrides)` is the
    configuration `pose` mode runs. The README example, a 96³ laminography
    scan with ±1° and ±2 px motion, goes from 0.57 to 0.087 relative error in
    14 s, with rotations to 0.0026°.
  - An alignment whose next level cannot fit in device memory stops at the
    level before, with a warning; `info["factors"]` lists the levels that ran
    and `info["factors_skipped"]` the others. A first level that cannot fit
    raises `AlignmentMemoryError` before any work.
- **Several GPUs.** `tj.project`, `tj.backproject` and `tj.reconstruct` with
  `cgls` or `fista` take `devices=` (one device or several; `jax.devices()`
  for all), as do `CGLSConfig` and `FistaConfig`. Each device projects its
  share of the views and holds the whole volume, and their backprojections
  are summed, so the transpose stays exact; each device reads only its own
  views, and the CUDA kernels launch on the GPU holding their buffers.
  Twenty FISTA iterations on the binned walnut take 24.8 s on one H100,
  13.6 s on two and 7.4 s on four (docs/performance.md).
  - FBP and FDK (`FBPConfig.devices`, `FDKConfig.devices`) weight each view
    for the whole scan and filter and backproject each device's share in a
    thread of its own; `fdk_host` gives each device its own z slabs, so a
    volume larger than any one GPU reconstructs on several.
  - `tj.align(devices=)` shares the views in `pose` alignment's joint pose and
    volume update (one `shard_map`: each device holds its views' projections,
    pose columns and pose increments) and in cone-beam reconstruction steps.
    The devices are not a setting of the alignment, so a checkpoint made on
    some resumes on others. SPDHG stays on one device: each of its steps
    would sum a whole volume across the devices for one block of views.
- **Host streaming.** FISTA, CGLS and SPDHG read NumPy or memmap projections
  larger than 40% of free device memory one view batch at a time inside the
  compiled solve (`stream_projections` forces either way). On a 512³,
  3072-view laminography scan (3.2 GB) on an 8 GB GPU, FISTA peaks at 4.3 GB,
  CGLS at 3.2 GB and SPDHG at 4.3 GB; where both fit, streaming costs FISTA
  4%. `fbp` streams NumPy or memmap input, and `fbp_host` takes every
  geometry `fbp` does: a 1024³, 1024-view laminography FBP from and to
  memmaps (4.3 GB each) runs in 37 s on an 8 GB GPU, where 768³ previously
  ran out of memory.
- `Scan.binned(n)` averages n x n detector pixels. Iterative
  `tj.reconstruct` and `tj.align` warn when the detector samples the rotation
  axis at least twice as finely as the voxels, naming the `binned(n)` that
  makes them up to n² times cheaper. On the FIPS walnut (pixels half a voxel
  at the axis) it makes iterative reconstruction 3.7 times faster with no
  loss of accuracy.
- `tomojax preprocess` is a thin layer over `tj.load_frames` and the
  corrections: `--flats`/`--darks` (TIFFs or levels, for any input),
  `--select-views`, `--reject-views`, `--crop`, `--zingers`,
  `--remove-stripes WIDTH` (rings), `--reject-outliers`, `--beam-hardening
  C1,C2,...` and, expert, `--paganin`, `--epsilon` and the HDF5 paths. The
  scan written records each correction, and `tomojax inspect` lists them.
- `tomojax export` writes a reconstruction as 32-bit or scaled 16-bit TIFF
  z-slices, or one raw file, with a JSON sidecar of shape, voxel size and
  scaling, reading one slice at a time.
- `tomojax --version`; `tomojax simulate` needs only `-o`, and sizes a cone
  detector to see the whole volume. `Scan.source` is the dataset record a
  scan was loaded from; `LaminographyGeometry.axis_unit_lab` gives its
  rotation axis; geometries can supply a vectorized `stack_poses`.

### Fixed

- CUDA cone backprojection no longer drops rays when a close source or yawed
  detector makes a tile footprint cross infinity. Both transpose paths keep
  conservative pixel bounds at a projection pole, preserving matched CGLS
  reconstruction on these geometries. Footprint bounds are clamped before
  integer conversion, so narrow detector windows cannot overflow them.
- Separable CUDA cone backprojection now enumerates detector rows in either
  sampling direction. Wide, yawed detectors can produce reversed row steps at
  source-side plane intersections; these no longer lose transpose contributions.

- `tj.align(mode="cor")` (and `tomojax align --mode cor`) found a wrong axis
  for a parallel scan of a sample larger than the field of view: on an APS
  2-BM scan (720 views of 22 x 1536) it seeded −88.5 pixels for a true −15.1
  and spent about 30 minutes refining from there. A parallel scan over a half
  turn is now seeded by Vo, Atwood and Drakopoulos's (2014) sinogram method
  (−15.25 here, in 1.6 s), refined on a slab of its central rows with the
  batched operators, scored without linearizing, and stopped when a round
  gains little: 61 s to −15.11. Other geometries keep the reprojection
  search. The validation residuals batch as many views as fit the device
  when `views_per_batch` is 0, instead of one.
- `tomojax align --mode pose` (and `align_multires` with pose-only schedules)
  optimized the poses against an all-zero volume and returned the nominal
  geometry. Pose stages alternate with reconstruction again, and a given
  `lipschitz` is honored at full resolution and on resume.
- The coupled solver shifted poses alone to fix the translation gauge, which
  capped its accuracy at about 0.08°. `gn_coupling="joint"` now applies to
  every pose-only stage of a named schedule.
- Each view's 5 x 5 pose block is solved in scaled variables, with Marquardt
  damping only where its FP32 Cholesky factor fails. Unscaled factorizations
  of weakly determined blocks returned NaN and rejected whole Gauss-Newton
  steps.
- The translation seed search never ran at the first coarse-to-fine level.
- `tomojax recon --algo spdhg` always clipped the volume at zero, whatever
  `--no-positivity` said.
- `--warm-start fbp` did not start FISTA.
- FBP weighted tilted (laminography) axes, partial or full turns and
  irregular angles as a uniform untilted half turn. It now fits the axis, arc
  and angular spacing from the poses and filters each view to match: tilted
  reconstructions match the measured-frequency truth to 5% (14% and 42%
  before, for full and half turns). Uniform untilted half turns are
  unchanged.
- Laminography and anisotropic FBP backprojected with the ray-model adjoint,
  which blurred the result (5% error on a smooth parallel phantom, 0.1% now).
  FBP now backprojects voxel by voxel with bilinear interpolation in every
  geometry, with the Pallas kernel on CUDA; explicit `det_grid` inputs keep
  the ray model.

### Performance

- **Cone beam on CUDA.** One forward kernel serves every view and is 1.3 to
  3.7 times faster than this release's first cone kernels; the transpose
  keeps full occupancy at 40 registers (20% faster). On the FIPS walnut's
  three orbits (every 4th view, 20 iterations), non-negative least squares
  takes 86 s binned 2 x 2 (ASTRA 91 s) and 304 s unbinned (ASTRA 217 s).
- **FDK** filters rows up to 2048 pixels with one matrix product and samples
  the filtered images through the texture unit from half floats, with
  interpolation weights rounded to 1/256 as in ASTRA's FDK. On the FIPS walnut
  (1200 views, 501³) it takes 1.7–1.9 s against ASTRA's 2.13 s and agrees
  with ASTRA's volume to 0.05%; a synthetic 256³ case takes 0.048 s (ASTRA
  0.29 s), and a 1024³ host FDK 8.0 s. FDK compiles a third as many programs
  on its first call and reads the next batch of views while the current one
  runs.
- **FISTA and SPDHG** run on the batched operators CGLS uses: 50 FISTA
  iterations on a 64³ scan fall from 20 s to 0.15–0.19 s, and 40 SPDHG
  iterations from 1.3 s to 0.05–0.07 s, with equal or lower error. FISTA also
  runs one projection fewer per iteration (a quarter faster), reuses its
  first backprojection as its first gradient, and skips the TV step when the
  TV weight is zero. On the 128³ TV comparison (`bench/compare_tv.py`) FISTA
  reaches 0.076 relative error in 1.13 s; TIGRE's FISTA reaches 0.101 in
  9.7 s and ASD-POCS 0.146 in 5.7 s.
- **CUDA C Joseph transpose**, compiled at run time with CuPy (now in the
  `cuda12` extra), for volumes of 2^24 voxels and more (it costs about 0.3 s
  per process to start): laminography backprojection is 1.6x and parallel
  1.3x faster at 256³, structured 256³
  laminography CGLS takes 1023 ms instead of 1372 ms warm, and a 512³
  FISTA-TV solve 48.7 s instead of 63.1 s. `TOMOJAX_CUDA_KERNELS` forces the
  CUDA kernels on (1) or off (0).
- The Joseph forward kernel skips the planes a ray does not cross (8–13%
  faster at 256³, bitwise unchanged), and its 8 x 16 ray tiles make
  laminography projection 18% faster. Joseph kernels are traced once per
  configuration, cutting a CGLS solve's tracing time by about a third.
- **Alignment.** The coupled solver caches pose Jacobian columns whenever
  five sinograms fit in a quarter of free device memory: full-resolution
  `tomojax align --mode pose` on a 256³, 361-view laminography scan takes
  188 s, with rotations to 0.0030°. Reconstruction batches sized from free
  memory make warm alignment of the free-voxel cells 1.9–2.3x faster and cold
  1.4–2x. Alignment's reconstruction step uses the matched Joseph transpose
  and the CUDA kernels with dynamic poses: pose alignment of analytic 128³
  scans takes 41 s (parallel) and 45 s (laminography).
- A saved detector roll of zero no longer sends `tomojax recon` down the
  ray-model path one view at a time: 100 FISTA iterations on the 720-view
  chip phantom take 29 s, where one took more than 400 s.
- **Start-up.** Importing `tomojax.geometry` and `tomojax.recon` loads JAX
  and SciPy only when needed (a Fourier reconstruction imports in about 50 ms
  instead of 450 ms). CGLS checks its inputs inside the solve: a cold 64³
  laminography call takes 675 ms instead of about 930 ms, or 385 ms with a
  warm cache.
- **Device memory.** On a 512³, 768-view laminography scan on an 8 GB GPU,
  CGLS (previously out of memory) peaks at 5.6 GB, FISTA-TV falls from 7.2 to
  4.6 GB and SPDHG-TV (previously out of memory) peaks at 4.9 GB. The Joseph
  and cone kernels read and write the `(view, row, column)` layout, so no
  transposed copies of the projections are made; the transposes accumulate view batches
  in place; FISTA's TV step keeps three volumes instead of five; and CGLS,
  `project_joseph` and parallel `fbp_host` no longer copy NumPy inputs to the
  device twice. `tj.project` and `tj.backproject` run compiled (peak 3.1 GB,
  was 5.6, on the unbinned walnut). Alignment's joint update works through
  view batches (7.2 to 5.8 GiB at the walnut's finest level), and the shift
  search correlates 32 views at a time.

### Development

- Design rules for contributors, held by `tests/test_architecture.py`: the
  public API is recorded in `tests/guardrails/api_surface.txt` so every
  change shows in review, CLI options must map to Python keywords, and
  ratchets in `tests/guardrails/ratchets.json` (configuration fields,
  exported names, CLI flags, long files and functions, lint suppressions,
  complex functions, type errors, positional options, first-device probes,
  jaxlib and test private imports) may fall but not rise.
- Ruff rejects positional boolean parameters, private member access across
  objects, `print` in the library, shadowed builtins and commented-out code.
- The CPU tests run on four CPU devices, so CI exercises the multi-GPU split.
  `just test-cuda` runs every test with the GPU visible. The
  checkpoint-resume test runs on the CPU, whose arithmetic is reproducible.
- About 1,350 lines of unused code are deleted.
- Benchmarks: `bench/walnut.py` (starting JAX's and ASTRA's GPU runtimes
  before timing either), `bench/walnut_alignment.py`, `bench/compare_tv.py`,
  and a gVXR chip-package laminography phantom in `bench/phantoms` with an
  exact mesh voxelizer for the truth.

## 0.3.0 — 2026-10-04

This release adds matched Joseph/CGLS reconstruction, exact trilinear ray
integration, opt-in coupled alignment, and revised installation and data guides.
It remains an early research release: the frozen reconstruction comparison has
accepted pairs in 26/27 cells, and the opt-in free-voxel alignment pilot passes
5/6 cells. The stretch performance and recovery targets are not met. See
[measurement scope](docs/measurements.md) and [known limitations](docs/known-limitations.md).

- Fix NaN derivatives through Huber-TV updates in flat image regions and through
  the Huber conjugate proximal map at zero duals. Preserve the ordinary update
  values; verify regularized unrolled and implicit reconstruction derivatives
  against dense systems across parallel, anisotropic, and tilted geometry.

- Store bulk benchmark evidence as lossless gzip archives with verified original
  and archive hashes. Keep summaries readable and exclude regenerated raw logs
  from the source change list; preserve every recorded measurement and failure.

- Rewrite the README and task guides with explicit installation, physical units,
  input domains, supported scope, and failure-inclusive measurement links. Add
  a reproducible public-API reconstruction figure and image provenance catalog.
- Fix the Python example's removed projector import and use a matched public
  Joseph/CGLS workflow. Run it in CI. Extend the fresh installed-wheel check
  through reconstruction and labeled slice export using shared smoke steps.
- Share angle-sidecar parsing between TIFF ingestion and preprocessing. Reject
  empty/nonfinite vectors, non-vector NPY arrays, and malformed rows after
  numeric data begins; preserve acquisition order and leading CSV headers.
- Correct TIFF ingestion's `--det-center-u/v` conversion from detector pixels
  to physical length. Previously non-unit detector pitch produced wrong stored
  offsets. Re-ingest affected stacks from the original data and requested pixel
  offsets; existing files are not silently rewritten.
- Make developer recipes preserve the selected environment with `--no-sync`.
  Replace the blanket surface-test marker with explicit API/CLI/IO/checkpoint
  selections; keep numerical tests and aggregate coverage in the full gate. Add an optional plotting dependency group.

- Add opt-in exact line integration of the zero-extended trilinear voxel basis
  to alignment and iterative reconstruction. Carry `ray_integrator="exact"`
  through reconstruction, pose scoring, setup validation and translation seeds;
  reject resuming under a different operator. CUDA provides a matched volume
  adjoint, while alignment pose scoring retains the differentiable JAX reference.

- Add opt-in coupled volume/pose Gauss–Newton updates, with a stacked solve
  or exact elimination of the small pose blocks. Preserve the fixed-volume
  default. The frozen free-voxel pilot passes five of six cells; noisy
  anisotropic recovery still misses the rotation gate.
- Reuse compiled joint objectives across scans with matching shapes and solver
  options, while passing each scan's measurements, geometry arrays and weights
  as inputs. The six-cell comparison shows faster warm calls, with unchanged
  cold startup, process GPU memory and recovery coverage.

- Stop inflating the reused FISTA step bound by 20% after every alignment
  outer iteration. Preserve the solver's effective bound instead of shrinking
  voxel updates exponentially, including across checkpoint resume. Convert the
  carried total bound to the public solver's data bound on fallback, so Huber-TV
  curvature is included once.
- Replace alignment's dimension-only initial step estimate with the maximum
  row sum of the nonnegative normal operator. Account for physical voxel and
  detector spacing, offsets, sampling density and tilted geometry; a change of
  length units no longer changes unregularized voxel updates.

- Keep rigid pose composition, inverse-pose translation and Gauss–Newton
  normal equations at full FP32 multiplication precision on CUDA. Reduced
  matrix-multiply defaults could bias recovered small rotations.

- Add an explicit central finite-difference Gauss–Newton Jacobian for sharp
  object recovery at trilinear interpolation boundaries, with physically scaled
  translation and rotation stencils. Preserve default autodiff and exact
  forward/volume-adjoint semantics; numerical columns cost extra projections.

- Add explicit detector-frame translations to the public alignment API,
  preserving object-frame defaults and checkpoint compatibility. Carry the
  convention through pose updates, reconstruction, multiresolution stages,
  checkpoints and parameter exports. Reject incompatible mean-shift gauge
  constraints and resuming under a different frame.
- Apply existing per-view poses when reconstructing training subsets for setup
  objectives; previously those subsets discarded the pose offsets.
- Correct the direction of phase-correlation translation seeds and convert
  detector displacements into the chosen pose frame. Preserve frozen offsets
  and discard unobservable seed directions in the legacy object-frame model.
- Correct comparison-worker startup isolation: external ASTRA/TIGRE fixture
  loading no longer imports JAX/Pallas. Retain measured warm attempts for failed
  reconstruction budgets without counting them as accepted-result timings.

- Overlap bounded host row preparation and output writes with large CUDA
  Fourier reconstructions, including asynchronous transfers through pinned
  buffers and two pending GPU slabs. Cache bounded immutable small-geometry
  arrays and reduce fractional-row interpolation allocations while preserving
  arithmetic and independent per-call working buffers. Reuse device queues
  across calls to prevent growth of cached stream-specific allocations.

- Extend the exact unit detector-row CUDA adjoint specialization to cubic
  interpolation, reusing vertical weights while preserving negative lobes and
  absolute-weight error bounds. Tilted and non-unit mappings retain the general
  gather path.

- Add opt-in `CGLSConfig.gradient_damping` for squared physical voxel differences,
  with free boundaries and a matched regularized normal-residual stopping check.
  The zero default preserves unregularized execution.

- Add `joseph_pose_normal_equations` for per-view least-squares pose updates.
  CUDA accumulates the gradient and small Gauss–Newton matrices directly and
  returns residuals for line search, without storing a full projection Jacobian.

- Add explicit Keys cubic interpolation to Joseph projection, fused loss and
  CGLS, with matched CUDA volume/pose derivatives and a gather transpose that
  retains negative weights. Linear interpolation remains the default. CGLS
  accounts for those negative weights in its componentwise roundoff estimate.

- Add `project_joseph` with bounded-memory first-order CUDA volume/pose
  derivatives and `joseph_l2_value_and_grad` with fused projection/pose-gradient
  accumulation. Preserve a JAX reference, physical coordinates, batching and
  first-order forward/reverse transformations; existing alignment defaults stay
  on the trilinear ray model.
- Remove repeated dynamic integer division from the Joseph gather transpose
  while preserving its footprint and accumulation order.

- Add opt-in `fourier_reconstruct`/`FourierConfig` for uniform parallel scans, with an independently checked NumPy reference, CuPy FFTs and a CUDA Kaiser–Bessel interpolation kernel. Support detector offsets, anisotropic and cropped grids, opposing/reordered views and bounded host-output slabs; keep the default reconstruction selection unchanged.

- Fix CGLS stopping when a bright region masked meaningful updates in a weak region. Verify convergence with recomputed residuals and report componentwise FP32 stagnation separately.
- Check CGLS residuals periodically near the FP32 noise floor, preventing occasional JAX CUDA atomic-reduction noise from evading stagnation checks until the iteration limit.

- Add opt-in Joseph plane sampling to CGLS, with a deterministic CUDA gather transpose and independent physical-ray matrix checks. The default ray model is unchanged.
- Add optional isolated gVXR material fixtures with verified units and geometry, synthetic spectral attenuation and reproducible Poisson noise.
- Add optional `cgls_multires` with explicit per-level iteration budgets, physical-coordinate-preserving initialization, and a final full-data solve.
- Preserve all physical volume faces when coarsening odd or explicitly positioned grids; keep coarse detector rays uniformly spaced without duplicated edge samples. Old multiresolution alignment checkpoints are rejected because their sampling convention can differ; restart those runs. Single-resolution checkpoint compatibility is unchanged.
- Add frozen sharp-ellipsoid and noisy-ellipsoid comparison suites with independent chord-length data and retained failed quality gates.
- Add public `cgls`/`CGLSConfig` for matched-adjoint least squares with scalar damping, JAX/CUDA backends, dynamic iteration budgets, and explicit termination diagnostics.
- Accumulate the Pallas batch adjoint into one volume instead of allocating a volume per view.
- Factor Pallas interpolation and share ray traversal across kernels; preserve masked boundary loads and the forward sample recurrence.
- Build built-in laminography pose stacks with one device transfer and preserve custom parallel-geometry pose overrides.
- Add isolated, fixed-quality reconstruction comparisons against ASTRA/TIGRE, including unsuccessful budgets, cold search costs, and sampled process GPU memory.
- Reuse compiled FISTA/SPDHG loops and shared operator-norm estimation with dynamic data and geometry inputs; transfer loss histories to the host in one operation.
- Accumulate FP32 batches of adjoint rays into one volume, reducing temporary memory while preserving mixed-precision adjoint semantics.
- Cache alignment gauge projection and compile L-BFGS evaluations/updates once per optimization call.
- Fix false rejection of finite anisotropic volumes caused by float32 finiteness-average rounding.
- Remove duplicate implicit-alignment reconstruction and propagate its measurement-data gradient through the implicit adjoint.
- Remove exact detector-size tuning overrides and preserve explicitly requested JAX reconstruction backends.
- Add full public workflow benchmarks and regressions for fresh inputs, weighted solver steps, operator norms, implicit gradients, and alignment validity.
- Correct FBP attenuation scaling and replace circular FFT filtering with a zero-padded discrete ramp. Quantitative FBP output changes; regenerate reconstructions that depend on the old normalization.
- Preserve filtered detector tails through the full volume in built-in parallel FBP, removing corner bias from premature cropping. Raw data remain zero outside the measured detector; genuinely truncated acquisitions still need an appropriate correction.
- Stream direct FBP padding, filtering and backprojection in bounded view batches, avoiding full-stack FFT temporaries. Preserve partial batches, shifted detector coordinates and the explicit Pallas helper's translated poses.
- Add `fbp_host` and `FBPHostConfig` for axial-slab parallel reconstruction from NumPy/memmap inputs into optional host output storage, bounding projection and volume device storage by slab dimensions while preserving physical coordinates and partial slabs.
- Add automatic voxel-driven CUDA/Pallas parallel FBP and `FBPConfig.backprojector` (`auto`, `jax`, `pallas`); remove the superseded tiled FBP kernel.
- Fix long-ray adjoint coordinate drift and scatter FP32 gradients directly into the accumulator.
- Synchronize FBP fallback chunks before committing progress, so asynchronous out-of-memory retries preserve every view exactly once.
- Preserve useful Pallas tiles on odd detector dimensions with masked loads/stores; reject unsafe integer-slice specializations for tiny tilts and accumulated row-spacing drift.
- Fix Pallas loop unrolling and CPU interpretation of masked/repeated-index atomic updates.
- Upgrade JAX to 0.11.2 with a `<0.12` compatibility bound and use ImageIO's maintained tifffile backend.
- Add analytic accuracy, adjoint, weighted-gradient, real-CUDA, and iterative convergence regressions, plus reproducible ASTRA/TIGRE and FBP benchmarks with retained results.
- Consolidate the public CLI/API, minimal examples, and product workflow tests.
- Remove obsolete benchmark harnesses, historical/v1-parity gates, one-off runners, oversized development logs, and diagnostic artifact builders from the shipped tree; retain them in a separate development archive. Current reproducible development benchmarks live in `bench/` outside the installed package.
- Remove `tomojax.bench` and `tomojax.verify` entirely from the shipped tree.
- Laminography geometry now aligns the rotation axis with the volume z-axis, so lamino reconstructions produce z-stacks with square x–y slices; regenerate datasets/recons if you relied on the old orientation.
- Recon CLI now crops to detector FOV by default (`--roi auto`); pass `--roi off` to keep legacy behavior.
- Normalize NX volume IO: write volumes on disk in `zyx` order with `@volume_axes_order` metadata, transpose on load, and warn (silence via `TOMOJAX_AXES_SILENCE`).
- Add CLI `--volume-axes` override for `recon`/`align` and update NX data wrangler to tag volumes.
- Fix CUDA “invalid image” faults on Turing GPUs by replacing the projector’s small GEMM with element-wise transforms, ensuring SPDHG/FWD projections compile cleanly on RTX 6000/8000 while keeping mixed-precision gather heuristics.

## 0.2.0 — v2 at repo root
- Promote the v2 implementation to the primary package at `tomojax`.
- Move v2 code under `src/tomojax`, tests under `tests`, docs under `docs`.
- Add root `pyproject.toml` (src/ layout) and update `pixi.toml` tasks.
- Remove legacy root examples and experimental folders.
