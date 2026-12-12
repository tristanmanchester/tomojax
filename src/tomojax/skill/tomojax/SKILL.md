---
name: tomojax
description: Reconstructs, aligns and checks X-ray tomography with TomoJAX (parallel-beam, laminography and lab cone-beam CT) through its MCP server or Python API. Use when the user wants to load or correct a scan, find the rotation center, align per-view motion, reconstruct a volume, compare or tune reconstruction settings without ground truth, point at or segment a feature in a slice, or report a TomoJAX bug.
license: GPL-3.0-only
compatibility: Python 3.12 or newer with the tomojax package; a CUDA 12 GPU is optional but much faster; the MCP tools need the native worker from tomojax-studio and a client running `tomojax mcp`.
---

# TomoJAX

TomoJAX turns X-ray projections into volumes: parallel-beam synchrotron scans, laminography and lab cone-beam CT. It loads the common facility and vendor formats, corrects raw frames, fits the rotation center, setup angles and per-view motion, and reconstructs with analytical or iterative methods. Volumes are `(z, y, x)` and projections `(view, v, u)`; voxel and detector spacings share one length unit and angles are in degrees.

## MCP server or your own Python

Use the **TomoJAX MCP server** (tools such as `open`, `reconstruct`, `view`, `python`) for anything that touches TomoJAX data:

- operations on scans and volumes, which stay resident in the server's worker between calls (keeping solver execution on the GPU when one is available, while registered array handles stage on the host);
- rendering slices with TomoJAX's display conventions (`view`), including marks and feature outlines;
- long jobs, which run as MCP tasks with progress and cancellation.

For compound work on that data (a sweep of settings, a loop over slices, a custom measure) use the server's `python` tool: one call runs your code in the worker beside the data and returns a small result. Its namespace has `tj`, `np`, `handles`, `register`, `register_feature`, `view` and `show`; [references/python.md](references/python.md) has the details and worked examples.

Use **your own Python** for everything general: plotting your own figures, statistics on numbers the tools returned, file management, writing reports. Do not copy large arrays out of the server to do what a `python` call can do in place.

Without the MCP server, the same operations are plain Python calls on `import tomojax as tj`.

## The five verbs

| Verb | MCP tool | Python |
| --- | --- | --- |
| Load | `inspect`, then `open` | `tj.inspect(path)`, `tj.load(path)` or `tj.load_frames(path)` |
| Correct | `correct` | `frames.corrected(...)` (corrects on demand; `scan.held().projections` for a full array) |
| Align | `align` | `tj.align(scan, fit=...)` |
| Reconstruct | `reconstruct` (with optional `slices` and NeXus `path`) | `tj.reconstruct(scan, method, slices=..., ...)` |
| Save | `save` (optional `slices` for a scan), `export` | `tj.save(path, result)`, `tj.export(...)` |

Key choices:

- **Method.** `auto` picks the Fourier-slice inverse for well-sampled axial half-turn and full-turn scans that are unposed or carry axial rotations about `z` alone, CGLS for multi-orbit segmented cone geometry and for cone arcs shorter than 180° plus the fan angle (from the effective source orbit), and FBP/FDK otherwise (including single-orbit `ConeSegments` with per-view detector offsets and adequate sampling). Its choice and limitations are in the result's `info["automatic"]` (`method`, `reason`, `status`, `reasons`, `center_status`); read it before trusting the result, since automatic selection checks neither geometry nor artifacts. For region-of-interest scans where the object extends past the detector, all seven methods model the exterior by default (`exterior="cylinder"`): `fourier`, `fbp`, and cone-beam FDK continue each detector row with a cylinder model, while `cgls`, `sirt`, `fista`, and `spdhg` subtract a coarse exterior estimate before solving and `mlem` adds its nonnegative estimate to predicted counts (skipped when detector edges are zero). Pass `config={"exterior": "zero"}` with an explicit `method` to fit the measured data directly. With `iterations` omitted, unpenalized `cgls` (with at least two views, `tolerance=None`, and zero `absolute_tolerance`) solves the even and odd views apart, stops each half where it best predicts views held out from the other half (capped at 50 updates per half) and averages the halves, full-data `sirt` stops at an estimated projection discrepancy capped at 50 sweeps (with momentum unless `acceleration=False` or `relaxation` is set above 1), while `fista` calibrates TV weight and stops at its proximal-gradient noise estimate up to 200 updates; read `info["termination"]`, `early_stop`, and `effective_iterations` to check whether the cap ended the run. For noisy or few-view data, `fista` with `nonnegative=True` usually gives a cleaner volume, and `warm_start` starts it from FBP. [references/solvers.md](references/solvers.md) covers the solvers and stopping rules.
- **Center.** TomoJAX never estimates the center during reconstruction: it comes from the file or from `align`. Fit it with `align` and `fit="center"` (no other options needed): on an unposed, unrolled, well-sampled axial parallel scan this measures the axis directly across the full detector width without reconstructing a volume (`image` is `None`), including on half turns where the specimen extends beyond the detector and full turns (recording `agreement` in `diagnostics` and warning below 0.5, as when a laminography scan is opened as parallel); other geometries use the joint fit. For a center-only fit with a grid, region or solver options, specify `method="joint"`. Use `method="direct"` to require direct measurement. Use `method="opposite-views"` only for a pair-only check, or check by eye with a `center_sweep` preview, whose offsets are signed horizontal detector pixels. The fitted center is in the detector's length unit, matching `Detector.center`. See [references/find-the-center.md](references/find-the-center.md).
- **Rings and flat fields.** Use `Rings()` in Python (or `{"type": "Rings"}` in `correct`) with no width parameter to remove fine and wide detector rings. It handles stationary column errors on half and full turns; angle-varying swirls are not rings and are not removed. Bracketing multi-frame flat sets default to `flat_weights: "views"`, weighting local texture from a sample of the views while interpolating common row gain by position (single-frame sets interpolate by position). When views move the flat by more than 1% over more than 1% of the detector, `correct` returns a warning in `notes` (and in the text summary) explaining that a shadow in both flat sets with no open-beam views leaves the incident intensity uncertain. Inspect `flat_moved_by_views` and `flat_structure_unmatched` in the `flat_dark` record from `structuredContent.corrections` on MCP handle replies (or `scan.corrections` in Python). Shadows in both flat sets leave a broad error beyond what `Rings()` removes, and smooth beam-level changes cannot be separated from object attenuation; borrow clean flats from a matching scan by passing its path as `flats` on `open` or `tj.load_frames`, or pass `flat_weights: "position"` to blend by position alone.
- **Half-acquisition.** On an axial parallel full turn with an offset detector, keep all views and fit `center`. Inspect the aligned scan for `field_of_view_px` and `overlap_px` (or `central_gap_px` if the axis lies outside the detector). A detector-derived grid expands to the far edge, including after saving and reopening a corrected scan; a grid stated by the file or caller keeps its extent unless you pass `grid` explicitly. Ring correction uses the fitted axis. For multi-gigabyte outputs, fit `center` on a cropped row band, then open the full raw frames with `geometry: {"detector_center": [U, V]}` (or a full-height `Detector` in Python) and stream with `reconstruct`.
- **Alignment fits.** `fit` takes `center`, `tilt`, `roll`, `translations` (per-view shifts) and `rotations` (per-view wobble). Fit the center first on a new instrument. On densely sampled scans, the joint fit builds its working image from a subset of views spaced so projected motion stays within about one working detector pixel, measures neighbor shifts directly, accounts for objects crossing the beam, and updates every individual view's pose (`image_view_count` and `measured_poses` in `info`). Every joint fit checks for objects crossing the field of view and returns `disturbed_views` (`score`, `ranges`, `angles`, `message`). Inspect any flagged projections before excluding confirmed half-open ranges via `config: {"exclude_views": [[start, stop], ...]}` (excluded views stay in `result.scan` with interpolated pose increments, and `fit_views` lists the retained indices). `AlignConfig` also accepts `detector_columns` (`"fixed"`, `"transient"`, or `"both"`) for column errors and `image_tv_weight="coverage"` for coverage-weighted TV on the working volume.
- **Before a large job**, call `reconstruct` or `align` with `dry_run=true` to see the method, grid and memory placement. Use `slices` on `reconstruct` to reconstruct a band or stride of axial planes, or pass a NeXus `path` to write the volume directly to disk (the fastest route for large FBP, FDK, and Fourier volumes, especially on cluster filesystems such as GPFS). A job that may be killed or canceled takes `checkpoint`, a directory it resumes from when called again with the same arguments; see [references/large-scans.md](references/large-scans.md).
- **What the file and the solver tell you.** `inspect` reports under `loading` what a file does not record (pixel size, rotation center, rotation axis), whether a stopped scan was cut short, full-turn parallel orbit dimensions (`full_turn`, `axis_to_edge_px`, `field_of_view_px`, `overlap_px`, and `central_gap_px`), and CWI FleX-ray metadata (`geometry_files`, `repeated_endpoints`, and `grid_source`, alongside flat and dark frame counts in `flats_darks`), and shows recorded pixel sizes even without a whole detector; raw HDF5 frames outside `data/projections`, `projections`, and `instrument/detector/data` (including links to the same dataset) report `geometry: "not_recorded"` even when angles or pixel sizes are present and need `geometry` declared on `open` (or `geometry="parallel"` / `tj.DeclaredGeometry(...)` in `tj.load` and `tj.load_frames`) before aligning or reconstructing. `export` refuses unrecognized file endings with the list of valid endings (use a path with no suffix or ending in `/` for a TIFF slice directory). Every `reconstruct` result reports `truncation` (`outside_fraction` and `interior_shift`, plus `outside_grid`, `data_model`, and `background_treatment` for iterative methods, `"N% of attenuation beyond the detector"` in the summary text from 1% up, and the iterative background treatment when applied), saves that whole-scan record and iterative stopping diagnostics in `volume.reconstruction_info`. Scan-carrying MCP replies include `corrections` in `structuredContent`, and `save` returns the saved dataset path in `paths`. Iterative results report `termination` and `effective_iterations` (plus `slab_stopping` on independent axial SIRT slabs and banded automatic axial FISTA), and FISTA its automatic `resolved_tv_weight`; quote them when you report a result.

## Check a result without ground truth

A low residual is not a good reconstruction. Look at slices: `view` with no axis shows three central planes, and an off-center slice and a profile across a sharp edge show blur, double edges, rings and streaks. Then:

- compare settings with `evaluate`, which scores candidates on held-out projections, and inspect the leading candidates' slices at the same display limits;
- for a decision about a specific structure, score candidates on that structure ([references/tuning-without-truth.md](references/tuning-without-truth.md));
- with a simulation, and only then, compare against the phantom.

Simulated data has ground truth; real scans do not. Do not propose optimizing against ground truth unless the data is simulated.

## Agree a feature by pointing at it

When the user names a structure ("the bright thin shell", "that crack"), do not describe it back in words. Mark it, check the report, then ask:

1. **Mark.** `view` the slice with `marks`. Point at a pixel of the image you are looking at, `{"type": "point", "at": {"pixel": [x, y], "image": "render-…"}, "label": "shell?", "snap": "peak"}`, or give array indices, `"at": [z, y, x]`. `snap` (`peak`, `trough` or `edge`) locks the point onto the brightest or darkest sample or the steepest edge within `within` index units (default 5). For a small or thin target, zoom in with an `roi` around it first.
2. **Check.** A point or arrow on flat ground, with no peak, trough or edge within 2 samples, comes back with a `warning` and, when structure exists on that plane, `nearest`: the array indices, distance, value and percentile of the closest structure (a completely flat plane returns `warning` with no `nearest`). When `nearest` is present, mark `nearest.at` with `snap` and view again. On structure, compare the `value` and its `percentile` with the description: a "bright" structure under a mark at the 3rd percentile is the wrong structure. Never ask the user about a mark that has a warning or whose value contradicts what they described.
3. **Ask.** Show the image and ask whether that is the feature. Mark alternatives in different colors if unsure.
4. Once confirmed, make it a feature handle with the `feature` tool and outline it with `view` and `features`, on any volume on the same grid and side by side across candidates (`source` as a list).

[references/pointing-and-features.md](references/pointing-and-features.md) has the mark types and feature recipes, and [references/thin-shell.md](references/thin-shell.md) works through a thin bright shell from a mark to scores.

## Stay within the task

Work with the data, handles and files the task names, and the outputs you create. Do not read other agents' threads, sessions or working files, or files outside the task, to find hints or answers.

## Report a TomoJAX bug

If TomoJAX raises an internal error, gives a result that is clearly wrong, or documentation disagrees with behavior, follow [references/reporting-bugs.md](references/reporting-bugs.md). Never attach the user's data, file paths or images of their data without their permission.

## When to read each reference

| Reference | Read it when |
| --- | --- |
| [reconstruct-scan.md](references/reconstruct-scan.md) | Reconstructing a scan from a file or handle |
| [lab-ct-start-to-finish.md](references/lab-ct-start-to-finish.md) | Processing a lab cone-beam acquisition (Nikon, Zeiss, SkyScan, CWI FleX-ray, TIFF) |
| [find-the-center.md](references/find-the-center.md) | The center is unknown or the slices show rings or arcs |
| [check-a-reconstruction.md](references/check-a-reconstruction.md) | Judging a volume or comparing settings |
| [pointing-and-features.md](references/pointing-and-features.md) | Showing the user a location, or turning it into a region |
| [tuning-without-truth.md](references/tuning-without-truth.md) | Choosing reconstruction settings on a real scan |
| [thin-shell.md](references/thin-shell.md) | Segmenting or scoring a thin structure that touches two materials |
| [python.md](references/python.md) | Writing code for the `python` tool, custom solvers or analysis |
| [solvers.md](references/solvers.md), [geometry.md](references/geometry.md), [calibration.md](references/calibration.md) | Direct solver calls, custom geometry, acquisition metadata |
| [large-scans.md](references/large-scans.md) | The scan or volume is larger than GPU or host memory, there are several GPUs, or a cluster job needs checkpoint and resume |
| [reporting-bugs.md](references/reporting-bugs.md) | Filing an issue |

The MCP server also serves the workflow references as `tomojax://guide/{topic}` resources and prompts, `tomojax://handle/{id}` for a handle's provenance and `tomojax://describe/{operation}` for an operation's settings.
