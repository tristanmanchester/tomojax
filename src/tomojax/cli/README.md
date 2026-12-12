# tomojax.cli

`tomojax.cli` implements the `tomojax` console script.

## Conventions

- Commands that produce a file (`correct`, `reconstruct`, `align`, `export`) take
  `INPUT -o OUTPUT [options]`. `correct`, `align`, and `reconstruct` accept
  `--dry-run` without `-o`; `export --dry-run` still requires `-o` to select
  the output format.
- `inspect INPUT [--json] [--preview-dir DIR [--slice AXIS=INDEX] [--centers SPEC]]`
  reports on a dataset without `-o`. `--json` and `--progress json` are
  mutually exclusive.
- `simulate -o OUTPUT [options]` generates a synthetic scan without an input.
- `serve`, `mcp [--connection NAME]`, and `studio [PROJECT_OR_INPUT] [--build] [--demo]` launch the
  Python numerical executor, the MCP stdio server, and the native desktop workspace.
- `skill [-o SKILLS_DIR]` prints where the Agent Skill is, or copies it into
  `SKILLS_DIR/tomojax`.
- An existing output is refused unless `--force` is given, and an output may never
  collide with an input or another output of the same run (`--watch-dir`
  rewrites its named preview PNGs in place without requiring `--force`, while
  still refusing paths that collide with live inputs).
- `tomojax <command> --help` lists the command's options. Expert settings are
  not on the help page: put them in a TOML file and pass it with
  `--config FILE` (`correct`, `reconstruct`, `align` and `simulate`).
  `tomojax <command> --config-keys` prints a reusable TOML template.
  Select a method to include its solver settings, for example
  `tomojax reconstruct --method fista --config-keys > fista.toml`.
  Explicit command-line options override the file.
- Exit status is 0 on success, 1 on failure, 2 for a usage error, and 130 when
  a command is interrupted. `inspect` exits 1 if the input path is missing,
  the dataset is invalid, or a preview fails. With `--progress json`, a
  missing input produces an error record with `kind="input"`.
- `tomojax --version` prints the version.
- A usage error prints the message, a hint where the fix is known (`--force` for an
  existing output, the close match for a mistyped command, choice, option or config
  key) and the command's one-line usage. With `--progress json` it is also an
  `error` record on stdout, whose message carries no hint.

The options match the Python API's keywords: `tomojax reconstruct --method cgls
--iterations 50` is `tj.reconstruct(scan, "cgls", iterations=50)`, and
`tomojax align --fit translations roll` is
`tj.align(scan, fit=("translations", "roll"))`.

Use `tomojax reconstruct scan.nxs -o band.nxs --slices 10:30` to save axial planes 10 through 29. Indices start at zero on the grid chosen by `--region` and `--grid`. Use `--slices 5` for plane 5 alone, `--slices ::5` for every fifth plane from zero or `--slices 10:30:2` for every other plane in the band. The saved grid keeps the physical positions of the selected planes. Direct methods (`fbp`, FDK, `fourier`) read only the contributing detector rows. On an unposed, unrolled axial parallel scan matching detector rows one-to-one with `data_term = "absolute"`, default automatic `fista` calibrates TV noise on native detector neighborhoods from a fixed acquisition-wide sample and solves only the overlapping 32-plane bands containing requested slices (matching whole-volume slices, and reusing full-data gradients across rotating angle groups between full-view checks on dense scans); fixed-iteration `fista` with explicit `--tv-weight` and no objective-tolerance stopping also calibrates from a fixed acquisition-wide sample and holds only the selected band and its TV neighbors. On a full-turn laminography scan, default automatic `fista` fits a coarse background through the full depth and refines only the native-resolution bands containing requested slices, extending each band sideways by the distance a ray travels across it so fine structure just outside the output stays out of neighboring slice edges. Direct NeXus output (`-o volume.nxs`, without `--preview` or `--include-scan`) writes FBP, FDK, and Fourier volumes straight to disk without mapping the file first on Linux (faster on cluster filesystems such as GPFS), records the scan's corrections after reconstructing so a `--slices` band calibrates only its own rows, and checks the output against live inputs from its open file descriptor on macOS as on Linux.

`--fit` takes one or more of `center`, `translations`, `tilt`, `roll` and `rotations`. With no options, alignment fits per-view translations. `--fit center` measures the axis directly on unposed, unrolled axial parallel scans with a well-sampled half or full turn. It runs a joint fit elsewhere. For a center-only fit with `--grid`, `--region` or solver settings, include `--method joint`. Both `--method direct` and `--method opposite-views` imply `--fit center`. The former requires a scan eligible for direct measurement and the latter checks opposing pairs alone.

## Commands

- `inspect`: `tj.inspect`, describing a dataset and checking that it can be reconstructed;
  `--json` prints the report as JSON. Its Loading section says whether the file loads with
  no further arguments or needs the arguments under `Issues`, and reports full-turn parallel
  orbit dimensions (field diameter, overlap, or central gap when the axis is known),
  cone-vector geometry tables, omitted closing views, and grid source for CWI FleX-ray scans,
  the length unit loaded in (`"mm"` when a raw acquisition records its pixel size, or `"pixel"`
  when no pixel size is recorded), recorded pixel pitches even without a whole detector, a
  rotation center or geometry the file does not record, or the frames a stopped scan was cut
  to. Given a checkpoint
  directory, it reports the stopped run instead. `--preview-dir DIR` writes PNGs: the central
  projection when the file holds projections, and slices named
  `slice_<axis>_<index>.png`. A saved reconstruction's slices are read from the file
  (its three central planes by default); a scan's are reconstructed (its central z
  plane by default). `--slice AXIS=INDEX` chooses planes and can be repeated.
  `--centers SPEC` sweeps the detector center on a scan: it reconstructs the plane of
  the first `--slice` (or the central z plane) at each center of `START:STOP:STEP`
  or a comma list, in pixels from the detector middle, and writes one image per
  candidate and a contact sheet, `center_sweep.png`. The report lists each candidate
  with the `U` to pass to `tomojax correct --detector-center U V`.
- `correct`: import raw acquisitions or datasets, supply missing metadata (`--flats`,
  `--darks`, `--angles`, `--pixel-size`, `--detector-center`, `--geometry`, `--tilt`
  and cone parameters), and apply optional corrections (`--zingers`, `--paganin 100 0.1 25 6.5e-7`,
  `--rings`, `--reject-views`) and `--views`, `--crop` and `--binning`.
  `--data-path`, `--image-key-path`, and `--angles-path` select datasets in saved HDF5
  scans as well as raw acquisitions (rejected on fixed-layout formats). Supplying
  `--flats` or `--darks` on an unlabeled stack calibrates detector counts in any storage
  dtype. On raw frames every step runs; on a dataset of line integrals only the steps that
  act on them do, and raw-only calibration flags (`--epsilon`, `--flat-weights`) are rejected. `--flats` and `--darks` accept frame stacks, scalar levels, or
  another scan's HDF5/NeXus file (taking only its flat or dark frames). Bracketing
  multi-frame flat sets are weighted from a sample of the views by default while
  interpolating common row gain by position; when views move the flat by more than
  1% over more than 1% of the detector, `correct` prints a warning explaining when a
  shadow in both flat sets leaves the incident intensity uncertain and naming both
  remedies (`--flats` from another scan, or the expert `--flat-weights position`
  flag, also `flat_weights = "position"` in `--config`; see
  [flat fields](../corrections/README.md#flat-fields)). `--detector-center U V`
  sets the first detector's center, in the
  pixel size's unit, after everything else has loaded, and moves every segment of a
  segmented scan by the same amount. `--preview PNG` draws a band of output rows as
  sinograms before and after the steps and their difference (the expert
  `--preview-rows A:B` chooses the band). `--dry-run` writes no scan: it prints the
  steps in run order, the output shape and size, and writes the preview if asked.
- `reconstruct`: choose automatically, or reconstruct with Fourier, FBP/FDK, CGLS,
  FISTA-TV, SPDHG-TV, SIRT or MLEM with `tj.reconstruct`, with the poses saved in
  the input unless `--no-apply-poses`. Pass `--slices` to select axial planes on
  the resolved grid (`5`, `10:30`, `10:30:2` or `::5`). Its expert settings are fields of the method's
  configuration class (`tomojax.recon.FBPConfig`, `FourierConfig`, `CGLSConfig`,
  `FISTAConfig`, `SPDHGConfig`, `SIRTConfig` or `MLEMConfig`), each replacing that
  field of the class's defaults, as `tj.reconstruct(config=...)` takes them;
  `--region cyl` zeros the volume outside the cylinder every view sees. By
  default (`exterior = "cylinder"`), `fbp` (including cone-beam FDK) and
  `fourier` continue each detector row past both edges with a cylinder model
  for truncated scans, while iterative methods fit a coarse model outside the
  reconstruction grid from those continued rows, average it in-plane at the
  fitted view spacing on few-view scans, and account for its projections
  during the solve (subtracting it from the fit data for `cgls`, `sirt`, `fista`,
  and `spdhg`, or adding it to the Poisson mean for `mlem`). Pass `exterior = "zero"`
  in `--config` with an explicit `--method` to assume zero beyond the detector.
  `reconstruct` records `truncation` (`edge_ratio`, `outside_fraction`,
  `interior_shift`, `radius`, `field_of_view_radius`, plus `outside_grid`,
  `data_model`, and `background_treatment` for iterative methods) in the output
  file, and appends `, N% of attenuation beyond the detector`
  to its closing line whenever `outside_fraction` rounds to at least 1% (0.5% or
  above), followed for iterative methods with exterior modeling active by
  `, modeled exterior subtracted from fit data` (or
  `, modeled exterior added to the Poisson mean` for `mlem`). Omitting
  `--iterations` enables automatic stopping for `cgls` (each half of the views
  stops where it best predicts views held out from the other half, capped at 50
  updates), for full-data `sirt` (estimated projection discrepancy, capped at 50
  updates, with FISTA momentum unless `relaxation` is set above 1) and for `fista` (estimated
  proximal-gradient noise score, capped at 200 updates). Ordered-subset `sirt`
  and `mlem` run 50 sweeps, and `spdhg` runs ceil(600 × √B) updates for B sampled data blocks. Passing
  `--iterations N` fixes the budget (and runs plain sweeps for `sirt` unless
  `acceleration = true` is also set in `--config`). For iterative solvers,
  `reconstruct` prints a closing line stating how many updates ran, why the
  solve stopped, and any automatic TV weight; check `termination`,
  `early_stop`, and `effective_iterations` (plus `resolved_tv_weight` for
  `fista`) in `tomojax inspect recon.nxs --json` for the same fields in JSON. The output
  holds the volume, its geometry and record, and names the input projections;
  `--include-scan` keeps them too. `--checkpoint DIR` (also accepted as `checkpoint` in
  `--config`) saves solver state and finished slabs in `DIR` so a killed run resumes
  when the same command runs again (fingerprinting a raw scan from its input
  acquisition and correction recipe without fitting every detector row first), exiting `130` on `SIGTERM` or Ctrl-C after saving and
  deleting `DIR` once all outputs are written; `tomojax inspect DIR` shows what it holds
  and the command line that started it
  ([resume a run after a kill](../../../docs/large-scans.md#resume-a-run-after-a-kill)).
  `--seed`, SPDHG's view order, is an expert option not listed by `--help`.
  `--dry-run` prints the plan: the method and why,
  the grid, and the estimated memory against the memory available.
- `align`: estimate the named geometry corrections with `tj.align`, on top of the poses saved in
  the input unless `--no-apply-poses`. On an unposed, unrolled, well-sampled axial parallel scan,
  `--fit center` measures the rotation center directly across the detector width from the half-turn
  sinogram or the strip shared by opposing views of a full turn (recording `agreement` and warning
  below 0.5, as when a laminography scan is opened as parallel) without writing a working image.
  To fit an image too, use `--method joint --fit center`. This starts from the measured center. For cone data, `--fit center` fits detector-u and detector-v jointly;
  `--fit translations tilt roll` adds shared setup angles to per-view shifts, and
  `--fit translations rotations` adds per-view sample rotations. `--motion`, `--iterations`,
  `--image-iterations`, `--tolerance`, `--interpolation` and `--resolution` are `tj.align`'s
  keywords; a `--config` file sets the other `tomojax.alignment.AlignConfig` fields
  (including `exclude_views`, `detector_columns`, and `image_tv_weight = "coverage"`).
  Joint fits print the `disturbed_views` screening summary when views are flagged
  or the check cannot run.
  `--method opposite-views` runs the pair-only center check from near-opposite views without an
  image. `--grid` sets image sampling. `--checkpoint DIR` saves finished resolution levels,
  within-level solver state, and refinement poses in `DIR` so a killed fit resumes when the
  same command runs again, exiting `130` on `SIGTERM` or Ctrl-C after saving and deleting `DIR` once
  all outputs are written ([resume a run after a kill](../../../docs/large-scans.md#resume-a-run-after-a-kill)).
  `--dry-run` prints the plan: sampled views and pairs for
  direct axial center measurement, angular pairs for `opposite-views`, or each level's grid and
  budget for a joint fit, along with estimated memory.
- `export`: `tj.export`, writing one registered member (volume, scan projections or
  sinograms, or feature mask) as ImageJ TIFF (`.tif`, `.tiff`), OME-TIFF (`.ome.tif`,
  `.ome.tiff`), a TIFF slice directory (a path with no suffix or ending in `/`), raw binary
  (`.raw`), MetaImage (`.mhd`), AmiraMesh (`.am`), NeXus NXdata (`.h5`, `.hdf5`, `.nxs`), or
  OME-Zarr 0.5 (`.zarr`, `.ome.zarr`, with `tomojax[zarr]`) according to OUTPUT, refusing
  unrecognized file endings with the list of valid endings. Accepts optional `--crop`,
  `--binning`, `--axis`, `--dtype`, `--range`, `--compress`, and `--member`. Use
  `--dry-run` to inspect the files, axes, value mapping, and space estimates before
  writing. For scripts, use `--progress json`. See [export](../../../docs/export.md).
- `simulate`: `tj.simulate`, writing a synthetic scan of a phantom with the phantom as its volume.
  Use `--translation-sigma DIST` to simulate independent object shifts with standard
  deviation `DIST` voxel pitches along each detector axis.
- `serve`: run the Python JSON Lines numerical executor over stdin/stdout (managed by
  `tomojax-worker serve` or `tomojax-worker connect NAME` for Studio, MCP, and clients
  that use native pixel streaming, file transfers, or durable jobs).
  See the [worker protocol](../../../docs/protocol.md).
- `mcp`: run the Rust Model Context Protocol server over stdio (`--connection NAME` selects a
  profile from `$XDG_CONFIG_HOME/tomojax/connections.toml`, falling back to
  `~/.config/tomojax/connections.toml`, default `local`) so AI agents such as
  Claude Code or Codex can inspect, process, view, submit durable jobs, transfer files, and
  script scans on local or remote machines. Requires `tomojax-worker` from `tomojax-studio`;
  see [use TomoJAX from an AI agent](../../../docs/mcp.md).
- `skill`: print where the TomoJAX Agent Skill is in this installation and the directories
  common agents read skills from, or copy it there with `-o SKILLS_DIR` (`--force` replaces
  an existing copy). See [use TomoJAX from an AI agent](../../../docs/mcp.md).
- `studio`: launch [TomoJAX Studio](../../../studio/README.md) with the active Python
  environment. Pass an optional `PROJECT_OR_INPUT` path to open a saved project or queue an
  acquisition for import, `--build` to compile the native binary from a source checkout, or
  `--demo` to start a sample simulation workflow.

## A lab CT scan from start to finish

```bash
tomojax correct scan/scan.xtekct --darks dark.tif -o scan.nxs
tomojax inspect scan.nxs
tomojax align scan.nxs -o aligned.nxs --fit center roll
tomojax reconstruct aligned.nxs -o recon.nxs
tomojax inspect recon.nxs --preview-dir previews
tomojax export recon.nxs -o slices/
```

A file that records the pixel size but not the rotation center (external
NXtomo or Data Exchange, ESRF Bliss or EDF) loads with the center at the middle
of the detector, and `reconstruct` reports that status. A raw HDF5 file whose
selected frames are outside `data/projections`, `projections`, and
`instrument/detector/data` (including links to the same dataset) warns on load
(`geometry: not recorded` under `Loading` in `inspect`), even when the file has
angles or pixel sizes; pass `--geometry` on `tomojax correct` (for example,
`--geometry parallel`) before `align` or `reconstruct`. Fit the center first:

```bash
tomojax align scan.h5 -o aligned.nxs --fit center
tomojax reconstruct aligned.nxs -o recon.nxs
```

Nikon scans record no dark field: `--darks` takes a dark image or one level,
and `--darks 0` suits only counts that are already dark-corrected.
`align --fit center roll` estimates the cone detector's center and roll,
and `reconstruct` uses them. `previews/` then holds the three central slices, such
as `slice_z_256.png`. See the [lab cone-beam CT guide](../../../docs/lab-ct.md).

To judge the center by eye on a corrected scan instead, sweep it and look at the contact sheet:

```bash
tomojax inspect scan.nxs --preview-dir sweep --centers -20:20:2
tomojax correct scan.nxs -o centered.nxs --detector-center U V   # U from the table, V from the printed command
```

## Follow or cancel a command

The six data commands (`inspect`, `correct`, `reconstruct`, `align`, `export`, and `simulate`)
accept `--progress auto|bar|json|none`. The default, `auto`, shows
live progress when stderr is a terminal: a row per running task with its count,
time left and metrics, and a line left behind for each finished level or solver,
such as `✓ binning 2  4/12 steps  objective 4.38 → 0.0833  13.5s`. `bar` off a
terminal prints only those finished lines and warnings; `none` prints warnings only.
Press Ctrl-C to cancel at the next work boundary (batch, iteration, slab, or
alignment step). The
command exits 130 after cleanup. A second Ctrl-C interrupts immediately. When
`--checkpoint DIR` is set on `reconstruct` or `align`, Ctrl-C or `SIGTERM`
finishes the current iteration, slab, or step, saves state to `DIR`, prints a
message naming `DIR`, and exits 130; with `--progress json` the `error` record
carries `checkpoint: DIR`.

`reconstruct --watch-dir DIR` and `align --watch-dir DIR` rewrite PNGs of the
solve's central planes in DIR as the solve progresses (`slice_z.png`, `slice_y.png`,
`slice_x.png`, and `poses.png` for an alignment). Keep an image viewer open on DIR
to watch a long run converge.

```bash
tomojax reconstruct scan.nxs -o recon.nxs --method cgls --progress json > progress.jsonl
```

In JSON mode stdout contains one flushed JSON record per line. TomoJAX's log
messages and warnings are `note` records; other packages' warnings and
tracebacks go to stderr. Each task has a `started` and a `finished` record.
Use `task` and `parent` to follow nested operations. Built-in stages use the
`name` vocabulary from the progress schema (including correction passes, solver
setup, compilation, and first computation), and custom nonempty stage names are
also accepted. Display `label` (such as `binning 2` for a `level` or
`refine poses` for a `refine` task; task labels that carry filenames preserve
their case). An `advanced` record counts
completed work in the unit named by `started`. An unknown total is `null`,
and a later advance can revise the total. Times are seconds since the watch began.
The [v2 JSON schema](../../../docs/protocol/progress.schema.json) defines the records.

If a watch image or optional reconstruction PNG cannot be written, the CLI reports a warning. A completed reconstruction or alignment still exits 0. Check the terminal result’s `outputs` for the files that were written. A failure to save the primary output exits 1.

A successful command exits 0 and ends the JSON stream with a `result` record whose `outputs` list each primary written output (excluding `--watch-dir` preview PNGs) and whose `info.summary.corrections` carries the scan's ordered correction history for scan-producing commands (`correct`, `reconstruct`, `align`, and `simulate`). Operational failures emit an `error` with a
machine-readable kind and exit 1. Cancellation closes active tasks, emits a
`canceled` error and exits 130. An internal exception emits an `internal` error,
prints its traceback on stderr with where to report the bug, and exits 1.
Unexpected EOF before completion can indicate external process termination.
Argument errors exit 2. A dry run with `--progress json` ends with a `result`
record whose `info.summary` is the plan.
