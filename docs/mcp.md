# Use TomoJAX from an AI agent

`tomojax mcp` exposes the full TomoJAX workflow as a [Model Context Protocol](https://modelcontextprotocol.io) server over stdio—locally or over SSH to a GPU workstation or Slurm cluster. An agent can inspect, load, calibrate, align, reconstruct, visually inspect labeled slices, point at and segment 3D features, submit durable Slurm jobs, export volumes, run Python directly beside loaded data, and even drive a live TomoJAX Studio window. Every tool is non-interactive so an agent can take a scan from raw counts to a verified reconstruction unattended.

![Three central planes of FIPS walnut 1 as an agent receives them from the reconstruct tool, each labeled with its handle, plane index, physical extent and display limits.](images/mcp-walnut-panels.png)

What the agent sees after `reconstruct` on the FIPS walnut (three orbits, FISTA): the central planes, labeled with the result's handle, the plane, its extent and the display limits, beside a short text summary.

## Install and connect

Install TomoJAX and the matching `tomojax-studio` wheel in the Python 3.12–3.14 environment your MCP client will start. The wheel includes the native worker. For local CUDA 12 and physical X-ray spectra on Linux, start in a new directory and use [uv](installation.md#use-cuda-12).

```bash
uv venv --python 3.14
source .venv/bin/activate
uv pip install "tomojax[cuda12,spectra]" tomojax-studio
```

For a remote connection, install TomoJAX with the compute machine's CPU or CUDA dependencies there. On the laptop, `tomojax mcp --connection NAME` starts the native server for that connection. With the base package alone, `tomojax serve` runs the Python executor. If the launcher cannot find `tomojax-worker` in its environment or on `PATH`, `tomojax mcp` prints the install command for the matching Studio wheel. See [remote session setup](remote.md).

![The tomography worker acts on scans on the data host. Studio window MCP acts on controls. The project agent uses those window tools and requests approval for changes.](images/mcp-interfaces.svg)

### Claude Code

Add the server, then allow its tools so that calls run without a permission prompt:

```bash
claude mcp add tomojax -- tomojax mcp
```

```json
{
  "permissions": {
    "allow": ["mcp__tomojax"]
  }
}
```

Put the `permissions` block in `.claude/settings.json` (shared with the project) or `.claude/settings.local.json` (yours only). To share the server with a project instead, commit a `.mcp.json`:

```json
{
  "mcpServers": {
    "tomojax": {
      "command": "tomojax",
      "args": ["mcp"]
    }
  }
}
```

A project server needs approval once per checkout. Pre-approve it with `"enabledMcpjsonServers": ["tomojax"]` in `.claude/settings.local.json`.

From a development checkout, build the worker with `(cd studio && cargo build --locked -p tomojax-worker)`. Put the directory containing that binary on `PATH`, then run `uv run tomojax mcp`.

The repository also carries a Claude Code plugin in `plugins/tomojax/`, with this server and the Agent Skill described below.

### Codex and other clients

Any MCP client that starts stdio servers can run the same command. For Codex, add to `~/.codex/config.toml`:

```toml
[mcp_servers.tomojax]
command = "tomojax"
args = ["mcp"]
```

### Inspect and submit jobs on another machine

A stdio client on your laptop can use a named connection from `$XDG_CONFIG_HOME/tomojax/connections.toml` (falling back to `~/.config/tomojax/connections.toml`). This Codex entry starts the server for a connection named `beamline`.

```toml
[mcp_servers.tomojax_beamline]
command = "tomojax"
args = ["mcp", "--connection", "beamline"]
```

Use `status` to see the connected host, working directory, and job launcher; data paths belong to that machine.

- **Connecting and waiting for allocation:** If the connection needs a login, run `tomojax-worker connect beamline --login` in your terminal and retry. While the executor starts or waits for a Slurm allocation, numerical tools return `unavailable`—poll `status` until ready while continuing to list jobs, inspect directories, and transfer files.
- **Interactive workflow:** Call `open` for a session handle, pass it to `correct`, `align`, or `reconstruct`, and inspect outputs with `view` (planes, projections, sinograms, differences, statistics, line profiles, pose plots) or `preview` (correction comparisons, center sweeps, binned alignment checks).
- **Pointing and scripting:** Place `marks` (points, labels, arrows, boxes, circles, paths) by array index or image pixel—with optional snapping to a peak, trough, or edge—and turn agreed structures into registered 3D `feature` masks. The `python` tool runs in the executor on the connected machine with live handles and that machine's GPUs in scope.

To run a small simulation, pass these arguments to `submit`.

```json
{"operation":{"type":"simulate","size":16,"n_views":24}}
```

Keep the returned `job` ID. With the process or Slurm launcher, you can close the client and reconnect later. Call `jobs` with no arguments to list jobs, or with `{"job":"ID"}` to read one job's progress, receipt and result slices. Pass the returned byte `offset` on your next poll to read subsequent records. To request cancellation, pass the job ID to `cancel_job`.

`submit` also accepts `correct`, `reconstruct`, and `align`. Give a detached operation the paths of its saved inputs. The connection's `results` directory holds the jobs, with `~/tomojax` as the default. To work with a different results directory, pass the same `results` argument to `submit`, `jobs` and `cancel_job`.

To bring a slice image to the laptop, call `download` with `{"path":"slices/center.png","to":"center.png"}`. To send a file to the worker, call `upload` with `{"from":"mask.npy","path":"inputs/mask.npy"}`. The laptop paths (`to` and `from`) resolve against `CLAUDE_PROJECT_DIR` or the server's working directory. Both tools copy one file up to 100 MiB, verify its SHA-256 digest and require a new destination in an existing directory. Uploaded files inherit the target umask and directory ACLs.

### Install the Agent Skill

The TomoJAX Agent Skill teaches an agent how to use TomoJAX well: when to use the server and when its own Python, how to choose a method and check a result without ground truth, how to agree a feature with you by marking it, and how to report a bug. It follows the [Agent Skills](https://agentskills.io) format and ships inside the `tomojax` package. Copy it into the directory your agent reads skills from:

```bash
tomojax skill -o ~/.claude/skills    # Claude Code, every project
tomojax skill -o ~/.codex/skills     # Codex
```

`tomojax skill` with no options prints where the Skill is and the usual locations. Pass `--force` to replace an earlier copy after upgrading TomoJAX.

## Tools

| Tool | What it does |
| --- | --- |
| `status` | Versions, devices, GPU memory, live handles and running jobs |
| `inspect` | Report on a file and what loading it reads, list the datasets and checkpoints in a directory, show an HDF5 tree, or describe a checkpoint |
| `open` | Load a scan, raw frames, or a saved result as a handle, with metadata overrides, dataset path selectors, and explicit flat/dark calibration (`apply_poses` applies only to scans and frames) |
| `describe` | Expert settings for an operation or solver, with defaults and units |
| `correct` | Flat/dark correction (default `flat_weights="views"`, or `"position"`), zingers, phase retrieval, rings, beam hardening, and detector binning on raw frames (on a scan of line integrals, use `edit_scan` with `bin` instead) |
| `reconstruct` | Reconstruct with an automatic or named method, optionally selecting axial planes with `slices` or writing directly to a NeXus `path` (`force` overwrites); returns central planes when returning a handle |
| `align` | Fit the rotation center, setup angles or per-view motion; returns slices, a pose plot when per-view motion is fitted, and `disturbed_views` screening for joint fits |
| `simulate` | Simulate a scan of a phantom, with optional detector artifacts |
| `project`, `backproject` | Apply the forward projector or its exact transpose |
| `edit_scan` | Select views, crop, bin, replace poses or combine scans |
| `preview` | Single slices (`slice`), center sweeps (`center_sweep`, with optional `roi` zoom), before/after corrections on detector rows, a single full frame, or a reconstructed middle slice (`correction_preview` with `paired`, `view`, or `reconstruct_slice`), binned alignment checks (`align_preview`), and region estimates (`region_preview`) |
| `view` | Planes, projections, sinograms, differences, profiles, statistics, pose tables and pose plots, with marks and feature outlines |
| `feature` | Make a named mask from a box, sphere, cylinder or prism, a region grown from seed points, or a band around another feature |
| `evaluate` | Score candidate settings on held-out views |
| `save`, `export` | Write a dataset or feature mask with its embedded processing record and return the written `paths` (`save` also accepts `slices` to save selected detector rows of a scan), or [export a registered volume](export.md). Use `dry_run` to inspect destinations, axes, value mapping and space requirements |
| `control` | Cancel, pause or resume a session request, close a handle or restart the worker |
| `python` | Run Python on the connected machine with live handles and `tj` in scope |
| `submit`, `jobs`, `cancel_job` | Start, inspect or cancel a durable job on the connected machine |
| `download`, `upload` | Transfer a file between the laptop and the connected machine |
| `connection_probe`, `connection_try`, `connection_run`, `connection_test_job`, `connection_save` | Set up or repair a connection: look at its hosts (platform, GPUs, Slurm partitions, Python, TomoJAX, `uv` and room on the first host), start TomoJAX through it and report the stage that fails, run a command on the far host, queue a tiny job that imports TomoJAX on a compute node, and save it. The CLI equivalents are `tomojax-worker connect NAME --probe`, `--check`, `--run COMMAND`, `--test-job`, and `--save` (which reads a JSON profile from stdin, corresponding to `connection_save`'s required `profile` argument). None starts a login: an expired one comes back as `login_needed`, and the user logs in from Studio or `tomojax-worker connect NAME --login` |

Workflow tools with dry-run validation (`open`, `correct`, `align`, `reconstruct`, `simulate`, `project`, `backproject`, `edit_scan`, `feature`, `evaluate`, `preview`, `save`, and `export`) accept `dry_run=true` to report the validated plan without running compute or writing files: the method, grid, and memory estimate for reconstruction, the files an export will create, or the shapes a simulation will produce. A preview dry run checks the operation and, for a cropped slice or center sweep, that the display ROI contains the requested plane. It returns `validated` on success and creates no images or handles. Use `describe` before setting expert keys in `config`. A call with a malformed argument returns an error that shows the shape the argument should have, so the agent can correct it on the next try.

## Handles and references

Handle-producing tools keep each result in the server with an ID such as `@scan-3fa94c1e` (file-producing calls return `paths` and `evaluate` returns scores without publishing a handle). Pass that ID to any tool that takes data. Add a member to choose part of a result, for example `@align-91c0d2aa.scan` for the aligned scan or `@sim-07be55f1.phantom` for a simulation's phantom. A bare handle gives the whole object to `save` and `export`, and its main array (volume, projections, phantom or working image) to an array field.

Workflow `source` fields accept acquisition paths through the normal loader. For array fields, use a handle member, a session array such as `@array-…`, a `.npy` file or an explicit HDF5 dataset such as `scan.h5::/entry/data/data`. Literal arrays use storage order. Relative data paths resolve against the connected worker's directory, shown by `status`. Write `./@name` for a file whose name starts with `@`.

To view or backproject measured line integrals, use `open` and select the scan's `.projections`. For raw counts, open with `kind=frames` and select `.counts`. Use `inspect` with `preview=true` for a first look, or `preview` with `correction_preview` to compare raw and corrected rows.

`view` and the `volume` field of `project` also accept saved TomoJAX volumes by path (`.nxs` or `.h5`). They use logical `(z, y, x)` order. The worker's `read` and `statistics` commands use the same references as `view` and can read a region of a saved volume or lazy frames handle in bounded tiles.

Handles last until you close them, the worker restarts, or the server exits. Save results you want to keep. An ID from an earlier session returns an error that lists the live handles.

## Results, images and long jobs

Every result has a short text summary, the same fields as structured content, and labeled PNG panels where an image helps: three central planes after `reconstruct`, working slices (and a pose plot when per-view motion is fitted) after joint `align`, and the requested planes from `view` and `preview`. Panels that are meant to be compared, such as a center sweep, share one display range. Large replies are split to fit the client's limits, with the remainder served as `tomojax://result/...` resources that the reply names (a single encoded reply above 64 MiB returns a smaller-result error with no continuation URI). Each connection retains up to 64 MiB of paged replies for up to 15 minutes, evicting the oldest first; repeat the call if a page has expired or been evicted.

Long jobs send progress with the current stage, its metrics and an estimate of the time left. When the negotiated MCP protocol version and client capabilities support the MCP tasks extension, `python` and non-dry-run workflow calls can run as tasks that the client polls and cancels (task entries expire after 86,400 seconds, canceling any task still running at expiry); other clients wait for the result and can cancel a running job by reading its ID from `status` and calling `control` with `action="cancel"`. A canceled job stops at the next work boundary (an iteration, slab, or alignment step), saving first when it has a `checkpoint`.

The server runs one worker connection with one execution queue, so GPU jobs run one after another. While connected, the MCP server sends periodic heartbeats every 15 seconds so calls longer than two minutes keep their worker alive past its idle timeout. Running out of GPU memory returns an ordinary error with suggestions, and the existing handles stay. If a reconstruction fails with `The CUDA context is lost. Restart the process.`, call `control` with `action="restart"` to start a fresh worker (existing handles are discarded). If the worker process itself dies, the server reports which handles were lost and starts a new worker.

### What the loader and solver report

`inspect` on a file includes a `loading` section describing what `open` reads without extra arguments: `full_turn` for closed axial parallel orbits (plus `axis_to_edge_px`, `field_of_view_px`, `overlap_px`, and `central_gap_px` when the axis is known and roll is a multiple of 90°), `geometry_files`, `repeated_endpoints`, and `grid_source` for CWI FleX-ray cone-vector scans, `length_unit` (the unit loaded in, such as `"mm"` for a raw acquisition that records its pixel size, or `"pixel"` when no pixel size is recorded), `center` (`"not_recorded"` when the rotation center defaults to the detector middle until fitted), `geometry` (`"not_recorded"` for raw HDF5 frames outside `data/projections`, `projections`, and `instrument/detector/data`, including links to the same dataset, even when the file contains angles or pixel sizes), `frame_records` (the counts of frames, `image_key`, and angles when a scan stopped early and loading trims to their common prefix), or `message` naming a missing argument. The text summary repeats these fields, and every scan, frames, reconstruction, and alignment result carries `detector_center_status`, `geometry_status`, and `frame_records` in its `geometry` field. When `loading.geometry` is `"not_recorded"`, you can open and correct the frames, and reconstruction and alignment refuse the scan until you `open` it with `geometry`, such as `{"kind": "parallel"}` (or `"lamino"` with `tilt`, or `"cone"` with `source_to_axis` and `source_to_detector`).

Iterative `reconstruct` results carry every scalar diagnostic the solver reports alongside the stopping summary in the text (for example, `"78 updates, stopped at the estimated noise level; automatic TV weight 4.75e-05"` or `"14 updates, stopped where held-out views were predicted best"`). Read `termination` (`"held_out_prediction"` for CGLS, `"projection_discrepancy"` for SIRT, `"noise_score"` or `"objective_tolerance"` for FISTA, `"converged"`, `"roundoff_limit"`, `"numerical_breakdown"`, or `"iteration_limit"`), `early_stop`, and `effective_iterations`, plus `resolved_tv_weight` and `noise_score_rms` for FISTA and `measurement_noise_rms` and `projection_error_rms` for SIRT. Every `reconstruct` result also carries `truncation` (`edge_ratio`, `outside_fraction`, `interior_shift`, `radius`, and `field_of_view_radius`); iterative results add `outside_grid`, `data_model` (`"continued_exterior"`, `"oblique_ray_background"`, or `"measured"`), and `background_treatment` (`"subtracted"`, `"additive_poisson"`, or `"none"`). When `outside_fraction` rounds to at least 1% (0.5% or above), the text summary appends `"N% of attenuation beyond the detector"`; when an iterative exterior fit ran, it also appends `"modeled exterior subtracted from fit data"` (CGLS, SIRT, FISTA, SPDHG) or `"modeled exterior added to the Poisson mean"` (MLEM). To turn off exterior modeling, pass `config: {"exterior": "zero"}` with an explicit `method` to `reconstruct`. The saved configuration records the choice.

To reconstruct only selected axial planes on the resolved grid, pass `slices` to `reconstruct` (`{"type": "middle", "count": 20}`, `{"type": "every", "stride": 5}`, or `{"type": "range", "start": 10, "stop": 30}`). Direct solvers (`fbp`, FDK, `fourier`) read only the contributing detector rows. For an unposed, unrolled axial parallel scan matching detector rows one-to-one with `data_term: "absolute"`, default `fista` (`tv_weight` omitted) calibrates TV noise on native detector neighborhoods from a fixed acquisition-wide sample and solves only the overlapping 32-plane bands containing requested slices (reporting each band in `slab_stopping`, and on dense scans reusing full-data gradients across rotating angle groups between full-view checks with `loss_full_view_interval`), so a trial slice matches the whole volume. Fixed-iteration `fista` with an explicit `tv_weight` and no objective-tolerance stopping (`tolerance` omitted or `0`, or `patience: 0`) also calibrates from a fixed acquisition-wide sample (up to 16 row intervals and 256 view intervals) and holds only the selected band plus `iterations * tv_prox_iterations` TV neighbor rows on each side (`0` when `tv_weight: 0`). On a full-turn laminography scan, default `fista` fits a coarse background through the full depth and refines only the native-resolution bands containing `slices`, extending each band sideways by the distance a ray travels across it so fine structure just outside the output stays out of neighboring slice edges. Per-view contrast, explicit weight with objective-tolerance stopping, and other coupled geometries still need the full scan. Naming a NeXus `path` (and `force: true` to replace an existing file) is the fastest way to write a large FBP, FDK, or Fourier volume without keeping a volume handle, especially on cluster filesystems such as GPFS; direct NeXus reconstruction verifies its output from the open file descriptor on macOS as on Linux. Fit the center with `align` on the corrected scan before reconstructing.

`correct` and `preview` (`correction_preview`) blend bracketing flat sets with `flat_weights="views"` by default; pass `flat_weights="position"` to blend by position alone. When the views move the flat by more than 1% over more than 1% of the detector, the tool returns a warning in `notes` (and in the text summary) noting that the views do not follow the flat sets' positions and that a shadow covering both flat sets with no open-beam views leaves the incident intensity uncertain. To use clean flats from a matching scan, pass that scan's path as `flats` on `open`.

Every handle reply that carries a scan (`open`, `correct`, `reconstruct`, `align`, `simulate`, and `edit_scan`) returns the ordered correction records from `scan.corrections` in `structuredContent.corrections`. The `flat_dark` record includes its settings and findings such as `flat_weights_from_views`, `later_flat_weight`, `flat_structure_unmatched`, and `flat_moved_by_views`. A large numeric list appears as `null` in the record, with its array reference under the matching JSON pointer in `info.arrays` (attached to `structuredContent.info` even at `detail="summary"`). `save` returns the saved dataset path in `structuredContent.paths`, and adds an MCP `resource_link` when saving to an absolute path on the `local` connection.

### Choose job resources

On a Slurm connection, call `status` for the account’s available partitions, per-node GPU, CPU and memory capacity, time limits, job defaults and current session request. Pass a `resources` object to `submit` for this job. Omitted fields use the connection and partition defaults. For example, on a partition named `gpu` that offers two GPUs:

```json
{"operation":{"type":"reconstruct","source":"/data/scan.nxs","method":"fbp"},"resources":{"partition":"gpu","gpus":2,"cores":8,"memory_mib":32768,"time_minutes":45}}
```

Use `gpus: 0` for a CPU job. For a reservation or account, add Slurm arguments such as `"additional":["--account=imaging"]`. On a workstation with several GPUs, pass a `device` from `status.site.devices`. The submission reply, `jobs` row and completed receipt carry the resolved request.

### Long jobs that must survive a kill

Use `submit` on a `process` or `slurm` connection for work that must keep running after the client disconnects. For `reconstruct` and `align`, the launcher assigns a checkpoint directory inside the job folder by default. Reconnect and read the job with `jobs`. If the scheduler preempted it, the job reports which checkpoint can be resumed.

For an inline solve, pass `checkpoint` to either tool, or `checkpoint=...` to the corresponding TomoJAX function inside `python`. Relative paths are resolved in the worker's directory. On local and named connections, closing MCP input or sending the server `SIGTERM` gives a checkpointed solve up to 120 seconds to reach an iteration, slab or alignment boundary and finish saving. If a scheduler signals only the MCP client, the client must stop its server in time for the save. Canceling a typed call with `control` or MCP task cancellation while connected returns a `canceled` error with the directory in `checkpoint` and instructions in `next`.

To resume, repeat the call on the same machine with the same input, arguments and checkpoint directory. Checking a checkpoint on a raw scan fingerprints the raw acquisition and its correction recipe without fitting every detector row first. If the worker loses the connection, the deadline expires, or the node suffers a hard kill, only previously committed state is available. A direct reconstruction with an output path writes each finished band into `checkpoint/volume.nxs` and publishes that file by hard link when the destination shares its filesystem (or copies it across filesystems). TomoJAX removes the directory when the solve completes. [Checkpoint contents and save intervals](large-scans.md#resume-a-run-after-a-kill)

Handles do not outlive the server, so a later session cannot reuse `@scan-…` IDs. Before a long run, `save` the input scan and run from its path; the call can then be repeated exactly. To pick up another session's work, `inspect` the working directory, which lists `checkpoints`, then `inspect` a checkpoint: it reports the run's operation, method and settings, the request that started it (its worker operation with tagged source objects such as `{"type": "path", "path": "..."}` and the provenance of its inputs; pass `source` as the path string when calling the MCP tool), when it was last saved, and whether a running process still holds it (`in_use`).

## Point at a feature

An agent can show you exactly what it means instead of describing it. `view` takes `marks`: points, arrows, boxes, circles, polylines, polygons and text, each with an optional label and color. A position is either array indices of the source, `[z, y, x]` for a volume or `[view, v, u]` for projections, or a pixel in an image an earlier `view` returned, `{"pixel": [x, y], "image": "render-12"}` with the origin at the top left, which the server converts to indices. Either way a mark lands on the same voxel in every plane, ROI and zoom; a circle is a sphere, and each plane shows its cross-section. Index ticks along the image edges, or a pixel grid with `grid`, help the agent aim. The result reports, for each mark, its positions in array indices and, for each plane, whether it was drawn, its pixel in the image, the value under it, and that value's percentile in the plane and place within the display limits. A point or arrow head on flat ground, with no peak, trough or edge within 2 samples, also gets a `warning` and, when structure exists on that plane, `nearest`: the array indices, distance, value and percentile of the closest structure (on a completely flat plane, `warning` is returned with no `nearest`). A point with `snap` set to `peak`, `trough` or `edge` moves, on each plane, to the brightest or darkest sample or the steepest edge within `within` index units (5 by default), and the report gives where it moved to and how far.

![A click below the walnut shell resolves to axial slice 250, row 101.15, column 250. Snapping to a nearby peak moves the seed to row 94, column 249.](images/mcp-walnut-point.png)

FIPS Walnut 1, authors’ AGD reference. The pixel belongs to the original MCP render. The enlargement shows the two marks returned by `view` for the same click.

`view` images stay within 1568 pixels on the long edge and 1.15 megapixels, so a model sees them unscaled and its pixel positions match the server's. Give `source` a list to show several candidates side by side on the same planes, with the same marks and outlines, and `limits` to fix the display range.

Once you agree on a structure, the `feature` tool turns it into a named mask held by the server: a box, sphere, cylinder or extruded polygon from the mark, a region grown from a seed point through voxels of similar value, or a band of chosen width around another feature. `view` with `features` outlines up to five features on any volume on the same grid, which is how an agent shows what it will optimize for, and the Skill's `feature_scores.py` scores candidate reconstructions on a feature and its surroundings without ground truth.

Bands, feature outlines and side-by-side views require the same physical sampling at every array index. The tools compare shape, axis order, frames, axis units, fixed planes, origins, signed pitches and complete coordinate vectors. The absolute tolerance is `1e-6` in each axis's unit. Use a feature made on the target grid or resample the mask explicitly before measuring it. Volume differences also require matching value units. The MCP `view` difference can transpose a saved volume by its axis names to compare the same voxels.

For an inner rim one voxel thick, use `inner=-1, outer=0`. The space beyond every grid face is background, so the rim follows the feature even where it meets a face, edge or corner of the volume. An outer band includes only source voxels. A full-volume feature thus has an empty outer band, with count zero and null moments.

## Files

A saved feature stores a compressed mask under `/entry/masks/<name>/data`.
Its record holds the recipe, bounding box, coordinate axes and lineage. Reopen
it with `kind="feature"` to view, export or use the mask again.

`save`, `export`, and `reconstruct` with a `path` refuse to replace an existing file unless the call sets `force`. Files stay protected while a running operation, open handle, unreleased artifact or reachable Python result depends on them. A dry run releases its inputs on success or failure. Protection covers HDF5 links, virtual datasets, external raw storage, individual frame files and calibration from another scan. It also applies to sidecars and checkpoint directories. A conflicting path, including a symlink or hard link, returns an error naming the input. Choose a different destination. Each output is written beside its destination and moved into place once whole.

The tool annotations identify read-only operations, including `jobs`, and operations that can discard work or replace files, including `cancel_job`, `save`, `export`, `reconstruct`, `control`, and `python`.

## Python

`python` runs code in the worker, beside the loaded data, with `tj`, `np` and `handles` in scope. `handles` maps live IDs to their TomoJAX objects, and `ID.member` selects a member as in the typed tools. On a raw scan, `scan.projections` corrects detector rows or view batches on demand, so pass `scan.held().projections` to NumPy, JAX, or low-level solvers that expect a full array. `register(obj)` publishes a new handle from a `Scan`, `Reconstruction`, array or other result (converting JAX arrays to host NumPy via `np.asarray` and staging them), and `register_feature(mask, like=ID)` registers a feature on that object's grid. `view(...)` renders `planes`, `projection`, or `sinogram` (with `other=` for differences and index-only `marks`, plus `features`, `roi`, `stride`, `ticks`, `limits`, and `grid`; use the MCP `view` tool for statistics, profiles, poses, `bins`, `percentiles`, or pixel-coordinate marks), and `show(array, marks=...)` adds an image of a 2D array to the reply. Variables persist between calls until `reset` or a worker restart.

Use it for compound work and for anything the typed tools do not cover: a sweep of reconstruction settings in one call, a custom geometry, a direct solver such as `tomojax.recon.cgls`, `tomojax.forward`, phase unwrapping or your own analysis. The result is the last expression: a top-level NumPy or JAX array is automatically registered and returned as an array ID (even with 16 or fewer elements), while arrays nested inside another returned value (such as a `dict` or `list`) return as lists up to 16 values and as shape/dtype summaries above that (including min/max/mean for real arrays with finite values; complex or all-nonfinite arrays return shape and dtype only). Errors report the exception and the lines of your code it passed through; set `traceback` for the full trace. Long calls run as tasks and can be canceled at TomoJAX's work boundaries (an iteration, slab, or alignment step). The `tomojax://guide/python` resource has worked examples.

## Guides and prompts

The server publishes the Agent Skill's references as resources, and its workflow guides also as prompts, which Claude Code lists as slash commands: `reconstruct-scan`, `lab-ct-start-to-finish`, `find-the-center` and `check-a-reconstruction`. Read them as `tomojax://guide/{topic}`, alongside `python`, `solvers`, `geometry`, `calibration`, `pointing-and-features`, `tuning-without-truth`, `thin-shell`, `large-scans` and `reporting-bugs`. `tomojax://handle/{id}` gives a handle's summary and provenance, and `tomojax://describe/{operation}` its settings.

## Drive the Studio window

A running Studio serves a second MCP server, on a local port, whose tools act on its window as a person at the screen would. An agent can follow what Studio shows, fill in forms, press buttons and look at the result, on the project that is open.

| Tool | What it does |
| --- | --- |
| `studio_snapshot` | What the window shows, as an indented outline: each control's role, its key in brackets, its words, value and state. `under` limits the outline to one control and what it holds; words longer than 240 characters are shortened unless `full` is true |
| `studio_act` | Act on a control by its key: `click`, `focus`, `set_value`, `type`, `key` (such as `enter` or `mod+k`, where `mod` is ⌘ on macOS and Ctrl elsewhere), `expand`, `collapse`, `increment`, `decrement` or `scroll_into_view` |
| `studio_wait` | Wait until text or a control appears, or with `gone`, until it disappears. With both `key` and `text`, it waits for the text inside that control |
| `studio_picture` | A PNG of the window once it has stopped moving |
| `studio_items` | The open project's scans with their recipes and results (how much of the scan, how far through the recipe, made or being made), its recipes and its recent runs, each with a link |
| `studio_open` | Show what a link points at, at the view it names; a link to something since deleted says so |

Keys that an agent needs to find again are predictable: a result's row on a scan's page is `result-row-<name>`, with its **Open** button `open-result-<name>`, where `<name>` is the result's name in lower case with dashes for spaces and punctuation.

Links name the project and use its stable ids, so they keep pointing at the same thing after a rename:

```text
tomojax-studio://<project>/scan/<scan id>
tomojax-studio://<project>/result/<result key>?plane=axial&slice=1081&window=0.01,0.36
tomojax-studio://<project>/compare/<result key>,<result key>?plane=axial&slice=1081
tomojax-studio://<project>/recipe/<recipe id>?step=<step id>
tomojax-studio://<project>/run/<run id>
```

A result's key comes from the scan as it was read, the settings of every step that made it, and how much of the scan it covers, so the same result made again has the same key. `plane`, `slice` and `window` are optional. A link opens through `studio_open` or `tomojax-studio control open`; Studio does not register itself with the desktop to open these links from other programs.

The server listens on 127.0.0.1 only and answers a request only when it carries a bearer token Studio issued. Studio writes the address and a token to `studio-<pid>.json` in your runtime directory (`$XDG_RUNTIME_DIR/tomojax` on Linux), readable by your account alone, and removes the file when it closes. If Studio cannot listen for agent requests or write that file, the window reports the error (and `--no-window` exits, because agents need the file to reach it). Requests from web pages are refused.

From a shell, `tomojax-studio control` calls the same tools on the newest running Studio:

```bash
tomojax-studio control snapshot
tomojax-studio control act '{"action":"click","key":"new-project"}'
# Fill in the New project dialog fields, then submit:
tomojax-studio control act '{"action":"click","key":"create-project"}'
tomojax-studio control wait '{"text":"Project created","timeout_s":30}'
tomojax-studio control picture --out studio.png
tomojax-studio control items
tomojax-studio control open '{"link":"tomojax-studio://…/result/…?plane=axial"}'
```

`tomojax-studio --no-window` runs Studio without a screen, with the same state, keys and drawing, for an agent or a test on a machine with no display. It accepts `--size` and `--scale` (as `--snap` does), needs a GPU adapter (which can be a software one), and stops on Ctrl+C or SIGTERM.

### The agent panel

**Ask about this** in Studio's top bar opens the agent panel beside the page, with what the page shows already named in the message box. The panel holds one conversation per project with your own Claude Code or Codex. Studio starts the program you have installed, on your own sign-in, and keeps the conversation in the project's `agent` folder, so it carries on when the project opens again. If Studio cannot read `conversation.json`, it moves the file aside as `conversation.unreadable.json` (or `conversation.unreadable-2.json`, etc., if a backup already exists) instead of overwriting it and opens a fresh conversation with a note naming the kept file; if the file cannot be moved, the panel reports the error and leaves the file untouched. **New conversation** starts afresh.

The agent in the panel has Studio's window tools and nothing else: it cannot run commands, read or change files, or use other MCP servers. Claude Code runs with no tools of its own, none of your settings, hooks or servers, and its permission requests answered by Studio, which allows only Studio's tools. Codex runs in a read-only sandbox with its shell tool off, and Studio declines every command or file change it asks to make. Reading the window, listing the project, opening a link, waiting, taking a picture, and read-only focus/scroll/expand/collapse actions run straight away. A mutating action in the window (a click, typing, a key) waits in the panel for **Approve** or **Decline**, and **Approve every action in this conversation** stops asking until the conversation ends.

Messages arrive whole. Each tool call is a row with its name, its arguments and how it went; pressing a row shows the tool's answer and its pictures. A `tomojax-studio://` link supplied by a tool or by you shows as a chip with the thing's name and kind, which opens it at the view the link names; a link to something deleted says so, and an unrecognized link written by the agent stays as text. In the message box, `@` picks a scan, result or run to refer to. **Stop** ends the agent's turn and declines what it was waiting to do. Under the conversation, the panel says what the conversation has cost (Claude Code) or how many tokens it has used (Codex), as the program reports it.

Host names, file paths and what Studio shows go to the agent's provider. Studio reads whether each agent is installed and signed in from its own files (`~/.claude`, `~/.codex/auth.json`) or an API key in the environment, and never signs in for you.

### Ask an agent in a terminal

Before a project is open, on the connection screens, beside a connection failure and on a failed run, **Ask an agent** opens your own Claude Code or Codex in a terminal window, set up with both servers for the open session: the window tools above, with a token issued for that agent alone, and `tomojax mcp` on the project's connection. Its first message says what you were doing and what Studio last reported as wrong, then asks what you would like. That agent runs commands as you, on this computer and through the connection. **Copy prompt** puts the same message on the clipboard with how to add both servers, for another agent. Ctrl+Shift+A opens the agent panel in a project and this dialog outside one.

## Transport and session lifetime

The server communicates over stdio on the agent's machine. The connection selects the worker that owns the scan and compute devices. Live handles and active tasks persist for the lifetime of the server process (task entries expire after 86,400 seconds); use `save` or `export` for results you want to keep across sessions.

To export an aligned scan as sinograms, give `export` the scan's `<handle>.projections` member, a destination path and `axis="v"`. Use `dry_run=true` to inspect the written axes, shape and file list.
