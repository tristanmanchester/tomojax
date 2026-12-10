# Studio architecture

![Cargo workspace crates: tomojax-studio and tomojax-worker share studio-core without graphics or HDF5 dependencies, tomojax-io uses studio-core, and studio-core uses tomojax-jobs. The worker uses all three and supervises tomojax serve.](../docs/images/studio-crates.svg)

(Crate dependencies also include `studio-core -> tomojax-jobs` and `tomojax-io -> studio-core`; `static-hdf5` is an optional Cargo feature on `tomojax-io`, and only detached `process`/`slurm` launchers survive client disconnects while inline runs share the worker's lifetime.)

## Ownership

The Python executor owns tomography operations, numerical arrays, progress,
validation, cancellation at work boundaries and committed scientific exports. The Rust
application owns projects, durable asset identities, parameter drafts, job submission
and recovery, and display preferences. The renderer owns GPU resources derived from
registered scalar data. A display operation never mutates a numerical input.

The workspace separates the desktop application from the worker on the data host.
`tomojax-studio` handles rendering and Rune views. `studio-core` holds the
project, connection and worker client. `tomojax-worker` owns the session pipes,
request admission, executor and file transfers. It uses `tomojax-io` for NPY
and HDF5 selections, headers and pixel encoding, and `tomojax-jobs` for jobs.
`tests/test_architecture.py` reads `Cargo.lock` and fails if `studio-core` comes
to depend on Rune, wgpu, winit or HDF5, so its tests build and run without them:

```sh
cargo test --manifest-path studio/Cargo.toml -p studio-core
```

| `studio-core` module | Responsibility |
| --- | --- |
| `connection/` | SSH profiles (`connections.toml`), a private askpass relay to the Studio window, worker deployment by digest, and session supervision |
| `protocol.rs` | Typed official protocol responses and parameter schema |
| `pixels/` | Binary block framing and credit, plane selection and decoding, per-pane fetch state and bounded decode queue |
| `transfer.rs` | SHA-256 verified file upload and download up to 100 MiB |
| `engine.rs` | Bounded worker transport, request correlation, process lifecycle |
| `project.rs` | Versioned manifest, captured inputs, job records, single writer and atomic autosave |
| `recipe/` | Recipes as lists of steps with ways (`list.rs`), runs and how much of a scan they cover (`run.rs`), expansion of a run into one job script per scan with shared lines (`expand.rs`), and the record and key of each result (`record.rs`) |
| `series.rs` | Ordered scan series, per-run measured values, neighbour-based concern detection, and review decisions |
| `operations.rs` | Operation names, groups and method titles shared by projects and forms |
| `opened.rs` | Scans opened in the worker for a form's checks, and handles and artifacts closed once nothing reads them |
| `project/script.rs`, `project/receipt.rs` | Capture projection roles, job scripts (with candidate banded raw-slab routes), and receipts, then apply progress and the final receipt to the project |
| `progress.rs` | Durable task trees, plain-English stage wording for every schema stage, later-half completed-part time-left pacing, metric histories, registry units and notes |
| `agents.rs`, `agents/` | Whether the person's Claude Code or Codex is installed and signed in, the terminal agent, and the agent panel's clients: `claude` over its JSON lines and `codex app-server` over JSON-RPC behind one interface (start, send, events, stop, resume), and the conversation a project keeps |

| `tomojax-studio` module | Responsibility |
| --- | --- |
| `app/` | Workflow scheduling, recipes, series discovery and review, dialogs, project actions, presentation model and view coordination |
| `scenes.rs` | Named headless verification states (`--scene NAME`) exercised by `tools/verify_studio.py` |
| `agent/` | The window's MCP server on 127.0.0.1 (bearer token per session, connection file in the runtime directory), answered inside each frame by the compositor from the accessibility tree; `--no-window` host and `control` client. A token issued to the agent panel makes mutating actions wait for approval in the panel (focus, scroll-into-view, expand, and collapse run directly, and **Approve every action in this conversation** approves subsequent actions automatically) |
| `ui/topbar.rs`, `ui/activity.rs`, `ui/overlays.rs` | Project menu, location chip and interactive session popover, workspace tabs, **Ask about this**, **Activity** open/follow/tracked state (`ui/activity.rs`), and rendering of the **Activity** popover and full history page (`ui/overlays.rs`) |
| `ui/status.rs` | Status bar and transient foreground rows in **Activity** (scans being opened, file tasks, image reads, session startup, and active jobs with counts, ETA, and cancellation) |
| `ui/scans/`, `app/scans.rs`, `app/scan_facts.rs` | A scan's page: the run sentence and its floating choice menus, what was read from the file with its geometry and pinned centre, and the results table |
| `ui/recipes/`, `app/recipes.rs` | The recipe list and editor: steps, ways compared as a table, varied settings and combinations |
| `ui/result.rs`, `app/result.rs` | A result's page from its record: run the whole scan like it, take its settings as the recipe, delete it with its file |
| `ui/compare.rs`, `app/compare.rs` | Ticked results, or one result across ticked scans, side by side, flipped through or subtracted, paired by place in the scan |
| `ui/overview.rs`, `app/overview.rs` | Every scan against every result its recipe makes, the run of everything not yet made as one Slurm array, and the scans that need a look |
| `app/links.rs` | `tomojax-studio://` links to scans, results, comparisons, recipes and runs, and opening them |
| `ui/agent_panel.rs`, `app/agent_panel.rs` | The agent panel: the project's conversation, tool rows, approvals, link chips, `@` references and **Ask about this** |
| `ui/series.rs`, `ui/series/inspector.rs` | Series progress, per-scan value chart, contact sheet, and worst-first review inspector |
| `ui/viewer/volume.rs` | Volume **Planes**, **3D** and **Both** views |
| `ui/stack.rs` | One-time TIFF stack role question (**Projections** or **Slices of a volume**) |
| `ui/files/project_dialog.rs`, `ui/files/login.rs` | **New project** and **Project settings** dialogs, host-key confirmation, and secure SSH challenge fields |
| `forms.rs`, `app/validation.rs` | Schema-derived drafts, exact field paths, debounced worker validation and plans |
| `app/durable.rs` | Sends captured scripts and Slurm arrays after a manifest save, polls job directories and handles controls and receipts |
| `live.rs` | Coherent registered solver previews, pose tables and artifact read leases |
| `imaging/` | Registered display geometry, worker-backed plane and volume reads, bounded scalar cache |
| `volume/` | Scalar image shaders, transfer textures, opacity curve, and volume ray casting within Rune |
| `preferences.rs` | Recent projects, remembered per-operation job resources, and keyboard shortcuts |
| `ui/` | Native layout, controls, scientific overlays and presentation-only drafts |

The library target holds `imaging`, `live` and `volume`; the binary
holds `app`, `forms`, `preferences` and `ui`. `forms.rs` keeps its drafts in
Rune `TextEdit`s inside `UiState`, shortcuts are Rune chords, and `live.rs` reads
previews through `imaging`, so these stay out of `studio-core`.

[STATECHART.md](STATECHART.md) charts job submission and recovery, solver preview generations and manifest saves. Under `cargo test`,
`crates/studio-core/tests/protocol_model.rs` checks every interleaving of each
modeled workflow within small bounds. `crates/studio-core/tests/job_recovery.rs` also exercises capture, polling, relinking and restart against real project snapshots. Property tests run random action
sequences through the real code and check invariants after every step:
`crates/tomojax-studio/src/app/state_machine_tests.rs` drives `AppState` through
selection, views, window edits, jobs, Activity, relinking and reopening.

`UiModel` is a presentation snapshot derived from the project and live service
state. `UiAction` is the view's route to application effects. It does not contain
an independent copy of the scientific workflow. `UiState` owns editable drafts
and transient view interaction. The progress view borrows retained histories from
the project; routine model refreshes do not copy every metric sample.

## Requests and jobs

For a local project the bridge starts its sibling `tomojax-worker serve` over pipes using the Python interpreter forwarded by `tomojax studio`. A named SSH connection selects the worker binary for the remote architecture, deploys it by content hash on the last host, and runs the profile's data-host interpreter and session command. The connection owner handles authentication state, transport failures and retries. The laptop's MCP server (`tomojax-worker mcp`) uses the same connection code. The worker forwards numerical requests to the active Python executor. Requests have unique string IDs. Transport threads read and
write bounded messages without blocking Rune's event loop. Stderr is diagnostic
output, never a protocol source.

Studio captures the job script, input paths and projection roles and waits for the project writer before submitting. Recipes run their correction, alignment and reconstruction operations in order, writing published volumes to `<results root>/<scan>/<result>_<extent>…` and reusable alignment fits to `<results root>/fits/<scan>/` (while scripts, progress records, checkpoints, and receipts stay under `jobs/`). Studio polls each job from its saved byte offset; `tomojax-worker` retries stale file handles when reading job status, `tomojax-jobs` reads recovery checkpoint state only for stopped jobs (failed, canceled, or interrupted), and Studio clears a temporary progress read error on the next successful poll. Receipt adoption updates the asset, job and cursor in one manifest write. A run's results join its scan's results table, and **Activity** records completed jobs in its history (and shows tracked runs under **Finished** in the popover). Inspection and frame calibration also check the source asset's intent number.

The native `session_startup` command lets Studio cancel a pending interactive session launcher and suspend retries (or re-enable startup later) while keeping file operations and detached jobs available.

The bridge tracks observed channel admissions, not speculative revisions. A
rejected replacement cannot invalidate a prior admitted request. Stale terminals
still resolve request bookkeeping. Control acknowledgment is distinct from the
target request's terminal result. Shutdown drains worker output before process
reaping, with a bounded forced-exit fallback and owned temporary directory cleanup.

Controls name a job directory. Studio reads scheduler state from the worker and pause progress from the running inline attempt. A new connection verifies the project, lists its jobs and reads the recorded directories.

### Runs and results

A run names a recipe, the scans, how much of each (`Extent`), how far through the recipe, and where it runs. `recipe/expand.rs` turns it into one script per scan: lines with the same operation, settings and source are written once, so the branches of a recipe share their opened scan and fitted values, and each line that makes a result is published. Before a run, Studio drops the results whose key it already holds, so asking again for a result finds it. Every result carries a `Record` of the steps and ways that made it, how much of the scan, the scan as it was read, the values found, the versions and where it ran. A result's page and **Use these settings as the recipe** read that record, so they stay right after the recipe changes or is deleted. **Run the whole scan like this** recovers the recorded recipe steps and expands them using the scan's current opening parameters (including its current geometry and pinned center). Deleting a result goes through the worker's `project_results` delete (or local data-root check), which refuses any file outside the project's marked results folder.

A queued run over several scans from **Overview** goes to Slurm as one array through the same staging that series use. Links (`app/links.rs`) name a project and its stable ids: a result by its record's key, a recipe and a run by id, so a renamed result keeps its link and a deleted one says so.

### Opened scans and retired handles

A form under **One operation** is checked by the worker as it is filled in. `opened.rs` opens each input once as a handle, keeps the two most recently used open besides, and hands back their sources to validation. Handles and artifacts Studio has finished with, including a closed result's, are closed or released once no image on screen still reads them. `ui/status.rs` merges scans being opened, file tasks, image reads, session startup, and running jobs into one status line with counts, time left, cancellation, and a `+N more` button that opens **Activity**.

### Editing and plans

Form edits trigger worker `validate` after 350 ms. Supported reconstruction and
alignment forms then request `plan`; the exact supported wrapper and parameter
fields come from `describe`, selecting reconstruction fields for `reconstruct` plans and **Align** fields for `align` plans. A plan carries its setting signature and full captured
source identity, so relinking an asset cannot reuse the old grid.

Errors retain the worker's complete `path`. A nested object error highlights its
JSON editor; an indexed correction path targets the appropriate guided control
when one exists, otherwise the ordered JSON editor. Correction drafts preserve
explicit JSON null separately from omission.

A result's page reads the export format list from `Export.path.x-formats` and each option from the corresponding worker parameter. A change to the destination, input or options invalidates the displayed plan. The validated operation and the queued operation use the same draft. A native save and an array bundle keep their own operations.

### Solver previews and progress

Reconstruction and alignment scripts optionally request solver previews. Each job poll names one published generation. The reader loads its planes and full-precision pose table together. A superseded or expired generation leaves the previous complete frame on screen.

Progress tasks are keyed by request and task ID, with parent IDs interpreted
within their request. Open, run and save phases cannot overwrite one another's
reused task IDs. Each task keeps its own count, per-part pace, placement and metric samples.
`TaskProgress::title` translates every built-in stage name from the progress schema into plain words (passing a Python script's own stage through as its label), and `TaskProgress::left` estimates time left from the pace of the later half of the parts timed since every participating device completed its first part, and reports `Left::Estimating` until that estimate settles: the finish it predicts must hold within a third of the time left over the latest tenth of it. `Script::runs_to_the_result` decides whether a time lasts until the result exists or only for the current step. Units
come from the worker-generated metric registry in `docs/progress-metrics.md`.
The job retains notes and all metric samples, including null gaps and categories.
Plot rendering selects at most 600 original extrema per history and never joins
across a null sample. Pose rows are virtualized.

## Storage and recovery

A version 4 manifest binds the local project folder to its connection and remote results directory, storing scans, recipes, runs, series, and results with their records. Studio migrates version 3 manifests to version 4 on open (turning each scan's distinct settings into a recipe and each variant into its scan with that recipe) and rejects version 2 and earlier. When creating a remote project, typing a results folder records it as the parent directory so the worker creates a project subfolder inside it, matching the folder browser; **Project settings** records an exact results directory. Any results-folder error clears once the worker accepts the folder. On opening the project, the worker verifies the project marker before Studio uses the saved paths or adopts a job receipt.
Job inputs and worker provenance retain their original values.
Studio restores the active asset and view on reopen. Without a valid active asset
it selects the newest result, or the newest acquisition in a project without results.

Studio serializes a snapshot. A coalescing background writer atomically replaces the manifest. Acknowledgments
carry generations so an older save cannot clear a newer dirty state. The writer
holds an OS lock for its lifetime. An unsupported manifest version is rejected
without rewriting it. Both reading and writing enforce the existing 32 MiB
manifest limit. Oversized metadata remains in memory with a visible save error;
it does not replace the last valid file. Only the latest generation's
acknowledgment sets or clears the save error: an older successful write cannot
clear a newer error, and an older failed write cannot fail a newer save.

Managed data uses relative project paths. Referenced acquisitions stay external
unless the user selects copying. Captured job inputs retain their original paths
even if the asset is later relinked.

Managed source copies and array-only outputs use owned staging paths. Copies use
bounded chunks, observe cancellation, and publish only after validation. Shared
artifact tokens are released once.

Reopening restores each scripted job's last observation and reads its directory on the project connection. Until the remote connection confirms an active run, **Activity** lists it under **Last seen** without its cached stage, progress, time-limit warning or step tree, the status line shows **Last seen running** or **Last seen queued** with no stale time left, and **Overview** shows **Last seen being made**. If the worker never received the submission, Activity records that outcome. A detached job can continue through a disconnect. The worker reports a successful run as running until its published receipt becomes visible on the worker's host, naming that machine while waiting. A checkpoint resume uses a new job identity and the line and path from the current worker reply.

## Registered scientific viewing

Array descriptors carry storage, shape, dtype, named axes, coordinate frames,
units and fixed coordinates. The worker reads bounded hyperslabs from HDF5 and numeric NPY arrays, reading sampled rows from NPY files in parallel. Stored axis permutations, signed spacing and irregular view
coordinates remain explicit. The application maps physical z/y/x controls onto
the stored axis names.

The project manifest's optional `connection` selects the plane source for all its
assets. Local projects connect to a sibling worker over pipes. `Imaging`
requests a windowed JPEG up to 512 pixels across while moving. Each pane keeps
its newest wanted index while a JPEG is in flight. Once the index settles, the
pane requests float32 samples at its displayed size. Moving again supersedes
that lossless request immediately. When zoom makes a finer sampling stride
visible, the pane requests the visible row and column bounds on the same
channel. Its whole-plane texture stays available for the background and
thumbnails. The detail texture and the probe share those source bounds.
Compared results each read their own slice at the same place in the scan, by
their slice coordinates, so a trial of a few slices lines up with the whole
volume. Difference subtracts only two results that share a sample grid.

The engine's stdout reader consumes and acknowledges pixel blocks before
handing a complete frame to the decoder. The reader sizes the credit window
from the measured block transfer rate, targeting a tenth of a second of data.
One decoder serves the connection and can replace a waiting JPEG with a newer
one for the same slot. The slot checks its generation and source before
installing a frame. An interim JPEG carries its own coordinates. The probe,
profiles, measurements and histogram use only settled samples. A disconnect
clears the old planes. Volume reads, metadata, coordinate vectors and pose tables use the same worker.
Local volume views fetch float32 for the original finite-value statistics and
texture. Remote volume views use uint16 over their reported scalar range.

The scalar cache has a 512 MiB default budget. Active decoded views and a bounded
number of in-flight loads also consume memory; this is a cache budget, not a hard
process RSS limit. New slice requests supersede old requests for the same slot.
A moving frame can arrive before its lossless replacement.
Project replacement, relinking and authoritative metadata refresh call
`Imaging::invalidate()` before requesting new views. Its generation rejects late
reads from the old source. Ordinary navigation does not stat source files.
Replacing an asset's data or calibration clears its saved measurements.

The compositor uses Rune's actual wgpu device and painter order. Plane textures
retain float scalar samples; windowing and color maps are GPU uniforms. The
volume texture is a normalized half-float display representation with a retained
scalar range. The ray marcher accounts for physical anisotropy, integrates
front-to-back opacity and supports transfer functions, lighting and clipping.
Quantitative measurements use the original float plane samples, not rendered
color or the half-float volume texture.

Display-window text is a draft until committed on Enter or when focus leaves the pair of limit fields. The renderer uses
the committed range; invalid edits remain editable and persist without changing
the image. An untouched field follows the window on screen, even while the
other field holds an edit.
View undo/redo restores display state without rewinding parameter forms
or scientific jobs.

A finished job's result joins the project without retargeting the active
controls. Measurements belong to a result's identity, slice index and physical
coordinate frame.

Volume uploads and ray-cast resolution are bounded. An unchanged camera and
transfer function reuse the rendered volume frame. Interaction uses reduced
rendering effort and a later frame refines it. Rendering remains independent of
the numerical worker's execution queue.

## Build

The worker links HDF5 and Studio links the platform graphics libraries. The source build and Studio wheel place both executables together. The Python launcher, `tomojax studio`, is part of
TomoJAX.
