# Large scans and several GPUs

TomoJAX corrects raw scans on demand as detector rows or view batches are read, streams projections and reconstructs in slabs when a scan or volume exceeds GPU memory, and backs large host arrays with temporary files when their working set exceeds available host or job memory. In Python, call `scan.held().projections` only when your own code or a low-level iterative solver needs the full array. The full account, with each method's limits, is at https://tomojax.dev/large-scans/.

## Before a large job

- Run `reconstruct` or `align` with `dry_run=true`. The plan reports the method, grid and memory placement, so you can see whether the volume will stay on the GPU or go to host slabs.
- `status` shows device memory, live handles and their sizes. Close handles you no longer need with `control` and `action="close"`.
- Large host arrays spill to `TMPDIR`. On Linux machines where `/tmp` is RAM-backed, a full synchrotron scan can fill it; ask the user for a fast local disk and start the server with `TMPDIR` pointing there.
- Reduce the work when the question allows: `binning` in `correct`, `edit_scan` to select views or crop rows, or a `preview` slice instead of a full volume.

## Volumes larger than memory

- Use `reconstruct` with a destination `path` (and `force: true` to overwrite) to write a NeXus volume directly to disk. Pass `slices` to run a band or a stride: `{"type": "middle", "count": 20}`, `{"type": "every", "stride": 5}`, or `{"type": "range", "start": 10, "stop": 30}`. Run `correct` on raw frames first.
- In Python, pass `slices=` (`range`, `slice`, or a positive integer stride) to `tj.reconstruct`, or pass a writable `float32` memmap of the output shape as `out=` to write the volume to disk slab by slab for the methods that support host slabs. See [python.md](python.md) under "Memory-mapped reconstruction".

## Several GPUs

Direct FBP, FDK and Fourier share output bands across visible GPUs. Each device processes all the views of its assigned bands.

Pass `devices=` in Python to select devices for reconstruction, projection or backprojection. In the corresponding MCP tools, pass device IDs from `status`, such as `["gpu:0", "gpu:1"]`. CGLS and FISTA share views across the requested devices. Project and backproject do the same. Those operations otherwise use the default device. Joint alignment automatically shares large image solves across visible GPUs.

In a view-shared iterative solve, each GPU holds a full copy of the volume and its own views in VRAM. The volume must fit on every card. On multiple CUDA GPUs, `fista` shares automatic TV calibration and, for resident `float32` volumes of at least 64 MiB that split cleanly with a `tv_prox_iterations` halo per side, splits the gradient reduction and TV proximal into overlapping slabs (`psum_scatter` and `all_gather`). Per-iteration volume collectives over the host interconnect limit speedup on large scans (for example, 3.03× for CGLS and 2.89× for FISTA-TV on four PCIe V100S 32 GB GPUs for 50 iterations of 2,000-view `64 × 2560 × 2560` K11-52567; 3.34× on four NVLink H100 80 GB GPUs for 20 iterations of the 900-view 501³ walnut), and host startup limits speedup on short or small solves.

## Clusters and checkpointing

On a cluster managed by Slurm, either connect Studio or `tomojax mcp --connection NAME` using a `jobs = "slurm"` profile in `~/.config/tomojax/connections.toml` (submitting detached runs via `submit` and polling them with `jobs`), or run the CLI or Python inside a batch allocation requesting the GPUs and memory the dry-run plan reports.

To survive time limits, preemption, node failures or a cancel, give `reconstruct` or `align` a `checkpoint` directory (`checkpoint=DIR` in Python, `--checkpoint DIR` on `tomojax reconstruct` and `tomojax align`). Detached `process` and `slurm` jobs started via `submit` or Studio assign a checkpoint directory inside the job folder automatically. The run saves at loop boundaries once 10 minutes and 20 save durations have passed (at most 5% overhead), after each finished slab, and whenever it is stopped at a boundary by a `control` cancel, Ctrl-C, or `SIGTERM` on a direct Python/CLI run. A stopped run ends with a `canceled` error whose `checkpoint` field names the directory. Calling the same tool or command again with the same arguments, on the same input, resumes from the saved state and deletes the directory on completion; a different input or setting is refused, naming what differs.

Handles do not survive the server, so plan for another session to resume:

1. `save` the corrected or aligned scan to a file and run the long job from that path, with `checkpoint` in the project directory (or use `submit` on a `process` or `slurm` connection).
2. When a session finds unfinished work, `inspect` the project directory: its `checkpoints` lists checkpoint directories. `inspect` one to read the run (operation, method, settings, input file), the request that started it (its arguments and input provenance), when it was last saved and whether a running process holds it (`in_use`).
3. Repeat the request. The recorded `request` uses the worker's wire form (for example, `source: {"type": "path", "path": "..."}`); pass `source` as the path string when calling the MCP tool. If its source was a handle, rebuild the input the same way first (the provenance lists each step), so its digest matches. A worker or MCP `reconstruct` run with a destination path writes finished bands into `DIR/volume.nxs` and hard-links it to the destination on completion when both share a filesystem (or copies it across filesystems).

For standalone Slurm CLI scripts, run with `srun` so the signal reaches TomoJAX, pass `--signal=TERM@N` with `N` larger than one iteration plus one save (large volumes cannot save inside a 30 s `KillWait`), and pass `--requeue` and call `scontrol requeue "$SLURM_JOB_ID"` on exit `130`. Under `tomojax mcp`, use `submit` on a `process` or `slurm` connection for work that must survive disconnection or scheduler signals, or cancel an inline call with `control` before closing the server. A `SIGKILL` or lost node allows no final save: the run resumes from the last periodic save. Direct calls to `tomojax.recon.*` do not take `checkpoint`. See https://tomojax.dev/large-scans/#resume-a-run-after-a-kill for the full Slurm script and caveats.
