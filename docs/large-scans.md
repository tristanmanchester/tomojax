# Large scans and several GPUs

TomoJAX automatically streams projections from host memory and reconstructs volumes in slabs when a scan exceeds GPU memory, and backs large host arrays with temporary files when their working set will not fit in RAM. Loading raw data attaches a correction source. Direct reconstructions, alignment, backprojection, and saving read its detector rows or view batches on demand without holding the full corrected stack. An iterative solver holds its corrected input once (the full scan, or the contributing bands and their TV neighbors for axial FISTA) on the GPU, in host memory, or in a temporary file according to available space. For NumPy or JAX code that needs the whole array, `scan.held().projections` returns it. For long runs on a cluster, pass `checkpoint=` in Python, `--checkpoint DIR` on the CLI, or `checkpoint` to the worker or MCP server to save state to disk and [resume after a kill](#resume-a-run-after-a-kill).

## GPU allocator

Importing `tomojax` sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` unless you have set it yourself, so JAX allocates GPU memory on demand instead of reserving 75% up front. This leaves room for cuSolver, CuPy, and CUDA kernel workspaces. The JAX pool still caps at 75% of VRAM and retains freed blocks for reuse. Explicit `XLA_PYTHON_CLIENT_PREALLOCATE`, `XLA_CLIENT_MEM_FRACTION` (current; the older `XLA_PYTHON_CLIENT_MEM_FRACTION` is deprecated, and setting both raises an error), and `XLA_PYTHON_CLIENT_ALLOCATOR` settings take precedence. Import `tomojax` or set these variables before the first JAX operation. `tj.load` and `tj.load_frames` start the CUDA driver and open visible GPUs on a background thread while reading a scan, so set `CUDA_VISIBLE_DEVICES` or `JAX_PLATFORMS` beforehand. Before an unwatched, uncheckpointed compiled iterative solve runs, if allocator statistics show the largest free block is smaller than the program's new buffers, TomoJAX attempts to grow the pool in one region to avoid fragmentation.

Several TomoJAX processes can share one GPU on demand; set `XLA_CLIENT_MEM_FRACTION` in each process if you want fixed per-process caps (leaving headroom for CUDA contexts, kernels, cuSolver, and CuPy). If a process loses its CUDA context (for example from an illegal memory access or a cuFFT plan failure with a sticky illegal address), reconstruction stops instead of retrying as out of memory and raises `RuntimeError("The CUDA context is lost. Restart the process.")` with the underlying CUDA error attached as its cause. Restart the Python process (or the worker via `control` with `action="restart"` under `tomojax mcp`).

## What has to fit in host memory

TomoJAX uses available host RAM, including the job's memory limit, to choose between a resident array and an unlinked temporary file. A file-backed array is returned as a NumPy memmap.

| Array | Spills to a temporary file when |
| --- | --- |
| Corrected projections explicitly held in host memory | The output would leave less room than the batch workspace or one eighth of available RAM, whichever is larger |
| Host-slab volume (FBP, FDK, Fourier, independent axial SIRT/MLEM, cone SIRT/MLEM) | Volume exceeds half of available RAM |
| Multi-volume solver state (host-slab CGLS, FISTA-TV, accelerated cone SIRT) | Combined output and work volumes exceed half of available RAM |

Pass a raw scan from `tj.load` or `Frames.corrected(...)` straight to `tj.reconstruct` without calling `scan.held()`. Axial FBP and Fourier read the scan once in bounded detector-row blocks sized for available host memory and share those reads across GPUs; FDK requests guarded, rounded row windows per slab (adjacent windows can overlap across slabs or devices), and full-frame corrections such as `Paganin` read full frames before cropping. When a GPU needs a few rows from each view in a large block, CPU threads gather them into two pinned buffers of up to 16 MiB each, overlapping transfer with filling.

Axial FISTA samples separated detector rows across the scan to calibrate a slice trial or a whole volume. With ring correction, fitting those rows can require every view. When HDF5 stores each frame as contiguous, uncompressed pixels, TomoJAX gathers the sampled rows together in frame order (up to one eighth of available host memory per group, falling back to the ordinary row reader if one binned row exceeds that budget).

To avoid holding a second full volume in RAM or copying a temporary file afterward, either name a NeXus output file on the CLI/worker (direct-to-file slab writing applies to `fbp`/FDK and `fourier` when `--include-scan` and `--preview` are absent; iterative worker calls solve first and copy in blocks) or pass a writable `float32` memmap as `out=` in Python (see [Reconstruct a volume larger than the GPU](#reconstruct-a-volume-larger-than-the-gpu)).

Without `out=`, large host arrays spill to an unlinked temporary file. `scan.held()` logs the spill location; `tj.reconstruct` logs it and records the directory in `info["temporary_file"]`. Because the temporary file is unlinked, it disappears once the array is garbage-collected; save the result with `tj.save`.

Temporary files go in Python's standard temporary directory. A cluster job whose `TMPDIR` points to node-local disk uses that disk automatically. To choose another disk, set `TMPDIR` before starting Python. If the directory lacks enough free space, TomoJAX raises `MemoryError` listing the required size and free space. On Linux systems where `/tmp` is `tmpfs` (RAM-backed), point `TMPDIR` to a fast local disk before loading, or reduce size with `binning=` or `Frames.selected(...)`.

## What has to fit on the GPU

| Method | Projections | Volume |
| --- | --- | --- |
| FBP (parallel and laminography) | Read on demand by detector row (axial) or view batch (oblique) from a raw scan, or streamed from host memory | Switches to host slabs when the FP32 output exceeds 40% of free VRAM, including with a rolled detector, or whenever reading a raw projection source or writing `out=` |
| Fourier (axial parallel only) | Read on demand by detector row from a raw scan, from host arrays or memmaps by row slab, or directly on the GPU from a device-resident JAX array (unrolled detector) | Always built in host slabs |
| FDK (cone beam) | Read on demand by detector-row band from a raw scan, or from host memory when volume is in host slabs | Switches to host z-slabs when the FP32 output exceeds 40% of free VRAM, or whenever reading a raw projection source or writing `out=` |
| CGLS | Streamed when resident data and solver state exceed free VRAM | Switches to host slabs automatically for cone beam and CUDA linear Joseph parallel/laminography |
| SIRT and MLEM | Kept on the GPU when projections fit beside the working volumes (SIRT recomputes row weights per batch if both do not fit together); streamed in view batches (or detector-row bands on cone slabs) when they do not | Switches to host slabs automatically on independent axial parallel planes and cone-beam scans |
| FISTA-TV | Streamed under the same rule; host-volume sweeps keep a detector-row ring | CUDA Joseph switches unmasked ordinary TV to host slabs when resident state does not fit |
| SPDHG-TV | Streamed under the same rule, with its sinogram dual and weights in host memory | Five volumes on the GPU with TV enabled (iterate, data backprojection, three TV duals) or two with `tv_weight=0`, plus one view block and small workspace; raises `MemoryError` if it does not fit |

Set `stream = true` or `false` in `CGLSConfig`, `FISTAConfig`, or `SPDHGConfig` (`--config` TOML with an explicit `--method`, or Python `*Config`) to override automatic projection streaming (`FBPConfig`, `FourierConfig`, `SIRTConfig`, and `MLEMConfig` have no `stream` field). Streaming requires the standard batched operators (canonical detector grid; linear/cubic Joseph rather than exact ray integration).

What the large-volume paths hold in memory:

- **Iterative exterior fit (`exterior="cylinder"`):** before a truncated iterative solve starts, TomoJAX fits a coarse exterior model capped at 128 detector columns and rows (binned further if needed to fit available GPU memory), averages the fitted exterior in-plane at the angular resolution of the fitted views so few-view scans do not carry coarse-fit oscillations into the fine solve, and allocates one private copy of the projections to hold either the subtracted fit data (CGLS, SIRT, FISTA, SPDHG) or the additive background (MLEM). Auxiliary CuPy scratch is freed before the fine solve begins, and contained scans whose detector edges are zero skip this step. Set `exterior="zero"` in the method configuration to avoid the extra projection copy when no exterior modeling is needed.
- **Streamed CGLS** solves the equivalent normal equations and periodically recomputes the exact gradient to prevent drift. Host-slab CGLS keeps four host volumes (iterate, normal residual, search direction, normal image), plus held-out validation residual and projected-direction buffers during automatic split-half stopping. Parallel/laminography host CGLS reads measured views in batches while using a full detector stack's worth of GPU capacity for its sweep workspace; cone-beam slab sweeps stream projections through a detector-row ring.
- **Host-slab FISTA-TV** solves the same global objective, automatic noise-score calibration, stopping rule, and finite-iteration TV proximal as resident FISTA-TV (not independent slices), keeping three host volumes (iterate, extrapolate, gradient). Its exact TV halo adds `tv_prox_iterations` planes per side on the GPU, so very high `tv_prox_iterations` can still exhaust VRAM. Huber-TV, support masks, and multi-GPU FISTA-TV require a device-resident volume.
- **Private z-contiguous layout:** resident CUDA solvers convert the volume once at entry and exit, requiring one temporary volume copy. Single-device CUDA `tj.project`, `tj.backproject`, and `tj.Projector` calls (parallel, laminography, and cone beam) use that copy inside `jax.jit` and autodiff traces so traced projection and differentiation run at kernel speed; eager calls claim the compiled program's working memory for the copy and fall back to z-fast bands (parallel/laminography) or in-place `(z, y, x)` kernels when it does not fit, with identical results. Axial parallel projection streams 32 planes at a time and needs no copy.

See [memory measurements](measurements.md#large-volumes-memory-and-checkpointing) for peak VRAM across solvers on an 8 GB GPU.

## Plan and watch a long run

`--dry-run` resolves a run without starting it. It prints the method and why it was chosen, the grid, and the estimated memory against the memory available:

```bash
tomojax reconstruct scan.nxs --method cgls --dry-run
```

A run prints the same plan in one line as it starts. If it then runs out of memory, the error says what the plan needed and which options would shrink it. `--watch-dir DIR` rewrites central-plane PNGs in `DIR` whenever the solver emits previews (note that automatic axial and oblique FISTA band solves emit the assembled volume only at the end, without per-iteration band previews):

```bash
tomojax reconstruct scan.nxs -o recon.nxs --method cgls --watch-dir watch
```

## Resume an export

Rerun the same export command after a cancellation or hard kill. Slice directories, raw, and MetaImage exports from an unchanged file with a stable source identity continue from the last synced slab using the hidden `.partial` directory beside the destination (a handled write error such as a full disk cleans up `.partial` and starts fresh on retry). See [Continue an interrupted export](export.md#continue-an-interrupted-export).

## Resume a run after a kill

Pass `checkpoint=DIR` to `tj.reconstruct` or `tj.align`, `--checkpoint DIR` to `tomojax reconstruct` and `tomojax align`, or `checkpoint` to the worker's and MCP server's `reconstruct` and `align`, to save a run's state in `DIR`. You can also set `checkpoint = "DIR"` in a `--config` TOML file. If the run is killed by a scheduler time limit, preemption, or a node failure, run the same call again with the same directory, input, and settings. TomoJAX resumes from the saved state and returns what an uninterrupted run returns. `DIR` is created if absent and deleted when the call returns (for CLI commands, after all output files are written).

```python
recon = tj.reconstruct(scan, "cgls", iterations=200, checkpoint="recon.ckpt")
result = tj.align(scan, fit="translations", checkpoint="align.ckpt")
```

```bash
tomojax reconstruct scan.nxs -o recon.nxs --method cgls --iterations 200 --checkpoint recon.ckpt
tomojax align scan.nxs -o aligned.nxs --fit translations --checkpoint align.ckpt
```

Canceling a checkpointed run also saves it. Ctrl-C on the command line, `control` with `cancel` in the worker or MCP server, and `Control.cancel()` on a `progress.watch` finish the current iteration, slab, or step, save, and stop with `tomojax.errors.Canceled`, whose `checkpoint` attribute names `DIR` once the checkpoint is open; the CLI's JSON `error` record, the worker's error, and the MCP tool error carry the same `checkpoint` field. Canceling during initial CLI loading before the checkpoint directory is opened stops at once without a checkpoint path; canceling inside an open session outside a checkpointed loop leaves whatever was previously saved in `DIR`.

To find out what a checkpoint holds, inspect its directory: `tomojax inspect DIR`, `tj.inspect(DIR)["checkpoint"]`, or the MCP `inspect` tool. The report names the run (operation, method and settings, input file, TomoJAX version), how it was requested (the command line and its working directory, or the worker operation with its inputs' provenance), when it was created and last saved, each saved entry, its size, and whether a running process holds it. Inspecting a directory with the MCP `inspect` tool lists the checkpoints in its subdirectories.

What each run saves:

| Run | Saved state |
| --- | --- |
| Iterative solvers (`cgls`, `fista`, `sirt`, `spdhg`, `mlem`) | The iterate, every other array the next iteration reads (such as CGLS search direction and residual, or SPDHG primal and dual iterates), counters, stopping state, and the fitted exterior projection model when `exterior="cylinder"` applies. A resumed automatic FISTA uses the same TV weight and stops at the same update; host-slab FISTA saves its calibrated noise level and skips the probe backprojection on resume. Warm-start FBP or FDK volumes are not saved because the solver state supersedes them. |
| Host-slab volumes (`fbp`, `fdk`, and `fourier` slabs; independent-plane `sirt` and `mlem` slabs) | Each slab as it finishes; independent-plane `sirt` and `mlem` also save the solver state of the slab in progress (analytic `fbp`, `fdk`, and `fourier` have no intra-slab state). |
| `tj.align` (joint fits) | Each finished resolution level (volume, poses, and record), the volume, poses, damping, and step history within a level at Gauss-Newton step boundaries, and the poses during refinement. |

For automatic CGLS, the saved state includes the held-out views' residual alongside the iterate; for automatic SIRT, its stopping statistic. Each independent axial SIRT slab estimates its own discrepancy and can stop at a different sweep. The saved state retains the slab partition and finished slabs' diagnostics. The result lists each slab's z range, sweep count, and residual in `info["slab_stopping"]`; top-level `effective_iterations` is the largest sweep count across slabs, `termination` is `"iteration_limit"` if any slab reached the cap, and `early_stop` is `True` only when every slab stopped early. A coupled cone reconstruction uses one stopping test over all detector rows.

### Save schedule, time, and disk space

Iterative solvers and alignment become eligible to save at a loop boundary (an iteration, a ~0.25 s JAX chunk, or an alignment step) once both 10 minutes and 20 times the previous save duration have passed since the previous save, targeting at most ~5% periodic saving overhead (a slower save or a long step delays the next boundary). Finished slabs save as each slab completes, independently of that timer. Runs without `checkpoint=` take the unmodified code paths with no overhead. See [checkpoint measurements](measurements.md#large-volumes-memory-and-checkpointing) for measured overhead, save times, disk sizes, and host RSS on a synchrotron scan.

Each save writes a new `state-NNNNNN` directory of fsynced `.npy` files beside the previous entry, replaces `checkpoint.json` in one atomic rename (`os.replace`, fsynced), and then deletes the superseded entry. Budget disk space for one copy of the solver state, and up to twice that briefly while a save is written:

- **Iterative solver state:** CGLS saves iterate, search direction, and residual (two volumes and one projection-sized array, plus a gradient volume for CUDA CGLS), or three volumes (plus the held-out residual for automatic CGLS) for host-slab CGLS. Host-slab FISTA saves two volumes (iterate and extrapolate), and dense axial FISTA with reused gradients also saves its anchor image and full-data gradient; host SIRT saves one volume (two with acceleration); host MLEM saves one volume and its seen-voxel mask.
- **Finished slabs:** slabs of a volume held in memory or in an unlinked temporary file add one copy of the volume on disk. When `out=` is a writable memmap of a named file (`np.lib.format.open_memmap(...)`), TomoJAX flushes each finished slab to that file and records a CRC fingerprint in the checkpoint instead of copying the planes; if the file's planes later change, those slabs are recomputed. Direct NeXus output uses the same range flush, so a checkpoint waits only for the pages containing the finished slab.
- **Host memory:** saving copies one device array at a time to host memory. A resumed run keeps restored arrays larger than 1 MiB memory-mapped while the loop runs; those pages are reclaimable file cache, though Linux memory cgroups count them toward RSS.

### Signals, hard kills, and refused checkpoints

On `SIGTERM` inside a checkpointed loop on the main thread, TomoJAX finishes the current iteration, slab, or alignment step, writes a checkpoint, and raises `tomojax.errors.Canceled` with a message naming the directory. The CLI prints that message and exits with status `130`. `SIGTERM` outside a checkpointed loop (for example, while loading a scan) terminates the process as usual. In a background thread of your own program, `SIGTERM` is not intercepted and only periodic saves run. When driving `tomojax serve` directly, it handles `SIGTERM` by closing admission and canceling active jobs so checkpointed jobs save before exiting.

When Studio quits, the MCP client closes its input, or the MCP server receives `SIGTERM`, the worker cancels inline work on the connected machine. A checkpointed solve has up to 120 seconds to reach its next boundary and save. TomoJAX calls through MCP's `python` tool get the same grace period. Reconnect and repeat the call with the original input, settings and checkpoint to resume. To keep a job running after disconnect, use `submit` with a `process` or `slurm` launcher. [MCP long jobs](mcp.md#long-jobs-that-must-survive-a-kill)

On a hard kill (`SIGKILL`, a node failure, or a `SIGTERM` whose current step plus save runs past the scheduler grace period), no final save runs and the next run resumes from the last completed periodic or slab save. Because `checkpoint.json` is replaced atomically after the new entry is synced, a kill during a save leaves the previous entry intact, and any incomplete entry directory is deleted on the next open.

![Two timelines of a checkpointed job. In the first, a SIGTERM shortly before the time limit makes the run save and exit; the requeued job starts from that save. In the second, a hard kill stops the run between two periodic saves; the requeued job starts from the last periodic save and repeats the work done after it, shown in orange.](images/checkpoint-timeline.png)

A schematic of the two cases. An early `SIGTERM` costs no work. A hard kill repeats the work done since the last committed save (typically one save interval of 10 minutes or more, plus any step or save in progress).

```bash
# Run from a source checkout with `uv sync --group examples` (Matplotlib)
uv run --no-sync python examples/gallery/checkpoint_timeline.py checkpoint-timeline.png
```

TomoJAX refuses a checkpoint with `InvalidParameter` (a `ValueError` subclass) when:

- the directory holds another run's checkpoint (different operation, TomoJAX version, input digest, geometry, or settings such as method, config, explicit `devices=`, filter, or warm start; arrays above 4 million elements are digested from 8 evenly spaced slices along axis 0, raw scans loaded with `tj.load` or `Frames.corrected(...)` are digested from their input acquisition and correction recipe without fitting corrected detector rows first, and the error names what differs);
- the directory contains unrelated files without a `checkpoint.json`;
- a direct-output checkpoint has saved entries whose `volume.nxs` work file is missing;
- the checkpoint format version does not match; or
- another process holds the directory's file lock (`checkpoint.lock` via `flock`).

### Bit-level agreement and scope

A resumed run continues from the exact arrays and scalars the next iteration reads, so it matches an uninterrupted run bit for bit whenever repeated uninterrupted runs match (on CPU, and in every case checked on one GPU model). A resumed result can differ in the last floating-point bits when:

- you resume on a different GPU model, a different number of visible devices (when `devices=` is omitted; changing an explicit `devices=` argument changes the checkpoint fingerprint and is refused), or a different JAX or CUDA build;
- you run cone-beam alignment, whose CUDA pose-derivative kernel accumulates per-view column sums with floating-point `atomicAdd` (two uninterrupted runs on the same GPU can differ in the same way);
- free device memory changes between runs so a slabbed method picks a different slab partition, wherever a method's arithmetic depends on slab boundaries (slabs only partly covered by finished slabs are recomputed under the new plan); or
- chunked JAX automatic FISTA recomputes its seeded calibration inside the compiled program on resume, which matches bit for bit only when the device and build repeat that arithmetic identically.

In `tj.align`, step metrics of finished levels are restored from JSON as Python `float` values where an uninterrupted run holds NumPy `float32` scalars (equal values, different types).

`checkpoint=` is available on `tj.reconstruct`, `tj.align`, `tomojax reconstruct`, `tomojax align`, and the `reconstruct` and `align` operations in the worker and MCP server. A direct reconstruction (`fbp`/FDK or `fourier`) with an output path (and without `--include-scan` or `--preview`) writes each finished band into `DIR/volume.nxs` and publishes that file by hard link on completion when the destination shares its filesystem (another filesystem needs space for a copy). In TomoJAX Studio, remote `process` and `slurm` jobs automatically get a checkpoint directory inside the job folder for `reconstruct` and `align`. Inline jobs accept `checkpoint` in advanced settings; an interrupted or canceled job with a usable checkpoint offers **Resume** in Activity. Direct expert solver calls (`tomojax.recon.cgls`, `cgls_multires`, `fista`, `fbp_host`, `fdk_host`, `fourier`, and the other functions in `tomojax.recon`) do not expose `checkpoint=`. Direct axial center fits (`tj.align(scan, fit="center")` on eligible unposed, unrolled axial parallel scans without joint options, and `method="opposite-views"`) have no iterative loop to checkpoint.

### Checkpoint a Slurm job

Request an early `SIGTERM` before the wall-clock limit, launch TomoJAX with `srun` so the signal reaches the process, enable requeuing, and requeue on exit status `130`:

```bash
#!/bin/bash
#SBATCH --time=04:00:00
#SBATCH --signal=TERM@300
#SBATCH --requeue
#SBATCH --open-mode=append

# Add your cluster's partition, GPU, CPU, and memory directives above.
srun tomojax reconstruct scan.nxs -o recon.nxs --method cgls --iterations 500 --checkpoint recon.ckpt
status=$?
if [ "$status" -eq 130 ]; then
    scontrol requeue "$SLURM_JOB_ID" || exit 1
    exit 0
fi
exit "$status"
```

Set the `--signal=TERM@N` lead time `N` (in seconds) larger than one iteration (or slab) plus one save. Without `--signal`, Slurm sends `SIGTERM` at the time limit or on `scancel` and follows with `SIGKILL` after `KillWait` (commonly 30 seconds). Small solves finish a step and save within 30 seconds, but large host-slab volumes do not: writing three 57 GB CGLS volumes at ~1.3 GB/s takes roughly two minutes on top of the current iteration. If `SIGKILL` arrives before the save finishes, the checkpoint keeps the previous periodic save for the next run. `--requeue` makes the job eligible for Slurm requeuing on preemption or node failure (and on exit `130` via `scontrol requeue`), and `--open-mode=append` keeps output from all segments in one log file. Checking `scontrol requeue ... || exit 1` ensures a failed requeue marks the job failed instead of exiting 0, and exiting with `$status` preserves real failures. When driving cluster jobs from an AI agent, use MCP `submit` on a Slurm connection so the job runs outside the MCP session ([MCP long jobs](mcp.md#long-jobs-that-must-survive-a-kill)).

## Reconstruct a volume larger than the GPU

To avoid holding a second full volume in RAM or copying a temporary file afterward, write straight to a named NeXus file on the CLI/worker or pass a writable `float32` memmap via `out=` in Python.

On the CLI or worker, passing `-o volume.nxs` (or setting `path` in the worker/MCP, or running from Studio) streams finished `fbp`, FDK, and `fourier` slabs directly into the NeXus file when `--include-scan` and `--preview` are absent; several GPUs write disjoint slabs in parallel. (Iterative worker calls with `path` solve first and copy the completed volume in blocks.) Open the result afterward with `tj.load_reconstruction("volume.nxs")`:

```bash
tomojax reconstruct scan.nxs -o volume.nxs --method fbp
```

```python
import tomojax as tj

recon = tj.load_reconstruction("volume.nxs")
middle = recon.volume[recon.grid.nz // 2]
```

To write directly from Python into a NumPy array you manage, create a writable C-ordered `float32` memmap of a named file (`np.lib.format.open_memmap` uses C order by default) and pass it as `out=`. Whole-volume `out=` is supported by FBP, FDK, Fourier, cone CGLS/SIRT/MLEM, and CUDA Joseph parallel/laminography/cone CGLS and FISTA-TV. Automatic-weight FISTA-TV also writes whole volumes into `out=` on its independent axial and full circular laminography band paths, including on CPU. With `slices=`, other solvers can copy the requested planes into a matching buffer after solving. On Linux, finished axial slabs write directly to the named file (splitting blocks over 16 MiB into parallel 16 MiB writes through separate file descriptors), and several GPUs write disjoint slabs in parallel. On GPFS, unmapped NeXus output can outpace memory-mapped `out=` under multi-GPU contention (in rc19 benchmarks on Diamond V100S nodes, raw GPFS throughput was 6.4 GiB/s unmapped vs 1.7 GiB/s mapped, which made 4-V100S full Fourier faster via NeXus while `out=` remained 1–6 s faster in the other measured cases):

```python
import numpy as np
import tomojax as tj

scan = tj.load("scan.nxs")
grid = scan.grid
volume = np.lib.format.open_memmap(
    "volume.npy", mode="w+", dtype=np.float32, shape=(grid.nz, grid.ny, grid.nx)
)
recon = tj.reconstruct(scan, "fbp", out=volume)  # FDK for cone, FBP for parallel/lamino
volume.flush()
```

On macOS, direct NeXus reconstruction checks output collisions against live inputs automatically, while a caller-created `out=` memmap can be refused when the operating system cannot identify its backing file beside a live scan.

Input projections and `out=` must not overlap (including separate mappings of the same file). Completed slabs are written as they finish, so an interrupted run can leave partial data on disk (pass `checkpoint=` to resume from the last finished slab). Host-slab routes set `Reconstruction.info["host_slabs"] = True` and are not differentiable.

Geometry-specific slab behavior:

- **Cone-beam FDK:** processes z-slabs, filtering only the detector rows each slab projects onto. Use `fdk_host` with `FDKHostConfig(slices_per_batch=...)` for explicit slab depth (default uses about a third of free VRAM).
- **Axial parallel FBP and Fourier with an unrolled detector:** processes axial z-slabs (at most 8 slices for FBP), reading only matching detector rows. C-ordered `(z, y, x)` keeps xy-planes contiguous on disk.
- **Laminography and FBP with out-of-plane rotations:** processes z-slabs (sized to about half of free VRAM), streaming and filtering views per slab. Use `fbp_host` with `FBPHostConfig(slices_per_batch=...)` to override slab depth. A 1024³ laminography volume runs in [37 s on an 8 GB laptop GPU](measurements.md#large-volumes-memory-and-checkpointing).

### Stream raw frames directly into slabs

Open a raw scan with `tj.load` or `Frames.corrected(...)` and select the output planes on its grid with `slices=`. A contiguous range reads only the contributing detector rows for axial FBP and Fourier, including the extra rows reached by fitted shifts. FDK projects the corners of each band to find the detector rows it needs. Laminography and scans with fitted out-of-plane rotations may need the full detector even for a single slice. The two-dimensional filter couples detector rows before backprojection. FBP reads each native view batch once per slab. On a rolled detector it fits each horizontal line's cylinder from all views and reuses the fit across batches.

```python
import tomojax as tj
from tomojax.corrections import Rings

scan = tj.load_frames("scan.nxs").corrected(Rings())
middle = (scan.grid.nz - 20) // 2
volume = tj.reconstruct(scan, slices=range(middle, middle + 20))
tj.save("middle.nxs", volume)
```

Select planes on the resolved volume grid. `slices=5` or `--slices 5` returns plane 5 as a volume of depth one. Count from zero. Use `slices=slice(None, None, 5)` or `--slices ::5` for planes 0, 5, 10 and so on. A half-open `range` or `slice` selects a band. For example, `--slices 10:30` saves planes 10 through 29 and `--slices 10:30:2` saves every other plane in that band. Empty or out-of-bounds intervals fail validation. Omit the selection for the whole volume.

The returned grid records the first selected voxel center and the spacing between planes. Align once and pass the aligned scan to both trial and full reconstructions. Alignment can use `region=` and `AlignConfig(exclude_views=...)` to restrict the fit.

For absolute-data FISTA on an unposed, unrolled axial parallel scan, each detector row measures one image plane when their counts, vertical spacings and origins match. The default TV weight uses up to 256 evenly spaced views. Each contributes four groups of four adjacent rows across all columns. The groups shift between views to cover up to 64 heights across the detector. Detectors with 16 rows or fewer contribute every row. The solver measures noise and curvature in the corrected observations before fitting exterior attenuation. The row mean starts the step-size estimate for the in-plane operator, evaluated over all angles. A trial and the whole run use the same calibration.

With automatic weight, the solver divides the output into 32-plane bands anchored at the middle of the grid. The outer bands absorb end fragments shorter than 16 planes. Each band includes `tv_prox_iterations` extra planes on each side where available and applies 3D TV and the stopping rule within that enlarged band. Only its interior enters the output. The overlap approximates coupling across bands. The same slice comes from the same solve in a trial and in a whole volume. A sparse trial skips bands containing no requested plane. The result records each band's range, iteration count and stopping reason in `slab_stopping`.

On dense scans, a device-resident band can reuse the data gradient for up to eight updates. Between full measurements it projects the change in the image onto a rotating sample of angles. The projector and its transpose use the same rays. `loss_full_view_interval` reports the number of updates between full measurements. Intervening loss values use the sampled curvature. The solver evaluates all views on the last update and whenever a sampled update reaches the noise threshold. A scan that stays above that threshold runs to its iteration limit.

For a full circular laminography scan, an oblique ray can cross both a trial slice and distant material. Default FISTA-TV first fits the measured views at coarse resolution through the full depth. With `exterior="cylinder"` the coarse grid extends laterally to cover the ray paths, up to the continuation limit of 1.5 detector diagonals from the grid center. With `exterior="zero"` it ends at the requested grid faces. The coarse solve uses its own automatic stopping rule, including when you request a fixed number of native updates. Each native-resolution band fits the projections after subtracting the coarse contribution from the rest of the specimen. Its lateral margin covers the distance a ray can travel across the band, up to the edge of the coarse model. On a single CUDA GPU, the coarse starting image is packed once into the memory order the projector uses for successive updates. Only the requested field is written. This keeps fine structure just outside the field from appearing on the wrong plane at its edges. A trial reads the full detector and refines only the bands containing the selected planes. Adjacent bands blend their estimates over one coarse cell in depth. A trial at a band boundary uses both neighbors.

On a complete tilted orbit, two directions observe each measured spatial frequency away from the boundary of the missing cone. FISTA uses the maximum of that directional disagreement and an independent-noise floor to set the TV weight (from the fine-scale part) and the stopping score (from the full disagreement) at each depth. The background remains an estimate in the missing cone. `slab_stopping` records each band's weight, step-size bound, stopping score, and update count. The top-level weights and scores are medians over the returned bands. Partial arcs, varying ray inclinations, explicit TV weights, support masks, and per-view contrast use the whole-volume tilted-ray solve.

With explicit `tv_weight` and fixed iterations, the solver samples up to 16 evenly spaced rows for its contrast and step size. It holds the selected span plus `iterations * tv_prox_iterations` rows on each side, the full reach of the updates (zero rows when TV is off). A correction such as ring removal can still read every view of each required row. Positive objective tolerance with positive patience and explicit weight uses the full grid. Per-view contrast, per-view poses, a rolled detector, a nonmatching vertical grid, cone beam and laminography also need the full data for FISTA.

The worker and MCP server accept the same extents on `reconstruct` (`{"type": "middle", "count": 20}`, `{"type": "every", "stride": 5}`, or `{"type": "range", "start": 10, "stop": 30}`). Supply a NeXus `path` (and `force: true` to overwrite) to write the volume directly to disk without returning a handle. In Python, supply a writable float32 array or memmap with the selected output shape via `out=`.

## Reuse a fit in another job

A worker that advertises `fit_store` can keep fits beside a project's results.
Supply the same `fit_directory` when opening the scan in each job. The first
read fits the flat fields and any requested ring rows. A later read fits only
the missing rows. A repeated alignment restores the fitted geometry and
working image. Changing a correction reuses the earlier fits and computes new
ones from the changed step onward. Replacing an acquisition file or changing
its modification time also starts a new fit.

To see which scan and recipe produced a file, inspect it with
`tj.inspect(path)["record"]["made"]`. The worker writes this field when the
producing line supplies the result context. NeXus, OME-Zarr and TIFF carry it
in their metadata. Keep the processing sidecar with raw or MetaImage exports.
The [worker protocol](protocol.md#kept-fits-and-result-records) describes the
fields and the per-branch memory estimates used to size a job.

## Read one plane of a saved result

A saved volume can be larger than RAM. Index the plane you need after opening the file.

```python
import tomojax as tj

result = tj.load_reconstruction("volume.nxs")
plane = result.volume[result.grid.nz // 2]
```

TomoJAX format 2 stores native projection and volume arrays contiguously, so loading maps mappable contiguous arrays read-only and brings indexed pages into memory on demand (chunked or externally stored layouts fall back to reading the full array). The arrays and their metadata belong to the same open file generation if another process replaces its name. Saving transfers each array in tiles. A scan-free reconstruction records its source and geometry and leaves out the projection stack.

## Bin detectors finer than the grid

When the detector pixel pitch (divided by magnification in cone beam) is finer than the reconstruction voxel pitch, projectors trace more rays than the grid can resolve. `scan.binned(factor)` averages `factor × factor` pixel blocks, reducing detector samples by up to `factor²` and adjusting the detector center to match (remainder edge pixels are dropped). Iterative `tj.reconstruct` warns with the suggested factor whenever the detector is at least twice as fine as the grid. On the CLI, pass `--binning` to `tomojax correct`. On an unbinned FIPS walnut orbit in a November 2026 study, 2 × 2 binning made iterative reconstruction 3.5× faster with matching accuracy ([cone-beam and laminography measurements](measurements.md#cone-beam-ct-and-laminography)).

## Use several GPUs

Pass `devices=` in Python to choose which GPUs share a reconstruction. `jax.devices()` lists all visible devices.

```python
import jax
import tomojax as tj

scan = tj.load("scan.nxs")
recon = tj.reconstruct(scan, "fista", nonnegative=True, devices=jax.devices())
```

In the JSON Lines worker (`tomojax serve`) and MCP server (`tomojax mcp`), pass the device IDs reported by `status` (such as `["gpu:0", "gpu:1"]`) in the `devices` field of `reconstruct`, `project`, or `backproject`. Direct reconstructions use the visible GPUs by default. Studio jobs give FISTA and CGLS their reserved GPUs unless the recipe specifies placement. For a direct worker request, select several devices to distribute these iterative solves, `project` or `backproject`.

How each solver shares work:

- **Fourier, axial FBP and FDK** assign independent output bands to the selected GPUs. For oblique FBP with host projections, each GPU filters a share of the views and their partial slabs are summed. On a raw scan, axial FBP streams slabs of at most 8 slices through two workers per GPU (each slab fitting its cylinder exterior from its own rows and keeping a corrected row band on the GPU when it fits). On CUDA, Fourier gives each GPU a worker that overlaps reading its next slab's corrected rows (or device-resident JAX rows on an unrolled detector) with computing and writing the previous slab, compiles its kernels on zeros while the first rows are read on first use, and keeps its forward and inverse cuFFT plans across slabs and reconstructions. With a named NeXus output file or a named C-ordered `out=` memmap on Linux, GPUs write disjoint slabs in parallel. The low-level device functions `fbp` and `fdk` can also divide views and sum their partial volumes.
- **CGLS (`"cgls"`):** each GPU projects and backprojects its contiguous share of views against a full copy of the volume inside one `shard_map`, then all-reduces the gradient volume every iteration. On axial parallel scans, the CUDA backprojector assigns neighboring threads along each group's middle ray axis so different angular ranges take matching time.
- **FISTA-TV (`"fista"`):** each GPU projects its view share against a full copy of the volume, and automatic TV-weight calibration (`tv_weight=None`) generates and backprojects each noise-probe view on its owning device (on automatic axial FISTA band solves, each band solves one haloed slab and the common calibration probe runs on the first selected device without view splitting). For resident `float32` CUDA volumes of at least 64 MiB (when partitioning the longest axis gives each device an interior of at least `2 * tv_prox_iterations` voxels and a haloed slab smaller than the axis), a reduce-scatter (`psum_scatter`) sums each device's gradient slab with an overlapping `tv_prox_iterations`-voxel halo per side, each device runs the CUDA TV proximal on its slab with the full grid's step size, and an `all_gather` of the disjoint updated interiors restores the full iterate for the next projection and for checkpointing. Both parallel-beam and cone-beam FISTA use these paths. Smaller volumes, non-CUDA devices, or large `tv_prox_iterations` fall back to all-reducing the gradient and running TV on each GPU.

What limits multi-GPU scaling and capacity:

- **Interconnect bandwidth:** every CGLS or FISTA iteration moves volume-sized collectives across the GPUs. In pre-rc20 scaling studies, 4-GPU PCIe collectives on V100S took 18–20% of wall time (yielding 3.03× for CGLS and 2.89× for FISTA-TV), while 4-GPU NVLink H100 reached 3.34× on Walnut 1 FISTA-TV; see [multi-GPU scaling](measurements.md#multiple-gpus) for full timings.
- **Short or small solves:** on small volumes or low iteration counts, host preparation and dispatch take a larger fraction of wall time (see [multi-GPU scaling](measurements.md#multiple-gpus)).
- **Volume capacity and streaming:** in view-split reconstruction each GPU holds a full copy of the volume (or haloed axial band) and its view shard in VRAM, and `devices=` cannot be combined with host streaming (`ValueError`). Direct band solvers (FBP, FDK, and Fourier) require room for a slab on each active GPU.
- **Device selection** also applies to the matching worker and MCP operations. Joint alignment (including `tomojax align`) automatically shares large image solves across visible GPUs, distributing cubic CUDA backprojections by voxel slab in acquisition order, can use a second GPU during linearization, line search, and final pose refinement, and distributes per-view pose updates across visible GPUs on densely sampled scans. Set `CUDA_VISIBLE_DEVICES` to limit the cards available to any entry point.
- **Floating-point rounding and scope:** GPUs must belong to one process on one machine. Uneven view counts are padded with zero-weight trailing slots and summed globally before normalization and regularization so sharded weighted objectives and gradients match single-device sums over the reals ([view-sharding check](../formal/README.md#view-sharing)). Cross-device reductions still change floating-point addition order, so multi-GPU CGLS and FISTA can differ from single-GPU runs in the last `float32` bits (for example, `5.94 × 10⁻⁷` relative L2 on 4-GPU FISTA for K11-52567).
