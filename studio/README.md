# TomoJAX Studio

TomoJAX Studio is a native desktop workspace for tomography. A project on this computer records your scans, recipes, series, and results while its data stays on the machine you choose when creating the project. Each scan moves through a five-step recipe (**Load** → **Correct** → **Align** → **Reconstruct** → **Export**) with previews at every step, and one run executes the whole recipe as a single job.

![TomoJAX Studio in Process on a simulated scan of a watch movement, with the five-step recipe strip done and the Correct step selected. Its middle slice is split at the dragged line: on the Before side, ring artifacts circle the rotation axis and zinger streaks cross the slice; on the After side, with Remove zingers and Suppress rings switched on, they are gone.](../docs/images/studio-process.webp)

## Install and run

TomoJAX Studio runs on Linux `x86_64` and `aarch64` (for example an NVIDIA DGX Spark) with a working Vulkan driver, and on macOS 13 or later on Apple silicon. On Linux it also needs the keyboard library `libxkbcommon`, and on an X11 desktop `libxkbcommon-x11` (`libxkbcommon0` and `libxkbcommon-x11-0` on Debian and Ubuntu); desktop installations normally have both, and Studio names the one that is missing. On a Mac, a project on this computer reconstructs on the CPU. To reconstruct on a GPU, keep the project's data on a Linux machine and [connect to it](../docs/remote.md).

### Install a prebuilt wheel

Install `tomojax-studio` into the same environment as `tomojax` (use `cuda12` on an NVIDIA GPU, or `cpu` for CPU execution; `--prerelease=allow`, or `--pre` with `pip`, is needed while `1.0.0` is in release candidate):

```sh
uv venv --python 3.12
uv pip install --python .venv/bin/python --prerelease=allow "tomojax[cuda12]" tomojax-studio
.venv/bin/tomojax studio
```

On a Mac, install the `cpu` extra:

```sh
uv venv --python 3.12
uv pip install --python .venv/bin/python --prerelease=allow "tomojax[cpu]" tomojax-studio
.venv/bin/tomojax studio
```

The `tomojax-studio` wheels (`manylinux_2_28_x86_64`, `manylinux_2_28_aarch64` and `macosx_13_0_arm64`) bundle `tomojax-studio` and `tomojax-worker` with HDF5 and `zlib-ng` statically linked, so they require no Rust toolchain or system `libhdf5` package. The macOS wheel uses only libraries that come with macOS. Prebuilt wheels and standalone tarballs are also attached to each GitHub Release.

### Build from source

To build Studio from a source checkout, install Rust **1.99.1**, a C compiler, and the native build packages (`libhdf5-dev`, `libfontconfig1-dev`, `libxkbcommon-dev`, `pkg-config` on Debian/Ubuntu; or omit `libhdf5-dev` and build with `--features static-hdf5` when `cmake` is available):

```sh
uv sync --locked --extra cuda12 --dev
uv run --no-sync tomojax studio --build
```

On macOS, install the Xcode Command Line Tools and `cmake`, build with static HDF5, and start Studio with the launcher, which finds the build in `studio/target/release`:

```sh
uv sync --locked --extra cpu --dev
cargo build --locked --release --manifest-path studio/Cargo.toml -p tomojax-studio -p tomojax-worker --features static-hdf5
uv run --no-sync tomojax studio
```

The launcher forwards the active Python interpreter to Studio and checks source builds, the active environment's `bin/`, and `PATH`. Subsequent launches reuse the compiled or installed binary:

```sh
tomojax studio                        # open the start screen
tomojax studio /path/to/project       # reopen a saved project
tomojax studio /path/to/scan.nxs      # launch with an acquisition ready to import
tomojax studio --demo                 # create a demo project and simulate a scan in it
```

## Top bar and workspaces

The top bar keeps project and connection controls alongside four workspaces:

- **Project menu:** open **New project…**, **Open project…**, **Recent** projects, **Project settings…** (rename the project or change its location and results folder), **Show project folder**, or **Close project**.
- **Location chip:** shows **This computer** or the active SSH connection with its status and device or partition. Open it to inspect the **Interactive session** (used for previews and file reads, separate from queued job resources), change **Session resources…** on Slurm, **Browse files…**, **Log in again**, or manage **Connections…**. If you cancel pending session startup from the status bar, you can start the session again here or from the status bar while file browsing and detached jobs stay available.
- **Search commands**, **Keyboard shortcuts**, **Activity**, and panel toggles for the scan list and inspector sit at the right of the top bar.

| Workspace | Purpose |
| --- | --- |
| **Process** | Step through a scan's recipe (**Load**, **Correct**, **Align**, **Reconstruct**, **Export**), preview each step, manage shared recipes, and run or review scan series |
| **Explore** | Inspect reconstructed volumes as **Planes**, **3D**, or **Both**, take physical box and cursor measurements, fork a recorded recipe as a new variant, and export results |
| **Compare** | Compare two volumes **Side by side**, with a draggable **Split** curtain, or as a **Difference** map |
| **Jobs** | Follow running, queued, and finished jobs with live slice previews, per-view pose tables, convergence plots, and logs |

## Start a project and import data

Choose **Create a project** on the start screen (or **New project…** from the project menu). In the **New project** dialog, give the project a **Name**, choose **This computer** or a saved SSH connection (or choose **Add a connection…**), enter the **Results folder** on that machine, and select **Create project**. On **This computer**, enter the full path to the new project folder. On a remote connection, enter an existing parent folder; whether you type the path or choose it in the folder browser, Studio creates a subfolder with the project name inside it. Studio keeps the project file on this computer while scans and results stay on the machine you chose.

Add scans in the sidebar with **Add scans**, **Add a folder as a series**, or drag-and-drop. Derived volumes nest under the scan that produced them, and each row shows its content kind, format, and a status word (`Running`, percentage progress, `Queued`, `Paused`, `Failed`, `Stopped`, or `Missing`).

- **Referenced vs managed copies:** by default, Studio references files in place. Enable **Copy the scan files into the project** before importing to copy inputs under `inputs/` while leaving originals untouched. For header-driven formats such as Nikon `.xtekct` or SkyScan `.log`, copying brings along the whole acquisition folder. Reference HDF5 files that use external links, virtual datasets, or external raw storage in place.
- **Supported formats:** NXtomo/HDF5, Data Exchange, ESRF Bliss/EDF/PyHST, Nikon `.xtekct`, Zeiss `.txrm`, SkyScan logs, PSI cSAXS `.mat`, TIFF stacks, and numeric `.npy` arrays. For older TomoJAX rc6 datasets, install `tomojax==1.0.0rc7` and re-save them before importing.
- **TIFF stacks:** opening a TIFF file or a folder of TIFFs asks once **What do these images hold?** Choose **Projections** (and supply the rotation angles file, plus optional flat and dark fields) or **Slices of a volume** (with **Slice order**, optional **Voxel size**, and **Units of the values**). You can change the answer later from the file's row.
- **Fast initial preview:** standard NXtomo/HDF5 metadata and initial views load through `tomojax-worker` while the Python executor starts. For TIFF or vendor scans, Studio displays and lets you probe the first projection before full numerical statistics finish.

To try Studio without scan files on disk, choose **Try a demo project** on the start screen or launch with `tomojax studio --demo`. Studio creates a project under its data folder (`~/.local/share/tomojax/Demo projects` on Linux, `~/Library/Application Support/tomojax/Demo projects` on macOS) and simulates a phantom scan with ground truth. In any project, open **Search commands** (`Ctrl+K` / `⌘K`) and run **Configure simulation** to generate a synthetic scan.

## Create a project on another machine

Follow [Reconstruct a scan on another machine](../docs/remote.md) to set up SSH, install the matching TomoJAX environment, choose a results folder, and queue jobs on a workstation or Slurm cluster. Reopen the project folder on your laptop to inspect the finished volume.

## Process a scan with a recipe

Select a scan in the sidebar to open it in **Process**. Five cards across the top show the scan's recipe in order: **Load** → **Correct** → **Align** → **Reconstruct** → **Export**. Each card shows its status icon and a two-line summary (`Edited`, `Running`, done check, or a warning when required input is missing). The viewer toolbar switches between the views that fit the current step, and a folded **Display** line sits at the top of the inspector above the step's settings.

- **Load:** shows what TomoJAX read from the file (**From the file**: projections, angles, flat and dark fields, detector size, pixel size, and recorded geometry) and lets you choose **Parallel**, **Cone**, or **Laminography** under **Geometry**. If a scan lacks a value that TomoJAX cannot infer (such as a laminography tilt or cone-beam source distances), **Load** highlights the field with where to find it, marks the step on the strip, and disables Run until you enter the value. Switch between **Frames** and **Sinogram** in the viewer.
- **Correct:** turns raw detector counts into line integrals and runs ordered correction steps (**Remove zingers**, **Suppress rings**, **Retrieve phase**, and **Edit corrections as JSON** for custom pipelines). Switch between **Slice**, **Sinogram**, and **Frames** in the viewer and drag the vertical line to compare **Before** and **After**, which Studio fetches together at the displayed resolution. **Frames** shows the whole detector for one sample frame with per-frame corrections applied and skips cross-view steps (ring suppression and view rejection); a note below the image states when either is omitted. **Sinogram** reads only the rows needed for the selected detector row across all views. **Slice** reconstructs the middle plane on both sides (for raw frames, the before side applies flat- and dark-field calibration, and both sides reuse the same detector rows) and reads only the rows needed for that plane on unrolled axial parallel scans. Use **Sinogram** or **Slice** to judge ring suppression and view rejection. Repeated previews on an opened raw scan reuse its flat- and dark-field calibration.
- **Align:** choose a preset under **What to fix**: **Centre only** (fastest), **Centre and drift** (fits the centre and smooth per-view shifts), or **Everything** (adds axis tilt, detector roll, and per-view wobble). Open **Customise** to toggle individual shared and per-view terms. For centre-only fits, drag the **Centre of rotation, detector column** slider until edges are single and arcs disappear, then click **Use this centre for the scan** to store that column in the scan's **Load** settings so later runs open there. On unrolled axial parallel raw scans, the centre preview reads only the detector rows needed for that single plane and reuses the scan's flat- and dark-field calibration. For fits beyond the centre, click **Preview on a binned copy** to test the fit on a downsampled copy first; Studio fetches the before and after planes together at the displayed resolution alongside **Centre column**, **Largest shift**, and **Largest wobble**, and displays an **Out of date** notice if you change alignment settings afterwards. Switch between **Result**, **Sinogram**, and **Frames** in the viewer.

![The Align step with Everything selected and its preview on a binned copy of the watch scan: before the fit the balance wheel is smeared into arcs, and after it the wheels and their spokes are sharp.](../docs/images/studio-align.webp)

- **Reconstruct:** previews the middle slice as you change the method or solver settings, validates parameters against the worker, and shows the resolved **Plan** (method and voxel grid). Expand **Show advanced settings** for solver options and checkpoint folders.
- **Export:** writes the reconstructed volume as a NeXus file in the results folder (and lets you export to interchange formats from **Explore** once the volume finishes).

### Recipes and one-job runs

Edits you make in any step stay on that scan without changing other scans, and the **Recipe** chip beside the scan's name shows an **edited** badge. Open the **Recipe** menu to:

- **Revert to the recipe:** discard this scan's own edits.
- **Update `<recipe>`:** write this scan's settings back to the shared recipe (the menu tells you how many other scans use it).
- **Save as a new recipe:** name and save the current pipeline to reuse on other scans or series.
- **Use another recipe:** switch this scan to another saved recipe or back to **Defaults**.

The Run panel stays pinned at the bottom of the inspector and summarizes what one run will do: **Changed**, **Align**, **Writes**, **Size** (estimated from the planned or configured grid), **Takes** (from the last matching completed run), and **Runs on**. On a Slurm cluster, a run nobody has sized asks for one GPU's share of a GPU node, with at least the memory TomoJAX's plan estimates. On a Slurm cluster or multi-GPU workstation, choose **Change** beside **Runs on** to pick the partition, GPU count, CPU cores, memory, time limit, or additional Slurm options. Click **Run `<scan>`** (or press `Ctrl+Enter` / `⌘Enter`) to queue the whole recipe as one job. While that job runs, its live preview replaces the viewer image. When the recipe finishes and its scan is still selected, Studio opens the new volume in **Explore**.

When a raw-scan recipe uses only flat- and dark-field calibration and optional **Suppress rings** (no zinger removal, phase retrieval, beam hardening, radial distortion, view rejection, binning, or crop region), either no alignment or a **Centre only** axial fit, and a slab-supported reconstruction method (**FBP**, **Fourier**, **SIRT**, or **MLEM** on unposed axial parallel scans, or cone-beam **FDK**), Studio reconstructs directly from the raw file in detector bands without writing a full corrected projection stack. As each slab finishes, Studio reports the completed slab count, the expected total, and the estimated time left. If a **Centre only** fit is included, it reads only the detector rows needed to fit the centre before streaming the volume. Recipes outside those bounds run their correction, alignment, and reconstruction steps in order. In both cases, a run saves its volume once, with its geometry and correction record, and omits the corrected projections.

Changing a control supersedes any in-flight interactive preview while keeping the last image on screen until the new one arrives. On this computer, Studio runs one job at a time in its worker; you can reorder waiting jobs, inspect finished volumes, or prepare the next scan while a job runs.

## Run and review a series of scans

Click the folder icon beside **Add scans** in the sidebar (**Add a folder as a series**) to group a folder of scans that share one recipe. The series appears as a collapsible folder row in the sidebar with a progress bar and a count of finished scans and scans that need a look.

- **Progress and per-scan chart:** the top cards show counts for **Done**, **Running**, **Queued**, and **Need a look**, beside a per-scan chart switching between **Centre**, **Angular coverage**, and **Views** plotted relative to the series median.
- **Contact sheet:** switch thumbnails between **Middle slice** and **Sinogram**. Shift-click to select multiple scans. Scans that need attention carry a tag (**Run failed**, **Partial scan**, **Centre off**, or **Fewer views**).
- **Review worst first:** click **Review the N that need a look** to step through flagged scans in priority order. For each scan, choose **Pin to the neighbours' centre**, **Leave out** (or **Include again**), **Accept as it is**, or **Open this scan** to inspect it in detail. Then click **Rerun changed scans** to reprocess only the scans whose decisions changed.
- **Slurm arrays and folder watching:** choose the shared **Recipe** in the inspector, adjust how many scans run at once (`N scans at a time`) and click **Resources…** to configure the allocation, then run the series. On a Slurm connection, Studio submits the scans as one Slurm job array. Use **Pause series** / **Resume series** to hold or resume queued scans, and enable **Watch the folder** (off by default) to process newly arriving scans automatically while the project is open.

## Explore and compare volumes

Select a volume in the sidebar to open it in **Explore**. Three modes sit beside the volume's name: **Planes**, **3D**, and **Both**.

![The aligned watch movement in Explore using Both mode: the Axial plane through the balance wheel and hairspring, Coronal and Sagittal planes through its staff, and the 3D view clipped to the box drawn on the Coronal plane, with Show only the box switched on under Clip.](../docs/images/studio-explore-both.webp)

- **Planes:** shows one large zoomable plane beside the other two orthogonal planes, with axis-colored crosshairs, per-plane sliders, and physical scale bars. Expand **Display** to adjust the grayscale window, histogram, colormap (**Gray**, **Bone**, **Viridis**, **Magma**), or contrast inversion. Under **Measure**, switch between **Navigate**, **Distance**, and **Region** (or click **Draw a box**) to compute **Values in the box** (dimensions, mean, standard deviation, minimum, maximum, and valid samples) while **Cursor** reports **Position (X, Y, Z)** in physical units, **Voxel (X, Y, Z)**, and **Value**.
- **3D** and **Both:** **3D** fills the viewer with the GPU ray caster; **Both** places **Axial**, **Coronal**, **Sagittal**, and **3D volume** in a two-by-two grid. Under **Opacity and colour**, drag the three opacity handles (**Low values**, **Middle values**, **High values**) over the volume histogram or click **Auto**, choose a colormap, and tune **Overall opacity**. Under **Rendering**, switch between **Full** and **Brightest along the ray** and adjust **Lighting**. Under **Clip**, enable **Show only the box** to restrict the 3D view to the region box drawn on a slice. The 3D view arrives coarse in a fraction of a second and refines up to 64 million voxels while you hold still; while turning, it stays within the display's frame budget.
- **Provenance and variants:** above any volume produced by a recipe run, a read-only step strip shows the recorded settings and the source scan, recipe name, and timestamp (**Made from …**). Click any step on that strip to open the recorded recipe as a separate editable variant; a banner confirms you are editing a new variant, and clicking **Run as a new variant** writes a new volume while keeping the original intact.

| Interaction | Action |
| --- | --- |
| Drag in **3D** mode | Orbit the volume camera |
| Scroll wheel over a slice | Step through slices |
| Wheel in **3D**, Ctrl+wheel over an image, or Cmd+wheel on macOS | Zoom about the pointer, 1.2× per notch |
| Middle-button drag over a slice, or Shift-drag in **3D** | Pan |
| Click or drag in **Navigate** mode | Move linked crosshairs across orthogonal views |
| Double-click, **Fit image**, or `F` | Reset zoom and pan |
| `=` and `−` | Zoom in and out about the pane's center |
| `←` and `→`, `Page Up` and `Page Down`, `Home` and `End` | Step one image, ten images, or to the first or last |
| `Shift` with arrow keys | Turn or tilt the **3D** view 15° |
| `I`, `J`, `K`, `L` on a focused image (`Shift` to pan) | Move the cursor pixel by pixel; press `Enter` at measurement endpoints |
| **Distance**, then drag on a slice | Measure physical distance between sample centers |
| **Region**, then drag a box on a slice | Compute mean, standard deviation, and range of finite samples |

- **Pixel probe and zoom detail:** rest the pointer on a 2D pane to read the stored sample under it and its source row and column. Over a coarse overview, the readout notes how many stored pixels each sample stands for. On a large volume made by a run, a sagittal plane at overview resolution comes from the volume's side views, averaged over 2 × 2 × 2 or 4 × 4 × 4 voxels, and the readout says so; zoom in to read stored voxels. Zoom in to inspect finer detail; Studio fetches the visible region at the pane's resolution, down to individual source pixels.
- **Zoom and pan per image:** each scan and result keeps its own zoom and pan, saved with the project. One opened for the first time is fitted to its pane.
- **Measurements:** saved distance and region measurements stay tied to their asset, slice index, and physical coordinate frame, and reappear whenever you return to that slice.

### Compare results

Open **Compare** and pick **Left** and **Right** volumes in the inspector (or select two volumes in the sidebar). Pick **Axial**, **Coronal**, or **Sagittal**, then switch between three modes:

| Mode | Shows |
| --- | --- |
| **Side by side** | Both results locked to the same slice, zoom, and pan |
| **Split** | Left result on one side of a draggable curtain, right result on the other |
| **Difference** | Left minus right on a grayscale window symmetric around zero |

**Split** and **Difference** compare results on matching grids. Enable **Share display window** to lock both sides to one intensity range, or disable it to scale each side independently.

![Compare showing the watch scan reconstructed without alignment and after Everything was fitted, side by side on the same axial slice at 200%: the balance wheel's timing screws are smeared on the left and sharp on the right, with the hairspring's coils inside the rim.](../docs/images/studio-compare.webp)

## Activity and Jobs

The status bar shows the active foreground request (a preview, scan metadata read, file copy, image read, session startup, or running job) with its progress count and estimated time left when the worker reports them. Click **Cancel** to stop the displayed request. If you cancel pending interactive session startup, file browsing and detached jobs stay available and the status bar shows **Start session** to start it again. When several requests are active, click **+N more** to open **Activity** and see every active request.

Click **Activity** in the top bar from any workspace to open the Activity popover. It lists active interactive previews and file tasks (each with **Cancel**), then groups jobs into **Running now** (with live previews and progress), **Need attention** (failed, canceled, or interrupted jobs with recovery actions), and **Finished** (completed jobs from the session), and links to all jobs.

Open **Jobs** for the full history, nested task progress, active-time ETAs, live slice previews, and per-view pose tables. Expand **Details** on any job to inspect its convergence plots, captured settings, recorded warnings, and **Show log**. You can pause an inline solve at its next iteration, slab, or alignment step. For a batch job, Activity and Jobs show the scheduler state and the devices reported by the job. Cancel acts on the selected job even while the session executor waits in a queue.

## Project layout, recovery, and export

The manifest lives in the local project folder. Data paths below are relative to the project's results folder on its connection.

```text
project.tomojax.json   # assets, recipes, series, job records, provenance, and workspace state
inputs/                # managed source copies (when copying is enabled)
jobs/                  # immutable scripts, progress records, checkpoints, and published results
kept/                  # saved interactive previews
cache/                 # local viewer cache and registered TIFF stacks
```

- **Autosave and locking:** workspace state (active asset, recipe edits, slice indices, display window, 3D camera, clipping, comparison pair, measurements, and series decisions) saves atomically in the background. An OS file lock ensures only one Studio window writes to a project at a time. The manifest holds up to 32 MiB; if a write fails, the previous manifest stays intact and the status bar reports the error.
- **Managing assets:** rename results inline in the project tree, or remove unused entries from the project (files on disk remain untouched). Assets referenced by a queued or running job stay protected until that job completes or is canceled.
- **Session recovery:** process and Slurm jobs keep running after disconnection. Reopening the project retrieves their progress and results. Inline work, including jobs on this computer, ends with the worker session (giving a checkpointed inline solve up to 120 seconds to save when you quit). A canceled or interrupted solve with a usable checkpoint offers **Resume** in **Activity** or **Jobs**. If the scheduler cannot locate a job, **Abandon** leaves a cancellation request against that job's recorded identity.
- **Export:** save derived volumes from **Explore** as TomoJAX NeXus (`.nxs`), any supported interchange format (ImageJ TIFF, OME-TIFF, TIFF slices, raw, MetaImage, AmiraMesh, NeXus NXdata, or OME-Zarr 0.5), or registered NPY bundles for array-only previews. See [Export from Explore](#export-from-explore).

## Shortcuts, preferences, and environment variables

Press `Ctrl+K` (or `⌘K` on macOS) or click **Search commands** to run any command from the keyboard. Open **Keyboard shortcuts** (`Ctrl+,` / `⌘,`) and click **Record** to rebind keys (conflicts and reserved keys are flagged immediately). Keys without `Ctrl` or `Cmd` leave a focused text field alone, and `Esc` closes open menus and popovers.

| Default shortcut | Action |
| --- | --- |
| `1`–`5` | Switch recipe step (**Load**, **Correct**, **Align**, **Reconstruct**, **Export**) |
| `[` and `]` | Previous / next row in the sidebar |
| `Ctrl+Enter` / `⌘Enter` | Run the active scan's recipe |
| `Ctrl+K` / `⌘K` | **Search commands** |
| `Ctrl+,` / `⌘,` | **Keyboard shortcuts** |
| `A`, `C`, `S`, `V` | Axial, Coronal, Sagittal, or 3D volume view |
| `F`, `W` | **Fit image**, **Auto** display window |
| `I`, `J`, `K`, `L` (+ `Shift`) | Move cursor on a focused image (hold `Shift` to pan; `Enter` sets measurement endpoints) |
| `←` / `→` | Step images, or select scans on the series chart |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / redo display and navigation changes (never rewinds jobs or recipe edits) |

| Environment variable | Purpose |
| --- | --- |
| `TOMOJAX_STUDIO_PYTHON` | Python interpreter for `tomojax serve` (`tomojax studio` sets it). Without it, Studio uses the `python3` beside `tomojax-studio`, as in the environment a wheel installs into, then `python3` on `PATH` |
| `TOMOJAX_STUDIO_SLOWLINK` | Development override for the whole project. Fetch planes through the worker using a JSON array of relay arguments, or `[]` for a direct pipe. |
| `TOMOJAX_STUDIO_SETTINGS` | Override the preferences file path (recent projects and custom shortcuts) for isolated runs |
| `TOMOJAX_STUDIO_INPUT` | Project directory or acquisition path opened on startup |
| `TOMOJAX_STUDIO_LATENCY` | File to which Studio appends one JSON line per scroll, zoom, view key, turn of the 3D view, pan, other drag or pointer move over a 2D pane: milliseconds from the event's arrival in the window to the compositor's report that the first frame showing its result reached the screen (`present_ms`), and to that frame's encoding (`encode_ms`). A slice step counts once the new slice's pixels are drawn. `present_ms` is `null` where the platform gives no presentation time (X11, a Wayland compositor without `wp_presentation`). Each line also gives when the answering frame started (`start_ms`) and when its present call returned (`submit_ms`). `tools/measure_studio_latency.py` drives it in a nested Hyprland or, with `--live`, on an empty workspace of the current one; the `wayland_present` example measures the compositor alone |
| `WGPU_POWER_PREF` | `high` draws Studio on the discrete GPU of a laptop whose screen runs on the integrated one, which makes the 3D view sharper while it turns and keeps the discrete GPU powered, several watts, for as long as Studio is open. By default Studio draws on the GPU that drives the display |
| `TOMOJAX_WORKER_INDEX` | Package index (PyPI simple API) from which a connection downloads the Linux worker for a data host on another platform; default `https://pypi.org/simple` |

## Export from Explore

Select a volume and choose its output format under **Output** in **Explore**. **TomoJAX result (.nxs)** saves a result for reopening. For interchange ([Export a reconstruction](../docs/export.md)), choose a file or a parent directory and enter the options for that format. Leave an option blank to use the worker default. The crop and range fields accept JSON arrays. The worker shows the number of files, uncompressed bytes, and coordinates or calibration that the reader can recover. **Queue export** becomes available when the plan matches the current input and settings. Array-only results export as registered NPY bundles.

## Agents

A running Studio serves MCP tools that read and act on its window: an outline of what is on screen with a key for each control, actions on a control by its key, waiting for text, and a picture. `tomojax-studio control` calls them from a shell, and `tomojax-studio --no-window` runs Studio without a screen. See [Drive the Studio window](../docs/mcp.md#drive-the-studio-window).

## Verification

From the repository root, `just studio-check` runs formatting, Clippy, and the tests, and `just studio-verify` builds Studio. It captures the Start screen, each workspace of a small simulated project, the named scenes in [scenes.rs](crates/tomojax-studio/src/scenes.rs) (menus, project settings, each recipe step, the volume modes, a series and its review, the TIFF question, and the New project dialog), live **Process** steps with TomoJAX ready, the remote file browser, transfers, connection states, and seven Activity states from a worker using a test Slurm scheduler into `.artifacts/studio-snap/`. It fails on a missing, wrongly sized, or blank image; look at the images to judge a visual change. The underlying commands:

```sh
export RUSTUP_TOOLCHAIN=1.99.1
cargo fmt --all --manifest-path studio/Cargo.toml --check
cargo clippy --locked --manifest-path studio/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --release --locked --manifest-path studio/Cargo.toml --workspace
TOMOJAX_TEST_PYTHON="$PWD/.venv/bin/python" cargo test --release --locked --manifest-path studio/Cargo.toml --workspace -- --ignored
uv run --no-sync python tools/verify_studio.py --build
```

The pictures in this README and the repository README come from a real project on a simulated scan of the [watch movement](../examples/README.md#reproduce-the-readme-figures), and `just studio-gallery` makes them again. [studio_watch_scan.py](../examples/studio_watch_scan.py) traces a raw scan with gVXR: 600 views of 800 × 180 pixels with flat and dark fields, an off-centre rotation axis, a smoothly wobbling and drifting sample, detector columns that drifted after the flats were taken, and zingers. Studio then imports the scan, switches on **Remove zingers** and **Suppress rings**, runs the recipe once without alignment and once fitting **Everything** (FISTA-TV, about 9 minutes on an RTX 4070 Laptop GPU), and captures each picture with a live worker into `docs/images/studio-*.webp`. It needs a CUDA GPU, Blender 4.5 and the gVXR environment of the [benchmark README](../bench/README.md#watch-movement-phantom). The scan and project are kept in `--work` (default `.artifacts/studio-gallery`, about 2 GB) and reused; `--rebuild` makes the project again from the scan. `just studio-verify` keeps its small, fast capture set.

To run the same capture suite through the local worker at 1.2 MB/s and 54 ms round-trip delay, run this from the repository root.

```sh
TOMOJAX_STUDIO_PYTHON="$PWD/.venv/bin/python" \
TOMOJAX_STUDIO_SLOWLINK='["'"$PWD"'/tools/slowlink.py","--rate","1200000","--delay-ms","27"]' \
just studio-verify
```

Studio and its worker share a Cargo workspace. `studio-core` handles projects, recipes, series, the worker client, and previews. `tomojax-studio` renders the desktop. `tomojax-worker` serves files and manages the Python executor, using `tomojax-io` for storage and `tomojax-jobs` for job execution. `studio-core` builds without Rune, wgpu, or HDF5, so `cargo test --manifest-path studio/Cargo.toml -p studio-core` checks the protocol, manifest, recipe, series, and state-machine logic in seconds.

The `--ignored` suite exercises the live Python worker (preview supersession, validation, plans, pause/cancel boundaries, recipe runs, and durable saves), checks `tomojax-io`'s NeXus metadata reader against what `tj.load` and `tj.inspect` read from files TomoJAX writes, and checks GPU rendering pixels and opacity against analytic expectations.

Each checkout builds into its own `studio/target` unless `CARGO_TARGET_DIR` says otherwise. Give every worktree its own `CARGO_TARGET_DIR`: Cargo leaves a local package's path out of its artifact names, so two checkouts of this workspace sharing one directory overwrite each other's test binaries. The ignored tests that run TomoJAX need a Python with `tomojax` in `TOMOJAX_TEST_PYTHON` (and `TOMOJAX_STUDIO_PYTHON` for the ones started directly) and `tomojax-worker` built in the same target directory; they stop at once and say which is missing.

To see what an input sequence looks like over time, `uv run --no-sync python tools/replay_studio_input.py SCRIPT.json --out DIR` replays a Rune input script (drags, mouse wheel and trackpad scrolls, keys) through a release Studio in real time on a simulated project. It writes a strip of the frames and each frame's CPU time.

Studio also supports headless offscreen rendering through the same scientific compositor:

```sh
TOMOJAX_STUDIO_INPUT=/path/to/project studio/target/release/tomojax-studio \
  --snap /tmp/studio.png --size 1440x900 --scale 2 --at 1.0
```

See [DESIGN.md](DESIGN.md) for the visual system and [ARCHITECTURE.md](ARCHITECTURE.md) for ownership and persistence boundaries.
