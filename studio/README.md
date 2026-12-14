# TomoJAX Studio

TomoJAX Studio is a native Rust/[Rune](https://github.com/anomalyco/rune) desktop workspace for tomography—local on your workstation or connected over SSH to a remote GPU server or Slurm cluster. Keep persistent projects on your computer while large scan files and reconstructions stay where your data lives. Build multi-way **Recipes**, run anything from a 20-slice interactive preview to a whole-scan Slurm array, compare results side by side or with difference maps, explore volumes in linked **Planes** and GPU **3D** ray casting, and work alongside your own Claude Code or Codex in the embedded agent panel—with complete provenance on every result.

![TomoJAX Studio on a simulated scan of Calibre 11.5: the scan's page with the run said as a sentence, the recipe's steps as chips, and the results the runs made in a table below.](../docs/images/studio-scans.webp)

## Install and run

TomoJAX Studio runs on Linux `x86_64` and `aarch64` (for example an NVIDIA DGX Spark) with a working Vulkan driver, and on macOS 13 or later on Apple silicon. On Linux it also needs the keyboard library `libxkbcommon`, and on an X11 desktop `libxkbcommon-x11` (`libxkbcommon0` and `libxkbcommon-x11-0` on Debian and Ubuntu); desktop installations normally have both, and Studio names the one that is missing. On a Mac, a project on this computer reconstructs on the CPU. To reconstruct on a GPU, keep the project's data on a Linux machine and [connect to it](../docs/remote.md).

### Install a prebuilt wheel

Install Studio and TomoJAX together with [uv](https://docs.astral.sh/uv/getting-started/installation/) and **Python 3.12–3.14**. The examples select 3.14 because Python 3.15 lacks a compatible CuPy wheel for CUDA 12.

On Linux with an NVIDIA GPU, run these commands in a new directory.

```bash
uv venv --python 3.14
source .venv/bin/activate
uv pip install "tomojax[cuda12]" tomojax-studio
tomojax studio
```

On a Mac or a CPU-only Linux machine, use the `cpu` extra.

```bash
uv venv --python 3.14
source .venv/bin/activate
uv pip install "tomojax[cpu]" tomojax-studio
tomojax studio
```

The `tomojax-studio` wheels (`manylinux_2_28_x86_64`, `manylinux_2_28_aarch64` and `macosx_13_0_arm64`) bundle `tomojax-studio` and `tomojax-worker` with HDF5 and `zlib-ng` statically linked, so they require no Rust toolchain or system `libhdf5` package. The macOS wheel uses only libraries that come with macOS. Prebuilt wheels and standalone tarballs are also attached to each GitHub Release.

### First run with a demo project

To verify your installation without scan files on disk, click **Try a demo project** on the start screen or run:

```sh
tomojax studio --demo
```

Studio creates a demo project, simulates a phantom scan with ground truth, and opens its page under **Scans**. Click **Run** (or press `Ctrl+Enter` / `⌘Enter`) to run the default recipe, then click **Open** on the finished row in **Results** to inspect the volume.

### Build from source

To build Studio from a source checkout, install Rust **1.99.1**, a C compiler, and the native build packages (`libhdf5-dev`, `libfontconfig1-dev`, `libxkbcommon-dev`, `pkg-config` on Debian/Ubuntu):

```sh
uv sync --locked --extra cuda12 --dev
uv run --no-sync tomojax studio --build
```

`tomojax studio --build` builds into `studio/target` (ignoring `CARGO_TARGET_DIR`) without extra Cargo features. To omit `libhdf5-dev` on Linux when `cmake` is available, invoke Cargo directly with `--features static-hdf5` (the same command shown for macOS below). On macOS, install the Xcode Command Line Tools and `cmake`, build with static HDF5, and start Studio with the launcher, which finds the build in `studio/target/release`:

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

The top bar keeps project and connection controls alongside three workspaces:

- **Project menu:** sits on the left after the scan-list sidebar toggle. Open **New project…**, **Open project…**, **Recent** projects, **Project settings…** (rename the project or change its location and results folder), **Show project folder**, or **Close project**.
- **Location chip:** shows **This computer** or the active SSH connection with its status and device or partition. Connection states share one color and plain wording across the location chip, **Connections**, and a banner across the top of the project. An expired login (**Log in…**), a closed connection (**Retry now**), or a results folder still to choose (**Choose results folder…**) appears in the banner as a next step, while a refused or lost connection or a mismatched TomoJAX version (**Set up TomoJAX…**) appears as a connection failure. Open the chip to inspect the **Interactive session** (used for numerical runs in the session, separate from queued job resources; file browsing, stored image reads, and detached job tracking run through the file worker even while a Slurm session is pending or stopped), change **Session resources…** on Slurm, **Browse files…**, **Log in again**, or manage **Connections…**. If you cancel pending session startup from the status bar, you can start the session again here or from the status bar while file browsing and detached jobs stay available.
- **Ask about this**, **Search commands**, **Keyboard shortcuts**, **Activity**, and the inspector panel toggle (hidden on the full **Activity** page) sit at the right of the top bar.

| Workspace | Purpose |
| --- | --- |
| **Scans** | A scan's page with its run and its results, each result's own page, and comparisons of the results you tick |
| **Recipes** | Build recipes as lists of steps, each done one or more ways |
| **Overview** | Every scan as a row and every result its recipe makes as a column, with one run for everything not yet made |

**Activity** in the top bar lists running and finished runs, and **View all activity** opens the full history.

## Start a project and import data

Choose **Create a project** on the start screen (or **New project…** from the project menu). In the **New project** dialog, give the project a **Name**, choose **This computer** or a saved SSH connection (or choose **Add a connection…**), enter the results folder on that machine, and select **Create project**. On **This computer**, leaving **Results folder on this computer** blank uses the folder named after the project shown in the field's placeholder, or select **Choose…** to pick a folder in the system dialog. On a remote connection, enter an existing parent folder; whether you type the path or choose it in the folder browser, Studio creates a subfolder with the project name inside it. Studio keeps the project file on this computer while scans and results stay on the machine you chose.

![Studio start screen with options to create or open a project or try the demo.](../docs/images/studio-start.webp)

Add scans in the sidebar with **Add scans**, **Add a folder as a series**, or drag-and-drop (local projects only; on a remote project, use the remote file browser or **Copy from this computer**). In **Add scans**, hidden dotfiles stay out of sight, files Studio does not open as scans are dimmed, Nikon and Zeiss files show their format, **Recent folders** sit on their own row, and you can select several files before clicking **Add N scans** (or **Add this folder**). Derived volumes nest under the scan that produced them, and each row shows its content kind, format, and a status word (`Reading`, `Running`, percentage progress, `Queued`, `Paused`, `Failed`, `Stopped`, or `Missing`).

- **Referenced vs managed copies:** by default, Studio references files in place. Enable **Copy the scan files into the project** before importing to copy inputs under `inputs/` while leaving originals untouched. For header-driven formats such as Nikon `.xtekct` or SkyScan `.log`, copying brings along the whole acquisition folder. Reference HDF5 files that use external links, virtual datasets, or external raw storage in place.
- **Supported formats:** NXtomo/HDF5, Data Exchange, ESRF Bliss/EDF/PyHST, CWI FleX-ray, Nikon `.xtekct`, Zeiss `.txrm`, SkyScan logs, PSI cSAXS `.mat`, and TIFF stacks (the worker also displays registered `.npy` array bundles created from saved results, though standalone `.npy` files are not scan acquisitions). For older TomoJAX rc6 datasets, install `tomojax==1.0.0rc7` and re-save them before importing.
- **TIFF stacks:** opening a TIFF file or a folder of TIFFs asks once **What do these images hold?** Choose **Projections** (and supply the rotation angles file, plus optional flat and dark fields) or **Slices of a volume** (with **Slice order**, optional **Voxel size**, and **Units of the values**). Selecting an imported TIFF stack on **Scans** also shows its images and this question, and you can change the answer later from the file's row.
- **Fast initial preview and full read:** standard NXtomo/HDF5 metadata and initial views load through `tomojax-worker` while the Python executor starts, reading acquisition files without taking HDF5's file lock so files held for writing remain readable. Choosing an HDF5 file to add as a scan names any parts that cannot be opened yet. For TIFF or vendor scans, Studio displays and lets you probe the first projection before full numerical statistics finish. TomoJAX's full inspect always runs automatically after the quick header read; while either runs, the scan shows **Reading** and the viewer shows **Reading the file…**. On a raw scan with flats or darks, the frame slider names the frame kind as you step through (`Projection 12 / 1441`, `Flat 3 / 38`, or `Dark 1 / 20`).

To create a demo project later, choose **Try a demo project** on the start screen or run `tomojax studio --demo` (stored under `$XDG_DATA_HOME/tomojax/Demo projects` — defaulting to `~/.local/share/tomojax/Demo projects` — on Linux, or `~/Library/Application Support/tomojax/Demo projects` on macOS). In any project, open **Search commands** (`Ctrl+K` / `⌘K`), run **Configure simulation** to open the simulation form, and click **Queue simulation** to generate a synthetic scan.

## Create a project on another machine

Follow [Reconstruct a scan on another machine](../docs/remote.md) to set up SSH, install the matching TomoJAX environment, choose a results folder, and queue jobs on a workstation or Slurm cluster. Reopen the project folder on your laptop to inspect the finished volume.

## Run a scan's recipe

Select a scan in the sidebar to open its page under **Scans**. If two or more eligible scans are ticked in the sidebar, choosing a recipe reassigns all ticked scans and clicking **Run** runs all of them; otherwise changes and runs apply to the open scan. The heading names the recipe the scan uses, and the run reads as one sentence:

> Run **Usual treatment** on **the middle 20 slices** as far as **the end** in **the session**

Click any bold part to open its choices in a menu below the word (with a line explaining each option, without pushing the page down):

- **Recipe:** the recipe this scan runs. Every scan picks one; a scan that needs different settings picks another recipe or chooses **New recipe…** from the menu to make a copy for the targeted scan or ticked scans.
- **How much:** **the middle** `n` slices, **every** `m`th slice, **slices** `a` to `b`, or **the whole scan**.
- **How far:** **the end** of the recipe, or the step a run stops after. A run that stops at a correction makes corrected detector rows; one that stops at **Align** makes the fitted values with its slices reconstructed by the direct method. The step chips under the sentence set the same stop.
- **Where:** **the session** runs while Studio is connected. **The queue** uses the connection's job launcher. On **This computer** or an `inline` connection, keep Studio connected until the run finishes. Queued runs on `process` and `slurm` connections continue after Studio closes.

The line under the sentence says how many results the run makes, how many of them exist already, about how much it writes (accounting for the recipe's binning, crop, view selection, and a full-turn parallel scan's widened grid around an off-center rotation axis, saying "at least" before any run finds the axis), and how long the last run like it took. If the scan still needs a geometry or other input before it can run, that line carries a warning mark and points to **Geometry**. **Run** (or `Ctrl+Enter` / `⌘Enter`) starts the run and stays on the scan page so you can watch the **Results** table; it makes only the results that do not exist yet, so asking again for a result already made finds it instead of making it twice. When a queued run would take longer than the time limit asked for, a warning says so before you run it.

**What was read** on the right shows what TomoJAX read from the scan's file (projections, angles, flat and dark fields, detector size, pixel size, and geometry). Pixel sizes are shown in readable metric units such as `0.54 µm`, or **Not recorded in the file** when the file records none, in which case slice positions are given in pixels. Before TomoJAX has read the file, **Geometry** says the file has not been read yet and selects nothing. A raw HDF5 scan whose frames are outside TomoJAX's recognized projection layouts shows **Not recorded** under **Geometry**, even on a remote connection before a session starts. Choose **Parallel**, **Cone**, or **Laminography** under **Geometry**, and enter a laminography tilt or cone-beam source distances when the file does not record them; Studio asks for a geometry before any run that aligns or reconstructs. Under **Centre of rotation**, Studio shows a center as found only once an alignment has found one (to a hundredth of a column); on a full turn, the center step warns if opposing rays disagree (`agreement < 0.5`), as when a laminography scan is opened as parallel. Pin that column or type one so later runs use it instead of fitting it again, placed in the units TomoJAX loads the scan in. The center belongs to the scan, not to a recipe, so to sweep several centers type each column in turn and run a trial: each result is named by its center, such as `Usual treatment · centre at column 150`, and **Flip through** in **Compare** steps between them.

**Results** at the bottom of the page lists everything the scan's runs made or are making: each result's name, how much of the scan it covers, how far through the recipe it went, when it was made, its size, and its state. When a recipe changes and a new run makes another result for the scan, Studio names the new result by what differs (for example `Usual treatment · with Suppress rings`, `Usual treatment · Joint alignment`, `Usual treatment · Align changed`, or `Usual treatment · centre at column 150`), and writes result files without spaces or middle dots. In a narrow view (such as when the agent panel is open), **How much** and **How far** stack under the name while **Made** and **Size** stay in the result's own record. **Open** shows a result on its own page; **Stop** cancels the job still making it.

## Build a recipe

**Recipes** lists the project's recipes; a new project starts with **Usual treatment** (flat and dark fields, the center of rotation, and the reconstruction TomoJAX picks for the scan). Choose a recipe to edit it:

- **Add a step** opens the worker's catalog of corrections, alignment, and reconstruction, offering only operations not already in the recipe. A step joins the recipe where it belongs: TomoJAX applies corrections in the order of what they act on, so **Move up** and **Move down** move a step only among steps of its kind.
- Switch a step off to leave it out of every run, or turn on **Keep output** to write what the step makes even when a later step uses it.
- A step can be done more than one way. **Add another way** copies the last way that has settings; **Add a way that skips it** makes leaving the step out one of the ways. Method choices carry a one-line explanation, and setting hints name their defaults. With several ways, the step shows them side by side as a table, with the settings in which they differ marked, so that four ways with many settings still fit on screen. **Show all `n` settings** lists the step's configurable settings including defaults (excluding advanced, run-controlled, and structured fields). Studio warns when two ways are identical before a run makes duplicate results.
- **Vary** on a number setting gives it several values (**Values, separated by commas**), and **Make one way per value** turns each value into a way, such as one reconstruction per iteration count.
- **What a run makes** counts enabled combinations of ways (turning on **Keep output** on an intermediate step publishes additional intermediate results). Untick a combination to leave it out of every run.
- **Duplicate** copies a recipe under a new name, so that one scan can try a change without changing the others.
- Removing a step or way, or deleting a recipe, shows a bar with **Undo** so you can put it back.

![The watch's recipe with its Align step open on two ways, no alignment and Everything, side by side as a table with the settings in which they differ marked.](../docs/images/studio-recipes.webp)

## Run and review a series of scans

Click the folder icon beside **Add scans** in the sidebar (**Add a folder as a series**) to group eligible scan files directly inside a chosen folder (nested subdirectories are skipped) under one shared recipe. The series appears as a collapsible folder row in the sidebar with a progress bar and a count of finished scans and scans that need a look.

- **Progress and per-scan chart:** the top cards show counts for **Done**, **Running**, **Queued**, and **Need a look**, beside a per-scan chart switching between **Centre**, **Angular coverage**, and **Views** plotted relative to the series median.
- **Contact sheet:** switch thumbnails between **Middle slice** and **Sinogram**. Shift-click to select multiple scans. Scans that need attention carry a tag (**Run failed**, **Partial scan**, **Centre off**, or **Fewer views**).
- **Review worst first:** click **Review the N that need a look** to step through flagged scans in priority order, using the previous and next buttons in the inspector to move back or forward. For each scan, choose **Pin to the neighbours' centre**, **Leave out** (or **Include again**), **Accept as it is**, or **Open this scan** to inspect it in detail. Click **Rerun changed scans** to queue every non-excluded scan without an active run whose expected result keys are missing (including newly pinned centers and previously unrun scans).
- **Slurm arrays and folder watching:** choose the shared **Recipe** in the inspector and click **Resources…** to configure the allocation, then run the series. On a Slurm connection, adjust how many scans run at once (`N scans at a time`) and Studio submits the scans as one Slurm job array; other launchers run one scan at a time. Use **Pause series** / **Resume series** to hold or resume queued scans, and enable **Watch the folder** (off by default) to process newly arriving stable files automatically while the project and backend are open.

![Series review with two flagged scans, the chart of center estimates, and actions to pin a center, leave out a scan or accept it.](../docs/images/studio-series-review.webp)

## Look at a result

A result opens on its own page under **Scans**. The heading says how much of which scan it is and how far it went. The panel beside the image reads from the result's own record, so it stays right after the recipe changes or is deleted:

- **This result:** how much, how far, when it was made and in how long, where it ran, and its size.
- **Settings that made it:** each step and the way it was done. **View everything that made this** replaces the short list with every setting, **Found for this scan** (including **Centre of rotation** as a detector column when the detector is known), and **Where and when** (start time, duration, device or partition, TomoJAX version, and file path); click **Hide the full record** to close it.
- **Run the whole scan like this** (for a result of part of a scan) queues the recorded recipe steps with the trial's scan-opening settings, including its geometry and pinned center. Studio estimates the output size before submission and reuses an existing whole-scan result with those settings.
- **Use these settings as the recipe** makes these settings the recipe the scan runs: a recipe already in the project with the same steps, or a new one.
- **Delete** removes the result and its file after you confirm. Both locally and on a remote computer, Studio refuses to delete any file outside the project's results/data folder or referenced by active work.

A result added from another project or folder without its source scan keeps the record TomoJAX wrote into its file. Its page shows what made it and omits the rerun, adopt, and delete controls; to run that scan again, open the scan's own project.

![Three linked slices through aligned Calibre 11.5. The expanded result record shows the correction, alignment and FISTA-TV settings.](../docs/images/studio-result.webp)

A volume shows as **Planes**, **3D**, or **Both**:

![Planes mode with linked axial, coronal and sagittal slices through Calibre 11.5.](../docs/images/studio-explore-planes.webp)

![3D mode showing clipped Calibre 11.5 and its opacity curve.](../docs/images/studio-explore-3d.webp)

![Both mode shows the axial plane through the balance wheel and hairspring, coronal and sagittal planes through its staff, and the clipped 3D volume.](../docs/images/studio-explore-both.webp)

- **Planes:** shows one large zoomable plane beside the other two orthogonal planes, with axis-colored crosshairs, per-plane sliders, and physical scale bars in readable metric units (such as `µm` or `mm`, or pixels when no pixel size is recorded; headings omit the pixel pitch when none is recorded). Expand **Display** to adjust the grayscale window (**Minimum** and **Maximum** apply on Enter or when focus leaves the pair of fields, with **Auto** beside them and the window shaded with edge markers on the histogram), color map (**Grey**, **Bone**, **Viridis**, **Magma**), or contrast inversion. Under **Measure**, switch between **Navigate**, **Distance**, and **Region** (or click **Draw a box**) to compute **Values in the box** (dimensions, mean, standard deviation, minimum, maximum, and how many voxels have values) while **Cursor** reports **Position (X, Y, Z)** in physical units, **Voxel (X, Y, Z)**, and **Value**.
- **3D** and **Both:** **3D** fills the viewer with the GPU ray caster; **Both** places **Axial**, **Coronal**, **Sagittal**, and **3D volume** in a two-by-two grid. Under **Opacity and colour**, drag the three opacity handles (**Low values**, **Middle values**, **High values**) over the volume histogram or click **Auto**, choose a colormap, and tune **Overall opacity**. Under **Rendering**, switch between **Full** and **Brightest along the ray** and adjust **Lighting**. Under **Clip**, enable **Show only the box** to restrict the 3D view to the region box drawn on a slice. The 3D view draws a coarse pass first, adapts its sampling to target the display's frame-time budget while turning, and refines up to 64 million voxels when you hold still.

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

## Compare results

Tick two or more volume results in the sidebar to compare them side by side, up to eight at once (mixed scan/result ticks and non-volume intermediates do not open Compare). Tick two or more scans instead to compare one named volume result across them; **Each scan's result** in the inspector chooses which result (scans missing that result are omitted). The panes share one slice, one zoom, and one display window, so only what made the results differs; **Auto** and the display histogram span every compared result. Where a result covers only part of a scan, its pane shows the same place in the scan as the others, and says **Not in this result** away from its slices. **Clear ticks** at the foot of the sidebar leaves nothing ticked while keeping the open result on screen, so the next results you tick start a fresh comparison.

| Mode | Shows |
| --- | --- |
| **Side by side** | Every ticked result at once, in a grid of up to two rows |
| **Flip through** | One result at a time, stepped with the strip under the image or the left and right arrow keys; **Play** flips on its own |
| **Difference** | One result minus another, chosen under **Difference** in the inspector, with a scale on a grayscale window symmetric around zero; both must share a grid |

![Compare showing the watch scan reconstructed without alignment and after Everything was fitted, side by side on the same axial slice: the balance wheel's timing screws are smeared on the left and sharp on the right, with the hairspring's coils inside the rim.](../docs/images/studio-compare.webp)

## Overview

**Overview** shows every scan as a row and every result its recipe makes as a column, with when each scan was added and the center found for it. Each scan counts results from its own recipe and shows a dash (`—`) where a column belongs to another recipe. A cell says **Ready** (click to open the result), the progress of the job making it, **Waiting**, **Last seen being made** (after reopening a project before the remote connection confirms the run), **Failed** with what the job said, how much of the scan a trial covers (**20 slices only**), or a dot (·) for a result that has yet to be made. Hovering over the dot shows **Not made**.

The sentence above the table runs each scan's recipe on the whole scan, through every step, for everything not yet made, in the queue or the open session, whether or not the scan belongs to a series. In the queue at a Slurm site, the scans run as one Slurm array, four at a time, and the line under the sentence says what each scan's job asks for and about how much it writes (accounting for binning, crop, and view selection). While a session is open, the next line says how much memory the largest scan needs, on the computer and on one GPU, and warns when that is more than the job asks for. TomoJAX works this out from the scans' headers and the recipe, without reading their frames. Tick two or more scans in the sidebar to filter and run only those (with zero or one scan ticked, Overview runs every eligible scan).

A scan **Needs a look** when its run did not finish, when it stopped early or turned through less than the scans taken before and after it, or when its center is unlike theirs. Each series is listed below the table with how many of its scans are done, how many need a look, a switch to watch its folder for new scans, and **Review** to step through them.

![Overview matrix with scans in rows and recipe results in columns, below the batch run controls.](../docs/images/studio-overview.webp)

## Activity

Studio uses "run" for what you start and watch and keeps "job" for the queue's own unit. The status bar shows the active foreground request (a scan being opened, a metadata read, a file copy, an image read, session startup, or a running job) with its stage in plain words, progress count, and estimated time left when available. Time left counts the remaining parts at the pace of the more recent parts, leaving out setup and each device's first part. Until that pace has settled the status bar says **Estimating time left…** rather than give a number. A time that covers only the current step, with more work after it, says **left in this step**. The status bar's cancel button names what it stops (**Cancel start**, **Cancel job**, **Stop reading**, or **Cancel** for file tasks); a run you stop reads **You stopped this run**, keeping Slurm's cancellation text for cancellations you did not make. If you cancel pending interactive session startup, file browsing and detached jobs stay available and the status bar shows **Start session** to start it again. When several requests are active, click **+N more** to open **Activity** and see every active request.

Click **Activity** in the top bar from another workspace to open the Activity popover (while the full **Activity** page is open, **Activity** stays highlighted and clicking it again is a no-op). The popover lists active file tasks (each with **Cancel**), then groups tracked runs into **Last seen** (remote runs not yet confirmed after reopening a project), **Running now** (with **Latest slices** and progress), **Waiting to start** (queued jobs), **Need attention** (tracked failed, canceled, or interrupted runs with recovery actions), and **Finished** (tracked completed runs or the run supplying the current preview; open **View all activity** for the full history). After reopening a project, an unconfirmed remote run shows **Last seen running** or **Last seen queued** in the status bar with no stale time left, and under **Last seen** in **Activity** says Studio is checking it with TomoJAX while hiding its cached stage, progress, time-limit warning, and step tree until TomoJAX answers. **View all activity** opens the full **Activity** page.

The full **Activity** page holds the whole history (grouped into **Last seen**, **In progress**, **Queued**, and **History**), nested task progress, time left, **Latest slices** during alignment and reconstruction (including for queued runs), and per-view pose tables. **Activity** and the status bar translate every built-in stage TomoJAX reports into plain words (from correcting frames and preparing GPU code to calibrating FISTA and each alignment resolution and update) rather than showing internal engine names; a Python script's own stage shows its label. Expand **Details** on any run to inspect its convergence plots, captured settings, recorded warnings, and **Show log**. An unreadable live preview is reported once in the preview pane, and an unexpected worker exit includes TomoJAX's last error line. You can pause an inline solve at its next iteration, slab, or alignment step. Activity shows where a local job runs, and for a queued job shows its Slurm state and reported devices; if Slurm finishes before result files appear on a shared filesystem, the run names the machine where they will show. Cancel acts on the selected job even while the session executor waits in a queue.

![Activity showing a queued reconstruction and the controls for checking the job.](../docs/images/studio-activity-queued.webp)

## Project layout, recovery, and export

The manifest lives in the local project folder. Data paths below are relative to the project's results folder on its connection (the decoded viewer cache stays in memory on the desktop machine).

```text
project.tomojax.json      # local manifest: assets, recipes, series, job records, provenance, and workspace state
inputs/                   # managed source copies on the data host (when copying is enabled)
<scan>/<result>_<extent>… # published recipe results on the data host
fits/<scan>/              # reusable alignment fits on the data host
jobs/                     # immutable scripts, progress records, checkpoints, and receipts
cache/                    # registered TIFF stack data on the data host
```

- **Autosave and locking:** workspace state (active asset, recipe edits, slice indices, display window, 3D camera, clipping, compared results, measurements, and series decisions) saves atomically in the background. An OS file lock ensures only one Studio window writes to a project at a time. The manifest holds up to 32 MiB; if a write fails, the previous manifest stays intact and the status bar reports the error.
- **Managing assets:** rename results inline in the project tree, or remove unused entries from the project (files on disk remain untouched). Assets referenced by a queued or running job stay protected until that job completes or is canceled.
- **Session recovery:** process and Slurm jobs keep running after disconnection. Reopening the project retrieves their progress and results. Inline work, including jobs on this computer, ends with the worker session (giving a checkpointed inline solve up to 120 seconds to save when you quit), and **Close project** restarts the local TomoJAX session so no project state carries over. A canceled or interrupted solve with a usable checkpoint offers **Resume** in **Activity**. If the scheduler cannot locate a job, **Abandon** leaves a cancellation request against that job's recorded identity.
- **Export:** save a result from its page as TomoJAX NeXus (`.nxs`), any supported interchange format (ImageJ TIFF, OME-TIFF, TIFF slices, raw, MetaImage, AmiraMesh, NeXus NXdata, or OME-Zarr 0.5), or registered NPY bundles for array-only results. See [Export a result](#export-a-result).

## Shortcuts, preferences, and environment variables

Press `Ctrl+K` (or `⌘K` on macOS) or click **Search commands** to run any command from the keyboard; `↑` and `↓` move the selection while the search box keeps focus. Open **Keyboard shortcuts** (`Ctrl+,` / `⌘,`) and click **Record** to rebind keys (conflicts and reserved keys are flagged immediately). Keys without `Ctrl` or `Cmd` leave a focused text field alone, and `Esc` closes open menus and popovers.

| Default shortcut | Action |
| --- | --- |
| `Ctrl+1`–`Ctrl+4` / `⌘1`–`⌘4` | Switch workspace (**Scans**, **Recipes**, **Overview**, **Activity**); `Ctrl+5` / `⌘5` opens **One operation** |
| `Ctrl+Shift+A` / `⌘Shift+A` | Open the agent panel (**Ask about this**) in a project, or **Ask an agent** outside one |
| `[` and `]` | Previous / next row in the sidebar |
| `Ctrl+Enter` / `⌘Enter` | Run the active scan's recipe |
| `Ctrl+K` / `⌘K` | **Search commands** |
| `Ctrl+,` / `⌘,` | **Keyboard shortcuts** |
| `A`, `C`, `S`, `V` | Axial, Coronal, Sagittal, or 3D volume view |
| `F`, `W` | **Fit image**, **Auto** display window |
| `I`, `J`, `K`, `L` (+ `Shift`) | Move cursor on a focused image (hold `Shift` to pan; `Enter` sets measurement endpoints) |
| `←` / `→` | Step images, or select scans on the series chart |
| `Ctrl+Z` / `Ctrl+Shift+Z` (`⌘Z` / `⌘Shift+Z` on macOS) | Undo / redo display and navigation changes (never rewinds jobs or recipe edits) |

| Environment variable | Purpose |
| --- | --- |
| `TOMOJAX_STUDIO_PYTHON` | Python interpreter for `tomojax serve` (`tomojax studio` sets it). Without it, Studio uses the `python3` beside `tomojax-studio`, as in the environment a wheel installs into, then `python3` on `PATH` |
| `TOMOJAX_STUDIO_SLOWLINK` | Development override for the whole project. Fetch planes through the worker using a JSON array of relay arguments, or `[]` for a direct pipe. |
| `TOMOJAX_STUDIO_SETTINGS` | Override the preferences file path (recent projects and custom shortcuts) for isolated runs |
| `TOMOJAX_STUDIO_INPUT` | Project directory or acquisition path opened on startup by the `tomojax-studio` binary directly (`tomojax studio` clears an inherited value and sets it from its positional argument) |
| `TOMOJAX_STUDIO_LATENCY` | File to which Studio appends one JSON line per scroll, zoom, view key, turn of the 3D view, pan, other drag or pointer move over a 2D pane: milliseconds from the event's arrival in the window to the compositor's report that the first frame showing its result reached the screen (`present_ms`), and to that frame's encoding (`encode_ms`). A slice step counts once the new slice's pixels are drawn. `present_ms` is `null` where the platform gives no presentation time (X11, a Wayland compositor without `wp_presentation`). Each line also gives when the answering frame started (`start_ms`) and when its present call returned (`submit_ms`). `tools/measure_studio_latency.py` drives it in a nested Hyprland or, with `--live`, on an empty workspace of the current one; the `wayland_present` example measures the compositor alone |
| `WGPU_POWER_PREF` | `high` draws Studio on the discrete GPU of a laptop whose screen runs on the integrated one, which makes the 3D view sharper while it turns and keeps the discrete GPU powered, several watts, for as long as Studio is open. By default Studio draws on the GPU that drives the display |
| `TOMOJAX_WORKER_INDEX` | Package index (PyPI simple API) from which a connection downloads the Linux worker for a data host on another platform; default `https://pypi.org/simple` |

## Export a result

Open a result and choose its output format under **Save as** beside the image. **TomoJAX result (.nxs)** saves a result for reopening via **Save TomoJAX result**; array-only results export as registered NPY bundles via **Export NumPy arrays**. For interchange ([Export a reconstruction](../docs/export.md)), click **Choose destination…** to pick a folder on the project's machine with **Use this folder**, and enter the options for that format (leave an option blank to use the worker default). **Crop** takes a from–to pair per axis (individual bounds may be left blank to keep the axis end), whereas **Value range** requires both a low and a high bound or neither. On a remote connection with no active session, opening export starts one to plan its files; if the session stopped or failed to start, **Start session** appears beside the export (and **One operation**) form. Under **Writes**, a live session shows the file count, uncompressed bytes, and calibration recovered by readers, and **Queue export** enables once the plan matches the current input and settings; when the data host is connected without a live numerical session, Studio can also queue an interchange export that validates at job start.

![Export form showing the selected format, destination, settings and planned output.](../docs/images/studio-export.webp)

## Agents

**Ask about this** in the top bar opens the agent panel: a conversation about the project with your own Claude Code or Codex, kept with the project. If Studio cannot read the saved `conversation.json`, it moves the file aside as `conversation.unreadable.json` (or `conversation.unreadable-2.json`, etc., if a backup already exists) instead of overwriting it and opens a fresh conversation noting where it was kept (or reports the error and leaves the file untouched if moving it fails). The agent sees the window, opens scans and results, and asks for your approval before mutating controls in the window (read-only navigation such as focus, scroll-into-view, expand, and collapse run immediately, and **Approve every action in this conversation** approves subsequent panel actions automatically); it cannot run shell commands or change files. `tomojax-studio://` links supplied by a tool or by you open in Studio. See [The agent panel](../docs/mcp.md#the-agent-panel).

![Agent panel showing a proposed window action and the controls to approve or decline it.](../docs/images/studio-agent-approval.webp)

A running Studio serves MCP tools that read and act on its window: an outline of what is on screen with a key for each control, actions on a control by its key, waiting for text or a control, a picture, a list of the project's scans, results, recipes, and runs, each with a `tomojax-studio://` link, and opening such a link. If Studio cannot listen for agent requests or write its window connection file, the window reports the error (and `--no-window` exits). `tomojax-studio control` calls them from a shell, and `tomojax-studio --no-window` runs Studio without a screen (taking `--size` and `--scale` as `--snap` does). See [Drive the Studio window](../docs/mcp.md#drive-the-studio-window).

## Verification

![Studio and the worker share studio-core. The worker also uses tomojax-io and tomojax-jobs. IO depends on core and core on jobs. Dashed arrows connect the desktop, worker and Python processes.](../docs/images/studio-crates.svg)

From the repository root, `just studio-check` runs formatting, Clippy, the workspace tests, and four live-worker Cargo test targets on Rust **1.99.1** with GPUs hidden, and `just studio-verify` builds Studio. It captures the Start screen, each workspace of a small simulated project, the named scenes in [scenes.rs](crates/tomojax-studio/src/scenes.rs) (menus, project settings, the run sentence and its choice menus, recipes with several ways, a result's page, the three ways to compare, Overview, the agent panel, the volume modes, a series and its review, the TIFF question, and the New project dialog), the Scans page and One operation with TomoJAX ready, the remote file browser, transfers, connection states, and seven Activity states from a worker using a test Slurm scheduler into `.artifacts/studio-snap/`. It fails on a missing, wrongly sized, or blank image; if a scene's setup step fails, Studio displays the error in the banner so captures show the failure instead of the wrong screen. Look at the images to judge a visual change. To run the broader release-profile checks directly (including every `--ignored` test without hiding GPUs):

```sh
export RUSTUP_TOOLCHAIN=1.99.1
cargo fmt --all --manifest-path studio/Cargo.toml --check
cargo clippy --locked --manifest-path studio/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --release --locked --manifest-path studio/Cargo.toml --workspace
TOMOJAX_TEST_PYTHON="$PWD/.venv/bin/python" cargo test --release --locked --manifest-path studio/Cargo.toml --workspace -- --ignored
uv run --no-sync python tools/verify_studio.py --build
```

The watch pictures in this README and the repository README come from a project on a simulated scan of [Calibre 11.5](../examples/README.md#reproduce-the-readme-figures), and `just studio-gallery` makes them again. [studio_watch_scan.py](../examples/studio_watch_scan.py) traces a raw scan with gVXR: 600 views of 928 × 224 pixels (58.0 µm) with 20 flat and 10 dark fields, an off-center rotation axis, a smoothly wobbling and drifting sample, detector columns that drifted after the flats were taken, and zingers. Studio then imports the scan, adds **Remove zingers** and **Suppress rings** to its recipe, gives **Align** two ways, none and **Everything**, and runs the whole scan once, which makes one result for each way (100-iteration FISTA-TV, about 4 minutes on one Blackwell GPU), and captures each picture with a live worker into `docs/images/studio-*.webp`. Creating the scan and reconstructions needs a CUDA GPU, Blender 4.5 and the gVXR environment of the [benchmark README](../bench/README.md#watch-movement-phantom). Software rendering is sufficient to recapture a finished project. The scan and project are kept in `--work` (default `.artifacts/studio-gallery`, about 2 GB) and reused; `--rebuild` makes the project again from the scan. The start screen, series review, overview, queued activity, export form and agent approval show verification fixtures. To publish those six scenes along with the watch captures, run `just studio-verify` followed by `just studio-gallery --verified .artifacts/studio-snap`.

To run the same capture suite through the local worker at 1.2 MB/s and 54 ms round-trip delay, run this from the repository root.

```sh
TOMOJAX_STUDIO_PYTHON="$PWD/.venv/bin/python" \
TOMOJAX_STUDIO_SLOWLINK='["'"$PWD"'/tools/slowlink.py","--rate","1200000","--delay-ms","27"]' \
just studio-verify
```

Studio and its worker share a Cargo workspace. `studio-core` handles projects, recipes, runs, series, and the worker client. `tomojax-studio` renders the desktop. `tomojax-worker` serves files and manages the Python executor, using `tomojax-io` for storage and `tomojax-jobs` for job execution. `studio-core` builds without Rune, wgpu, or HDF5, so `cargo test --manifest-path studio/Cargo.toml -p studio-core` checks the protocol, manifest, recipe, series, and state-machine logic in seconds.

The `--ignored` suite exercises the live Python worker (validation, plans, pause/cancel boundaries, recipe runs, and durable saves), checks `tomojax-io`'s NeXus metadata reader against what `tj.load` and `tj.inspect` read from files TomoJAX writes, and checks GPU rendering pixels and opacity against analytic expectations.

Each checkout builds into its own `studio/target` unless `CARGO_TARGET_DIR` says otherwise. Give every worktree its own `CARGO_TARGET_DIR`: Cargo leaves a local package's path out of its artifact names, so two checkouts of this workspace sharing one directory overwrite each other's test binaries. The ignored tests that run TomoJAX need a Python with `tomojax` in `TOMOJAX_TEST_PYTHON` (and `TOMOJAX_STUDIO_PYTHON` for the ones started directly) and `tomojax-worker` built in the same target directory; they stop at once and say which is missing.

To see what an input sequence looks like over time, `uv run --no-sync python tools/replay_studio_input.py SCRIPT.json --out DIR` replays a Rune input script (drags, mouse wheel and trackpad scrolls, keys) through a release Studio in real time on a simulated project. It writes a strip of the frames and each frame's CPU time.

Studio also supports headless offscreen rendering through the same scientific compositor:

```sh
TOMOJAX_STUDIO_INPUT=/path/to/project studio/target/release/tomojax-studio \
  --snap /tmp/studio.png --size 1440x900 --scale 2 --at 1.0
```

See [DESIGN.md](DESIGN.md) for the visual system and [ARCHITECTURE.md](ARCHITECTURE.md) for ownership and persistence boundaries.
