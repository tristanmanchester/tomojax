# Reconstruct a scan on another machine

Run Studio on your laptop and keep the scan and reconstruction on the machine that holds your data. A project folder on the laptop remembers the scan paths, settings, views and jobs. You can close Studio during a reconstruction on a workstation or Slurm cluster and reopen the project to see the result.

![A laptop running Studio or the MCP server connects over SSH to the file worker on the data host. Interactive work and durable jobs have separate Python executors there.](images/remote-session.svg)

## Connect from Studio

1. Open TomoJAX Studio on your Mac or Linux laptop. Choose **Connect to a computer**. Enter the host name or IP address of the computer that holds the scans. Use `user@host` if your account there has a different name. If you reach it through a gateway, enter the gateway address in the second field.
2. Choose **Connect**. The Connect screen names the machine asking each question. On a first visit, compare the host key fingerprint with the one from your site, then choose **Trust and continue**. Enter the password, key passphrase or one-time code when asked and press Return. If a known key has changed, SSH stops. Verify the change with your site administrator. Studio sends each answer to SSH and never saves it. An interactive second hop requires the gateway to permit SSH forwarding.
3. Studio checks the data host’s platform before uploading its worker. Choose a Linux x86-64 or Arm64 data host. Studio then checks for a matching TomoJAX environment, an NVIDIA GPU and Slurm. If it finds Slurm, Studio remembers the partitions your account can use and their limits. One connection serves CPU and GPU work at the site. A workstation runs jobs as separate processes.
4. If the matching version is missing, choose **Install matching TomoJAX**, or enter the Python interpreter from a site environment and choose **Check environment**. Installation runs on the first SSH host and needs package-index access and a folder that the data host and compute nodes also see; choose it under **Install in** (your home folder by default). TomoJAX with its GPU libraries takes about 7 GB, so on a cluster a project or scratch folder is often better than home. Studio uses `uv` from the path or from `module load uv`, or fetches it into that folder with the host's `python3`. Studio verifies the interpreter on the data host before using it. If a saved connection's environment later holds another TomoJAX version than Studio, as after updating Studio, the connection stops before anything runs and **Set up TomoJAX…** in the location chip offers the same two choices.
5. Studio saves the connection under the host name. Choose a folder on the laptop for the project, then choose the results folder on the data host. For another project on the same machine, choose its name under **Saved connections** on the connection form. SSH reuses the login until it expires.

For sites with custom launchers or scheduler requirements, **Advanced** contains the interpreter, launcher, scheduler options and default results folder. You can reopen it with **Edit** in Connections.

## Install the command-line tools or configure a profile by hand

The laptop needs Linux on x86-64 or Arm64 with a Vulkan driver, or macOS on Apple silicon, and SSH. The data host needs Linux on x86-64 or Arm64 with glibc 2.28 or later. Install TomoJAX and Studio in a Python 3.12, 3.13 or 3.14 environment on the laptop. Studio supplies the worker executable. When the data host’s platform differs from the laptop’s, the first connection downloads the Linux worker from the `tomojax-studio` wheel of the same version on PyPI, checks the wheel’s SHA-256 digest from the index and keeps the worker in the laptop’s cache. Set `TOMOJAX_WORKER_INDEX` to use another package index, such as a mirror, or place the Linux worker from that wheel beside `tomojax-worker` as `tomojax-worker-linux-x86_64` or `tomojax-worker-linux-aarch64`. On a Mac, the same commands install the macOS `tomojax-studio` wheel.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --pre tomojax tomojax-studio
```

Studio and the command-line tools share `~/.config/tomojax/connections.toml`. To configure a connection by hand, add an entry on the laptop. The example names the connection `cluster`. Replace the SSH destinations, partition and writable results path with yours. Use the SSH destinations in the order you normally reach them. With direct access to the submit host, give just that host.

```toml
[cluster]
ssh = ["login", "submit"]
jobs = "slurm"
session = "srun -p compute -c 4 --mem=16G -t 2:00:00 -u"
sbatch = "-p gpu --gres=gpu:1 -c 4 --mem=16G -t 1:00:00"
results = "/shared/visit/processing"
```

The worker runs on the last SSH host. It uses `session` to start an interactive Python executor. The `sbatch` options supply defaults for jobs. The submit host and compute nodes must see the same scan, Python environment and results folder. On a workstation, a connection can be as short as `[workstation]` followed by `ssh = ["lab-gpu"]`. It runs submitted jobs as separate processes.

Log in from the laptop. SSH handles the site's prompts. A subsequent connection reuses the login. TomoJAX requests eight idle hours for its SSH master unless your SSH configuration sets the lifetime.

```sh
tomojax-worker connect cluster --login
```

If your site already provides TomoJAX, add its absolute interpreter path as `python = "/path/to/env/bin/python"` under `[cluster]`. The default is `python3`. To install the laptop's version with CUDA 12 support, run the command below. It needs package-index access on the **first** SSH host and a folder shared by the machines that run Python: home by default, or the folder in `envs = "/path"` under `[cluster]`.

```sh
tomojax-worker connect cluster --install
```

Copy the printed `python =` line into `[cluster]`. On a CPU-only machine, use a Python environment with the matching base `tomojax` package. Check the connection before creating the project.

```sh
tomojax-worker connect cluster --check
tomojax studio
```

When a host has several addresses, Studio shows the address SSH is trying. Once SSH reaches the data host and starts the worker, the worker has 20 seconds to announce it is ready. Studio retries a silent connection and asks you to log in if SSH refuses authentication on either hop.

The check prints executor startup messages and reports the host, executor version, devices, and job launcher; if the executor exits before becoming ready, it reports the reason. The first connection copies the laptop's worker to the data host. The Slurm executor can take longer to answer if its allocation is queued.

## Change the interactive session

On a Slurm connection the interactive session is a Slurm job, and Studio asks for it only when something needs it: the first time you open a step to try a setting or preview it, or when an agent's tool computes. Browsing files, viewing results and following queued jobs need no session. A new connection asks for a small share of one GPU node (at most 8 cores and 32 GB, for two hours or the partition's limit), or the same on CPU where the site has no GPUs. The location chip shows the session's size and state, with **Stop session** to end it and **Start session** to ask for one at once; a session that has ended is not started again until something needs it. An existing profile can supply its own session launcher and defaults.

For a quick solve or GPU viewing, click the machine's location chip in the top bar, then choose **Session resources…**. Choose a partition and resources, save any temporary interactive results you need, and choose **Restart session**. Studio starts a new `srun` allocation and shows its queue status beside the machine name in the location chip and in the status bar. You can browse files, view saved images and follow submitted jobs while it waits, or click **Cancel** in the status bar to cancel pending startup and suspend retries until you click **Start session**. Studio saves the new session choice with this connection.

## Choose the project and results folders

1. On the Studio start screen choose **Create a project** (or open the project menu in the top bar and choose **New project…**).
2. In the **New project** dialog, enter a **Name**, select **cluster** under **Where the data lives and jobs run** (or choose **Add a connection…** to set one up), type or browse to an existing parent directory in **Results folder on cluster** (for a read-only beamtime folder, use the visit's processing directory), and choose **Create project**. Whether you type the path or choose it in the folder browser, Studio creates a project subfolder with the project name inside it for managed inputs, kept previews and job results, and checks its project marker when you reconnect. You can update the name, location or results folder later from the project menu under **Project settings…**.
3. Use **Add scans** in the sidebar to browse files on the cluster, or choose **Add a folder as a series** to track a folder of scans sharing one recipe. For a multi-file acquisition, select its header or master file. Leave **Copy the scan files into the project** off to read the acquisition where it was collected.

To try the workflow with simulated data, press `Ctrl+K` (or `⌘K` on macOS) to open **Search commands** and run **Configure simulation**. For raw detector counts or files that omit scan geometry, open the **Load** step in **Process** to check what TomoJAX read from the file and enter missing geometry values (such as a laminography tilt or cone-beam distances). Studio shows and lets you probe the first projection of a raw scan (including HDF5, TIFF, and vendor stacks) before full numerical inspection finishes.

## Queue and view a reconstruction

Select the scan in the sidebar to open its recipe in **Process**. Step across **Load**, **Correct**, **Align**, and **Reconstruct** in the step strip, previewing each step from its own settings. Raw-scan previews reuse the opened acquisition's flat- and dark-field calibration and read only the pixels they need: **Frames** in **Correct** shows one full frame with per-frame corrections (omitting cross-view ring suppression and view rejection), while **Sinogram**, **Slice**, and the **Align** center preview read only the detector rows for that row or plane. In **Correct** and **Align**, Studio fetches the before and after sides of a preview together on the displayed grid. The status bar shows whichever preview, file task, image read, or job is running, with its progress count, estimated time left, **Cancel**, and **+N more** to open **Activity** when several requests run at once. For a parallel-beam scan, **FBP** gives a first look at the reconstruction. The Run panel at the bottom of the inspector summarizes **Changed**, **Align**, **Writes**, **Size**, **Takes**, and **Runs on**.

On Slurm, choose **Change** beside **Runs on** to pick a partition, GPU count, CPU cores, memory in GB, and time limit in minutes. When the connection sets no job options, a run starts from one GPU's share of a GPU node (that node's cores and memory divided by its GPUs) on the partition the interactive session uses, or else the GPU partition that allows the longest jobs, with at least the memory TomoJAX's plan of the run asks for once the **Reconstruct** step has been checked. Options set in the connection are used instead. For a reservation, account or QoS, use **Additional Slurm options**. Studio uses Slurm's memory units. Entering 8 GB requests `--mem=8G` (8192 MiB). Fractional amounts round up to the next whole MiB when needed. The request line shows the exact allocation.

Choose **Run `<scan>`** (or press `Ctrl+Enter` / `⌘Enter`) to queue the whole recipe as one job. Supported raw-scan recipes (flat- and dark-field calibration with optional ring suppression, no other corrections, no binning or crop region, no alignment or a **Centre only** axial fit, and a slab-supported reconstruction method) run directly from the raw scan in detector bands without writing a full intermediate corrected stack, reporting completed slabs and estimated time left as each slab finishes. A reconstruction run saves its volume once with its geometry and correction record, without the corrected projections. When a recipe finishes while its scan is still selected, Studio opens the volume in **Explore** and lists completed jobs under **Finished** in **Activity**. For a folder added as a series, choose **Resources…** and how many scans to run at a time, then run the series as one Slurm job array. On a workstation with several GPUs, the resource chooser selects a device. On a single-GPU or CPU workstation, run the recipe directly. Once **Activity** in the top bar reports the worker's **Queued** or **Running** state, the remote job can finish with Studio closed.

Open the local project folder again. The connection checks the results folder and retrieves the job's progress. If Slurm finishes before the results become visible on the submit host, the job stays **Running** until the worker can read its result. Select the finished volume under its scan in the sidebar to inspect it in **Explore**. Switch between **Planes**, **3D**, and **Both**. While scrolling through slices, Studio requests small images; when you stop, it fetches lossless samples for probing and measurements. Zoom in on a feature and pause to fetch finer samples from the visible region. Volume rendering and display window adjustments run on the laptop.

During a network interruption, a cached image is marked **Not connected**. Studio reconnects and fetches the selected view again. Click the location chip in the top bar and choose **Log in…** (or **Log in again**) if SSH needs a new login. If a job was interrupted or canceled and has a usable checkpoint, choose **Resume** in **Activity** or **Jobs**. Jobs on **This computer** run in the session and stop when it closes.

## Copy a file

Click the location chip in the top bar and choose **Browse files…**. Select a remote file and choose **Copy to this computer…** to save it on the laptop. **Copy from this computer…** sends one laptop file into the displayed remote folder. Both directions verify the SHA-256 digest, accept files up to 100 MiB and require a new destination. Uploaded files inherit the target umask and directory ACLs. For an exported stack, select an individual slice to take home.

## Use the connection from an MCP client

Set the client's command to `tomojax` and its arguments to `["mcp", "--connection", "cluster"]`. Start it on the laptop using the same environment as Studio. File paths in tomography operations refer to the cluster. The `python` tool runs in the connected executor and can work with its live scans and volumes. Use `submit` with a saved scan path, keep the job ID, and call `jobs` with that ID after reconnecting. The job tools use the connection's `results` folder or `~/tomojax` by default. A `download` call takes a remote `path` and a laptop destination `to`. See the [MCP client setup and tool examples](mcp.md).
