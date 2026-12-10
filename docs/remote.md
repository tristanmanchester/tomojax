# Reconstruct a scan on another machine

Run Studio on your laptop and keep the scan and reconstruction on the machine that holds your data. A project folder on the laptop remembers the scan paths, settings, views, and jobs. Once a job is queued or running on a workstation (`process`) or Slurm cluster (`slurm`), you can close Studio and reopen the project later to inspect the result (work run in the interactive session stops when you disconnect).

![A laptop running Studio or the MCP server connects over SSH to the file worker on the data host. Interactive work and durable jobs have separate Python executors there.](images/remote-session.svg)

## Connect from Studio

1. Open TomoJAX Studio on your Mac or Linux laptop. Choose **Connect to a computer**. Enter the host name or IP address of the computer that holds the scans. Use `user@host` if your account there has a different name. If you reach it through a gateway, enter the gateway address in the second field.
2. Choose **Connect**. The Connect screen names the machine asking each question with a plain label (**Password**, **Passphrase for the key …**, or **Verification code**). On a first visit, compare the host key fingerprint with the one from your site, then choose **Trust and continue**. Enter your answer when asked and press Return. When SSH asks a question again, Studio shows SSH's own reason (such as a rejected password) as soon as it arrives while keeping any text you have already typed. If a known key has changed, SSH stops and Studio shows the new fingerprint along with the `ssh-keygen` command to remove the old entry after you verify the change with your site administrator. Studio sends each answer to SSH and never saves it. An interactive second hop requires the gateway to permit SSH forwarding.
3. Studio checks the data host’s platform before uploading its worker, showing elapsed time while it checks. Choose a Linux x86-64 or Arm64 data host. Studio then checks for a matching TomoJAX environment, an NVIDIA GPU and Slurm. If it finds Slurm, Studio remembers the partitions your account can use and their limits. One connection serves CPU and GPU work at the site. A workstation runs jobs as separate processes.
4. If the matching version is missing, choose **Install matching TomoJAX** (Studio shows elapsed time while it installs), or enter the Python interpreter from a site environment and choose **Check environment**. Installation runs on the first SSH host and needs package-index access and a folder that the data host and compute nodes also see; choose it under **Install in** (your home folder by default). TomoJAX with its GPU libraries takes about 7 GB, so on a cluster a project or scratch folder is often better than home. Studio uses `uv` from the path or from `module load uv`, or fetches it into that folder with the host's `python3`. Studio verifies the interpreter on the data host before using it. If a saved connection's environment later holds another TomoJAX version than Studio, as after updating Studio, the connection stops before anything runs and a banner across the project (and **Set up TomoJAX…** in the location chip) offers the same two choices.
5. Studio saves the connection under the host name. Choose a folder on the laptop for the project, then choose the results folder on the data host. For another project on the same machine, choose its name under **Saved connections** on the connection form. SSH reuses the login until it expires.

For sites with custom launchers or scheduler requirements, **Advanced settings** contains the interpreter, launcher, scheduler options and default results folder. You can reopen a connection with **Edit** in **Connections**, save changes with **Save connection** or **Connect**, or delete a saved profile with **Remove connection…**. When a connection needs attention, the location chip, **Connections**, and a banner across the top of the project show the same state and action button. An expired login (**Log in…**), a closed connection (**Retry now**), or a results folder still to choose (**Choose results folder…**) appears as a next step, while a refused or lost connection or a TomoJAX version mismatch (**Set up TomoJAX…**) appears as a connection failure.

## Install the command-line tools or configure a profile by hand

The laptop needs Linux on x86-64 or Arm64 with a Vulkan driver, or macOS on Apple silicon, and SSH. The data host needs Linux on x86-64 or Arm64 with glibc 2.28 or later. Install TomoJAX and Studio in a Python 3.12, 3.13 or 3.14 environment on the laptop. Studio supplies the worker executable. When the data host’s platform differs from the laptop’s, the first connection downloads the Linux worker from the `tomojax-studio` wheel of the same version on PyPI, checks the wheel’s SHA-256 digest from the index and keeps the worker in the laptop’s cache. Set `TOMOJAX_WORKER_INDEX` to use another package index, such as a mirror, or place the Linux worker from that wheel beside `tomojax-worker` as `tomojax-worker-linux-x86_64` or `tomojax-worker-linux-aarch64`. On a Mac, the same commands install the macOS `tomojax-studio` wheel.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --pre tomojax tomojax-studio
```

Studio and the command-line tools share `$XDG_CONFIG_HOME/tomojax/connections.toml` (falling back to `~/.config/tomojax/connections.toml`). If that file or a connection's scheduler options cannot be read or parsed, Studio reports the error and where to fix it instead of opening with empty defaults. To configure a connection by hand, add an entry on the laptop. The example names the connection `cluster`. Replace the SSH destinations, partition, and writable results path with yours. List at most two SSH destinations in the order you reach them (gateway then submit host); with direct access to the submit host, give just that host.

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

On a Slurm connection the interactive session is a Slurm job, and Studio asks for it only when something asks to compute: **Run** in the session, opening **One operation**, planning an export, or an agent tool that computes. Browsing files, viewing results and following queued jobs need no session. A new connection asks for a small share of one GPU node (at most 8 cores and 32 GB, for two hours or the partition's limit), or the same on CPU where the site has no GPUs; if the site's partitions supply no session size, Studio asks you to set the session command instead of falling back to one core. The location chip shows the session's size and state, with **Stop session** to end it and **Start session** to ask for one at once; if a session stopped or failed to start, **Start session** also appears beside the export and **One operation** forms. A session that has ended is not started again until something needs it. An existing profile can supply its own session launcher and defaults.

For a quick solve or GPU viewing, click the machine's location chip in the top bar, then choose **Session resources…**. Choose a partition and resources, save any temporary interactive results you need, and choose **Restart session** (the form stays locked while the session restarts, and any refused field is outlined). Studio starts a new `srun` allocation and shows its queue status beside the machine name in the location chip and in the status bar. You can browse files, view saved images and follow submitted jobs while it waits, or click **Cancel start** in the status bar to cancel pending startup and suspend retries until you click **Start session**. Studio saves the new session choice with this connection.

## Choose the project and results folders

1. On the Studio start screen choose **Create a project** (or open the project menu in the top bar and choose **New project…**).
2. In the **New project** dialog, enter a **Name**, select **cluster** under **Where the data lives and jobs run** (or choose **Add a connection…** to set one up), type or browse to an existing parent directory in **Results folder on cluster** (for a read-only beamtime folder, use the visit's processing directory), and choose **Create project**. Whether you type the path or choose it in the folder browser, Studio creates a project subfolder with the project name inside it for managed inputs, kept previews and job results, and checks its project marker when you reconnect. You can update the name, location or results folder later from the project menu under **Project settings…**.
3. Use **Add scans** in the sidebar to browse files on the cluster, or choose **Add a folder as a series** to track a folder of scans sharing one recipe. For a multi-file acquisition, select its header or master file. Leave **Copy the scan files into the project** off to read the acquisition where it was collected.

To try the workflow with simulated data, press `Ctrl+K` (or `⌘K` on macOS) to open **Search commands** and run **Configure simulation**. For raw detector counts or files that omit scan geometry, select the scan and look under **What was read** to check what TomoJAX read from the file (including recorded pixel size in readable metric units, or **Not recorded in the file**) and enter missing geometry values (such as a laminography tilt or cone-beam distances); before TomoJAX reads the file, **Geometry** stays unselected. Studio shows and lets you probe the first projection of a raw scan (including HDF5, TIFF, and vendor stacks) before full numerical inspection finishes.

## Queue and view a reconstruction

Select the scan in the sidebar to open its page under **Scans**. The run reads as a sentence: the recipe, how much of the scan, how far through the recipe, and where it runs. Run the middle slices **in the session** first: the interactive session runs while Studio is connected (disconnecting interrupts it), and the results table shows what each run made. Tick two results to compare them side by side. The status bar shows whichever file task, image read, or job is running, with its stage in plain words, progress count, estimated time left (**Estimating time left…** until the pace of the parts has settled, and **left in this step** when more work follows the current step), a cancel button naming what it stops (**Cancel start**, **Cancel job**, **Stop reading**, or **Cancel** for file tasks), and **+N more** to open **Activity** when several requests run at once.

On Slurm, choose **Choose job resources…** to pick a partition, GPU count, CPU cores, memory in GB, and **Time limit** in hours (any refused field is outlined in the form). When the connection sets no job options, a run starts from one GPU's share of a GPU node (that node's cores and memory divided by its GPUs) on the partition the interactive session uses, or else the GPU partition that allows the longest jobs, with at least the memory TomoJAX's plan of the run asks for from the scan headers and recipe. Options set in the connection are used instead. For a reservation, account or QoS, use **Other Slurm options**. Studio uses Slurm's memory units. Entering 8 GB requests `--mem=8G` (8192 MiB). Fractional amounts round up to the next whole MiB when needed. The request line shows the exact allocation.

When the settings look right, open the result and choose **Run the whole scan like this**, or set the sentence to **the whole scan** **in the queue** and choose **Run** (or press `Ctrl+Enter` / `⌘Enter`). A queued run is a job of its own; on a Slurm cluster, the resource form sets its partition, GPUs, memory, and time limit, and warns when the last run like it took longer than the limit. A reconstruction run saves its volume once with its geometry and correction record. **Overview** runs everything not yet made over every scan, or the ticked ones, as one Slurm job array. On a `process` or `slurm` connection, you can close Studio once **Activity** reports **Queued** or **Running**. On an `inline` connection, keep Studio connected until the job finishes.

![In-session solves and inline queued runs need Studio to stay connected. A process or Slurm job confirmed queued or running continues after disconnect. Reconnecting retrieves its progress and results.](images/remote-run-timelines.svg)

Open the local project folder again. Until the connection answers, any previously active remote run appears under **Last seen** in **Activity** (showing that Studio is checking it and hiding cached stage, progress, time-limit warnings, and step trees), as **Last seen being made** in **Overview**, and as **Last seen running** or **Last seen queued** with no stale time left in the status bar. Once connected, Studio retrieves the job's current progress. If Slurm finishes before the results become visible on the submit host, the job stays **Running** and names the machine where the result files will appear until the worker can read its receipt. Select the finished result under its scan or open it from the scan's results table. Switch between **Planes**, **3D**, and **Both**. While scrolling through slices, Studio requests small images; when you stop, it fetches lossless samples for probing and measurements. Zoom in on a feature and pause to fetch finer samples from the visible region. Volume rendering and display window adjustments run on the laptop.

During a network interruption, a cached image is marked **Not connected**. Studio reconnects and fetches the selected view again. Click the location chip in the top bar and choose **Log in…** (or **Log in again**) if SSH needs a new login. If a job was interrupted or canceled and has a usable checkpoint, choose **Resume** in **Activity**. Jobs on **This computer** run in the session and stop when it closes.

## Copy a file

Click the location chip in the top bar and choose **Browse files…**. Select a remote file and choose **Copy to this computer…** to save it on the laptop; after it finishes, **Show in folder** opens your file manager with the copied file selected. **Copy from this computer…** sends one laptop file into the displayed remote folder. Both directions verify the SHA-256 digest, accept files up to 100 MiB and require a new destination. Uploaded files inherit the target umask and directory ACLs. For an exported stack, select an individual slice to take home.

## Use the connection from an MCP client

Set the client's command to `tomojax` and its arguments to `["mcp", "--connection", "cluster"]`. Start it on the laptop using the same environment as Studio. File paths in tomography operations refer to the cluster. The `python` tool runs in the connected executor and can work with its live scans and volumes. Use `submit` with a saved scan path, keep the job ID, and call `jobs` with that ID after reconnecting. The job tools use the connection's `results` folder or `~/tomojax` by default. A `download` call takes a remote `path` and a laptop destination `to`. See the [MCP client setup and tool examples](mcp.md).
