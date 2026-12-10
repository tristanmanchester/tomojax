<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/tristanmanchester/tomojax/raw/main/assets/brand/tomojax-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://github.com/tristanmanchester/tomojax/raw/main/assets/brand/tomojax-logo.svg">
  <img alt="TomoJAX" src="https://github.com/tristanmanchester/tomojax/raw/main/assets/brand/tomojax-logo.svg" width="320">
</picture>

TomoJAX reconstructs and aligns parallel-beam tomography, laminography, and lab cone-beam CT in JAX with CUDA kernels. It provides differentiable forward projectors with exact transposes, fast analytical and iterative reconstruction (Fourier, FBP/FDK, CGLS, SIRT/OS-SART, MLEM/OSEM, FISTA-TV, SPDHG-TV), joint volume-and-pose alignment, a CLI, an MCP server for AI agents, and a native desktop workspace for NXtomo and NeXus scan files, APS Data Exchange, Nikon `.xtekct`, Zeiss `.txrm`, CWI FleX-ray, ESRF, SkyScan, and TIFF data.

Full documentation is at [tomojax.dev](https://tomojax.dev).

![A simulated mechanical watch movement reconstructed by TomoJAX and drawn by direct volume rendering: brass wheels and balance in gold, steel parts white and the titanium plate and bridges as blue glass.](https://github.com/tristanmanchester/tomojax/raw/main/images/watch-render.png)

A 29 mm mechanical watch movement simulated with 600 views of a 120 keV parallel beam in gVXR (independent of TomoJAX's projector), reconstructed with FISTA-TV on 38.5 µm voxels in 50 s on an RTX 4070 Laptop GPU (plus 19 s rendering, TomoJAX 0.3.0), and rendered directly in JAX. [Reproduce it](https://github.com/tristanmanchester/tomojax/blob/main/examples/README.md#volume-render-a-reconstruction).

![Truth, filtered backprojection and FISTA-TV slices through the hairspring of the watch movement, with close-ups of the balance on one gray scale.](https://github.com/tristanmanchester/tomojax/raw/main/images/reconstruction-example.png)

From 200 views at 10⁴ photons per pixel, filtered backprojection over the 32-slice slab through the hairspring has relative L2 error 0.357 against the reference volume (integrated along z over 4 × 4 sub-columns per voxel); FISTA-TV reaches 0.124 in 17 s. [Reproduce the figure](https://github.com/tristanmanchester/tomojax/blob/main/examples/README.md#reconstruct-a-few-view-noisy-scan).

![Nominal-geometry, aligned and true slices of the watch movement, close-ups of the balance, and recovered against true shifts for every view.](https://github.com/tristanmanchester/tomojax/raw/main/images/alignment-example.png)

`tomojax align` and `tj.align` fit geometry errors and per-view motion. On unposed, unrolled, well-sampled axial parallel scans, `fit="center"` measures the rotation axis directly from the projections across the full detector width without reconstructing a volume (passing `grid=`, `region=`, `config=`, or joint solver options selects the joint image-and-center fit instead). By default `tj.align` fits per-view translations jointly with the volume; add `"tilt"` and `"roll"` for shared setup angles, or `"rotations"` for per-view wobble. See [align a scan](https://tomojax.dev/align-a-scan/).

## First reconstruction

On Linux or Apple silicon macOS, install [uv](https://docs.astral.sh/uv/getting-started/installation/), create a Python 3.12 environment, and run a small CPU reconstruction:

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python "tomojax[cpu]"

.venv/bin/tomojax simulate -o synthetic.nxs --size 32 --n-views 60
.venv/bin/tomojax reconstruct synthetic.nxs -o recon.nxs
.venv/bin/tomojax inspect recon.nxs --preview-dir previews
```

Activate the environment with `source .venv/bin/activate` to run `tomojax` without the `.venv/bin/` prefix. To try unreleased changes from source, [build and install a wheel](https://tomojax.dev/installation/#build-and-install-an-unreleased-wheel) first, then run the same three commands.

For this axial parallel scan, `reconstruct` selects the Fourier-slice inverse automatically and writes the volume, geometry, and processing record to `recon.nxs` (pass `--include-scan` to keep the projections in the same file). `inspect` checks the file (`Valid: yes`) and writes display-scaled central slice PNGs to `previews/`.

Numerical commands that write data take `-o OUTPUT` and refuse to overwrite existing files without `--force` (`inspect` prints a report and optionally writes PNGs to `--preview-dir DIR`; `simulate` takes no input). Run `tomojax <command> --help` for flags, or see the [CLI overview](https://github.com/tristanmanchester/tomojax/blob/main/src/tomojax/cli/README.md). For CUDA 12 installation see [installation](https://tomojax.dev/installation/); for real data start with the [quickstart](https://tomojax.dev/quickstart/).

## Studio

[TomoJAX Studio](https://github.com/tristanmanchester/tomojax/blob/main/studio/README.md) is a native [Rune](https://github.com/anomalyco/rune) desktop workspace for persistent tomography projects. A recipe is a list of steps, each done one or more ways. A run takes any amount of a scan through it, from the middle slices in the open session to the whole scan in the queue, locally or over SSH on a workstation or Slurm cluster ([remote sessions](https://tomojax.dev/remote/)), and every result keeps a record of what made it. Tick results to compare them side by side or flip through them, run many scans as one Slurm array from **Overview**, inspect finished volumes as linked **Planes**, **3D**, or **Both**, and open the agent panel (**Ask about this**) to work on the project with your own Claude Code or Codex.

![TomoJAX Studio's Explore workspace in 3D mode on a simulated scan of a watch movement: a clip box cuts away the bridges to show the balance wheel with its timing screws, the gear train and the mainspring barrel, under the recipe strip with every step done.](https://github.com/tristanmanchester/tomojax/raw/main/docs/images/studio-explore-3d.webp)

Install the prebuilt Linux (`x86_64`, `aarch64`) or macOS Apple silicon wheel alongside TomoJAX (include `--prerelease=allow` with `uv`, or `--pre` with `pip`, when installing prereleases alongside a stable release). The `tomojax-studio` wheel bundles both Studio and `tomojax-worker`, which also serves remote sessions and `tomojax mcp`:

```bash
uv pip install --python .venv/bin/python --prerelease=allow "tomojax[cuda12]" tomojax-studio
.venv/bin/tomojax studio
```

Use `cpu` on macOS or CPU-only Linux machines, or build from a source checkout with Rust **1.99.1** (`uv run --no-sync tomojax studio --build`; see [install and run](https://github.com/tristanmanchester/tomojax/blob/main/studio/README.md#install-and-run)). Choose **Create a project** and add scans or a series folder, or **Try a demo project** to simulate a scan and reconstruct it. Reopen a project later with `tomojax studio /path/to/project`.

See the [Studio guide](https://github.com/tristanmanchester/tomojax/blob/main/studio/README.md) for recipes, previews, scan series, measurements, comparison modes, exports, and verification, and [studio/ARCHITECTURE.md](https://github.com/tristanmanchester/tomojax/blob/main/studio/ARCHITECTURE.md) for its persistence and rendering architecture.

## Choose a workflow

| Task | Guide |
| --- | --- |
| Manage persistent projects, queue work and explore 3D results in the native GUI | [TomoJAX Studio](https://github.com/tristanmanchester/tomojax/blob/main/studio/README.md) |
| Run Studio or MCP on a laptop with data and jobs on an SSH workstation or Slurm cluster | [Remote sessions](https://tomojax.dev/remote/) |
| Load, correct, and reconstruct NXtomo, Data Exchange, Nikon, or TIFF scans | [Quickstart](https://tomojax.dev/quickstart/) |
| Supply measured geometry for parallel or laminography scans, including TIFF stacks | [Real scan guide](https://tomojax.dev/real-laminography/) |
| Import, calibrate, and reconstruct lab cone-beam CT, including multi-orbit scans | [Lab cone-beam CT](https://tomojax.dev/lab-ct/) |
| Simulate data or script the Python API | [Synthetic tomography](https://tomojax.dev/synthetic-tomography/), [examples](https://github.com/tristanmanchester/tomojax/blob/main/examples/README.md) |
| Correct per-view motion, setup angles, or the center of rotation | [Align a scan](https://tomojax.dev/align-a-scan/) |
| Reconstruct volumes larger than GPU memory, use several GPUs, or resume killed cluster jobs | [Large scans and several GPUs](https://tomojax.dev/large-scans/) |
| Export calibrated volumes, projections, or masks for Fiji, ITK, VTK, Amira, or OME-Zarr | [Export a reconstruction](https://tomojax.dev/export/) |
| Let an AI agent such as Claude Code drive TomoJAX through MCP | [Use TomoJAX from an AI agent](https://tomojax.dev/mcp/) |
| Check supported formats, models, and limitations | [Support matrix](https://tomojax.dev/support-matrix/), [known limitations](https://tomojax.dev/known-limitations/) |

## Python API

A `Scan` bundles projections with their geometry, and every operation returns a result carrying its geometry and processing record. Loading a raw acquisition corrects detector rows or view batches on demand as reconstruction, alignment, or saving reads them; call `scan.held().projections` when your own NumPy or JAX code needs the full array:

```python
import tomojax as tj

scan = tj.load("scan.nxs")
recon = tj.reconstruct(scan)                                # chooses method from geometry
recon = tj.reconstruct(scan, "cgls", iterations=50)
band = tj.reconstruct(scan, slices=range(10, 30))           # planes 10 through 29
result = tj.align(scan, fit="translations")  # result.scan holds the updated poses
tj.save("recon.nxs", tj.reconstruct(result.scan))
```

CLI options use the same names: `tomojax reconstruct scan.nxs -o recon.nxs --method cgls --iterations 50`, `tomojax reconstruct scan.nxs -o band.nxs --slices 10:30`, and `tomojax align scan.nxs -o aligned.nxs --fit translations`. Pass method-specific settings via config classes from `tomojax.recon` (such as `FISTAConfig(regularizer="huber_tv")` or `FBPConfig(exterior="zero")`) or a TOML file passed to `--config`. For region-of-interest scans where the object extends past the detector, `fourier`, `fbp`, and cone-beam FDK continue each detector row with a cylinder model by default (`exterior="cylinder"`). Iterative methods use the continued rows to estimate the contribution from outside the reconstruction grid. All methods record truncation metrics in `recon.info["truncation"]`. See [truncated scans](https://tomojax.dev/quickstart/#truncated-and-region-of-interest-scans). See [align a scan](https://tomojax.dev/align-a-scan/#settings) for alignment settings.

Build a scan from arrays with `tj.Scan(projections, geometry)` and simulate projections with `tj.project(geometry, volume)`. Volumes use `(z, y, x)` and projections use `(view, v, u)`, with detector and voxel spacings in one consistent length unit. Lower-level interfaces live in `tomojax.recon`, `tomojax.alignment`, `tomojax.corrections`, `tomojax.geometry`, `tomojax.io`, `tomojax.forward`, and `tomojax.datasets`. Start with [examples/simulate_and_reconstruct.py](https://github.com/tristanmanchester/tomojax/blob/main/examples/simulate_and_reconstruct.py) or browse [tomojax.dev](https://tomojax.dev/).

## Benchmarks

TomoJAX 1.0.0rc20 reconstructed Diamond K11 scan 52544 (8,000 views, 56.62 GB output). The table gives median seconds from launch through the final disk flush. Each row compares three interleaved repeats on the same exclusive node, with the fastest competing configuration for that GPU count.

| GPUs | Fastest other (s) | Paired TomoJAX (s) | Other / TomoJAX at comparable quality |
| --- | --- | --- | ---: |
| 1 × V100S | tomocupy fourierrec (Parzen) 101.6 | TomoJAX Fourier 50.94 | Different quality |
| 4 × V100S | tomocupy fourierrec (Parzen) 50.46 | TomoJAX Fourier 45.95 | Different quality |
| 1 × Blackwell | tomocupy fourierrec 64.94 | TomoJAX Fourier 17.96 | 3.62× |
| 8 × Blackwell | tomocupy fourierrec (Parzen) 38.94 | TomoJAX Fourier 19.28 | Different quality |

The Parzen window reduced phantom noise and broadened the edge to 5.75 px, compared with 1.25 px for TomoJAX Fourier. The last column gives a ratio only where a paired TomoJAX run met the error, noise, edge-width and contrast criteria. At comparable phantom quality, tomocupy fourierrec was the fastest other method for the full scan. Its time divided by TomoJAX’s was 2.04×, 1.10×, 3.62× and 2.04× in GPU order above. TomoJAX and httomo read the beamline layout directly. The other libraries used a row-chunked copy that cost 96.0 s to prepare once. The measurement report includes 256-row bands, additional tomocupy settings, and reconstruction error and edge resolution for each method. [Measurements](https://tomojax.dev/measurements/#full-volume-speed-on-a-synchrotron-scan) · [Full-volume chart](https://github.com/tristanmanchester/tomojax/blob/main/docs/images/speed-comparison.png)

For direct solvers (`fourier`, unrolled `fbp`, FDK) and supported iterative paths (`cgls`, `sirt`, `mlem`, and unmasked ordinary CUDA Joseph `fista`), volumes larger than GPU memory stream automatically in host slabs (pass `out=` to stream a rolled parallel detector from array input). In an October 2026 run on an 8 GB laptop GPU, slabbed SIRT of a full Diamond I12 scan (1,801 views of 2,160 × 2,560 pixels into a 56.6 GB volume) used 1.4 GB of VRAM at 1.13× the per-voxel time of an eight-row in-core run; SPDHG-TV requires five device-resident volumes and does not use host slabs ([large scans](https://tomojax.dev/large-scans/)).

## Development and license

See [CONTRIBUTING.md](https://github.com/tristanmanchester/tomojax/blob/main/CONTRIBUTING.md) for development setup, conventions, and test commands, and [CHANGELOG.md](https://github.com/tristanmanchester/tomojax/blob/main/CHANGELOG.md) for release notes.

TomoJAX is licensed under [GPL-3.0-only](https://github.com/tristanmanchester/tomojax/blob/main/LICENSE).
