<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/tristanmanchester/tomojax/raw/main/assets/brand/tomojax-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://github.com/tristanmanchester/tomojax/raw/main/assets/brand/tomojax-logo.svg">
  <img alt="TomoJAX" src="https://github.com/tristanmanchester/tomojax/raw/main/assets/brand/tomojax-logo.svg" width="320">
</picture>

**Fast, exact-transpose X-ray tomography in JAX and CUDA.** TomoJAX loads, calibrates, aligns, and reconstructs parallel-beam tomography, laminography, and lab cone-beam CT — from Python, the CLI, a native desktop Studio, or an AI agent over MCP.

Full documentation is at [tomojax.dev](https://tomojax.dev).

![A blue X-ray of Calibre 11.5 advancing 12 hours in one turn beside a volume rendering of the bare movement in cyan and coral.](https://github.com/tristanmanchester/tomojax/raw/main/images/calibre-115.webp)

**Inside Calibre 11.5.** Left: simulated 120 keV X-ray of the watch turning once in 12 seconds while its hands advance 12 hours. Right: the bare 29 mm movement reconstructed by TomoJAX from 600 gVXR projections using FISTA-TV on 38.5 µm voxels, colored by X-ray attenuation. [Explore the scan](https://tomojax.dev/#calibre-115) · [How it was made](https://github.com/tristanmanchester/tomojax/blob/main/examples/README.md#volume-render-a-reconstruction)

## Why TomoJAX

![Overview of TomoJAX: unified differentiable CUDA/JAX engine across parallel beam, laminography, and cone beam with Python, CLI, Studio, and MCP surfaces and Lean 4/Z3 formal verification, beside Blackwell synchrotron throughput, missing-cone FISTA-TV, and Diamond K11 TEM joint alignment.](https://github.com/tristanmanchester/tomojax/raw/main/images/tomojax-overview.png)

- **Fastest full-volume synchrotron reconstruction.** Reconstructs an 8,000-view, 56.6 GB Diamond K11 scan directly from raw beamline files in **17.6 s** on one Blackwell GPU — **3.6× faster than tomocupy** at matched sharpness and **10× faster than ASTRA and TIGRE**, without their 96-second reformatting copy. Cone-beam FISTA-TV runs **10× faster than TIGRE** at equal error.
- **One exact-transpose CUDA engine for JAX and PyTorch.** Unified Joseph plane-sampling projectors for parallel beam, tilted laminography, and multi-orbit cone beam, with gather-based exact transposes (no scattered atomics), first-order volume and pose gradients in JAX and [PyTorch](https://tomojax.dev/pytorch/), and zero-copy tensor exchange through DLPack.
- **Alignment that recovers real geometry and motion.** Direct full-width axial center finding hits **0.029 px** median error in **0.3 s** without reconstructing a volume. Joint Gauss–Newton/Schur alignment solves for the volume alongside center, tilt, roll, per-view drift and slips, and wobble — **8.4× faster with 75× lower pose error than TomoPy**.
- **Real beamline and lab files, self-calibrating defaults.** Opens NXtomo, NeXus, Data Exchange, Nikon `.xtekct`, Zeiss `.txrm`, CWI FleX-ray, ESRF Bliss/EDF/PyHST, SkyScan, PSI cSAXS, and TIFF stacks directly and streams raw counts on demand. Automatic solver selection, noise-calibrated TV weights, split-half CGLS stopping, zero-parameter ring removal, view-weighted flats, and cylinder-exterior truncation modeling work out of the box.
- **8 GB laptops to multi-GPU Slurm clusters.** Automatic host-slab streaming reconstructs a **56.6 GB** synchrotron volume with iterative SIRT on an 8 GB laptop GPU in **1.4 GB of VRAM**. Scales across multiple GPUs and checkpoints cleanly on `SIGTERM` or Slurm preemption for exact resume.
- **Native Studio desktop app and MCP server.** [TomoJAX Studio](https://github.com/tristanmanchester/tomojax/blob/main/studio/README.md) gives you persistent projects, multi-way recipes, side-by-side comparison, GPU 3D ray casting, Slurm job arrays, remote SSH execution from a laptop, and an embedded agent panel. `tomojax mcp` exposes the full workflow to Claude Code, Codex, and other MCP clients.
- **Formally verified models, tested kernels.** [Lean proofs and Z3 checks](https://tomojax.dev/formal-verification/) cover 18 components, including projector adjointness, pose derivatives, and slab coverage. Some results require explicit rounding bounds. For example, Z3 checks `floor_split` for every binary32 input with magnitude below 2²². CI compares production code with independent calculations and tests deliberate changes to proofs and kernel code.

## Reconstruction and alignment in action

![Truth, filtered backprojection and FISTA-TV slices through the hairspring of Calibre 11.5, with close-ups of the balance on one gray scale.](https://github.com/tristanmanchester/tomojax/raw/main/images/reconstruction-example.png)

**Few-view, noisy reconstruction.** From 300 views at 2 × 10⁵ photons per pixel over the 32-slice slab through the hairspring of cased Calibre 11.5 (`40.6 µm` voxels), FISTA-TV cuts relative L2 error nearly **4×** over filtered backprojection — from **0.242** down to **0.065** in **8 s** on one Blackwell GPU (1.12 s for FBP). [Reproduce the figure](https://github.com/tristanmanchester/tomojax/blob/main/examples/README.md#reconstruct-a-few-view-noisy-scan)

![Nominal-geometry, aligned and true slices of Calibre 11.5, close-ups of the balance, and recovered against true shifts for every view.](https://github.com/tristanmanchester/tomojax/raw/main/images/alignment-example.png)

**Joint volume-and-pose alignment.** On 600 views of cased Calibre 11.5 (`960 × 960 × 224`, `54.2 µm` voxels) with a 5.3 px center offset plus per-view wobble and jitter, `tj.align` recovers per-view shifts to **0.07 px** across and **0.02 px** along the axis (and rotations to **0.06° RMS** or better) in **108 s** on one Blackwell GPU, dropping reconstruction error from **0.719** to **0.301** (matching the true-pose reconstruction at **0.301**). Fit `"center"` directly across the full detector width on axial parallel scans, `"translations"` by default, or add `"tilt"`, `"roll"`, and `"rotations"` in one joint optimization. [Align a scan](https://tomojax.dev/align-a-scan/) · [Reproduce the figure](https://github.com/tristanmanchester/tomojax/blob/main/examples/README.md#align-a-scan-with-per-view-motion)

## Benchmarks

Full-volume reconstruction of Diamond K11 scan 52544 (8,000 views of 2,160 × 2,560 pixels; 88.5 GB raw uint16 input, 56.62 GB float32 output). Median seconds from launch through final disk flush across three fresh-process launches on exclusive nodes, comparing methods at matched phantom sharpness (1.25–1.50 px edge width):

| GPUs | TomoJAX Fourier (s) | tomocupy fourierrec (s) | ASTRA FBP (s) | TIGRE FBP (s) | Speedup vs fastest matched |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × V100S | **50.94** | 103.9 | 715.4 | 532.6 | **2.04×** |
| 4 × V100S | **45.95** | 50.71 | 197.6 | 161.2 | **1.10×** |
| 1 × Blackwell | **17.59** | 64.94 | 175.4 | 176.2 | **3.62×** |
| 8 × Blackwell | **19.28** | 39.34 | 44.23 | 49.06 | **2.04×** |

*Each timing column shows the fastest three-launch median across rc20 jobs; on one Blackwell GPU, the `3.62×` speedup is the same-job paired ratio (`64.94 s / 17.96 s`, shown in panel **b** of the overview figure above).*

- **Zero reformatting tax:** TomoJAX reads the beamline HDF5 layout directly. Seven competing libraries (including tomocupy, ASTRA, TIGRE, LEAP, CIL, and Nabu) required a **96.0 s** row-chunked copy beforehand, excluded from their times above.
- **Full sharpness, no blur tricks:** tomocupy's default Parzen preset blurs edges 4.6× (to 5.75 px vs 1.25 px for TomoJAX Fourier); TomoJAX still finishes ahead of even that blurred preset on every GPU count.
- **Cone-beam & iterative:** On 512³ cone-beam FISTA-TV, TomoJAX reaches equal error **10× faster than TIGRE** (40.2 s vs 399.4 s) and hits **0.0164** relative error in 117 s vs CIL's **0.0241** in 2,203 s. On three-orbit CWI Walnut 1, TomoJAX runs **2.06× faster than LEAP** on FDK and **1.50× faster than ASTRA** on CGLS — with an exact transpose.
- **Alignment & center finding:** Direct axial center finding achieves **0.029 px** median error (`119/120` within 1 px vs Algotom default `9/120`) in 0.30 s. Joint alignment runs **8.4× faster** with **76.7× lower pose error** than TomoPy (36 s, 0.025 px RMS vs 302 s, 1.89 px). Across 42 CWI walnuts, median absolute orbit-height errors were **0.014 mm** for orbit 2 and **0.022 mm** for orbit 3.
- **Out-of-core on 8 GB VRAM:** Slabbed SIRT reconstructed a full 56.6 GB Diamond I12 scan on an 8 GB RTX 4070 Laptop GPU using **1.41 GB of VRAM** at 1.13× the per-voxel time of an in-core run.

[Full measurements across 9 libraries](https://tomojax.dev/measurements/) · [Full-volume chart](https://github.com/tristanmanchester/tomojax/blob/main/docs/images/speed-comparison.png) · [Reproduce the benchmarks](https://github.com/tristanmanchester/tomojax-benchmarks/blob/8671be80e14e15f41f67982980ef24fe71f066ad/README.md#rebuild-the-tables-and-plots-on-cpu)

## Studio

[TomoJAX Studio](https://github.com/tristanmanchester/tomojax/blob/main/studio/README.md) is a native [Rune](https://github.com/anomalyco/rune) desktop workspace for persistent tomography projects. Build multi-way **Recipes**, run anything from a 20-slice interactive preview to a whole-scan Slurm queue locally or over SSH ([remote sessions](https://tomojax.dev/remote/)), compare results side by side or with difference maps, launch scan series as one Slurm array from **Overview**, explore volumes in linked **Planes**, **3D**, or **Both**, and collaborate with your own Claude Code or Codex directly in the **Ask about this** panel.

![Studio in 3D mode on the simulated Calibre 11.5 watch scan. A clip box cuts away the dial and upper bridges to show the balance wheel with its timing screws, the gear train and the mainspring barrel inside the steel case.](https://github.com/tristanmanchester/tomojax/raw/main/docs/images/studio-explore-3d.webp)

Use **Python 3.12–3.14**. Specify the version because `uv venv` can select Python 3.15, which lacks a compatible CuPy wheel for CUDA 12.

On Linux (`x86_64` or `aarch64`) with an NVIDIA GPU, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands in a new directory.

```bash
uv venv --python 3.14
source .venv/bin/activate
uv pip install "tomojax[cuda12]" tomojax-studio
tomojax studio
```

On Apple silicon macOS or CPU-only Linux, replace `tomojax[cuda12]` with `tomojax[cpu]`. The Studio wheel includes `tomojax-worker` for SSH sessions and `tomojax mcp`. Run `tomojax studio --demo` to try a sample project or `tomojax studio /path/to/project` to reopen a saved project.

See the [Studio guide](https://github.com/tristanmanchester/tomojax/blob/main/studio/README.md) and [studio/ARCHITECTURE.md](https://github.com/tristanmanchester/tomojax/blob/main/studio/ARCHITECTURE.md).

## First reconstruction

If you installed Studio above, skip this setup and use the same environment. To try TomoJAX on the CPU without Studio, run these commands in a new directory on Linux or Apple silicon macOS.

```bash
uv venv --python 3.14
source .venv/bin/activate
uv pip install "tomojax[cpu]"
```

Simulate a scan, reconstruct it, and check the saved volume.

```bash
tomojax simulate -o synthetic.nxs --size 32 --n-views 60
tomojax reconstruct synthetic.nxs -o recon.nxs
tomojax inspect recon.nxs --preview-dir previews
```

`reconstruct` selects the Fourier-slice inverse automatically and writes the volume, geometry, and processing record to `recon.nxs`. `inspect` validates the file (`Valid: yes`) and writes central-slice PNGs to `previews/`.

Try the [ten-minute tutorial](https://tomojax.dev/tutorial/) to see how a misplaced rotation center changes a slice and how to recover it. See [installation](https://tomojax.dev/installation/) for CUDA 12 setup and the [quickstart](https://tomojax.dev/quickstart/) for real beamline and lab data. Run `tomojax <command> --help` or see the [CLI overview](https://github.com/tristanmanchester/tomojax/blob/main/src/tomojax/cli/README.md).

## Python API

A `Scan` bundles projections with geometry, and every operation returns a self-describing result carrying its geometry and processing record. Raw acquisitions stream and calibrate detector rows or view batches on demand:

```python
import tomojax as tj

scan = tj.load("scan.nxs")
recon = tj.reconstruct(scan)                           # selects solver from geometry
recon = tj.reconstruct(scan, "cgls", iterations=50)
band = tj.reconstruct(scan, slices=range(10, 30))      # axial planes 10 through 29
result = tj.align(scan, fit="translations")            # result.scan holds updated poses
tj.save("recon.nxs", tj.reconstruct(result.scan))
```

CLI flags mirror Python keywords (`tomojax reconstruct scan.nxs -o recon.nxs --method cgls --iterations 50`, `--slices 10:30`, `tomojax align --fit translations`). Configure solvers with typed dataclasses from `tomojax.recon` (such as `FISTAConfig(regularizer="huber_tv")`) or a TOML file via `--config`. All seven solvers model exterior attenuation by default (`exterior="cylinder"`) so region-of-interest scans reconstruct cleanly without rim or bowl artifacts ([truncated scans](https://tomojax.dev/quickstart/#truncated-and-region-of-interest-scans)).

Construct scans from arrays with `tj.Scan(projections, geometry)` and simulate projections with `tj.project(geometry, volume)`. Volumes use `(z, y, x)` and projections use `(view, v, u)` in one consistent physical length unit. Lower-level modules live in `tomojax.recon`, `tomojax.alignment`, `tomojax.corrections`, `tomojax.geometry`, `tomojax.io`, `tomojax.forward`, `tomojax.torch`, and `tomojax.datasets`. Start with [examples/simulate_and_reconstruct.py](https://github.com/tristanmanchester/tomojax/blob/main/examples/simulate_and_reconstruct.py) or browse [tomojax.dev](https://tomojax.dev/).

## Choose a workflow

| Task | Guide |
| --- | --- |
| Manage projects, multi-way recipes, Slurm arrays, and 3D viewing in the native GUI | [TomoJAX Studio](https://github.com/tristanmanchester/tomojax/blob/main/studio/README.md) |
| Run Studio or MCP on a laptop with data and jobs on an SSH workstation or Slurm cluster | [Remote sessions](https://tomojax.dev/remote/) |
| Load, correct, and reconstruct NXtomo, Data Exchange, Nikon, or TIFF scans | [Quickstart](https://tomojax.dev/quickstart/) |
| First-slice recipes for ESRF, TOMCAT, SYRMEP, cSAXS, Diamond I13, and half-acquisition | [Beamline exports](https://tomojax.dev/beamline-exports/) |
| Supply measured geometry for parallel or laminography scans, including TIFF stacks | [Real scan guide](https://tomojax.dev/real-laminography/) |
| Import, calibrate, and reconstruct lab cone-beam CT, including multi-orbit scans | [Lab cone-beam CT](https://tomojax.dev/lab-ct/) |
| Correct per-view motion, setup angles, or the center of rotation | [Align a scan](https://tomojax.dev/align-a-scan/) |
| Reconstruct volumes larger than GPU memory, use several GPUs, or resume killed cluster jobs | [Large scans and several GPUs](https://tomojax.dev/large-scans/) |
| Differentiate through exact-transpose CUDA projectors in PyTorch | [PyTorch bridge](https://tomojax.dev/pytorch/) |
| Export calibrated volumes, projections, or masks for Fiji, ITK, VTK, Amira, or OME-Zarr | [Export a reconstruction](https://tomojax.dev/export/) |
| Let an AI agent such as Claude Code or Codex drive TomoJAX through MCP | [Use TomoJAX from an AI agent](https://tomojax.dev/mcp/) |
| Simulate data or script the Python API | [Synthetic tomography](https://tomojax.dev/synthetic-tomography/), [examples](https://github.com/tristanmanchester/tomojax/blob/main/examples/README.md) |
| Review speed, accuracy, scaling, and memory benchmarks across 9 libraries | [Measurements](https://tomojax.dev/measurements/) |
| Check Lean 4 proofs, Z3 bounds, and mutation-tested invariants | [Formal verification](https://tomojax.dev/formal-verification/) |
| Check supported formats, solvers, and scope | [Support matrix](https://tomojax.dev/support-matrix/), [known limitations](https://tomojax.dev/known-limitations/) |

## Development and license

See [CONTRIBUTING.md](https://github.com/tristanmanchester/tomojax/blob/main/CONTRIBUTING.md) for development setup, conventions, and test commands, and [CHANGELOG.md](https://github.com/tristanmanchester/tomojax/blob/main/CHANGELOG.md) for release notes.

TomoJAX is licensed under [GPL-3.0-only](https://github.com/tristanmanchester/tomojax/blob/main/LICENSE).
The [phantom generators](https://github.com/tristanmanchester/tomojax/tree/main/bench/phantoms) use the MIT License. Their synthetic data are available under CC0 1.0.
