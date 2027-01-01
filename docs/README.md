# TomoJAX documentation

TomoJAX loads, calibrates, aligns, and reconstructs parallel-beam tomography, laminography, and lab cone-beam CT in JAX with exact-transpose CUDA kernels — from Python, the CLI, the PyTorch bridge, the native Studio desktop workspace, or an AI agent over MCP.

## Guides

| Task | Guide |
| --- | --- |
| Install CPU, CUDA 12, Studio, or worker dependencies | [Installation](installation.md) |
| Correct a three-pixel center error on a simulated scan | [Ten-minute tutorial](tutorial.md) |
| Manage persistent projects, multi-way recipes, Slurm arrays, and 3D viewing in the native GUI | [TomoJAX Studio](../studio/README.md) |
| Load, correct, and reconstruct NXtomo, Data Exchange, Nikon, or TIFF scans | [Quickstart](quickstart.md) |
| Run first-slice recipes for ESRF, TOMCAT, SYRMEP, cSAXS, Diamond I13, and offset-detector half-acquisition | [Beamline exports](beamline-exports.md) |
| Simulate data or script the Python API | [Synthetic tomography](synthetic-tomography.md), [examples](../examples/README.md) |
| Supply measured geometry for parallel or laminography scans, including TIFF stacks | [Real parallel and laminography scans](real-laminography.md) |
| Import, calibrate, and reconstruct lab cone-beam CT, including multi-orbit scans | [Lab cone-beam CT](lab-ct.md) |
| Correct per-view motion, setup angles, or the center of rotation | [Align a scan](align-a-scan.md) |
| Reconstruct volumes larger than GPU memory, use several GPUs, or resume killed cluster jobs | [Large scans and several GPUs](large-scans.md) |
| Reconstruct on a cluster and view the result on a laptop | [Remote sessions](remote.md) |
| Export calibrated volumes for ImageJ, Fiji, ITK, VTK, Amira, or OME-Zarr | [Export a reconstruction](export.md) |
| Differentiate through exact-transpose CUDA projectors in PyTorch | [PyTorch bridge](pytorch.md) |
| Reconstruct a moving watch and a chip with RAM 2 | [Learned CT reconstruction](learned-reconstruction.md) |
| Let an AI agent such as Claude Code or Codex drive TomoJAX through MCP | [Use TomoJAX from an AI agent](mcp.md) |
| Split observations for held-out validation | [Held-out evaluation](held-out-evaluation.md) |
| Browse reconstructed examples | [Gallery](gallery.md) |
| Review speed, accuracy, scaling, and memory benchmarks across 9 libraries | [Measurements](measurements.md) |
| Check Lean 4 proofs, Z3 floating-point checks, and mutation-tested invariants | [Formal verification](../formal/README.md) |
| Check supported formats, models, and scope | [Support matrix](support-matrix.md), [known limitations](known-limitations.md) |

## Example reconstructions

![Four reconstructed slices, one per geometry: a sandstone plug from Diamond I12 in parallel beam, a layer of glass spheres from Diamond K11 laminography, a copper oxide specimen from a Zeiss Xradia cone-beam scan, and a CWI walnut from three cone-beam orbits.](images/geometry-montage.png)

Four real scans cropped to the sample: Diamond I12 sandstone (parallel beam, ring-corrected, FBP at native detector resolution), Diamond K11 scan 54286 (laminography, aligned with `tj.align(scan)`, FBP at 2.16 µm), Zeiss Xradia CuO_2 tomo-B (cone beam, FDK at 1.13 µm using recorded center and shifts), and CWI walnut 1 (three cone orbits, 2×2 binned detector, CGLS on the authors' 0.1 mm grid).

```bash
# Requires a checkout with the examples dependency group (Matplotlib) and local scan files in DATA
uv sync --group examples
uv run --no-sync python examples/gallery/geometry_montage.py DATA geometry-montage.png
```

## Speed against other libraries

The chart compares full-volume reconstructions of Diamond K11 scan 52544. The [measurements page](measurements.md#full-volume-speed-on-a-synchrotron-scan) gives timings for all nine libraries, edge widths, and the cost of preparing each library’s input.

![Full K11 volume, 16 methods across four GPU configurations. Elapsed time is shown beside phantom error and edge width in pixels.](images/speed-comparison.png)

## Python reference and modules

Run `just docs` from a development checkout to build the Sphinx API reference at `.artifacts/docs/index.html` and generate the site's API pages from the NumPy-style docstrings, and `just docstrings` to validate parameter coverage.

Import through public package roots or their `.api` facades; modules starting with `_` and `tomojax.core` are internal.

- [Command line](../src/tomojax/cli/README.md): commands, conventions, live progress, and `--config` files.
- [Worker protocol](protocol.md): JSON Lines session protocol (`tomojax-worker serve`, `tomojax-worker connect`, and `tomojax serve`) and [progress metrics](progress-metrics.md).
- [Geometry](../src/tomojax/geometry/README.md): grids, detectors, coordinate frames, and poses.
- [Forward projection](../src/tomojax/forward/README.md): Joseph projection and derivatives.
- [Reconstruction](../src/tomojax/recon/README.md): solvers and configuration classes.
- [Corrections](../src/tomojax/corrections/README.md): flat/dark, phase retrieval, ring removal, and beam hardening.
- [IO](../src/tomojax/io/README.md): dataset formats, metadata readers, and TIFF angle files.
- [Alignment](../src/tomojax/alignment/README.md): axial center measurement, joint alignment solver, and convergence criteria.
- [Architecture map](architecture-map.md): subsystem ownership, shared vocabulary, and sources of truth.
- [Benchmarks](../bench/README.md): rerunning comparisons with ASTRA and TIGRE.
- [Contributing](../CONTRIBUTING.md): development setup, checks, and release process.
- [Changelog](../CHANGELOG.md): behavioral changes and migration notes.
