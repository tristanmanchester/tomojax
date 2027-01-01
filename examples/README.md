# Runnable examples

These scripts run from the repository root using public TomoJAX APIs. Most write no files unless an output path is given; the watch-figure scripts below default to writing into `images/` (pass `--out` to write elsewhere) and cache intermediate meshes and projections under `.artifacts/figures/watch`.

## Project and reconstruct a volume

```bash
uv run --no-sync python examples/simulate_and_reconstruct.py
```

[simulate_and_reconstruct.py](simulate_and_reconstruct.py) creates a 32³ Shepp–Logan phantom, simulates 60 parallel projections with the Joseph model, runs 24 CGLS iterations, and prints the shapes and full-volume relative L2 error. Prefix with `JAX_PLATFORMS=cpu` to run on CPU. For independent benchmarks against analytic references and real scans, see [measurements](../docs/measurements.md).

## Reproduce the README figures

The README shows Calibre 11.5, a 29 mm mechanical movement with a pin-wheel escapement and a balance with a hairspring, inside a 36.4 mm steel case with lugs, crown, dial, hands, and moonphase. Blender models each material as a closed mesh ([movement](../bench/phantoms/watch_blender.py), [case](../bench/phantoms/watch_case_blender.py)). The reconstruction, alignment, static volume render, and Studio gallery scripts below trace 120 keV rays through the full cased watch with gVXR, averaging 2 × 2 subpixel transmissions before Poisson noise and `-log`. The reference volume integrates mesh occupancy exactly along `z` across 4 × 4 sub-columns per voxel in `x` and `y` ([mesh_voxels.py](../bench/phantoms/mesh_voxels.py)).

Running these requires a CUDA GPU, Blender 4.5, and the gVXR environment described in [bench/README.md](../bench/README.md#watch-movement-phantom) (located under `.artifacts` or passed via `--blender` and `--gvxr-python`):

```bash
uv sync --locked --extra cuda12 --group examples --no-dev
uv run --no-sync python examples/reconstruct_watch.py
uv run --no-sync python examples/align_watch.py
uv run --no-sync python examples/render_watch.py
```

By default, each script writes its figure to `images/` (overwriting the tracked figure unless `--out` is given) alongside a JSON record of settings and timings (plus reconstruction/pose errors for `reconstruct_watch.py` and `align_watch.py`; `align_watch.py` also saves `alignment-slices.npz` in its cache), caching meshes and projections under `.artifacts/figures/watch` (first run builds the meshes in ~40 s). Timings below are on one RTX PRO 6000 Blackwell GPU.

### Reconstruct a few-view, noisy scan

[reconstruct_watch.py](reconstruct_watch.py) simulates 300 views over 180° at 2 × 10⁵ photons per pixel and reconstructs a 32-slice slab through the hairspring on 40.6 µm voxels (`1280 × 1280 × 32`) with Hann FBP (relative L2 error 0.242 in 1.12 s) and 200 iterations of nonnegative FISTA-TV (`tv_weight=3e-6`, error 0.065 in 8 s).

### Align a scan with per-view motion

[align_watch.py](align_watch.py) simulates 600 views of cased Calibre 11.5 on 54.2 µm voxels (`960 × 960 × 224`) at 2 × 10⁵ photons per pixel with a 5.3 px center offset plus per-view wobble and jitter (up to 0.25° rotations, 2.4 px across the axis, 1.5 px along it). `tj.align(scan, fit=("center", "translations", "rotations"), resolution=512)` took 108 s, recovering per-view shifts to 0.07 px across and 0.02 px along the axis and rotations to 0.06° RMS or better (0.27 px detector landmark RMS after registering the fitted and true frames). Relative L2 error fell from 0.719 with nominal geometry to 0.301 after alignment, matching the true-pose reconstruction (0.301) with the same 200-iteration FISTA-TV settings (`tv_weight=3e-6`).

A constant translation and a center offset can account for the same displacement. [Check the result](../docs/align-a-scan.md#check-the-result) in detector coordinates.

### Volume-render a reconstruction

The left panel of the README animation shows 12 hours in 12 seconds. Each frame advances the [watch mechanism](../bench/phantoms/watch_mechanics.py) by one minute and turns the case by half a degree. The hands move between views, so the renderer computes all 720 projections separately. It averages the seconds hand over each minute to keep it from appearing frozen. The right panel and the [interactive figure](https://tomojax.dev/#calibre-115) render the bare movement with five [color scales](../images/calibre-115.json) from the same reconstructed voxels.

[render_watch.py](render_watch.py) produces the static cutaway render of the cased watch (`images/watch-render.png`). It simulates 600 views at 2 × 10⁵ photons per pixel and reconstructs an 896 × 896 × 212 grid of 58.0 µm voxels with 60 FISTA-TV iterations (`tv_weight=3e-6`, 21 s), clips the dial and caseback in `z`, saves the volume in `.artifacts/figures/watch/render-volume.npy`, and renders it in [JAX](_volume_render.py).

### Write the raw scan behind the Studio pictures

[studio_watch_scan.py](studio_watch_scan.py) writes the scan that the Studio pictures show: 600 raw views of 928 × 224 pixels (58.0 µm) of cased Calibre 11.5 as uint16 counts with 20 flat and 10 dark fields in one NXtomo file. The rotation axis is 10.6 pixels off the detector center, the sample wobbles and drifts smoothly between views, 40 detector columns have drifted since the flat fields were taken, and every view carries zingers. `just studio-gallery` writes it, opens it in Studio and captures the pictures (see [Studio verification](../studio/README.md#verification)). The gVXR trace takes ~4 minutes.

## Prepare and align complex ptychography projections

```bash
uv sync --locked --extra cuda12 --extra fourier-cuda12 --no-dev
uv run --no-sync python examples/align_ptychography.py /path/to/porous_glass_dataset.mat
```

[align_ptychography.py](align_ptychography.py) reads either PSI MATLAB file: `porous_glass_dataset.mat` (v7.3, measured and aligned) or `example_data.mat` (v5, simulated with motion), preparing complex transmission in bounded device batches. For a fast CPU preview of the simulation, bin the unwrapped phase (not the complex pixels):

```bash
JAX_PLATFORMS=cpu uv run --no-sync python examples/align_ptychography.py \
  /path/to/example_data.mat --binning 4 -o phase-slices.npz
```

In Python:

```python
from examples.align_ptychography import run_example

volume, poses, report = run_example("example_data.mat", binning=4)
print(volume.shape, report["value_unit"])
```

The underlying public calls are:

```python
import tomojax as tj
from tomojax.corrections import remove_phase_ramp, unwrap_phase

phase = -remove_phase_ramp(unwrap_phase(objects), air_mask=air * abs(objects) ** 2)
scan = tj.Scan(phase, geometry)  # (view, v, u) in pixel units
aligned = tj.align(scan)
reconstruction = tj.reconstruct(aligned.scan, "fourier")
```

Adjust the air mask and border crop for other samples so `air_mask` covers only background air. For the measured file, recorded wavelength and pixel size convert reconstructed phase to refractive-index decrement (`wavelength / (2 * pi * pixel_size)`); the uncalibrated simulation reports `rad/pixel`. Pass `-o slices.npz` to save orthogonal slices, poses, and unit metadata.

To save the prepared phase as a `.nxs` dataset for the CLI (skipping any absorption logarithm):

```python
import numpy as np
import tomojax as tj
from examples.align_ptychography import make_scan, prepare_phase, read_psi_objects

objects, angles, _, _ = read_psi_objects("example_data.mat")
air = np.zeros(objects.shape[-2:], dtype=np.float32)
air[:, :50] = air[:, -50:] = 1
scan = make_scan(prepare_phase(objects, air), angles, binning=4)
aligned = tj.align(scan)
tj.save("aligned-phase.nxs", aligned.scan)
```

```bash
tomojax reconstruct aligned-phase.nxs -o phase-recon.nxs --method fourier
tomojax inspect phase-recon.nxs --preview-dir phase-previews
```

## Preview a real cone-beam orbit on a CPU

[import_walnut.py](import_walnut.py) prepares a single-orbit CWI walnut scan for CPU FDK or CGLS without ASTRA; follow [try one CWI walnut orbit on a CPU](../docs/lab-ct.md#try-one-cwi-walnut-orbit-on-a-cpu).

## Bring a real multi-orbit scan into register

Download and unzip a walnut from the CWI FleX-ray collection (Der Sarkissian et al., Scientific Data 6, 215, 2019; [Zenodo 2686726](https://zenodo.org/records/2686726)):

```bash
uv run --no-sync python examples/align_walnut_orbits.py ~/data/walnuts/Walnut1 -o walnut.nxs
```

[align_walnut_orbits.py](align_walnut_orbits.py) loads all three orbits with their uncorrected scanner geometry via `tj.load`, bins 2 × 2, aligns every 4th view (900 views) with `tj.align`, prints relative orbit heights, and reconstructs 20 iterations of nonnegative least squares. For the full unbinned 3,600-view Walnut 1 benchmark (972 × 768 detector), see [alignment measurements](../docs/measurements.md#known-pose-twins-and-real-scans), where `tj.align` recovered orbit heights of −0.385 and −0.753 mm against the authors' −0.397 and −0.794 mm in 292 s warm / 313 s cold on one V100S GPU.

![Walnut 1, axial and vertical slices from the published reference and three reconstructions using nominal, fitted and authors’ corrected orbit geometries.](../docs/images/walnut_alignment_slices.png)

![Heights of orbits 2 and 3 relative to orbit 1 for the walnut study shown above, with the fitted and authors’ corrections in millimeters.](../docs/images/walnut_alignment_heights.png)

## Reconstruct raw laminography from nominal geometry

[align_laminography.py](align_laminography.py) attaches nominal tilt (`--tilt`) and pixel pitch (`--pixel`) to raw laminography frames and fits translations, tilt, and roll jointly (override with `--fit`). Diamond/GDA layouts are detected automatically; pass `--data-path`, `--angles-path`, and `--image-key-path` for other HDF5 files. See [automatic NeXus laminography](../docs/real-laminography.md#automatic-nexus-laminography).

## Gallery figures

The scripts in [gallery/](gallery) generate the figures shown in [docs/gallery.md](../docs/gallery.md) and the topic guides. Most take an output PNG path. `alignment_ladder.py` takes an output directory and writes six figures. The procedural generators cache phantoms under `.artifacts/figures`. Install Matplotlib with `uv sync --locked --extra cuda12 --group examples --no-dev` (or `--extra cpu`).

[chip_laminography.py](gallery/chip_laminography.py) takes the [TXJ100 generator](../bench/phantoms/bga100/README.md) output and a destination directory. It plots the alignment and solder inspection after `verify.py` finishes. Render the `open` and `stack` views in Blender to include the package illustration.

## Reconstruct a moving watch and a chip with RAM 2

Follow the [RAM 2 tutorial](../docs/learned-reconstruction.md) to set up the simulator and model. [ram2_ct.py](gallery/ram2_ct.py) generates five figures comparing motion correction, view count, angular coverage, intensity scaling, and photon noise against CAD sections.

## Train a denoiser through the PyTorch projector

With a CUDA build of PyTorch installed, run [train_denoiser.py](train_denoiser.py) on the Diamond I12 NXtomo row cut (Zenodo 3339629):

```bash
python examples/train_denoiser.py full_rows1048-1111.nxs --center-px -138
```

A small residual CNN trains across two disjoint angle-interleaved view sets (one for FBP input, one for image and projection targets, backpropagating through `tomojax.torch.Projector`'s exact transpose), with a third set held out for projection-error reporting. Defaults bin 8 × 8 over all views for 500 steps; avoid undersampling the splits so the CNN does not learn to blur angular detail. `--center-px` specifies the rotation center in native pixels (omit to estimate it automatically). Pass `--output result.npz` to save outputs.
