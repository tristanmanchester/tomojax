# Simulate and reconstruct tomography data

Simulate synthetic scans to verify an installation or test reconstruction settings before running on real data.

## Generate a parallel scan

```bash
tomojax simulate -o synthetic.nxs --size 32 --n-views 60
tomojax reconstruct synthetic.nxs -o recon.nxs
tomojax inspect recon.nxs --preview-dir previews
```

`--size 32` builds a 32³ Shepp–Logan phantom and a 32×32 detector. `reconstruct` selects the Fourier-slice inverse automatically for this axial parallel scan (pass `--method fourier --filter ramp` to match FBP's detector response instead of Fourier's sharper, noisier native response; method-specific flags require an explicit `--method`). `inspect` writes the three central volume slice PNGs to `previews/` (`projection.png` is also written when you inspect `synthetic.nxs` or reconstruct with `--include-scan`).

Run `tomojax simulate --help` for other phantoms, Poisson noise (`--poisson-scale`), and random seeds (`--seed`). Detector artifacts (dead or hot pixels, zingers, stripes) and custom `grid` or `detector` shapes can be configured in a TOML file passed to `--config`; `tomojax simulate --config-keys` lists every key.

## Try tilted geometry

```bash
tomojax simulate -o tilted.nxs --geometry lamino --tilt 30 --size 32 --n-views 60
tomojax reconstruct tilted.nxs -o tilted-recon.nxs \
  --method fista --iterations 50 --tv-weight 0.005 --nonnegative
tomojax inspect tilted-recon.nxs --preview-dir tilted-previews
```

`--tilt` is the angle of the rotation axis away from the perpendicular tomography axis. Because laminography leaves a cone of frequencies around the rotation axis unmeasured, features blur along that axis. Omitting `--iterations` and `--tv-weight` lets FISTA calibrate the TV weight from the projections and stop at the estimated noise level (up to 200 updates per solve; full tilted orbits run a coarse depth solve before native band solves).

![Two rows, parallel beam and 30° laminography: the phantom's central slice, its first projection, the sinogram of the central detector row, and the reconstruction across and along the rotation axis. The laminography reconstruction is blurred along the axis.](images/synthetic-scans.png)

Both workflows above run at `--size 128`, with FISTA's automatic TV weight (capped at 50 native updates) and projections drawn from the simulation files:

```bash
# Run from a source checkout with `uv sync --group examples` (Matplotlib)
uv run --no-sync python examples/gallery/synthetic_scans.py synthetic-scans.png
```

## Use the Python API

From a checkout, run the standalone example:

```bash
python examples/simulate_and_reconstruct.py
```

[examples/simulate_and_reconstruct.py](../examples/simulate_and_reconstruct.py) builds a `Grid`, `Detector`, and `ParallelGeometry`, projects a phantom with `tj.project`, and reconstructs with CGLS:

```python
import numpy as np
import tomojax as tj
from tomojax.datasets import shepp_logan_3d

grid = tj.Grid(32, 32, 32, 1.0, 1.0, 1.0)
geometry = tj.ParallelGeometry(
    grid,
    tj.Detector(32, 32, 1.0, 1.0),
    np.linspace(0, 180, 60, endpoint=False),
)
scan = tj.Scan(tj.project(geometry, shepp_logan_3d(32, 32, 32)), geometry)
recon = tj.reconstruct(scan, "cgls", iterations=24)
volume = recon.volume
```

Python keywords mirror the CLI flags: `"cgls"`, `iterations=`, `tv_weight=`, and `nonnegative=` correspond to `--method cgls`, `--iterations`, `--tv-weight`, and `--nonnegative`. Omitting `iterations=` on unpenalized `"cgls"` (with at least two views and no explicit tolerance) stops each half of the views where it best predicts views held out from the other half (capped at 50 updates per half); on full-data `"sirt"` it stops when the projection residual reaches the estimated noise and sampling error (capped at 50 sweeps, with momentum unless `relaxation` is set above 1). Passing `iterations=` sets a ceiling for CGLS (which can still stop early as `"converged"`) and a fixed plain-sweep budget for SIRT (add `SIRTConfig(acceleration=True)` for momentum). Check `recon.info["termination"]`, `early_stop`, and `effective_iterations` to see why the solver stopped.

`tj.simulate` is the Python counterpart of `tomojax simulate`, and `tj.load_simulation` reads a saved simulation back as the scan and its true object:

```python
scan, phantom = tj.load_simulation("synthetic.nxs")
error = np.linalg.norm(tj.reconstruct(scan).volume - phantom) / np.linalg.norm(phantom)
```

Volumes use `(z, y, x)` order and projections use `(view, v, u)`. All voxel and detector spacings must share one physical length unit; projections integrate attenuation over that unit.

For independent benchmarks against analytic references and real scans, see [measurements](measurements.md). For the watch movement figures in the README, see [examples](../examples/README.md).

To simulate motion for an alignment exercise, pass `translation_sigma=0.5`
(`--translation-sigma 0.5` in the CLI). This is the standard deviation of
independent Gaussian object shifts along each detector axis, in the same
length unit as voxel spacing. For the CLI, one unit is one voxel pitch.
The projections include the shifts and the scan geometry remains nominal.

```python
sim = tj.simulate("shepp", size=32, translation_sigma=0.5)
aligned = tj.align(sim.scan)
before = tj.reconstruct(sim.scan, "cgls", iterations=24).volume
after = tj.reconstruct(aligned.scan, "cgls", iterations=24).volume
norm = np.linalg.norm(sim.phantom)
print("before:", np.linalg.norm(before - sim.phantom) / norm)
print("after:", np.linalg.norm(after - sim.phantom) / norm)
```

`sim.true_poses` uses the same column order and units as `Scan.poses`.
It is `None` when motion is disabled. Save with `tj.save("moving.nxs", sim)`
and reload the phantom and true poses with `tj.load_simulation("moving.nxs")`.

## Reconstruct microstructures from morphoGen

A thin fiber can look like an arc when the rotation center is wrong. A thin sheet can look thicker when the regularization is too strong. With a known specimen you can tell which step changed the shape.

[Justin Dirrenberger’s morphoGen](https://github.com/jdirr/morphoGen) supplies three specimens for this example. The [interactive gallery](gallery.md#microstructures-from-morphogen) adds a fourth specimen, a branching network.

![FISTA-TV reconstructions of the gyroid sheet, open-cell foam and curved fibers, viewed from the same angle.](../images/gallery/microstructures.webp)

### Run the example

From a TomoJAX checkout on Linux with an NVIDIA GPU, install the example in a separate environment. Only the microstructure examples need morphoGen.

```bash
uv venv --python 3.12 .artifacts/morphogen
python_bin=.artifacts/morphogen/bin/python
uv pip install --python "$python_bin" '.[cuda12]' 'morphogen==1.4.0' matplotlib
"$python_bin" examples/gallery/microstructures.py .artifacts/figures
```

[The script](../examples/gallery/microstructures.py) prints the fitted centers and whole-volume errors and writes four figures. To try another binary specimen, replace a model in `specimens`. The script reads phase 1 as solid (1.5 mm⁻¹) and phase 0 as air (0 mm⁻¹). It transposes morphoGen’s `(x, y, z)` array to TomoJAX’s `(z, y, x)` order.

Each scan covers 180° in 90 parallel-beam views. To simulate a 1.92 mm cube, the script projects a 384³ volume at 5 µm pitch with `tj.project`. It averages transmission over 2 × 2 subpixels, draws Poisson counts with 100,000 incident photons per detector pixel and takes the negative log. The reconstruction uses 192³ voxels at 10 µm pitch. Each reference voxel averages the eight fine voxels it contains.

### Fit the center before comparing solvers

The simulation sets the detector’s horizontal center to +3.25 pixels and hands the reconstruction a scan with that offset set to zero. Keep the projections fixed and change only the geometry.

```python
before = tj.reconstruct(scan, "fbp")
aligned = tj.align(scan, fit="center").scan
print(aligned.detector.center[0] / aligned.detector.du)  # detector pixels
after = tj.reconstruct(aligned, "fbp")
```

![A 0.96 mm crop of the fiber reference, FBP at zero offset and FBP at the fitted center. The bright arcs in the middle panel resolve into individual fiber cross-sections on the right.](../images/gallery/microstructure-center.png)

Look at the pair of small bright spots near the bottom center. Their arcs overlap in the unaligned reconstruction. Fitting the center separates them and reduces the fiber volume’s relative L2 error from 1.347 to 0.294.

### Compare reconstruction methods

![Axial slices of the gyroid, foam and fibers. Each row shows the reference, FBP, CGLS and FISTA-TV on the same gray scale. Streaks between the structures fade from left to right across the three reconstructions.](../images/gallery/microstructure-solvers.png)

All three solvers use the same fitted geometry for each specimen. The slices show 0 to 1.5 mm⁻¹. The table gives relative L2 error over the entire cube, including the air between features. Lower is better.

| Specimen | Fitted center (px) | FBP | CGLS | FISTA-TV | FISTA-TV, stronger TV |
|---|---:|---:|---:|---:|---:|
| Gyroid | +3.246 | 0.258 | 0.228 | 0.082 | 0.330 |
| Foam | +3.200 | 0.223 | 0.200 | 0.065 | 0.151 |
| Fibers | +3.255 | 0.294 | 0.258 | 0.080 | 0.208 |
| [Branches](#rebuild-the-interactive-volumes) | +3.266 | 0.382 | 0.345 | 0.086 | 0.206 |

CGLS used 20 iterations. Both FISTA-TV runs started from FBP and used 70 iterations with nonnegativity. The fourth column of images uses `tv_weight=2e-5`. Increasing it to `1.5e-4` left the foam and fibers closer to the reference than FBP, but made the gyroid worse than FBP.

![A line across two folds in the reference gyroid and their attenuation profiles. Stronger TV broadens both peaks and lowers their height to about 1.1 mm⁻¹.](../images/gallery/microstructure-profile.png)

The orange line crosses the same sheet twice. At the higher weight both peaks spread into the surrounding air. The reconstruction still shows two distinct crossings, but it underestimates the attenuation inside the sheet.

We tried several weights on these phantoms. For a real scan without a reference, [compare settings on held-out views](held-out-evaluation.md) and check a feature you need to measure.

### Rebuild the interactive volumes

The [volume script](../examples/gallery/microstructure_volumes.py) repeats the three scans above and grows a branching network toward 4,800 points in a nonperiodic cube. Its thinnest tips are about 15 µm across, only 1.5 reconstruction voxels. A gap in a thresholded surface can therefore reflect partial volume averaging. Check the slice against the reference before interpreting a break.

To regenerate the site's four volume files and the static gallery image, run these commands from the same checkout on a Linux host with EGL and OpenGL 3.3.

```bash
uv pip install --python "$python_bin" moderngl
"$python_bin" examples/gallery/microstructure_volumes.py
```

The viewer loads one 192³ reconstruction and its reference at a time. Both use 8-bit display values with 128 representing 1.5 mm⁻¹. **Surface** draws the first crossing of 0.75 mm⁻¹. **Depth** blends colors along the viewing ray. **X-ray** integrates the visible volume along parallel rays, so changing the cut changes the projection. The difference image subtracts the reference from the reconstruction and uses a square-root scale that saturates at ±0.375 mm⁻¹. The table above uses the original floating-point volumes.
