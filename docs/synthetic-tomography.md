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
