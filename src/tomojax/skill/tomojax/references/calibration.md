# Detector and sample models

Build a phantom on a known grid to check image error alongside held-out
projection error. The phantom builders use (nx, ny, nz) arguments and return
volumes in (z, y, x) order.

```python
from tomojax import datasets
dims = (32, 32, 32)
objects = [builder(*dims) for builder in
           (datasets.blobs, datasets.cube, datasets.sphere, datasets.rotated_centered_cube,
            datasets.shepp_logan_3d, datasets.lamino_disk, datasets.random_cubes_spheres)]
cfg = datasets.SimConfig(nx=32, ny=32, nz=32, nu=32, nv=32, n_views=48)
phantom = datasets.make_phantom(cfg)
synthetic = datasets.simulate(cfg)
```

With repeated measured flat and dark frames, estimate signal-dependent noise
then generate a reproducible detector exposure.

```python
model = datasets.DetectorModel.from_flats(flats, darks)
exposure: datasets.DetectorSimulation = model.simulate(scan.held().projections, flat_frames=8, dark_frames=8, seed=3)
float(np.std(exposure.projections - exposure.expected))
```

## Beam spectrum and phase

Given a measured phase stack and a boolean detector air mask, remove the air
ramp after unwrapping. For absorption data, inspect a beam-hardening response
before applying it. Spectrum modeling requires the optional physics libraries.

```python
from tomojax import corrections
unwrapped = corrections.unwrap_phase(phase)
phase_without_ramp = corrections.remove_phase_ramp(unwrapped, air_mask=air_mask)
energies, signal = corrections.tube_spectrum(80)
physical = corrections.BeamHardening.from_spectrum(energies, signal, "Al")
empirical = corrections.BeamHardening.from_polynomial([0, 1, 0.02], upto=2)
p = np.linspace(0, 2, 50)
residual = empirical.inverse(physical.curve(p)) - p
```

Bracketing multi-frame flat sets default to `flat_weights="views"` (weighting local texture from a sample of the views while interpolating common row gain by position); pass `flat_weights="position"` to blend by position alone, or pass another scan's file as `flats="other_scan.nxs"` to `tj.load_frames` to borrow its flat frames. For detector rings on line integrals, apply `corrections.Rings()` (no width parameter; `Frames.corrected` and `Scan.corrected` bind geometry automatically). Inspect the settings and findings recorded by a corrected scan (including the `flat_dark` record's `flat_weights`, `flat_weights_from_views`, `later_flat_weight`, `flat_structure_unmatched`, and `flat_moved_by_views`) with
`saved = [step.to_dict() for step in scan.corrections]` and restore a record
with `corrections.Correction.from_dict(saved[0])`.
