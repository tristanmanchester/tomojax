# TXJ100 wire-bonded package

![The TXJ100 die and gold wires beside an exploded view of the cap, die, substrate and solder balls.](../../../images/gallery/chip-package.webp)

Use this synthetic laminography scan to practise finding the rotation center,
correcting specimen motion and measuring gas pockets in solder. Give the analyst
only `inspection/L0042.nxs`. It includes the nominal geometry in millimetres,
960 projections, 16 dark frames and 16 flats at each end of the scan.
Keep `truth/` and `verification/` outside the inspection directory.

## Reproduce the scan

Run from the repository root on Linux with EGL and an NVIDIA GPU. Allow
about 4 GB of free disk space. The NeXus file alone takes 2 GB. Start with
a CUDA 12 checkout (`uv sync --locked --extra cuda12 --group examples`).
The commands below use separate environments for the mesh builder and gVXR.
They put cuRAND alongside the generated files and expose the CUDA wheel
libraries to CuPy for the scan command.

```bash
src=bench/phantoms/bga100
out=$PWD/.artifacts/txj100
uv run --no-project --python 3.12 --with trimesh==5.2.5 --with manifold3d==4.0.0 \
  --with shapely==2.2.0 --with mapbox-earcut --with scipy "$src/model.py" "$out/truth"
uv pip install --target "$out/runtime" --no-deps nvidia-curand-cu12
cuda_libs=$(printf '%s:' "$PWD"/.venv/lib/python*/site-packages/nvidia/*/lib)
LD_LIBRARY_PATH="$out/runtime/nvidia/curand/lib:$cuda_libs${LD_LIBRARY_PATH:-}" \
  uv run --no-sync --with moderngl --with xraylib "$src/scan.py" "$out"
uv run --no-project --python 3.12 --with gvxr==2.1.0 --with xraylib --with numpy \
  "$src/scan.py" "$out" --reference
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --no-sync "$src/verify.py" "$out"
```

To reproduce the [gallery figures](../../../docs/gallery.md#laminography-alignment-of-a-chip-package),
run the following commands. Skip the Blender 4.5 command if you only need
the alignment and void measurements.

```bash
blender -b --python-exit-code 1 -P "$src/studio.py" -- "$out" open stack
uv run --no-sync examples/gallery/chip_laminography.py "$out" images/gallery
```

Open `TXJ100.blend` for a decapsulated view. Add `macro sealed balls` after
`open stack` to render the wires, cap and underside as separate PNGs.
Enable collection 01 to show the cap. Select the Layers camera and change
the scene's **Separation** property from 0 to 1 for an exploded view.
Hide **Surface** for the underside camera. The Blender scene and X-ray
simulator read the same closed meshes. The optical finishes, lettering
and fine die artwork appear only in Blender. Collection 07 contains the
mounting strip, hidden in the product shots.

## What the simulation covers

The 5 mm square package has a silicon die on an insulating film, 100 gold wires,
two routed copper layers, two internal planes and three plies of woven
glass in epoxy. A 52 µm polyimide strip holds the moulded face.
The ball pitch is 0.40 mm. Look down from the die side with A1 at upper
left. Row letters skip I. The layout represents metal density and package
connections. It omits transistor-level circuitry.

The simulator integrates signed path lengths through the sealed package.
Embedded solids replace the surrounding material, so a cavity subtracts
the corresponding solder path. The reference step compares attenuation
and phase against gVXR at views 0 and 73 before propagation or noise.
Both paths use the same material coefficients.

The synthetic 54 keV beam illuminates a rotating stage tilted 35° about x.
The detector samples 6.25 µm pixels with 3 × 3 subpixels. For 10 mm
of propagation we approximate near-field contrast using the first-order
transport of intensity equation. Taking differences of the unwrapped
phase delay avoids aliasing from exponentiating large phase steps.
The approximation can miss diffraction fringes near sharp metal edges.
The detector model includes optical blur, veiling glare, beam drift,
dust, gain variation, correlated counting noise and read noise.
These are illustrative parameters. The model omits scatter, partial
coherence and motion during each exposure.

## Check the inspection

`verify.py` fits the center and then the view translations from the raw
data. It saves FBP slices after each step. For an 8 GB GPU it uses every
fourth view for a 20-iteration CGLS reconstruction on the full voxel grid.
It rejects streaks with less metal than a 26-voxel-diameter sphere and
counts enclosed regions larger than 20 voxels in the solder layer at
five thresholds. The reported diameter is that of a sphere with the same
volume. Compare the range across thresholds with `truth/design.json`.

We calibrated the segmentation on this scan. At 1.75 and 2.0 mm⁻¹ the
check requires the correct count in each ball. At 2.5, 3.0 and 3.5 mm⁻¹
it still rejects excess counts and reports missed pockets. At those
higher thresholds a thin wall near the pad can disappear. The pocket
then connects to the exterior and no longer counts as enclosed.

Only after reconstruction and segmentation does the script read the
planted poses and per-ball counts. It removes one global object translation
before scoring the shifts. The crop, thresholds and component size limits
are specific to this phantom. Small cavities near the resolution limit
are particularly sensitive to the segmentation threshold. The generated
voids are measurement targets. Their presence alone does not establish
a manufacturing failure.
