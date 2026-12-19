# Lab cone-beam CT

TomoJAX reconstructs and aligns lab cone-beam CT scans (point source, flat detector, turntable) from Nikon `.xtekct`, Zeiss `.txrm`, CWI FleX-ray cone-vector folders, SkyScan logs, ASTRA geometries, or generic TIFF folders, including multi-orbit acquisitions.

## Import

### Nikon (X-Tek)

A Nikon scan consists of an `.xtekct` parameter file alongside projection TIFFs. `tomojax correct` reads source and detector distances, pixel pitch and offsets, calibrated rotation axis (`ObjectOffsetX`, `ObjectRoll`, `ObjectTilt`, or legacy `CentreOfRotationTop/Bottom`), white level, and nominal angles (`InitialAngle` and `AngularStep`; `.ang` and `_ctdata.txt` sidecars are ignored). When `Name` is set in the header, only numbered projection TIFFs matching `<Name>` are loaded, skipping flat fields, thumbnails, and reconstructions. If a folder holds multiple `.xtekct` files, pass the calibrated one (typically `<name>_recon.xtekct`; an acquisition file with `AutomaticCentreOfRotation=1` and zeroed center fields loads at the detector middle while keeping any recorded detector offsets).

Nikon files do not store dark frames; supply measured darks with `--darks`, or `--darks 0` if counts are already dark-subtracted:

```bash
tomojax correct scan/part.xtekct --darks 0 -o scan.nxs
tomojax inspect scan.nxs
```

TomoJAX reverses Nikon's top-right panel origin and converts angles and offsets into its own frame while keeping lengths in millimeters. When `abs(AngularStep * Projections)` is approximately 360° and exactly one extra closing TIFF is present, TomoJAX excludes that closing frame with a warning. To override angles with a measured schedule, pass `angles=` (or `--angles`) in TomoJAX's object-angle frame.

### SkyScan (Bruker)

Export the acquisition with both geometric and flat-field corrections enabled in the scanner log (`ON`), keeping the numbered TIFFs beside the `.log` file. You can leave NRecon previews, ring-correction TIFFs and temporary reconstruction logs in the folder. When the TIFFs run from 0 through `Number Of Files`, TomoJAX keeps the extra end view and calculates its angle from the logged step.

For corrected TIFFs, TomoJAX uses `Reference Intensity` as the open-beam level and assumes the scanner has removed the dark offset. If the log omits that value, supply `--flats` and `--darks` with the levels for your export. Bit depth alone does not determine the open-beam level.

TomoJAX reads source/detector distances, pixel pitch and binning (using the log's object-plane voxel size when recorded), and the vertical optical-axis line; the horizontal center starts at the detector middle (`--detector-center` or `align --fit center`).

### Generic TIFF cone scans

For scanners without a dedicated reader, pass measured `ConeGeometry` to `tj.load_frames(..., geometry=..., flats=..., darks=...)`, or declare it on the CLI using one consistent physical length unit. Supply the detector-plane pixel pitch (`--pixel-size`), the source-to-axis distance, and the total **source-to-detector** distance (not origin-to-detector):

```bash
tomojax correct projections/ --flats flats/ --darks darks/ \
  --angles angles.csv --geometry cone \
  --source-to-axis 120.5 --source-to-detector 980.0 \
  --pixel-size 0.2 --detector-center 0.0 0.0 -o scan.nxs
```

`--flats` and `--darks` accept frame directories, HDF5/NeXus files (`.nx`, `.nxs`, `.h5`, `.hdf`, `.hdf5`), or scalar levels (`--flats 60000 --darks 0`). A dedicated calibration stack supplies all its frames. To borrow from another scan, its `image_key` must identify the requested frames (1 for flats, 2 for darks), or the scan must contain the corresponding `data_white` or `data_dark` dataset. `--pixel-size` accepts one value (square pixels) or `du dv`. For already-corrected line-integral TIFFs, read them with `tomojax.io.api.read_tiff_frames` and construct `tj.Scan(projections, geometry)` in Python.

`--axis-offset` shifts the rotation axis laterally in the same physical length unit. Optional detector orientation flags (`--detector-roll`, `--detector-pitch`, `--detector-yaw`) apply right-handed rotations about fixed lab axes (`-y`, `+x`, `+z`, corresponding to the unrotated detector normal pointing toward the source, `u`, and `v`) in roll, pitch, yaw order: positive roll turns `u` toward `v`, positive pitch tilts the `+v` edge toward the source, and positive yaw swings the `+u` edge away from it.

Without a recorded grid, cone scans default to one voxel per detector pixel at the rotation axis (`pixel_size / magnification`). Use `--grid NX NY NZ` on the CLI or `scan.grid.resampled(shape=(NZ, NY, NX))` in Python to resample the grid while preserving physical extent (note CLI `x, y, z` order versus Python `(z, y, x)` `shape` order).

### Artifact corrections

Pass `--rings` or `--zingers` to `tomojax correct` (or `Rings`, `Zingers`, `BeamHardening` to `frames.corrected(...)` in Python). To try settings before correcting the whole scan, add `--dry-run --preview band.png`: it corrects a band of rows, writes their sinograms before and after the steps and the difference, and writes no scan.

```bash
tomojax correct scan/scan.xtekct --darks 0 --rings --dry-run --preview band.png
```

For beam-hardening linearization with an explicit polynomial or X-ray spectrum, see [beam hardening](../src/tomojax/corrections/README.md#beam-hardening); vendor beam-hardening parameters are kept in metadata unapplied.

### Zeiss Xradia preview

Load the **projection acquisition** (`.txrm`), not a reconstructed `.txm` volume or scout image. TomoJAX reads embedded reference images, timestamps, exposure times, angles, distances, and per-view shifts (`alignment/x-shifts`, `y-shifts`), storing those shifts in per-view detector centers so measured pixels are never resampled.

- **Center:** shifts are relative to `AutoRecon/CenterShift`. Without it, loading puts the center at the detector middle (`detector_center_status="not_recorded"`); fit `"center"` with `tj.align` or supply `detector=tj.Detector(nu, nv, pitch, pitch, (u, 0))` (where `pitch` is recorded object-plane pixel size × magnification). Passing a full `geometry=` uses it verbatim and drops embedded shifts with a warning.
- **Orientation:** a volume comes out in the orientation of Xradia's own reconstruction of the same scan, so its slices compare with the vendor's `.txm` directly.
- **References and darks:** pass a separate flat with `--flats reference_Front.xrm` (or `flats=` + `flat_exposure_times=` in seconds for raw arrays). Single-frame timestamped references interpolate linearly by position. Files with `AcquisitionSettings/CameraStaticBackground = 1` need no darks; otherwise supply `--darks` / `darks=`.
- **Detector saturation:** Zeiss records the camera's linear ceiling in `MaxLinearRange` (45,000 counts on typical scans). Long exposures can push air pixels past that ceiling; TomoJAX warns as corrected pixels are read (not during lazy `tj.load()` alone) and records the affected fraction and `linear_limit_line_integral` in the `flat_dark` record. Saturated air reads as artificial absorption (for example ~0.33 instead of 0 on CuO_2) and appears as a bright background around the sample.

Saving a scan stores its effective detector, cone arrangements, and fitted poses. On reload, `detector=` sets the first panel and shifts each other panel by the same physical offset. Original Zeiss shifts describe the raw acquisition in its original view order and pixel units. Passing `apply_poses=False` when reloading a saved scan that incorporated Zeiss corrections raises `ValueError`; load the original `.txrm` with `apply_poses=False` for nominal geometry, or use `scan.with_poses(None)` to clear rigid poses while keeping the calibrated detector centers.

For a fast 64³ preview (every 8th view, 16 × 16 binning; prefix with `JAX_PLATFORMS=cpu` on a GPU machine to force CPU, and omit `--darks 0` when the `.txrm` sets `CameraStaticBackground = 1`, or supply measured darks otherwise):

```bash
tomojax correct scan.txrm --darks 0 -o corrected.nxs --views ::8 --binning 16
tomojax reconstruct corrected.nxs -o preview.nxs --method cgls --iterations 10 --grid 64 64 64
tomojax inspect preview.nxs --preview-dir previews
```

In Python (for a file with `CameraStaticBackground = 1`; pass `darks=` otherwise):

```python
import tomojax as tj

scan = tj.load_frames("scan.txrm").selected(slice(None, None, 8)).corrected(binning=16)
grid = scan.grid.resampled(shape=(64, 64, 64))
recon = tj.reconstruct(scan, "cgls", iterations=10, grid=grid)
tj.save("preview.nxs", recon)
```

Per-view detector shifts produce a `ConeSegments` geometry. When those shifts lie on one circular source orbit with adequate angular coverage (as in Zeiss `.txrm` scans such as CuO_2), automatic reconstruction still selects FDK (`fbp`); multiple source orbits or insufficient angular coverage select matched CGLS.

## Calibrate the detector center and setup angles

A wrong detector center doubles features, while detector roll introduces height-dependent blur. Fit both shared parameters together:

```bash
tomojax align scan.nxs -o calibrated.nxs --fit center roll
```

For cone data, `"center"` fits horizontal and vertical detector center offsets in lab `(x, z)` (distinct from `ConeBeam.axis_offset`), `"roll"` fits detector roll, and adding `"tilt"` fits the rotation-axis tilt. Source distances, pitch, and yaw stay fixed. Compare slices across several heights against an unaligned reconstruction, or sweep the center and choose it by eye (see [check the center by eye](align-a-scan.md#check-the-center-by-eye)).

## Reconstruct

For a single circular cone-beam orbit with at least 180° plus the fan angle (twice the largest absolute column fan angle about the axis ray) — and, on full turns, the rotation axis projecting onto the detector — `--method auto` selects FDK (`--method fbp` selects it explicitly):

```bash
tomojax reconstruct calibrated.nxs -o fdk.nxs
```

FDK handles full turns, offset-detector (half-fan) full turns, and Parker-weighted short scans; for shorter arcs, full turns whose axis projects outside the panel, or multi-orbit scans, `--method auto` selects matched CGLS instead (and explicit FDK can reject unsupported arcs). Like any circular-orbit FDK, it is exact in the orbit plane and develops cone artifacts away from it.

On a rolled detector (`ConeBeam(..., detector_roll=...)`), FDK filters along physical horizontal lines perpendicular to the rotation axis rather than along stored pixel rows. Quarter turns (90°, 180°, 270°) permute rows and columns with no interpolation; other roll angles resample onto horizontal lines with cubic interpolation before weighting, cylinder continuation, and ramp filtering. Each horizontal line uses its own measured endpoints for redundancy weights and exterior fitting.

FDK computes each view's angular weight and short-scan coverage from the effective source position in the object frame, not only from `geometry.angles`. Per-view rotations about the rotation axis supplied through `Scan.with_poses` (column 2, `phi` in degrees) enter repeated-view grouping, short-scan coverage checks (including `--method auto`'s choice between FDK and CGLS), angular quadrature, and Parker weights in the same way as a corrected encoder angle.

For region-of-interest scans where the specimen extends past the detector edges, both FDK and iterative cone solvers (`cgls`, `sirt`, `fista`, `spdhg`, `mlem`, including multi-orbit `ConeSegments`) model material outside the detector by default (`exterior="cylinder"`). FDK continues each detector row past both edges after angular weighting (an offset-detector edge covered by opposing views continues as zero) as a uniform cylinder about the rotation axis: on FIPS Walnut 1 cropped to the middle half of its detector (192 columns), FDK's rim error fell from 548% to 23% of the mean attenuation and its bowl fell from 91% to 14%. Iterative cone solvers run a coarse fit to the completed rows to estimate the exterior contribution. Read `recon.info["truncation"]` (`outside_fraction` is a model estimate; `tomojax reconstruct` appends a rounded share from `0.005` upward). See [truncated scans](quickstart.md#truncated-and-region-of-interest-scans) for `exterior="zero"`, config classes, and full truncation fields.

![FDK central slices of three lab scans, each above an enlarged region: a copper oxide specimen from a Zeiss Xradia at 1.13 µm, a box of seeds from a Nikon X-Tek at 94 µm and grains in a SkyScan 1172 at 14.1 µm.](images/lab-cone-slices.png)

Orbit-plane FDK slices of three lab scans loaded directly from vendor files at native axis-plane resolution without alignment: Zeiss Xradia CuO_2 tomo-B (3201 views, recorded center and shifts), Nikon X-Tek seeds (1571 views, `_recon.xtekct`), and SkyScan 1172 grains (996 views over 199°, nominal detector middle):

```bash
# Run from a source checkout with `uv sync --group examples` (Matplotlib) and local scan files
uv run --no-sync python examples/gallery/lab_cone_slices.py CuO_2_tomo-B.txrm \
  "47209 testscan korn01_recon.xtekct" jyvat.log lab-cone-slices.png
```

Iterative solvers model the exact cone-beam geometry and per-view poses, using the exact transpose of the forward projector (see [cone-beam and laminography measurements](measurements.md#cone-beam-ct-and-laminography)):

```bash
tomojax reconstruct calibrated.nxs -o cgls.nxs --method cgls --iterations 20
tomojax reconstruct calibrated.nxs -o tv.nxs --method fista --iterations 50 --tv-weight 0.002
```

Omitting `--iterations` enables automatic stopping:

- **CGLS** (unpenalized, ≥ 2 views, implicit tolerance) solves even and odd views separately, stops each half before an update that worsens held-out views from the other half (capped at 50 updates per half), and averages the two volumes.
- **Full-data SIRT** (`subsets=1`) stops when the projection residual reaches an estimate of detector noise plus sampling error, capped at 50 sweeps (with FISTA momentum unless `relaxation` is set above 1). On real cone-beam scans, scatter, motion, and calibration bias often keep the residual above the local estimate at 50 sweeps (`termination: "iteration_limit"`).
- **FISTA** calibrates TV weight and stops at its proximal-gradient noise estimate up to 200 updates (explicit `--iterations` sets a ceiling while keeping noise-score stopping active unless `--tv-weight` or an explicit `tolerance` is also set).

See [iterative solver defaults and stopping](quickstart.md#iterative-solver-defaults-and-stopping) for all override options. When the volume exceeds GPU memory, FDK, CGLS, SIRT, MLEM, and supported CUDA Joseph FISTA configurations switch automatically to host z-slabs; SPDHG keeps its volume state resident on the GPU ([large scans and several GPUs](large-scans.md)).

## Export

```bash
tomojax export fdk.nxs -o fdk_slices/               # 32-bit float TIFF z-slices
tomojax export fdk.nxs -o fdk.raw --dtype uint16    # little-endian z-major raw file
```

A raw export stores little-endian samples in `fdk.raw` and the registered axes and value mapping in `fdk.raw.json`. See [export a reconstruction](export.md) for calibrated TIFF and MetaImage.

## Correct per-view motion

Sample drift, stage wobble, and thermal motion shift the object between views. For cone data, `tomojax align` defaults to three lab-frame translations per view (including along-beam magnification shifts); add `rotations` when wobble remains:

```bash
tomojax align scan.nxs -o aligned.nxs --fit translations rotations
tomojax reconstruct aligned.nxs -o recon.nxs --method cgls
```

Fitted poses compose on top of any input poses; pass `--no-apply-poses` to `reconstruct` to ignore stored poses. See [align a scan](align-a-scan.md) for settings and gauges.

## Speed

See [cone-beam and laminography measurements](measurements.md#cone-beam-ct-and-laminography) for rc20 matched-error V100S comparisons against ASTRA, TIGRE, LEAP, and CIL, and [truncated-scan measurements](measurements.md#automatic-corrections) for exterior-modeling costs.

On one Blackwell GPU:

- **1024³ host-to-host FDK:** **8.0 s** vs **20.3 s** in ASTRA (**2.5× faster**) and **30.7 s** in TIGRE (**3.8× faster**).
- **Single-orbit Walnut 1 warm FDK:** **1.02 s** vs **1.71 s** in ASTRA (**1.7× faster**).
- **Three-orbit Walnut 1 iterative (exact transpose vs ASTRA's approximate backprojector):** 16-subset OS-SART takes **1.39 s** vs **2.10 s** in ASTRA; 16-subset OSEM takes **1.34 s** vs **1.83 s**; full CGLS/SIRT iterations match ASTRA (**1.30 s** vs **1.28 s**), and 10 warm-started CGLS iterations (`exterior="zero"`) finish in **15.6 s** vs **15.9 s**.
- **Exterior modeling:** fitting the default cylinder exterior on three-orbit Walnut 1 adds **4.5 s** on the first solve and **2.2 s** on subsequent solves of the same pixels in the session (cached in memory). On small truncated cone FDK volumes (384³ spheres, 501³ walnut), continuation adds 0.17–0.34 s on Blackwell (0.36–0.67 s on V100S).
- **Detector binning:** when the detector is much finer than the voxel grid, bin with `scan.binned(...)` (2×2 binning sped up an unbinned Walnut 1 orbit **3.5×** at matching accuracy).

## Python workflow

```python
import tomojax as tj

scan = tj.load_frames("scan/part.xtekct", darks=0).corrected()
calibrated = tj.align(scan, fit=("center", "roll")).scan
recon = tj.reconstruct(calibrated, "cgls")
tj.save("part-recon.nxs", recon)
```

For volumes larger than host RAM, pass a writable memmap via `out=` (for supported slab solvers) or stream raw frames with `tj.reconstruct` ([large scans and several GPUs](large-scans.md)).

## Coming from ASTRA

`tj.Scan.from_astra` converts ASTRA `(rows, views, columns)` projections with `cone` or `cone_vec` projection geometry and a 3-D volume geometry directly into a TomoJAX `Scan`:

```python
import astra
import tomojax as tj

proj_geom = astra.create_proj_geom("cone_vec", rows, cols, vectors)
# Pass your physical volume bounds (min/max x, y, z) to keep calibrated units
vol_geom = astra.create_vol_geom(501, 501, 501, -25.05, 25.05, -25.05, 25.05, -25.05, 25.05)
scan = tj.Scan.from_astra(data, proj_geom, vol_geom)
volume = tj.reconstruct(scan).volume            # (z, y, x), matching ASTRA
data, proj_geom, vol_geom = scan.to_astra()     # round-trip back to ASTRA
```

ASTRA rotates the source and detector around a fixed object (and its scalar `cone` geometry takes origin-to-detector distance rather than source-to-detector distance), whereas TomoJAX fixes the beam and rotates the object. `from_astra` fits a circular orbit (reversing angles automatically) and places axis tilts or per-view perturbations into `scan.poses`. Runs of views with different source/detector arrangements become segments of a `ConeSegments` scan (vectors whose source/detector arrangement changes arbitrarily every view are rejected). Converted projections agree with ASTRA within 0.2% relative error in conversion regression tests across tilted, offset, and jittered geometries.

## Load a CWI FleX-ray scan

Unpack the scan and pass its directory to `tj.load`. For the FIPS walnuts, each
numbered `Projections/tubeV*` folder holds one turn at one source height.
Opening the walnut or its `Projections` directory joins the turns in numerical
order on a shared grid. Each turn keeps its own source height, detector
position, flats and darks. [FIPS walnut data](https://doi.org/10.5281/zenodo.2686726)

```python
import tomojax as tj

scan = tj.load("Walnut1")
recon = tj.reconstruct(scan)                        # CGLS on all three turns
middle = tj.load("Walnut1/Projections/tubeV2")
fdk = tj.reconstruct(middle, "fbp")                 # FDK on the middle turn
```

The reader recognizes an orbit by its `scan_geom_corrected.geom` or
`scan_geom_original.geom` table alongside numbered `scan_*.tif` projections
(missing or extra projection files raise an error naming the mismatched file).
It prefers the corrected table because the authors registered the source
heights against one another, and uses the original table when that is the only
one present. To load the uncorrected scanner calibration when both exist, pass
the `.geom` file itself.

```python
from pathlib import Path

folders = Path("Walnut1/Projections")
original = tj.Scan.combine([
    tj.load(folders / f"tubeV{i}" / "scan_geom_original.geom") for i in (1, 2, 3)
])
aligned = tj.align(original)
```

Each geometry row gives the source, detector center, and two pixel vectors in
millimeters. The TIFFs run in reverse order relative to the table. The reader
turns the portrait images into detector rows and columns and omits the closing
geometry row and exposure when the orbit repeats its first position. It
subtracts each orbit's mean dark (`di*.tif`), divides by its mean flat
(`io*.tif`) after dark subtraction, and takes the negative logarithm. Because
the geometry files omit the reconstruction grid, loading defaults to the
published walnut reference grid, 501³ voxels at 0.1 mm centered on the origin;
pass `grid=` for another field of view or sampling. `tj.inspect(path)` (and
`tomojax inspect`) reports the geometry tables, grid source, detector pitch,
views kept, omitted closing views, and calibration frame counts.
[Acquisition and reconstruction methods](https://doi.org/10.1038/s41597-019-0235-y)

## Try one FIPS walnut orbit on a CPU

For a quick reconstruction, take every twentieth view of the middle orbit,
average 12 × 12 detector pixels and reconstruct on a 64³ grid over the same
50.1 mm field.

```python
import tomojax as tj

pitch = 50.1 / 64
scan = tj.load("Walnut1/Projections/tubeV2", grid=tj.Grid(64, 64, 64, pitch, pitch, pitch))
preview = scan.selected(slice(None, None, 20)).binned(12)
tj.save("walnut-fdk.nxs", tj.reconstruct(preview, "fbp"))
```

## Multi-orbit scans

Scans whose source/detector arrangement changes between orbits or stacked sections use `ConeSegments` (created by `tj.load` on a multi-orbit FleX-ray directory, `tj.Scan.from_astra`, or `tj.Scan.combine([a, b, c])`). Iterative solvers reconstruct all segments jointly; `warm_start=True` computes FDK across the complete scan using each view's calibrated arrangement when the scan's overall angular coverage supports FDK. FDK is an approximate inverse for multiple source heights.

Because recorded orbit heights often drift slightly, run `tj.align(scan)` to register all segments jointly (only relative orbit heights are observable, so the combined object can shift slightly in absolute z). [examples/align_walnut_orbits.py](../examples/align_walnut_orbits.py) runs the three-orbit FIPS walnut workflow at 2 × 2 binning on every fourth view, recovering orbit heights within about 0.04 mm (0.041 mm on orbit 3) of the authors' calibration ([walnut alignment measurements](measurements.md#known-pose-twins-and-real-scans)).

## Scope

TomoJAX models circular orbits (single- and multi-orbit), flat detectors, and single-material beam-hardening curves; helical trajectories and X-ray scatter are outside scope. See [scope and physical boundaries](known-limitations.md) for full details.
