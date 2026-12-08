# Lab cone-beam CT

TomoJAX reconstructs and aligns lab cone-beam CT scans (point source, flat detector, turntable) from Nikon `.xtekct`, Zeiss `.txrm`, CWI FleX-ray cone-vector folders, SkyScan logs, ASTRA geometries, or generic TIFF folders, including multi-orbit acquisitions.

## Import

### Nikon (X-Tek)

A Nikon scan consists of an `.xtekct` parameter file alongside projection TIFFs. `tomojax correct` reads source and detector distances, pixel pitch and offsets, calibrated rotation axis (`ObjectOffsetX`, `ObjectRoll`, `ObjectTilt`, or legacy `CentreOfRotationTop/Bottom`), white level, and nominal angles (`InitialAngle` and `AngularStep`; `.ang` and `_ctdata.txt` sidecars are ignored). Only numbered projection TIFFs matching `<Name>` are loaded, skipping flat fields, thumbnails, and reconstructions. If a folder holds multiple `.xtekct` files, pass the calibrated one (typically `<name>_recon.xtekct`; an acquisition file with `AutomaticCentreOfRotation=1` has no center and loads at the detector middle).

Nikon files do not store dark frames; supply measured darks with `--darks`, or `--darks 0` if counts are already dark-subtracted:

```bash
tomojax correct scan/part.xtekct --darks 0 -o scan.nxs
tomojax inspect scan.nxs
```

TomoJAX reverses Nikon's top-right panel origin and converts angles and offsets into its own frame while keeping lengths in millimeters. Any extra closing frame on a full turn is excluded with a warning. To override angles with a measured schedule, pass `angles=` (or `--angles`) in TomoJAX's object-angle frame.

### Generic TIFF cone scans

For scanners without a dedicated reader, pass measured `ConeGeometry` to `tj.load_frames(..., geometry=..., flats=..., darks=...)`, or declare it on the CLI using one consistent length unit:

```bash
tomojax correct projections/ --flats flats/ --darks darks/ \
  --angles angles.csv --geometry cone \
  --source-to-axis 120.5 --source-to-detector 980.0 \
  --pixel-size 0.2 --detector-center 0.0 0.0 -o scan.nxs
```

`--flats` and `--darks` accept frame directories, another scan's HDF5/NeXus file (taking only its flat or dark frames), or scalar levels (`--flats 60000 --darks 0`). `--pixel-size` accepts one value (square pixels) or `du dv`. For already-corrected line-integral TIFFs, read them with `tomojax.io.api.read_tiff_frames` and construct `tj.Scan(projections, geometry)` in Python.

Optional detector orientation flags (`--axis-offset`, `--detector-roll`, `--detector-pitch`, `--detector-yaw`) apply right-handed rotations about the detector normal (pointing towards the source), u, and v in that order: positive roll turns u towards v, positive pitch tilts the +v edge towards the source, and positive yaw swings the +u edge away from it.

Without a recorded grid, cone scans default to one voxel per detector pixel at the rotation axis (`pixel_size / magnification`). Use `--grid NX NY NZ` on the CLI or `scan.grid.resampled(shape=(64, 64, 64))` in Python to resample the grid while preserving physical extent.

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
- **Detector saturation:** Zeiss records the camera's linear ceiling in `MaxLinearRange` (45 000 counts on typical scans). Long exposures can push air pixels past that ceiling; `tj.load` warns when counts exceed it and records the affected fraction and `linear_limit_line_integral` in the `flat_dark` record. Saturated air reads as artificial absorption (e.g. ~0.33 instead of 0 on CuO_2) and appears as a bright background around the sample.

Saving a scan stores its effective detector, cone arrangements, and fitted poses. On reload, `detector=` sets the first panel and shifts each other panel by the same physical offset. Original Zeiss shifts describe the raw acquisition in its original view order and pixel units. Passing `apply_poses=False` when reloading a saved scan that incorporated Zeiss corrections raises `ValueError`; load the original `.txrm` with `apply_poses=False` for nominal geometry, or use `scan.with_poses(None)` to clear rigid poses while keeping the calibrated detector centers.

For a fast 64³ CPU preview (every 8th view, 16 × 16 binning):

```bash
tomojax correct scan.txrm --darks 0 -o corrected.nxs --views ::8 --binning 16
tomojax reconstruct corrected.nxs -o preview.nxs --method cgls --iterations 10 --grid 64 64 64
tomojax inspect preview.nxs --preview-dir previews
```

In Python:

```python
import tomojax as tj

scan = tj.load_frames("scan.txrm").selected(slice(None, None, 8)).corrected(binning=16)
grid = scan.grid.resampled(shape=(64, 64, 64))
recon = tj.reconstruct(scan, "cgls", iterations=10, grid=grid)
tj.save("preview.nxs", recon)
```

Per-view detector shifts produce a `ConeSegments` geometry, for which automatic reconstruction selects matched CGLS rather than single-arrangement FDK.

## Calibrate the detector center and setup angles

A wrong detector center doubles features, while detector roll introduces height-dependent blur. Fit both shared parameters together:

```bash
tomojax align scan.nxs -o calibrated.nxs --fit center roll
```

For cone data, `"center"` fits detector-u and detector-v offsets in the detector frame (distinct from `ConeBeam.axis_offset`), `"roll"` fits detector roll, and adding `"tilt"` fits the rotation-axis tilt. Source distances, pitch, and yaw stay fixed. Compare slices across several heights against an unaligned reconstruction, or sweep the center and choose it by eye (see [check the center by eye](align-a-scan.md#check-the-center-by-eye)).

## Reconstruct

For a single cone-beam arrangement, `--method auto` selects FDK (`--method fbp` selects it explicitly):

```bash
tomojax reconstruct calibrated.nxs -o fdk.nxs
```

FDK handles full turns, offset-detector (half-fan) full turns, and Parker-weighted short scans (≥ 180° + fan angle); for a shorter arc, `--method auto` selects matched CGLS instead. Like any circular-orbit FDK, it is exact in the orbit plane and develops cone artifacts away from it.

On a rolled detector (`ConeBeam(..., detector_roll=...)`), FDK filters along physical horizontal lines perpendicular to the rotation axis rather than along stored pixel rows. Quarter turns (90°, 180°, 270°) permute rows and columns with no interpolation; other roll angles resample onto horizontal lines with cubic interpolation before weighting, cylinder continuation, and ramp filtering. Each horizontal line uses its own measured endpoints for redundancy weights and exterior fitting.

FDK computes each view's angular weight and short-scan coverage from the effective source position in the object frame, not only from `geometry.angles`. Per-view rotations about the rotation axis supplied through `Scan.with_poses` (column 2, `phi` in degrees) enter repeated-view grouping, short-scan coverage checks (including `--method auto`'s choice between FDK and CGLS), angular quadrature, and Parker weights in the same way as a corrected encoder angle.

For region-of-interest scans where the specimen extends past the detector edges, both FDK and iterative cone solvers (`cgls`, `sirt`, `fista`, `spdhg`, `mlem`, including multi-orbit `ConeSegments`) model material outside the detector by default (`exterior="cylinder"`). FDK continues each detector row past both edges after angular weighting (an offset-detector edge covered by opposing views continues as zero) as the projection of a uniform cylinder about the rotation axis, and retains filtered rows as far as the grid projects: on FIPS Walnut 1 cropped to the middle half of its detector (192 columns), FDK's rim error fell from 548% to 23% of the mean attenuation and its bowl fell from 91% to 14%. Iterative cone solvers run a coarse fit to the completed rows to estimate the exterior contribution to each measured ray: CGLS, SIRT, FISTA, and SPDHG subtract only that calibrated exterior estimate before the fine solve, while MLEM adds its nonnegative estimate to the predicted counts. Set `exterior="zero"` in the method configuration (`FBPConfig`, `CGLSConfig`, `SIRTConfig`, `FISTAConfig`, `SPDHGConfig`, or `MLEMConfig`; `FDKConfig` in direct `fdk` calls; or `exterior = "zero"` in `--config` TOML with an explicit `--method`) to assume zero outside the detector and use zero padding for an FDK warm start. Read `recon.info["truncation"]` (`outside_fraction`, `interior_shift`, `edge_ratio`, `radius`, `field_of_view_radius`, plus `outside_grid`, `data_model`, and `background_treatment` for iterative methods) to check how much attenuation lies beyond the detector. `tomojax reconstruct` appends the share to its closing line from 1% up, along with the iterative background treatment when an exterior fit ran. Non-cylindrical exteriors (such as a square bar) still keep partial cupping and rim error. See [truncated scans](quickstart.md#truncated-and-region-of-interest-scans).

![FDK central slices of three lab scans, each above an enlarged region: a copper oxide specimen from a Zeiss Xradia at 1.13 µm, a box of seeds from a Nikon X-Tek at 94 µm and grains in a SkyScan 1172 at 14.1 µm.](images/lab-cone-slices.png)

Orbit-plane FDK slices of three lab scans loaded directly from vendor files at native axis-plane resolution without alignment: Zeiss Xradia CuO_2 tomo-B (3201 views, recorded center and shifts), Nikon X-Tek seeds (1571 views, `_recon.xtekct`), and SkyScan 1172 grains (996 views over 199°, nominal detector middle):

```bash
uv run python examples/gallery/lab_cone_slices.py CuO_2_tomo-B.txrm \
  "47209 testscan korn01_recon.xtekct" jyvat.log lab-cone-slices.png
```

Iterative solvers model the exact cone-beam geometry and per-view poses, using the exact transpose of the forward projector so CGLS stays stable across iterations (ASTRA's approximate backprojector diverges on long cone CGLS runs; see [cone-beam measurements](measurements.md#cone-beam-ct-against-astra-and-tigre)):

```bash
tomojax reconstruct calibrated.nxs -o cgls.nxs --method cgls --iterations 20
tomojax reconstruct calibrated.nxs -o tv.nxs --method fista --iterations 50 --tv-weight 0.002
```

Omitting `--iterations` enables automatic stopping: unpenalized `cgls` and full-data `sirt` stop when the projection residual reaches an estimate of detector noise plus sampling error, capped at 50 updates (full-data `sirt` also enables FISTA momentum unless `relaxation` is set above 1), and `fista` calibrates TV weight and stops at its proximal-gradient noise estimate up to 200 updates. Unpenalized CGLS and SIRT fit noise and discretization error if run for hundreds of updates even as the fitted residual keeps falling, so stopping early regularizes them. On real cone-beam scans, scatter, motion, and calibration bias often keep the residual above the local estimate at 50 updates (`termination: "iteration_limit"` in `recon.info` or the saved record, and printed on the closing line of `tomojax reconstruct`). Pass `--iterations N` for a fixed budget (plain sweeps for `sirt` unless `acceleration = true` is also set in `--config`), or `acceleration = false` in `--config` for plain automatic SIRT.

Pass method-specific settings via `--config` TOML files or `tomojax.recon.*Config` classes ([quickstart](quickstart.md#reconstruct-and-inspect-slices)). When the volume exceeds GPU memory, FDK and iterative cone solvers switch automatically to host z-slabs ([large scans and several GPUs](large-scans.md)).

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

On the three-orbit FIPS walnut on one Blackwell GPU, a CGLS or SIRT iteration with TomoJAX's exact transpose takes 1.30 s versus 1.28 s in ASTRA (whose backprojector is approximate), a 16-subset OS-SART or OSEM sweep takes 1.39 s or 1.34 s versus 2.10 s or 1.83 s in ASTRA, and ten CGLS iterations from FDK with `exterior="zero"` finish in 15.6 s versus ASTRA's 15.9 s. With the default cylinder exterior, fitting the exterior adds 4.5 s to a scan's first solve and 2.2 s to each later solve of the same pixels in the session, which reuses the coarse fit. Warm FDK on one walnut orbit takes 1.02 s versus 1.71 s in ASTRA, and 1024³ FDK from host memory back to host memory takes 8.0 s versus 20.3 s in ASTRA and 30.7 s in TIGRE. When the detector is much finer than the voxel grid, bin with `scan.binned(...)` (2×2 binning speeds up TomoJAX 3.5× on unbinned Walnut 1). On small cone volumes in a fresh process (384³ spheres and 501³ walnut, medians of three runs), cylinder exterior continuation adds 0.17 to 0.34 s on an RTX PRO 6000 Blackwell and 0.36 to 0.67 s on a Tesla V100S. See [cone-beam measurements](measurements.md#cone-beam-ct-against-astra-and-tigre) and [truncated-scan measurements](measurements.md#automatic-corrections) for full comparisons.

## Python workflow

```python
import tomojax as tj

scan = tj.load_frames("scan/part.xtekct", darks=0).corrected()
calibrated = tj.align(scan, fit=("center", "roll")).scan
recon = tj.reconstruct(calibrated, "cgls")
tj.save("part-recon.nxs", recon)
```

For volumes larger than host RAM, pass a writable memmap via `out=` or stream raw frames with `tj.reconstruct` ([large scans and several GPUs](large-scans.md)).

## Coming from ASTRA

`tj.Scan.from_astra` converts ASTRA `(rows, views, columns)` projections with `cone` or `cone_vec` projection geometry and a 3-D volume geometry directly into a TomoJAX `Scan`:

```python
import astra
import tomojax as tj

proj_geom = astra.create_proj_geom("cone_vec", rows, cols, vectors)
vol_geom = astra.create_vol_geom(501, 501, 501)
scan = tj.Scan.from_astra(data, proj_geom, vol_geom)
volume = tj.reconstruct(scan).volume            # (z, y, x), matching ASTRA
data, proj_geom, vol_geom = scan.to_astra()     # round-trip back to ASTRA
```

ASTRA rotates the source and detector around a fixed object, whereas TomoJAX fixes the beam and rotates the object; `from_astra` fits a circular orbit (reversing angles automatically) and places axis tilts or per-view perturbations into `scan.poses`. Runs of views with different source/detector arrangements become segments of a `ConeSegments` scan (vectors whose source/detector arrangement changes arbitrarily every view are rejected). Converted projections match ASTRA to 0.03% across tilted, offset, and jittered geometries.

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

Scans whose source/detector arrangement changes between orbits or stacked sections use `ConeSegments` (created by `tj.load` on a multi-orbit FleX-ray directory, `tj.Scan.from_astra`, or `tj.Scan.combine([a, b, c])`). Iterative solvers reconstruct all segments jointly; `warm_start=True` averages each segment's FDK volume when every segment covers an arc FDK supports. FDK is an approximate inverse for multiple source heights.

Because recorded orbit heights often drift slightly, run `tj.align(scan)` to register all segments jointly (only relative orbit heights are observable, so the combined object can shift slightly in absolute z). [examples/align_walnut_orbits.py](../examples/align_walnut_orbits.py) runs the full three-orbit FIPS walnut workflow at 2 × 2 binning in ~6 minutes on an 8 GB GPU, recovering orbit heights within 0.04 mm of the authors' calibration ([walnut alignment measurements](measurements.md#known-pose-twins-and-real-scans)).

## Limitations

TomoJAX models circular orbits (not helical scans) and flat detectors, uses single-material beam-hardening curves, and does not model X-ray scatter. See [known limitations](known-limitations.md) for full details.
