# Reconstruct a real parallel or laminography scan

This guide covers supplying measured geometry for parallel-beam and tilted-axis laminography scans, loading TIFF stacks, and choosing between FBP and FISTA-TV. Replace the example paths, dimensions, and tilt values with your acquisition's measurements. For lab cone-beam CT, see [lab cone-beam CT](lab-ct.md).

## Check an existing NeXus dataset

```bash
tomojax inspect scan.nxs
```

Confirm view count, angle range and coverage, detector pitch, and geometry family, and read the `Loading` section (`loading` in `tj.inspect` and MCP `inspect`) to see whether the file omits pixel size, rotation center, or rotation axis. Plain `tomojax inspect` omits voxel pitches, `tilt`, `tilt_about`, and the full angle sequence; inspect `--json` for voxel pitches and tilt metadata, or load the scan in Python to inspect `scan.geometry` and `scan.angles`. (`tilt` is the angle of the rotation axis away from the perpendicular tomography axis, not the angle to the beam.) When laminography tilt or the rotation axis is missing from the file, declare geometry when loading: `geometry=` in Python, `--geometry lamino --tilt ...` on `tomojax correct`, or `geometry` on worker or MCP `open`.

For raw NXtomo, NeXus, or Data Exchange frames with flats and darks, start with [correct raw detector frames](quickstart.md#correct-raw-detector-frames); bracketing flat sets default to `flat_weights="views"` (pass `flat_weights="position"` or `--flat-weights position` to blend by position alone, or `flats=` / `--flats` with another scan's file to borrow its flat frames). For other HDF5 layouts, pass `--data-path`, `--angles-path`, and `--image-key-path` (or `data_path=`, `angles_path=`, and `image_key_path=` in `tj.load_frames`).

## Prepare TIFF data

TIFF directories are read in natural filename order (`view2` before `view10`), preserving frame order within multi-page files. Supply a matching angle sidecar: either a 1-D `.npy` array or a single-column text/CSV file with one angle in degrees per line (leading headers, blank lines, and `#` comments are skipped; rows with more than one value are refused with the line number; angles are not re-sorted).

### Already-corrected absorption projections

For a folder of already negative-log line integrals (not raw counts or normalized transmission), build a `Scan` directly in Python and save it. `read_tiff_frames` expects same-sized, same-dtype 2D grayscale images already oriented as `(view, v, u)` and reads the stack eagerly:

```python
import tomojax as tj
from tomojax.io.api import load_angles, read_tiff_frames

projections = read_tiff_frames("projections")
angles = load_angles("angles.csv")
nv, nu = projections.shape[1:]
detector = tj.Detector(nu, nv, 0.65, 0.65, center=(0.0, 0.0))  # measured pitch and center (same length unit, e.g. µm)
grid = tj.Grid(nu, nu, nv, 0.65, 0.65, 0.65)
geometry = tj.ParallelGeometry(grid, detector, angles)
# For laminography, use tj.LaminographyGeometry(grid, detector, angles, tilt=30.0, tilt_about="x")
tj.save("corrected.nxs", tj.Scan(projections, geometry))
```

Detector and voxel pitches share one physical length unit, and `Detector.center` is in that same unit (a 2-pixel offset at 0.65 pitch is `1.3`). Use `tomojax align --fit center` to find the rotation center (on an unposed, unrolled, well-sampled axial parallel scan without joint options or an explicit grid, this measures the axis directly from the projections without reconstructing a volume; on laminography it runs the joint fit), and `tomojax reconstruct --grid NX NY NZ` to resample the output grid while preserving physical extent.

### Raw intensities with flat and dark frames

Pass TIFF folders and measured geometry to `tj.load_frames`:

```python
import tomojax as tj
from tomojax.io.api import load_angles

angles = load_angles("angles.csv")
geometry = tj.LaminographyGeometry(
    tj.Grid(nx=256, ny=256, nz=128, vx=0.65, vy=0.65, vz=0.65),
    tj.Detector(nu=256, nv=128, du=0.65, dv=0.65),
    angles,
    tilt=30.0,
    tilt_about="x",
)
frames = tj.load_frames("projections", flats="flats", darks="darks", geometry=geometry)
scan = frames.corrected()
tj.save("corrected-lamino.nxs", scan)
```

Use `tj.ParallelGeometry(grid, detector, angles)` for axial parallel scans, or pass `geometry="parallel"` or `geometry=tj.DeclaredGeometry("lamino", tilt=30.0)` alongside `angles=` and `pixel_size=` to let `tj.load_frames` build the detector and grid. On the CLI, declare geometry for raw frames with `tomojax correct projections/ --flats flats/ --darks darks/ --angles angles.csv --geometry lamino --tilt 30 --pixel-size 0.65 -o corrected-lamino.nxs`.

To declare laminography geometry on an already-corrected `.nxs` dataset without re-running preprocessing, load it with `geometry=tj.DeclaredGeometry(...)` and save the updated scan:

```python
import tomojax as tj

scan = tj.load("corrected.nxs", geometry=tj.DeclaredGeometry("lamino", tilt=30.0, tilt_about="x"))
print(scan.geometry)
tj.save("corrected-lamino.nxs", scan)
```

Verify the saved dataset with `tomojax inspect corrected-lamino.nxs` before reconstructing.

## Reconstruct with the recorded geometry

The default reconstruction for laminography is FBP (`tj.reconstruct(scan)` or `tomojax reconstruct corrected-lamino.nxs -o recon.nxs`), which runs in seconds (5.5 s on a 1441-view Diamond K11 scan on a 704 × 704 × 234 grid).

With the default `tilt_about="x"`, positive `tilt` leans the rotation axis from lab `+z` toward the beam (`+y`), leaving a cone of frequencies around the rotation axis unmeasured. (With `tilt_about="z"`, the axis leans toward `+x` perpendicular to the beam and does not create that missing cone.) FBP reconstructs measured frequencies cleanly and leaves the missing cone empty, elongating features along the axis. For sharper images and partial missing-cone recovery from volume bounds and total variation, use FISTA-TV:

```bash
tomojax reconstruct corrected-lamino.nxs -o recon.nxs \
  --method fista --nonnegative
tomojax inspect recon.nxs --preview-dir previews
```

With default settings, FISTA-TV calibrates its TV weight from detector noise and interpolation error and stops when the proximal gradient reaches the estimated noise level or at 200 updates. Passing `--iterations` changes the update cap while keeping noise-score stopping active unless you also pass `--tv-weight` or set an explicit `tolerance` in `--config` (`tolerance = 0` runs the full budget; positive `tolerance` with positive `patience` selects objective-change stopping). The CLI closing line prints the update count, stopping reason, and automatic TV weight; `recon.info` and `tomojax inspect recon.nxs --json` also carry `early_stop`. See [cone-beam and laminography measurements](measurements.md#cone-beam-ct-and-laminography) and [known limitations](known-limitations.md#reconstruction-and-regularization) for laminography benchmarks and missing-cone comparisons. Enable `--nonnegative` only when attenuation is nonnegative.

![Diamond K11 scan 54286 reconstructed by FBP and by FISTA-TV: in-plane slices through a layer of glass spheres, enlarged regions and vertical sections. The FISTA-TV slice has sharper sphere edges and a clean background, and its vertical section is dark around the layer where FBP's is gray.](images/k11-fbp-fista.png)

Diamond K11 scan 54286, aligned with `tj.align(scan)` and reconstructed on a 704 × 704 × 234 grid (6.48 µm voxels, since the native 2.16 µm grid exceeds an 8 GB GPU): FBP (top, 7 s) versus 100-iteration nonnegative FISTA-TV (bottom, 651 s), each displayed on its own gray range. FISTA-TV sharpens the glass spheres and clears the missing-cone haze above and below the layer.

When a parallel-beam or laminography specimen extends past the detector edges (common for wide plates and region-of-interest scans), all reconstruction methods model material beyond the detector by default (`exterior="cylinder"`). On stationary offset axial full turns, only the far edge is continued because opposing views cover the near edge; non-cylindrical exteriors retain partial cupping and rim error. On full circular oblique laminography scans, default FISTA-TV fits a coarse background through the specimen depth and refines native-resolution depth bands extended sideways by the ray travel across each band (up to the edge of the coarse model), writing only the requested field so fine structure just outside the output stays out of neighboring slice edges and slice trials match the whole volume ([large scans](large-scans.md#stream-raw-frames-directly-into-slabs)). See [truncated scans](quickstart.md#truncated-and-region-of-interest-scans) for `exterior="zero"`, config classes, and `recon.info["truncation"]`.

```bash
# Run from a source checkout with `uv sync --group examples` (Matplotlib) and local scan data
uv run --no-sync python examples/gallery/k11_fbp_fista.py k11-54286.nxs k11-fbp-fista.png
```

## Reconstruct scans larger than GPU memory

FBP streams projections from host memory and switches automatically to host slabs when the volume exceeds GPU memory; see [large scans and several GPUs](large-scans.md) for slab solvers and multi-GPU execution.

## Automatic NeXus laminography

NeXus scan files (including Diamond/GDA layouts) need no dataset path overrides when they declare a default plot, detector `image_key`, and angular coordinate, though raw frames omit laminography tilt and often pixel pitch (parallel scans without a recorded pitch load in pixel units unless you pass `pixel_size=` or `detector=`). Supply the nominal geometry before aligning, as in [examples/align_laminography.py](../examples/align_laminography.py):

```python
scan = tj.load("scan.nxs", geometry=tj.DeclaredGeometry("lamino", tilt=35), pixel_size=0.00216)
result = tj.align(scan, fit=("translations", "tilt", "roll"))
tj.save("aligned.nxs", result)
```

Or run the example script directly:

```bash
python examples/align_laminography.py scan.nxs --tilt 35 --pixel 0.00216 -o aligned.nxs
```

By default, `tj.align` fits independent per-view lab-frame translations jointly with the volume (pass `motion="smooth"` for a steady stage). Add `"tilt"` and `"roll"` for shared setup angles, or `"rotations"` for per-view wobble. `result.scan` retains the scan's original grid, native detector samples, and fitted poses so `tj.reconstruct(result.scan)` reconstructs at full resolution; `result.image` is the alignment's working-scale volume on `result.grid`. Pass an explicit `grid=` to fix sampling (explicit grids are not coarsened automatically).

Save an unaligned reconstruction first to compare slices, and see [align a scan](align-a-scan.md) for parameter selection and result checks.
