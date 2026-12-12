# Reconstruct your first scan

This guide walks through inspecting, correcting, reconstructing, and exporting a real scan with the CLI and Python API. If you have not activated your virtual environment (`source .venv/bin/activate`), prefix `tomojax` commands with `.venv/bin/`. If you do not have scan data yet, start with the [synthetic example](../README.md#first-reconstruction).

## Inspect the data and geometry

```bash
tomojax inspect raw.nxs
```

`inspect` prints a `Loading` section showing whether the file loads as-is or needs arguments listed under `Issues`. It reports full-turn parallel orbit dimensions when applicable, cone-vector geometry tables and omitted closing views for CWI FleX-ray scans, pixel units when no pixel size is recorded, an unrecorded rotation center or rotation axis, and the common frame prefix used when a scan stopped early.

Below `Loading`, `inspect` prints the projection count and shape, angle range and coverage, detector pitch, geometry family, calibration frame counts, and recorded corrections. Pass `--json` (matching `tj.inspect(path)`) for voxel pitches and laminography tilt, or load the scan in Python to inspect `scan.geometry` and the full `scan.angles` sequence. `inspect` exits 0 with `Valid: yes`, or lists problems and exits 1. Given a checkpoint directory from `--checkpoint DIR`, `tomojax inspect DIR` reports the saved run, starting command, last save time, and lock status. It recognizes NXtomo, NeXus scan files (including Diamond/GDA), APS Data Exchange, Nikon `.xtekct`, Zeiss `.txrm`, CWI FleX-ray orbit folders, and ESRF acquisitions without applying corrections.

Reconstruction expects line integrals (log attenuation), not raw counts or normalized transmission. TomoJAX applies flat/dark correction and `-log` automatically when the file marks raw frames (NXtomo `image_key`, Data Exchange `data_white`/`data_dark`, Nikon, Zeiss, CWI FleX-ray, or ESRF). If flats or darks are absent, supply `flats=` (frames or a single white level) and `darks=` to `tj.load_frames` (pass `darks=0` only when counts are already dark-subtracted). If your file already holds corrected line integrals, skip `tomojax correct` and pass your file directly to `tomojax reconstruct`.

## Beamline exports

For single-row first-slice recipes covering ESRF NXtomo, PSI TOMCAT, Elettra SYRMEP, PSI cSAXS, and Diamond I13, see [beamline exports](beamline-exports.md).

For a full-turn scan with the rotation axis near a detector edge, see [half-acquisition](beamline-exports.md#half-acquisition-with-an-offset-parallel-detector).

### Raw ESRF acquisitions

- **SPEC EDF folders:** `tj.load("scan_folder", angles=...)` reads uncompressed single-image EDF projections with `.info` or XML metadata. `PixelSize` gives the effective pitch in micrometers; supply `angles=` because the scan range alone does not fix the starting angle.
- **PyHST `.par` files:** pass the parameter file explicitly with `tj.load_frames("scan.par").corrected()`. This reads the indexed EDF sequence, angles, detector pitch, rotation axis, reconstruction region, and dark/flat schedule for raw single-image axial parallel EDFs (directory discovery does not auto-select `.par`; multi-frame, cone, helical, binning, and distortion modes are unsupported).
- **Raw Bliss HDF5:** `tj.load("raw_bliss.h5")` reads basic, half-turn, and full-turn Bliss step sequences, including flats, darks, and recorded angles (select among multiple sequences with `data_path` set to the sequence's entry name: `"1.1"` in a dataset file, `"sample_29042021: 1.1"` in a file that collects several datasets; the error lists the names). Effective pixel sizes and distances are kept in millimeters. Helical and multi-volume sequences are unsupported.

Neither SPEC EDF nor raw Bliss records a rotation center; loading places the center at the detector middle (`detector_center_status="not_recorded"`). Estimate it with `tj.align(scan, fit="center")`. Single-row HDF5 sinograms stored as `(view, u)` stay lazy and appear as `(view, 1, u)`.

## Correct raw detector frames

For an HDF5 scan with sample, flat, and dark frames:

```bash
tomojax correct raw.nxs -o corrected.nxs
tomojax inspect corrected.nxs
```

`correct` computes `-log((I - D) / (F - D))` (using dark-subtracted count rates when unequal flat and sample exposures are recorded) and stores the processing history in `corrected.nxs`. For bracketing multi-frame flat sets, it defaults to `flat_weights="views"`, blending local flat texture from a sample of views while interpolating common row gain by position ([flat fields](../src/tomojax/corrections/README.md#flat-fields)). When views move the flat by more than 1% over more than 1% of the detector, `correct` warns that a shadow covering both flat sets with no open-beam views leaves the incident intensity uncertain, and offers two remedies: borrow clean flats from a matching scan with `--flats other_scan.nxs`, or blend by position alone with `--flat-weights position` (`flat_weights = "position"` in `--config`).

Dataset paths are discovered automatically for NXtomo (including GDA files storing SmarAct rotation commands outside `NXtomo`; see [acquisition formats](support-matrix.md#acquisition-formats)), Data Exchange, and NeXus scan files. If a scan stopped early and its key or angles have a different length from the frame stack, TomoJAX reads the common prefix from the start and logs a warning. Add `--zingers`, `--rings`, or `--reject-views` for artifact removal, and `--views` or `--crop` to subset the scan. Skip `correct` if your file already holds line integrals.

Use `data_path`, `image_key_path`, and `angles_path` on `tj.load` or `tj.load_frames` (`--data-path`, `--image-key-path`, and `--angles-path` on the CLI, or the matching fields on worker and MCP `open`) to select datasets in a saved HDF5 scan as well as in a raw acquisition, for both eager and lazy loads. A Bliss acquisition accepts `data_path` to select its sequence. TIFF, MATLAB phase, Nikon, SkyScan, Zeiss, FleX-ray, and EDF inputs have fixed storage and reject these paths.

For an unlabeled projection stack, supplying `flats` or `darks` identifies the values as detector counts regardless of storage dtype (including `float32` and `float64`); supply both when the file provides neither. A recorded log correction or a PSI phase measurement identifies line integrals and rejects flat/dark calibration (and `--epsilon` or `--flat-weights` on `tomojax correct`). Exposure normalization (`exposure_times` and `flat_exposure_times`) requires flat frames rather than a scalar white level, along with both durations. Overriding a scan's geometry on load keeps its acquisition `view_positions`, including gaps and restarts used by alignment.

When an external file omits metadata:

- **Missing pixel pitch (parallel beam):** loads in pixel units (`length_unit: "pixel"`); override with `pixel_size=`, `detector=`, or `--pixel-size`. Cone-beam files require a physical pixel size.
- **Missing rotation center:** defaults to the detector middle (`detector_center_status="not_recorded"`). Supply `detector=` / `--detector-center U V`, or fit it afterwards with `tj.align(scan, fit="center")`. On unposed, unrolled, well-sampled axial parallel scans, `fit="center"` measures the axis directly without a working image. For a center-only fit with a working image or solver settings, add `method="joint"`. Use `method="opposite-views"` for a pair-only check.
- **Missing rotation axis:** a raw HDF5 file whose selected frames are outside the recognized projection layouts (`data/projections`, `projections`, and `instrument/detector/data`, including links to the same dataset) logs a warning on load (`loading["geometry"] == "not_recorded"` in `inspect`), even when the file contains angles or pixel sizes. You can open and correct the frames, and reconstruction and alignment refuse them until geometry is declared when loading: pass `geometry="parallel"` (or `tj.DeclaredGeometry("lamino", tilt=...)`) to `tj.load`, `--geometry parallel` (or `lamino` / `cone`) to `tomojax correct`, or `geometry: {"kind": "parallel"}` to worker or MCP `open`.
- **Missing angles or laminography tilt:** supply `angles=`, or declare the tilt with `geometry=tj.DeclaredGeometry("lamino", tilt=...)`. Explicit `detector=` or `geometry=` overrides are always used as given.

If a file records the wrong pixel sizes, pass the right ones with `detector=` (or `pixel_size=`, `--pixel-size` on the CLI).

In Python, `tj.load("raw.nxs")` attaches the default flat/dark/`-log` correction so projections are corrected on demand as detector rows or view batches are read. For cropping, view selection, or extra steps from `tomojax.corrections`, load frames first:

```python
import tomojax as tj
from tomojax.corrections import RejectViews, Rings

frames = tj.load_frames("raw.nxs")  # also works on TIFFs (with angles=) or Nikon .xtekct
scan = frames.cropped(slice(100, 900), slice(None)).corrected(Rings(), RejectViews())
print(scan)
tj.save("corrected.nxs", scan)
```

HDF5 and TIFF sample, flat, and dark stacks are read lazily. Both `tj.load` on raw files and `frames.corrected(...)` return a `Scan` that corrects rows or view batches on demand, so direct solvers (`fourier`, `fbp`, FDK), `tj.align`, `tj.backproject`, and `tj.save` do not hold the full corrected stack in memory (multi-pass iterative solvers materialize or spill the corrected stack when needed).

- Call `scan.held().projections` when NumPy or JAX code needs the full corrected array, or index a subset directly (such as `scan.projections[:, row]`).
- Call `.cropped(...)` or `.selected(...)` before `.corrected(...)` to narrow the raw input window (`np.asarray(frames.counts)` materializes raw counts). `.selected(...)` accepts a forward slice, increasing integer indices, or a boolean mask while preserving each view's geometry and its position between flat sets.
- Call `scan.corrected(...)` to apply line-integral steps (`Rings`, `BeamHardening`, `RejectViews`) to an already-corrected `Scan`.

### Ring removal

Use `Rings()` in Python or `--rings` on the CLI to remove fine and wide detector rings. The step needs no width or tuning parameters; `frames.corrected`, `scan.corrected`, and `tomojax correct --rings` bind the scan geometry automatically.

```bash
tomojax correct raw.nxs -o corrected-rings.nxs --rings
```

```python
from tomojax.corrections import Rings

frames = tj.load_frames("raw.nxs").cropped(slice(100, 116), slice(None))
scan = frames.corrected(Rings())
```

Crop detector rows for a quick preview so every view still contributes to the
fit. `Rings()` models each column's additive offset and transmission-dependent
response. On half-turn, rolled, non-parallel, or non-uniform scans it estimates
wide offsets from persistent jumps between columns as the sample rotates. When
an unrolled partial parallel scan also holds opposed views, such as an inclusive
0°–180° scan, it uses them to recover isolated column errors that would
otherwise leave an arc through the specimen. On unrolled stationary
parallel-beam full turns it compares opposed angular arcs across reflected
columns; rolled detectors and cone-beam scans skip same-row mirror comparisons
because mirrored columns in the same row can sample different heights
([opposite-view geometry](../formal/README.md#opposite-views)).

`Rings()` corrects stationary column errors only. Artifacts that vary with angle
(flux drops or angular swirls) are not detector rings and are not removed, and
this step does not interpolate dead pixels. Flat sets that disagree are weighted
from the views during flat-field correction, leaving `Rings()` a column-fixed
error for any fine unmatched texture (broad shadows present in both flat sets
still require clean flats via `flats=`). A
circular sample feature centered on the rotation axis gives the same
measurements as a symmetric detector offset, so compare corrected and
uncorrected slices near the axis.

![Three rows of slices around the rotation axis, from a half turn with fine rings, a half turn with wide rings and a full turn. Each row shows the slice without a ring step, with Rings(), and what Rings() removed, which is a set of concentric rings. The fine rings and the full-turn rings disappear; on the wide-ring scan most rings disappear, while some broad rings and the structure at the axis remain.](images/ring-removal.png)

One detector row of three real scans, each with its rotation center measured by `tj.align(scan, fit="center")` and reconstructed by the default `tj.reconstruct` without and with `Rings()`. Diamond K11 (DIAD) scan 52567 and setup scan 52510 are half turns of 8000 views on 2560 pixels of 0.54 µm; Diamond I13 scan 159950 is a full turn of 3001 views. Each panel shows 380 pixels around the axis, and the two slices in a row share one gray range.

```bash
# Run from a source checkout with `uv sync --group examples` (Matplotlib) and local scan files
uv run --no-sync python examples/gallery/ring_removal.py k11-52567-row1080.nxs \
  k11-52510-row1080.nxs 159950-row1035.nxs ring-removal.png
```

By default `Rings()` fits on 512 angular bin means, so it adds about 10 s on a
half turn and 20 s on a full turn of an 8,000-view 2160 × 2560 streamed Fourier
volume on one V100S, with ~15 MiB extra GPU memory. See
[ring removal](../src/tomojax/corrections/README.md#ring-removal) and
[ring measurements](measurements.md#automatic-corrections).

![A raw detector frame of a sandstone plug with a band of 16 rows marked, the corrected sinogram of one row, its FBP slice and an enlarged region of the slice.](images/i12-first-slice.png)

Diamond I12 sandstone (Vo et al., Zenodo 3339629; 1801 views of 2560-pixel rows): raw frame with 16 cropped rows marked, middle-row sinogram after ring correction, and FBP slice at axis column 1417.5:

```bash
# Run from a source checkout with `uv sync --group examples` (Matplotlib) and the I12 row cut
uv run --no-sync python examples/gallery/first_slice.py full_rows1048-1111.nxs i12-first-slice.png \
  --rows 24 40 --center -138 --crop 1500 1100 --title "Diamond I12, Vo et al."
```

### Binning and fast previews

Pass `binning=N` to `frames.corrected(...)` (or `--binning N` to `tomojax correct`) to average `N × N` blocks of line integrals after correction; `frames.corrected(binning=N)` corrects and bins on demand as views or detector rows are read without holding the unbinned stack in host RAM.

A detector-derived grid follows the binned detector automatically, including after saving and reopening a corrected scan. A grid recorded by the file or supplied by the caller keeps its sampling, so pass a matching coarse `grid=` when you want a fast axial parallel preview on a file-owned grid:

```python
import tomojax as tj

scan = tj.load_frames("raw.nxs").selected(slice(None, None, 4)).corrected(binning=8)
scan = tj.align(scan, fit="center").scan
d = scan.detector
grid = tj.Grid(d.nu, d.nu, d.nv, d.du, d.du, d.dv, vol_center=(0, 0, d.center[1]))
tj.save("preview.nxs", tj.reconstruct(scan, grid=grid))
```

To change sampling while keeping the physical field of view, use `shape=(nz, ny, nx)` in Python or `--grid NX NY NZ` on the CLI. Both apply after region selection. For example, `tj.reconstruct(scan, region="bbox", shape=(32, 128, 128))` covers the bounding box with 32 axial planes. If you already have a `tj.Grid`, pass it as `grid=` and omit `region` and `shape`.

### Lens distortion and Paganin phase retrieval

For calibrated lens distortion, pass `RadialDistortion(center=(col, row), coefficients=(c0, c1, ...))` from `tomojax.corrections`. It applies a backward radial polynomial on transmission before `-log` (`center` is in zero-based image pixels, not the rotation axis; estimate the rotation center afterwards, and apply before cropping if pixels outside the crop are needed).

For propagation-based phase contrast, `Paganin` filters transmission before `-log`. Supply the material's `delta_beta`, effective propagation `distance` in meters (sample-to-detector distance divided by magnification in cone beam), X-ray `energy_kev`, and sample-plane `pixel_size` in meters:

```python
import tomojax as tj
from tomojax.corrections import Paganin

step = Paganin(delta_beta=100, distance=0.1, energy_kev=25, pixel_size=0.65e-6)
scan = tj.load_frames("raw.nxs").corrected(step)
scan = scan.cropped(slice(100, 900), slice(None))  # crop after Paganin, not before
```

Paganin uses neighboring pixels. Crop after phase retrieval or correct a padded window. Apply `Zingers` first, then `RadialDistortion`, then `Paganin`. For `tomojax correct`, pass `--paganin 100 0.1 25 6.5e-7` or set `paganin = [100, 0.1, 25, 6.5e-7]` in the TOML file. The four values give the delta-to-beta ratio, distance in meters, energy in keV and pixel size at the sample in meters.

### TIFF frames

For TIFF stacks with flat/dark folders and angle sidecars, see [preparing TIFF data](real-laminography.md#prepare-tiff-data).

## Reconstruct and inspect slices

```bash
tomojax reconstruct corrected.nxs -o recon.nxs
tomojax inspect recon.nxs --preview-dir previews
```

The default `--method auto` chooses a solver from the geometry:

- Well-sampled axial `ParallelGeometry`, unposed or carrying per-view rotations about `z` alone -> `fourier` (otherwise `fbp`)
- `LaminographyGeometry`, or `ParallelGeometry` with per-view translations or out-of-plane rotations -> `fbp`
- Single circular cone-beam orbit (`ConeGeometry`, or `ConeSegments` with per-view detector offsets on one orbit) with at least 180° plus fan-angle coverage (and on full turns, the rotation axis projecting onto the detector) -> `fbp` (dispatched to FDK); otherwise `cgls`
- Multi-orbit `ConeSegments` -> `cgls`

Pass `--method` explicitly to fix a solver (`fourier`, `fbp`, `cgls`, `fista`, `spdhg`, `sirt`, `mlem`); method-specific options such as `--filter` or `--iterations` require an explicit `--method`. Add `--dry-run` to inspect the resolved method, grid, and memory estimate before running, `--watch-dir DIR` to rewrite central-slice PNGs as a supported iterative solve progresses, or `--checkpoint DIR` to save state on disk so a canceled or killed run resumes when repeated ([resume a run after a kill](large-scans.md#resume-a-run-after-a-kill)). For iterative solvers, `tomojax reconstruct` ends by printing how many updates ran, why the solve stopped, and any automatic TV weight. `recon.nxs` stores the volume, geometry, and record (add `--include-scan` to keep projections too), `tomojax inspect recon.nxs --json` shows the resolved method and settings in the record, and `inspect --preview-dir` writes display-scaled PNGs of the central slices (such as `slice_z_64.png`, plus `projection.png` when the file holds projections). Use the floating-point volume in `recon.nxs` for quantitative analysis.

### Region, grid, and slice options

By default, reconstruction keeps the scan's recorded grid (matching `region=None` in Python). Pass `--region auto` (or `bbox`, `cube`, `cyl`) to crop to the detector field of view; `--region cyl` also zeros voxels outside the cylinder seen by every view after solving. `--grid NX NY NZ` changes voxel counts while preserving the selected physical field of view.

To try one plane, use `tj.reconstruct(scan, slices=5)` or `--slices 5`. Plane indices start at zero. The result has shape `(1, ny, nx)`.

| Axial planes | Python | CLI |
|---|---|---|
| 10 through 29 | `slices=range(10, 30)` | `--slices 10:30` |
| 10, 12, …, 28 | `slices=slice(10, 30, 2)` | `--slices 10:30:2` |
| 0, 5, 10, … | `slices=slice(None, None, 5)` | `--slices ::5` |

The returned grid keeps the physical positions of the selected planes. Direct solvers (`fbp`, FDK, and `fourier`) read only the detector rows those planes need, and default axial `fista` calibrates from a fixed acquisition-wide sample and solves the bands containing the selected planes; see [stream raw frames directly into slabs](large-scans.md#stream-raw-frames-directly-into-slabs).

### Fourier-slice inverse

`--method fourier` (or `tj.reconstruct(scan, "fourier")`) runs a fast Fourier-slice inverse in host slabs for axial parallel scans (half turns and full turns), including offset-detector full-turn overlap weighting, rolled detectors (exact axis permutation at 90° multiples, cubic resampling onto horizontal lines otherwise), per-view rotations about `z`, and per-view translations. When JAX is running on CUDA (`tomojax[cuda12]`), Fourier selects CuPy automatically; when JAX is on CPU (including with `tomojax[cpu,fourier-cuda12]`), automatic selection uses NumPy unless you pass `FourierConfig(backend="cupy")` with a working NVIDIA driver and CUDA runtime. On CUDA, each GPU keeps its forward and inverse FFT plans across slabs and reconstructions, compiles kernels while the first rows are read on first use, reads corrected rows from a raw scan onto the GPU on demand, and keeps a device-resident JAX array on the GPU (for an unrolled detector) without copying it to the host.

By default (`filter=None`), Fourier uses its native response with a detector-Nyquist disk cutoff: edges stay sharper than in FBP, while high-frequency noise is higher. Pass `filter="ramp"` (`tj.reconstruct(scan, "fourier", filter="ramp")`, `--method fourier --filter ramp`, or `config=FourierConfig(filter="ramp")` in `tj.reconstruct`) for resolution and noise close to default FBP at Fourier's speed and GPU memory. On a scan with fewer views than detector columns the match is close near the rotation axis and weakens towards the edge of the field of view, as the figure below shows. The same option accepts `"hann"` and `"shepp-logan"` for stronger high-frequency smoothing.

![Three enlargements of one region of a sandstone slice from Diamond I12, reconstructed by FBP, by Fourier with its default response and by Fourier with filter="ramp", above the whole FBP slice and each Fourier slice minus FBP. The default Fourier slice is grainier than FBP and differs from it by strong fine-grained noise; the filter="ramp" slice looks like FBP and its difference is fainter.](images/fourier-response.png)

Detector row 1080 of the Diamond I12 scan of Vo et al. (Zenodo 3339629; 1801 views of 2560 pixels), ring-corrected and reconstructed three ways on one grid. In the enlarged region, about 280 pixels from the rotation axis, the RMS difference from FBP is 0.32 of FBP's standard deviation with the default response and 0.15 with `filter="ramp"`. More than about 700 pixels from the axis, both Fourier slices differ from FBP by similar amounts.

```bash
# Run from a source checkout with `uv sync --group examples` (Matplotlib) and the I12 row cut
uv run --no-sync python examples/gallery/fourier_response.py full_rows1048-1111.nxs fourier-response.png
```

### Truncated and region-of-interest scans

When an object extends past the detector edges, detector rows end on nonzero line integrals. Treating unmeasured rays beyond the detector as zero creates a step at both ends of every row, which produces a bright rim and a raised bowl across the reconstructed interior.

All seven reconstruction methods model material beyond the detector by default (`exterior="cylinder"`):

- **Analytic methods (`fourier`, `fbp`, and cone-beam FDK):** continue each detector row past its outer edges before filtering as the projection of a uniform cylinder about the rotation axis fitted to the row's edge values. Rows ending at zero continue as zero, so contained objects reconstruct unchanged.
- **Iterative methods (`cgls`, `sirt`, `fista`, `spdhg`, and `mlem`):** run one coarse 20-iteration fit on the cylinder-continued rows to estimate how much of each measured ray comes from outside the reconstruction grid (full circular oblique `fista` fits a coarse reference on measured projections with its own automatic budget). One gain matches that estimate to the continued-ray attenuation (one per volume for coupled cone fits, one per plane for independent axial planes so slice trials match the whole volume). Before projecting the exterior estimate onto measured rays, TomoJAX averages it in-plane at the angular resolution of the fitted views so few-view scans avoid coarse-grid lattice oscillations.
  - CGLS, SIRT, FISTA, and SPDHG subtract that calibrated exterior once before the fine solve; MLEM adds its nonnegative estimate to predicted counts at every update.
  - The scan keeps its original measurements, and an FBP/FDK warm start uses the same `exterior` setting. Contained scans whose detector edges are zero (or grids covering every extended ray) skip the cylinder-exterior fit (default full-orbit oblique `fista` still runs its coarse depth reference).

Direct solver functions in `tomojax.recon` (`cgls`, `sirt`, `fista`, `spdhg`, `mlem`) fit the arrays they receive without running the exterior estimate; use `tj.reconstruct` for automatic exterior handling.

To compare the default against assuming zero beyond the detector on a small truncated scan:

```python
import tomojax as tj
from tomojax.recon import CGLSConfig

sim = tj.simulate("sphere", size=48, n_views=64)
truncated = sim.scan.cropped(slice(20, 28), slice(16, 32))

with_exterior = tj.reconstruct(truncated, "cgls", region="cyl")
zero_exterior = tj.reconstruct(
    truncated, "cgls", region="cyl", config=CGLSConfig(exterior="zero")
)
print(with_exterior.info["truncation"])
```

Read the selected setting from `recon.info["config"]["exterior"]` both before and after saving.

To turn exterior modeling off, set `exterior="zero"` in the method configuration:

- **Python:** pass the method's config class to `tj.reconstruct` (`FBPConfig`, `FourierConfig`, `CGLSConfig`, `SIRTConfig`, `FISTAConfig`, `SPDHGConfig`, or `MLEMConfig`). Cone-beam FDK takes `FBPConfig` through the workflow and `FDKConfig` in direct `tomojax.recon.fdk` calls.
- **CLI:** put `exterior = "zero"` in a `--config` TOML file alongside an explicit `--method`:

  ```bash
  printf 'exterior = "zero"\n' > zero-exterior.toml
  tomojax reconstruct corrected.nxs -o recon.nxs --method cgls --config zero-exterior.toml
  ```

- **Worker and MCP:** pass `{"type": "CGLSConfig", "exterior": "zero"}` (using the chosen method's config tag) in the worker, or `{"exterior": "zero"}` alongside an explicit `method` in MCP `reconstruct`.

Turn `exterior="zero"` on when you know the specimen fits inside the detector and nonzero edge readings come from background or scatter you do not want modeled as an outer cylinder, when you want to compare against a zero-padded solver, or when a strongly non-cylindrical exterior makes you prefer the uncorrected fit or a wider grid.

Every reconstruction carries `recon.info["truncation"]`, computed from the measured projections regardless of `exterior` or method:

| Key | Applies to | Meaning |
| --- | --- | --- |
| `edge_ratio` | All methods | Mean line integral at the detector edges divided by the mean across the rows (zero when sampled edges are air) |
| `outside_fraction` | All methods | Share of the continued scan's attenuation that lies beyond the detector |
| `interior_shift` | All methods | Estimated change on the rotation axis from using the cylinder exterior, in the volume's units |
| `radius` | All methods | Median radius of the rows' fitted cylinders, in the scan's length unit |
| `field_of_view_radius` | All methods | Distance from the rotation axis to the nearer detector edge, or to the far edge on an offset axial parallel full turn (median over sampled horizontal chords on a rolled detector), in the scan's length unit |
| `outside_grid` | Iterative methods | Signed sum of the modeled exterior projection divided by the sum of the measured line integrals (zero when no exterior fit ran) |
| `data_model` | Iterative methods | `"continued_exterior"` when the coarse exterior fit ran, `"oblique_ray_background"` for full-turn laminography default FISTA-TV, or `"measured"` when the solver fitted the original data |
| `background_treatment` | Iterative methods | `"subtracted"` (CGLS, SIRT, FISTA, SPDHG), `"additive_poisson"` (MLEM), or `"none"` |

When `outside_fraction` rounds to at least 1% (0.5% or above), `tomojax reconstruct` and MCP `reconstruct` append `N% of attenuation beyond the detector` to their summary line. When an iterative exterior fit ran, they also append `modeled exterior subtracted from fit data` (CGLS, SIRT, FISTA, SPDHG) or `modeled exterior added to the Poisson mean` (MLEM).

How to read the reconstruction and its cost:

- **Analytic reconstructions:** edges, contrast between neighboring regions, and fine detail inside the field of view do not depend on the continuation. The absolute attenuation level depends on how closely the exterior matches a uniform cylinder about the rotation axis; compare `interior_shift` with the contrast you measure to judge how much of the level comes from the model. Non-cylindrical exteriors that leave the field of view only in some views (such as a square bar) retain partial cupping and rim error. Voxels outside the inscribed detector field hold the reconstruction of the continued rows; pass `region="cyl"` (`--region cyl`) to zero them.
- **Iterative reconstructions:** the exterior fit removes the bright rim and bowl when the object extends past the detector, while different exteriors can still produce identical measured rays. The absolute level depends on the assumed exterior, and a shorter discrepancy-stopped fit can recover less weak fine detail.
- **Runtime and memory cost:** on full-volume DIAD `k11-52567` (8,000 views of 2,160 × 2,560 into `2,160 × 2,560²`), analytic continuation adds no measurable time on a V100S (Fourier 31.60 s vs 33.10 s; FBP 324.40 s vs 338.40 s) and up to 5% on a Blackwell GPU (Fourier 12.60 s vs 12.00 s; FBP 55.80 s vs 56.00 s). On smaller truncated cone FDK volumes, continuation adds 0.17–0.76 s (about 32–37% of a sub-2 s solve).
  - For iterative methods, the coarse exterior fit runs on a downsampled lattice capped at 128 detector columns and rows (binned further if needed to fit free GPU memory) and allocates one private copy of the projections; auxiliary CuPy scratch is freed before the fine solve begins. TomoJAX caches the coarse fit in memory for the session and reuses it on later solves of the same pixels and geometry. After preparation, CGLS, SIRT, FISTA, and SPDHG iterations run at the same speed as `exterior="zero"`, while MLEM includes the additive estimate in each Poisson update. See [truncated-scan measurements](measurements.md#automatic-corrections) and [known limitations](known-limitations.md#reconstruction-and-regularization).

### Expert settings

Choose a method before setting solver options. In Python, import its configuration class from `tomojax.recon`. On the CLI, `tomojax reconstruct --method fista --config-keys > fista.toml` writes a template you can edit and pass with `--config fista.toml`. For cone-beam FBP, the method remains `"fbp"` and `recon.info["solver"]` identifies `"fdk"`.

```bash
printf 'regularizer = "huber_tv"\nhuber_delta = 0.01\n' > huber.toml
tomojax reconstruct corrected.nxs -o tv.nxs --method fista --config huber.toml
```

In Python:

```python
from tomojax.recon import FISTAConfig

recon = tj.reconstruct(scan, "fista", config=FISTAConfig(regularizer="huber_tv", huber_delta=0.01))
```

Direct keywords (such as `iterations=100`) override fields of the same name in `config`.

- **Per-view contrast in iterative solvers:** in `CGLSConfig`, `FISTAConfig`, or `SPDHGConfig`, `data_term="per_view_contrast"` profiles out one constant offset per detector view (leaving the absolute background level undetermined).
- **FISTA and SPDHG TV weight and stopping:** With `tv_weight=None` and `tolerance=None` (the defaults), FISTA estimates detector noise and linear interpolation error from the projections, propagates that scale through the backprojector to set the TV weight, and stops once the proximal gradient reaches the estimated noise level or at `iterations=200`. The CLI closing line prints the update count, stopping reason, and automatic TV weight; `recon.info` and the saved record also include `resolved_tv_weight` (dimensionless), `effective_tv_weight` (dimensional), `noise_score_rms`, `effective_iterations`, `early_stop`, and `termination` (`"noise_score"`, `"objective_tolerance"`, or `"iteration_limit"`).
  - Setting `iterations=N` alone changes the update ceiling while leaving automatic noise-score stopping active when `tv_weight` and `tolerance` are `None`. Pass any explicit `tolerance` (`FISTAConfig(tolerance=0)` for a fixed budget, or positive `tolerance` with positive `patience` for objective-change stopping) to disable noise-score stopping, or pass `tv_weight` explicitly (positive to fix the weight, `0` to disable TV) to bypass automatic calibration.
  - On an unposed, unrolled axial parallel scan matching detector rows one-to-one with `data_term="absolute"`, default automatic FISTA calibrates noise on native detector neighborhoods from a fixed sample across the acquisition and solves shared overlapping 32-plane bands so `slices=` trials match the whole volume (on dense scans, resident bands reuse full-data gradients across rotating angle groups between full-view checks, reported in `loss_full_view_interval`, and record each band in `slab_stopping`); see [stream raw frames directly into slabs](large-scans.md#stream-raw-frames-directly-into-slabs).
  - SPDHG uses the same isolated-voxel noise calibration when `tv_weight=None`, with its default update count scaling as `ceil(600 × √B)` for `B` view blocks (`views_per_block=16`). Remove rings before running automatic FISTA or SPDHG, because coherent detector errors survive scalar TV calibration.

![One region of a cathode slice from Diamond K11, reconstructed by FBP and by FISTA with its automatic TV weight, each above an enlarged part. The FBP slice is grainy; the FISTA slice keeps the particles and their edges without the grain.](images/fista-tv-weight.png)

Detector row 1080 of Diamond K11 (DIAD) scan 52567: 8000 views over a half turn on 2560 pixels of 0.54 µm, corrected with `Rings()` and reconstructed by `tj.reconstruct(scan, "fbp")` and `tj.reconstruct(scan, "fista")`. FISTA chose `resolved_tv_weight` 8.2e-6 and ran to the 200-update cap. All four panels share one gray range.

```bash
# Run from a source checkout with `uv sync --group examples` (Matplotlib) and the K11 row cut
uv run --no-sync python examples/gallery/fista_tv_weight.py k11-52567-row1080.nxs fista-tv-weight.png
```

### Iterative solver defaults and stopping

Unregularized iterative solvers (CGLS and SIRT) fit noise and discretization error if run for hundreds of updates, even as their fitted projection residual keeps falling. Stopping near the error level acts as their regularization. When you omit `iterations=` (`--iterations`), each iterative solver follows one of three stopping rules:

| Solver | Default stopping rule | Work cap / budget | Override for a fixed budget or plain path |
| --- | --- | --- | --- |
| `fista` | Proximal gradient falls below one estimated noise-score SD (`tv_weight=None`, `tolerance=None`) | Up to 200 updates | Pass `FISTAConfig(tolerance=0)` (fixed budget with auto weight) or explicit `tv_weight=...`; `iterations=N` sets the cap |
| `cgls` | Even and odd views solved apart, each half stopped before an update that would predict views held out from the other half worse, then averaged (when unpenalized, ≥ 2 views, and `tolerance=None`) | Up to 50 updates per half | Pass `iterations=N`, explicit `tolerance`, or nonzero `damping` / `gradient_damping` |
| `sirt` (full data, `subsets=1`) | Projection residual RMS falls below estimated detector noise plus sampling error, with FISTA momentum enabled unless `relaxation` is set above 1 | Up to 50 sweeps | Pass `iterations=N` (plain sweeps; add `SIRTConfig(acceleration=True)` for momentum) or `SIRTConfig(acceleration=False)` for plain automatic SIRT |
| `sirt` (`subsets > 1`), `mlem` | Fixed sweep budget (no momentum) | 50 sweeps | Pass `iterations=N` |
| `spdhg` | Block budget scales with view count | ceil(600 × √B) updates for B blocks | Pass `iterations=N` |

Check `recon.info`, the saved record, or the closing line of `tomojax reconstruct` after an iterative run:

- `termination` names why the solve ended: `"held_out_prediction"` (CGLS) when the held-out views stopped it, `"projection_discrepancy"` (SIRT) or `"noise_score"` (FISTA) when the solver stopped at the estimated error level, `"objective_tolerance"` (FISTA with an explicit `tolerance`), `"converged"`, `"roundoff_limit"`, or `"numerical_breakdown"` (CGLS), or `"iteration_limit"` when the budget ran out. `early_stop` is `False` when the budget was exhausted.
- `effective_iterations` gives the completed updates or sweeps (for automatic CGLS, both halves together; `halves` holds each half's record). SIRT's `measurement_noise_rms` gives the estimated detector noise SD, and `projection_error_rms` gives the total discrepancy threshold in projection units.
- SIRT also reports `pre_update_residual_rms` (measured at the point projected for the last sweep, including momentum when accelerated) and the resolved `acceleration` flag. On independent axial SIRT slabs, `slab_stopping` lists each slab's range, sweep count, and residual, while top-level `effective_iterations` is the largest sweep count across slabs.

SIRT's discrepancy test measures RMS over detector samples. Different spatial frequencies converge at different updates, so reaching this RMS does not imply that every feature has recovered its full contrast.

On real scans, motion, scatter, calibration bias, and correlated detector errors often keep the projection residual above the local noise-and-sampling estimate past 50 updates, so `termination="iteration_limit"` is common for SIRT. Inspect the slices, pass an explicit `iterations=` if structure is still under-resolved, or switch to `fista` when noise needs explicit TV regularization. Note two replay caveats:

- For **CGLS**, automatic stopping averages two separate even/odd half-view solves, whereas passing `iterations=N` runs a single all-view solve and produces a different volume; omit `iterations` to repeat automatic split-half stopping.
- For **SIRT**, passing `config=SIRTConfig(iterations=recon.info["effective_iterations"], acceleration=recon.info["acceleration"])` replays a coupled solve identically; on independent axial slabs, `effective_iterations` is the maximum across slabs, so a single global budget advances slabs that stopped earlier (`slab_stopping` records each slab's count).

### Export

```bash
tomojax export recon.nxs -o recon.tif
tomojax export recon.nxs -o detail.mhd --crop 100:300,:,: --binning 2
```

The first command writes one TIFF stack that you can open in Fiji. The second
takes planes 100 through 299 and averages each two-by-two-by-two block of
voxels before writing the MetaImage. Add `--dry-run` to see the output shape,
files and space required. In Python, use `tj.export("recon.tif", recon)`.
See [Export a reconstruction](export.md) to choose a viewer or export projections.

### Checking trial rotation centers by eye

Alongside `tomojax align --fit center`, sweep candidate detector centers on one slice and compare them on a single gray scale:

```bash
tomojax inspect corrected.nxs --preview-dir sweep --centers -20:20:2
tomojax correct corrected.nxs -o centered.nxs --detector-center U V
```

`sweep/center_sweep.png` shows every candidate side by side (outlining the recorded center when it appears in the swept values, and labeling `not swept` otherwise), and `inspect` prints a table of candidate `U` values alongside the `tomojax correct --detector-center U V` command template carrying the recorded `V`. The CLI sweep always reconstructs with FBP, whereas Python's `tomojax.interactive.center_sweep(scan, "z", scan.grid.nz // 2, (-4, -2, 0, 2, 4))` defaults to `method="auto"` (pass `method="fbp"` to match the CLI) and returns the stack of planes directly without writing intermediate volumes.

### Next steps

- **Volumes larger than GPU or host memory, several GPUs, and checkpoint/resume for cluster jobs:** [large scans and several GPUs](large-scans.md).
- **Export calibrated volumes for ImageJ, Fiji, ITK, VTK, or Amira:** [export a reconstruction](export.md).
- **Laminography and TIFF stacks:** [real parallel and laminography scans](real-laminography.md).
- **Lab cone-beam CT:** [lab cone-beam CT](lab-ct.md).
- **Motion and setup-angle correction:** [align a scan](align-a-scan.md).

## Reopen a saved result

To keep a reconstruction for later work in TomoJAX, save it as a NeXus
file. By default the file holds the volume, its geometry and the processing
record. If you also need the measured projections, include the scan when
you save. The CLI equivalent is `tomojax reconstruct --include-scan`.

```python
import tomojax as tj

scan = tj.load("corrected.nxs")
recon = tj.reconstruct(scan)
tj.save("recon-with-scan.nxs", recon, include_scan=True)

restored = tj.load_reconstruction("recon-with-scan.nxs")
middle = restored.volume[restored.grid.nz // 2]
projections = restored.scan.projections
```

Opening the saved reconstruction maps its volume read-only in z, y, x order.
For the default scan-free output, `restored.scan` is `None` and
`restored.info["source"]` records the input path, projection shape and byte count. For lazy projections, `views_sha256` is `None` so recording the source requires no extra reads.
You can read a plane this way even when the whole volume exceeds available
memory. Run `tomojax inspect recon-with-scan.nxs --json` to see which arrays
are present, their coordinates and how the file was produced.

| What you saved | How to reopen it |
| --- | --- |
| Corrected projections and scan geometry | `tj.load("corrected.nxs")` |
| Reconstructed volume | `tj.load_reconstruction("recon.nxs")` |
| Aligned scan, with the working image when the fit produced one | `tj.load_alignment("aligned.nxs")` |
| Simulated scan and its phantom | `tj.load_simulation("simulation.nxs")` |

A saved scan already contains line integrals. When opening its projections
in another application, skip flat-field correction and the logarithm. For a
file saved by rc6, install TomoJAX 1.0.0rc7 with
`python -m pip install "tomojax[cpu]==1.0.0rc7"` and follow the
[saved-object migration instructions](support-matrix.md#saved-objects).

## Watch a Python operation

Use a watch around loading, correction, reconstruction, or alignment. The
handler runs on the calling thread and must return quickly. The innermost
watch receives the events. Each event is an immutable snapshot. On a
`Started` event, use `name` to identify the stage from the progress schema
(including correction passes, solver setup, compilation, and first computation)
and `label` for display detail.
For example, a `level` task can have the label `resolution 1/2`, and a
`reconstruct` task can have the label `cgls`.

```python
import tomojax as tj
import tomojax.progress as progress

stop = progress.Control()

def report(event):
    if isinstance(event, progress.Advanced):
        print(event.task, event.done, event.total, dict(event.metrics))

with progress.watch(report, control=stop):
    scan = tj.load("scan.nxs")
    result = tj.reconstruct(scan, "cgls")
```

Call `stop.pause()` to hold work in memory at the next work boundary (the end of an iteration, slab, or batch) and `stop.resume()` to continue; unlike `checkpoint=`, pausing does not write state to disk or survive a killed process. The task emits `Paused` and `Resumed` on its owner thread.
The ETA on advances uses active elapsed time and excludes the pause.
A `Placed` event names the devices doing the work, in coordinator order.
Call `stop.cancel()` from the handler or another thread to request cancellation.
The operation raises `progress.Canceled` at the next work boundary and closes
its files and workers. When `checkpoint=` is set, a checkpointed loop saves at
its next boundary before raising `progress.Canceled`, whose `checkpoint`
attribute names the directory. A caller-supplied output array can contain completed
slabs. Cancellation requested on the last completed unit preserves the result.
An exception raised by the handler reaches the caller and ends event delivery; an out-of-memory exception raised by the handler is not taken for a device running out of memory.

Solver updates count full iterations, including a full sweep for subset methods.
Alignment reports each completed Gauss–Newton step with its diagnostics.
A raw scan can report views read while its correction group reports batches
written. A single-dispatch read or solve can finish with no advances.
`progress.to_json(event)` returns the same dictionary that the CLI writes in
JSON mode. Missing metrics and non-finite numbers become JSON null.
See the [command-line guide](../src/tomojax/cli/README.md#follow-or-cancel-a-command)
and the [record schema](protocol/progress.schema.json).
