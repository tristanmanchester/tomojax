# Align a scan

`tj.align` estimates geometry errors and sample motion. Choose which parameters to fit with `fit=`. Start with the simplest model that matches the artifact you see, check the result, and add parameters only while artifacts remain: unnecessary degrees of freedom cost accuracy, while missing ones leave errors the fit cannot represent.

Before aligning, correct projections to line integrals and check declared geometry against the instrument ([real scan guide](real-laminography.md)). If the scan may contain broken frames or diffraction flashes, pass `RejectViews()` during correction so the aligner does not move views to chase bad frames; check `scan.corrections` afterwards, because `RejectViews` can also drop valid views on modulated or hopping beams. Reconstruct once without alignment to keep a baseline for comparison.

## Choose what to fit

| What you see | Likely error | Fit |
| --- | --- | --- |
| Point-like features drawn as identical rings or arcs in every slice | Rotation center offset | `fit="center"` |
| Doubled or smeared edges that vary across features | Drift or sudden slips between views | `fit="translations"` (default) |
| Sharp central slice, with haloes and doubled edges growing towards top and bottom | Rotation axis or detector rolled about the beam | `fit=("translations", "roll")` |
| In laminography, doubling remaining after translations, worst far from the rotation axis | Laminography tilt error | `fit=("translations", "tilt")` |
| Blur remaining after translations and setup angles | Rotation axis wobbling between views | `fit=("translations", "rotations")` |

```python
import tomojax as tj

scan = tj.load("corrected.nxs")

# Choose the fit that matches the artifact:
result = tj.align(scan)                                # translations (default)
# result = tj.align(scan, fit="center")                # rotation center only
# result = tj.align(scan, fit=("translations", "roll"))  # translations + axis roll

tj.save("aligned.nxs", result)
recon = tj.reconstruct(result.scan, "cgls")            # result.scan carries the fitted geometry and poses
```

On the command line:

```bash
tomojax align corrected.nxs -o aligned.nxs --fit translations roll
```

Pass one name or a tuple of distinct names in any order; omitted parameters stay fixed at their input values. Multiple parameters are fitted jointly with the volume for parallel, laminography and cone-beam scans. After a vertical shift of `n` pixels, the outermost `n` top and bottom slices on the default grid are only partly covered by data.

| Name | Fitted parameters | Units and frame |
| --- | --- | --- |
| `center` | Detector-u center (plus detector-v for cone data) | Physical length, matching `Detector.center` |
| `tilt` | Shared axis or laminography tilt correction | Degrees; positive leans the rotation axis towards the beam |
| `roll` | Shared detector roll correction | Degrees, right-handed about the detector normal (positive turns u towards v) |
| `translations` | Per-view translations (2 for parallel/lamino; 3 for cone) | Physical lab-frame lengths: across beam and vertical, plus along beam for cone |
| `rotations` | Per-view wobble of the rotation axis (2 components; nominal view angle is kept as recorded) | Degrees, sample-frame rotations about object x and y |

The figures below illustrate each error before and after fitting on simulated scans (a watch movement in laminography and a spark plug in parallel beam, using the default `motion="independent"`). The lower row shows the difference against a true-geometry reconstruction; panel titles list pose error in detector pixels and runtime. See [How the figures were made](#how-the-figures-were-made).

## The rotation center

A wrong rotation center turns every small bright feature into a ring of the same radius across the entire slice.

![The balance wheel with a 6-pixel center error: each screw is drawn as a ring. After fit="center" the screws are points again, matching the true geometry.](images/alignment-ladder-center.png)

`fit="center"` estimates the horizontal detector center (`Detector.center[0]`) for parallel and laminography scans, and both detector-u and detector-v for cone data (cone data constrain detector-v weakly because a vertical detector shift is nearly equivalent to shifting the volume vertically). Run it first on a new instrument or after detector or stage changes. On the laminography watch scan above, the joint center fit runs in 23 s.

On an unposed, unrolled axial parallel scan, `tj.align(scan, fit="center")` needs no extra options and measures the rotation axis directly from the projections across the full detector width without reconstructing a working volume:

- **Half-turn scans (well-sampled):** over up to 401 views, the fit combines Fourier-slice edge sharpness, half-turn Fourier parity (periodic real part and antiperiodic imaginary part after detector reflection), and the sinusoidal motion of the projected center of mass (downweighting that third term when detector-edge signal, shared air-reference bias, or changing projection mass indicates background error or truncation). Up to 16 opposing view pairs then refine the center to fractions of a native pixel on their common illuminated support, closing an endpoint-exclusive half turn at the measured view spacing. Both stages account for specimens extending beyond the detector, stationary detector column structure, and linear flat-field drift. `result.info["diagnostics"]` records `focus_px`, `binning`, `views`, and `pairs`.
- **Full-turn scans (including offset-detector half-acquisition):** the fit matches attenuation changes across opposing angular pairs across the whole detector width to locate the shared strip, falling back to half-turn focus if no positive-margin correlation peak is found. When opposing-ray correlation succeeds, `result.info["diagnostics"]` records `estimator` (`"opposing-ray correlation"`), `pairs`, `rows`, `overlap_px`, and `agreement`; if it falls back to half-turn focus, `diagnostics` records `focus_px`, `binning`, `views`, and `pairs`. `agreement` measures how well rays half a turn apart match at the fitted center (close to 1 on a parallel scan). Below 0.5 the fit warns that the center does not describe the scan, which happens when a laminography scan is opened as parallel; declare the laminography geometry and its tilt. A detector-derived grid expands to the far detector edge while staying centered on the rotation axis, including after saving and reopening the corrected scan; a grid stated by the file or the caller keeps its extent. See [half-acquisition](beamline-exports.md#half-acquisition-with-an-offset-parallel-detector).

Both direct paths return the updated geometry in `result.scan` and the fitted center in `result.info["calibration"]["center"]`. The `value` uses geometry length units and the `change` uses native pixels. The method is `"direct"`. Read `result.info["diagnostics"]["estimator"]` to distinguish `"sinogram-focus"` from `"opposing-ray correlation"`. Both `result.image` and `result.grid` are `None`.

Use `tj.align(scan, method="direct")` to require a direct measurement. It raises an error if the scan is ineligible. Leave the method out of `tj.align(scan, fit="center")` to allow a joint fit on those scans. For a center-only fit with a working image, grid, region, shape or solver settings, specify `method="joint"`. Fitting several parameters together always uses the joint solver.

In benchmark checks, the direct fit is more accurate overall than joint center fitting (within 1 px on 95/96 real crop-displacement checks versus 63/96 for joint, and 119/120 synthetic checks). Well-sampled axial parallel joint fits initialize from the measured direct center; sparse axial joint center fits initialize from opposing pairs when usable pairs exist, and otherwise start from the input center. For a quick check from opposing view pairs alone (within 2°, requiring finite nonconstant data and suitable angular neighbors for inexact opposite pairs), run `tj.align(scan, method="opposite-views")`, which also leaves `result.image` and `result.grid` as `None`.

![Center-only dispatch and detector-column example. For nine pixels with the axis at column 2, the positive center offset is 4 minus 2, or +2 pixels.](images/center-dispatch.svg)

![A sandstone slice from Diamond I12 reconstructed with the rotation center at the detector middle and at the center fit="center" measures, 139 pixels away, each above an enlarged region away from the axis. At the detector middle every feature is smeared into arcs; at the measured center the pores and grains are sharp.](images/center-fit.png)

Detector row 1080 of the Diamond I12 scan of Vo et al. (Zenodo 3339629; 1801 views over a half turn on 2560 pixels). The file records no rotation center, so loading puts it at the detector middle. `tj.align(scan, fit="center")` measures it 139.0 pixels from there.

```bash
uv run python examples/gallery/center_fit.py full_rows1048-1111.nxs center-fit.png
```

On well-sampled parallel scans with rings, streaks, and flat-field drift, the direct fit recovers the center with median error under 1 px across detector widths from 24 to 2,560 columns ([axial center measurements](measurements.md#axial-rotation-center)). Measurement requires transmitted sample signal across the turn: a dark or empty row band has no axis to locate and can return a large arbitrary offset. Strong artifacts, severely spoiled flats, or smooth, nearly stationary structure can still shift the estimate by several pixels. If reconstructed features still look doubled after `fit="center"`:

1. Confirm the cropped row band holds illuminated sample structure across the turn, and apply `RejectViews()` or `Rings()` if broken frames or heavy rings are present.
2. Sweep nearby centers by eye (below) and set the sharpest value with `--detector-center` or `Detector(..., center=...)`.
3. If doubling grows from the middle towards the top and bottom, fit detector roll with `fit=("translations", "roll")`. If doubling varies across features within one slice, fit per-view drift with `fit="translations"` (which also absorbs a constant center offset on parallel scans).

### Check the center by eye

A center sweep reconstructs one slice at each of several detector centers, so you can pick the sharpest:

```bash
tomojax inspect scan.nxs --preview-dir sweep --centers -20:20:2 --slice z=300
```

![The same slice of the APS 2-BM test scan at three detector centers. At −24 px the grains are smeared; at −15 px their edges are sharp; at −6 px each grain trails a dark tail.](images/center-sweep-aps.png)

`--centers` takes `START:STOP:STEP` or a comma list, in detector pixels from the detector middle (`center_u / du`). To convert an observed zero-based rotation-axis column to this offset, use `center_u / du = (nu - 1) / 2 - axis_column` (so `axis_column = (nu - 1) / 2 - center_u / du`). `sweep/center_sweep.png` shows every candidate on the same gray scale, outlining the file's recorded center when that center is included in the sweep. `inspect` lists each candidate with its center in the pixel size's physical unit, and the command that applies one:

```bash
tomojax correct scan.nxs -o centered.nxs --detector-center U V
```

`--detector-center` sets the first detector's center and moves every other detector of a segmented scan by the same amount. In Python, `tj.interactive.center_sweep(scan, "z", 300, centers)` returns the planes as one array.

## Drift and slips

Sample motion between views doubles or smears features by varying amounts depending on when each view was acquired. `fit="translations"` tracks both gradual drift and sudden slips.

### Independent or smooth motion

`motion=` controls whether neighboring views are coupled:

- `motion="independent"` (default): each view moves freely, tracking smooth drift, sudden slips, and view-to-view stage jitter.
- `motion="smooth"`: translations follow a smooth spline and step between views only when the data justify a slip, and per-view rotations couple to neighbors. The coupling scale is estimated from view-to-view scatter in the scan itself so model error is not absorbed as jitter.

```python
result = tj.align(scan)                   # motion="independent"
result = tj.align(scan, motion="smooth")  # steady stage
```

On the earlier watch simulation (up to 0.8 px jitter per view), `motion="independent"` recovers shifts to 0.07 / 0.05 px RMS across and along the axis, while `motion="smooth"` leaves 0.47 / 0.29 px. On Diamond K11 scan 54013 (a steady stage), slices look the same either way, and `motion="smooth"` reduces the unexplained ruby-sphere track residual from 0.30 / 0.19 px to 0.20 / 0.18 px. Use `motion="smooth"` when you know the stage is steady.

![The balance wheel with drift and five slips between views: the screws are doubled. After fit="translations" the image matches the true geometry.](images/alignment-ladder-drift.png)

Here `fit="translations"` recovers the drift and five slips to 0.012 px in 36 s. In parallel and laminography scans it also absorbs any constant center offset, so you do not need to fit `"center"` first. When `"center"` and `"translations"` are requested together on parallel or laminography scans, the constant lab-`x` translation is constrained to zero mean so the shared gauge is unique (cone-beam scans constrain the two separately).

![A simulated sandstone plug sliced near its base and halfway up, as loaded and after tj.align(scan), each with an enlarged region. As loaded, the grains are doubled and smeared; after the call their edges are sharp.](images/alignment-rock.png)

A 384-voxel simulated sandstone plug drifting by 4.5 voxels over a parallel half turn with a 6-voxel slip a third of the way through, corrected by `tj.align(scan)`:

```bash
uv run python examples/gallery/rock_alignment.py alignment-rock.png
```

![Two slices through Diamond K11 laminography scan 54013 at 2.16 µm, through a ruby sphere's equator and 78 µm lower, as loaded and after tj.align(scan), each with an enlarged region where a large bubble meets the sphere. As loaded, the edges of the sphere and the bubble are doubled; after the call each is one line.](images/alignment-k11-sphere.png)

On Diamond K11 laminography scan 54013 (1441 views), `tj.align(scan)` on a 6.48 µm working grid turns the doubled sphere and bubble boundaries into sharp single edges when reconstructed by FBP at 2.16 µm:

```bash
uv run python examples/gallery/k11_sphere_alignment.py k11-54013.nxs alignment-k11-sphere.png
```

## The setup angles

### Roll

When the rotation axis or detector is rolled about the beam, each detector row sees a different rotation center. The middle row stays sharp while haloes and doubling grow linearly towards the top and bottom of the volume. Per-view translations move every row together and cannot fix roll.

![A vertical section of the spark plug with its rotation axis rolled 0.75° about the beam. The lower row, each section minus the true-geometry section, is blank at the detector's center row and shows doubled edges that grow towards the terminal at the top and the thread and electrodes at the bottom. fit="translations" spreads the error into the middle instead of removing it; after fit=("translations", "roll") the difference is nearly blank throughout.](images/alignment-ladder-roll-vertical.png)

Slices at four heights show how roll blurs small features away from the midplane:

![The spark plug sliced at four heights. 19 mm above the center row the terminal nut has a halo; at the center row the hex is sharp; 11 mm below, a 0.25 mm bubble in the glass seal is blurred away; 22 mm below, the platinum pad on the ground electrode is smeared. fit="translations" does not remove any of these. After fit=("translations", "roll") all four slices match the true geometry.](images/alignment-ladder-roll.png)

`fit=("translations", "roll")` recovers the 0.75° roll as 0.756° in 77 s (versus 50 s for translations alone), matching the true-geometry image to 0.3% relative L2 at every height. On parallel-beam instruments, roll is the first setup angle to check: even a fraction of a degree blurs the top and bottom of a tall sample.

### Tilt

When the rotation axis tilts towards or away from the beam, every point rises and falls once per turn in proportion to its depth along the beam. For a compact sample, per-view translations absorb almost all of this motion, leaving only a smaller residual that grows with distance from the sample's center.

![A vertical section of the spark plug, mounted 9 mm off the rotation axis, with the axis tilted 3° towards the beam. With the error, horizontal edges are smeared vertically, most at the threads and the ground electrode far from the axis. After fit="translations" only faint smearing remains.](images/alignment-ladder-tilt.png)

Mounted 9 mm off-axis with a large 3° tilt, the vertical section error drops from 49% to 10% under `fit="translations"` alone (even though pose error stays around 5 px because translations cannot express a tilt). In parallel-beam tomography, tilt is only weakly separated from translations, so rely on `fit="translations"` rather than adding `"tilt"`.

In laminography, tilt strongly affects projections and separates cleanly from translations: `fit=("translations", "tilt")` recovers a 2° laminography tilt error on the watch scan to 0.017 px in 84 s (versus 28 s for translations alone). Small laminography tilt errors below ~0.5° leave little visible artifact; doubling becomes clear around 2°.

Both `"tilt"` and `"roll"` are solved jointly with the image and per-view poses in one optimization rather than an outer grid search.

## Sample rotation

When the rotation axis wobbles between views, translations remove most blur but leave a fine residual. Adding `"rotations"` fits the two wobble angles per view while keeping each view's recorded rotation angle about the axis (stage encoders are typically accurate, though if recorded angles do contain errors, `tj.align` does not fit them: 0.07° RMS angle error moves features on the watch phantom by 0.13 px RMS).

![The balance wheel with random rotations of 0.37° RMS between views: the screws are smeared. fit="translations" removes most of the blur and leaves a faint ring at the screws; fit=("translations", "rotations") matches the true geometry.](images/alignment-ladder-rotations.png)

Add `"rotations"` only when a residual remains after translations and setup angles. When no wobble is present, extra rotational degrees of freedom degrade accuracy (on the 96 × 96 drift test, 0.080 px versus 0.022 px with translations alone), and on periodic structures such as a TEM grid they can lock onto a false orientation. Their size prior is in radians, independent of voxel size or binning.

## Try alignment on a synthetic scan

```bash
tomojax simulate -o moving.nxs --size 32 --n-views 64 --translation-sigma 0.5
tomojax align moving.nxs -o aligned.nxs
```

`--translation-sigma 0.5` shifts the object independently along the horizontal
and vertical detector axes in each view, with a Gaussian standard deviation
of half a voxel pitch along each axis. The saved scan declares the nominal
geometry. In Python, read the true shifts with
`tj.load_simulation("moving.nxs").true_poses`.

## Check the result

The CLI prints shared corrections (such as `center` in native pixels or angles in degrees), the RMS and maximum absolute per-view corrections, and the reason each joint-fit stage stopped.

1. **Compare reconstructions** against the unaligned baseline and simpler `fit=` choices; keep an extra parameter only when it removes a visible artifact.
2. **Inspect fitted globals and poses.** `result.scan` carries the complete updated geometry and per-view poses for reconstruction and saving—prefer reusing `result.scan.geometry` directly when passing an arbitrary fitted cone axis to another script. `result.info["calibration"]` holds `{"value": ..., "change": ...}` for each fitted global (`change` is in detector pixels for `center` and degrees for angles; on segmented cone scans, identical per-segment values collapse to a single value and differing values are listed in segment order). For standard setups, `"value"` maps to constructors as follows:

   | Parameter | Parallel or laminography | Cone beam |
   | --- | --- | --- |
   | `center` | `Detector(..., center=(center, v))` | `Detector(..., center=center)` |
   | `roll` | `ParallelGeometry(..., detector_roll=roll)` / `LaminographyGeometry(..., detector_roll=roll)` | `ConeBeam(..., detector_roll=roll)` |
   | `tilt` | `LaminographyGeometry(..., tilt=tilt)` | `ConeGeometry(..., axis_unit=(0, math.sin(math.radians(tilt)), math.cos(math.radians(tilt))))` (when `axis_unit` lies in the `y–z` plane; use `result.scan.geometry` to preserve any `x` component or encoder phase) |

   Per-view poses in `result.poses` have columns `(alpha, beta, phi, x, z, y)` in degrees and physical lengths.
3. **Check physical plausibility.** Multi-degree tilt shifts or per-view rotations larger than a fraction of a degree indicate model mismatch rather than real stage motion. A global rigid motion of the object cannot be observed from projections (and cone-beam 6-DOF poses also carry a common scale gauge), so remove one common rigid transform (and scale for cone fits) before comparing pose tables.
4. **Read `result.info["report"]` and `result.info["disturbed_views"]` (joint fits) or `result.info["diagnostics"]` (direct center fits).** For joint fits, `report` summarizes each level's termination (`pose_steps_below_tolerance` or `step_budget_reached`), smooth and view-to-view correction magnitudes, offset ranges, `advisories` (for example, weakly determined rotations on an axial parallel scan), and flagged views that also trigger warnings:
   - `isolated_views`: single-view jumps away from both neighbors (not permanent slips).
   - `unusual_views`: views with residuals at least 3× their neighbors', such as broken frames or diffraction flashes. Inspect those frames and drop them or rerun with `RejectViews()`.

   Joint fits also return `result.info["disturbed_views"]` to flag views where an object crosses the field of view (see [Inspect an object crossing the field of view](#inspect-an-object-crossing-the-field-of-view)); `tomojax align` and MCP `align` print its message when views are flagged or the check cannot run. For dense-scan subsampling (`image_view_count` and `measured_poses`), see [Working grid and per-view background](#working-grid-and-per-view-background).

   For direct axial center fits (`info["method"] == "direct"`), `info["diagnostics"]` records the half-turn focus or full-turn correlation measurements described above; for `method="opposite-views"`, it holds the per-pair offsets, scatter, row slope, and consistency p-value (conditional on local peak matching; common sample motion aliases the physical center). MCP `align` results return `calibration` and `diagnostics` for direct fits.
5. **Check held-out views** to test smooth motion recovery. For a leak-free test on raw acquisitions, select the training and test views on the raw `Frames` before flat-field correction (default `flat_weights="views"` samples views within each bracketing interval, and creating a `Split` on an already-corrected scan does not remove that coupling) or run the partition-aware evaluation workflow (`run.evaluate` / MCP `evaluate`; see [held-out evaluation](held-out-evaluation.md)). On an already-corrected scan with fixed flats, hold out every sixth view, fit with `motion="smooth"`, interpolate the fitted poses to the held-out views, and compare projection error against nominal poses after removing each view's offset and vertical ramp (this nuisance-adjusted RMS is a quick diagnostic and differs from `Split.score`, which evaluates predictions directly without fitting an offset or ramp):

   ```python
   import numpy as np

   index = np.arange(len(scan.angles))
   train, test = index % 6 != 5, index % 6 == 5
   fitted = tj.align(scan.selected(train), motion="smooth").poses
   poses = np.stack([np.interp(index, index[train], fitted[:, j]) for j in range(6)], 1)

   def held_out_error(table):
       candidate = scan.with_poses(table)
       volume = tj.reconstruct(candidate.selected(train), "fbp").volume
       error = np.asarray(tj.project(candidate.selected(test).geometry, volume))
       error = error - scan.projections[test]
       rows = np.linspace(-1, 1, error.shape[1]).repeat(error.shape[2])
       basis = np.stack([np.ones_like(rows), rows], 1)
       flat = error.reshape(len(error), -1).T
       flat = flat - basis @ np.linalg.lstsq(basis, flat, rcond=None)[0]
       return float(np.sqrt(np.mean(flat**2)))

   print(held_out_error(np.zeros((len(index), 6))), held_out_error(poses))
   ```

### Inspect an object crossing the field of view

A sample-holder strut, compression-rig post, or other material outside the reconstruction grid can sweep across the detector over part of a rotation. On densely sampled scans, the default joint fit downweights column-wide changes shared across distant detector rows so a crossing rig stays out of the pose fit. On sparser scans, or when an obstruction still affects poses or streaks the reconstruction, `result.info["disturbed_views"]` flags the affected views and `AlignConfig(exclude_views=...)` excludes them.

![A simulated projection showing a vertical strut crossing the top and bottom quarters of the detector, the per-view disturbed_views score spiking above 0.5 over 150° to 177°, the horizontal pose error spiking when all views are aligned and staying flat with exclude_views, and central CGLS slices from all aligned views versus exclude_views reconstructed on fit_views.](images/alignment-crossing.png)

A 128 × 128 × 48 synthetic specimen drifting over a 120-view 360° parallel-beam scan while a vertical strut crosses the detector over views 50 through 59 (150° to 177°). `disturbed_views` flags those ten views; passing them to `AlignConfig(exclude_views=...)` drops horizontal pose RMS on the crossing views from 1.94 px to 0.11 px (and from 0.57 px to 0.04 px across all views) and removes the streak and pose smear in the central CGLS slice:

```bash
JAX_PLATFORMS=cpu uv run --with matplotlib python examples/gallery/crossing_views.py \
  docs/images/alignment-crossing.png
```

Every joint fit screens its coarsest binned measurements for unexpected column-wide attenuation shared by the top and bottom quarters of the detector and returns `result.info["disturbed_views"]`:

- `score`: one number per input view. A value above `0.5` means the signal shared by the top and bottom bands exceeds both their disagreement and the estimated pixel noise. `None` means there were too few paired measurements or you excluded that view.
- `ranges`: zero-based half-open `[start, stop]` index intervals of consecutive flagged views (for example, `[50, 60]` means views 50 through 59 inclusive).
- `angles`: `[first, last]` exposure angles in degrees for each flagged range.
- `message`: a one-line review summary. Whenever any view is flagged, `tj.align` logs it as a warning, `tomojax align` prints it, and worker and MCP `align` include it in the result summary.

All views stay in the fit by default. To screen a corrected scan before solving for a volume or poses, call `disturbed_views` from `tomojax.alignment.api`. It reads the native detector once at the joint solver's coarsest binning (pass `resolution=` if you plan to change `AlignConfig.resolution` from 320):

```python
from tomojax.alignment import AlignConfig
from tomojax.alignment.api import disturbed_views

report = disturbed_views(scan.projections, scan.geometry, view_positions=scan.view_positions)
print(report["message"], report["ranges"])
```

Inspect the flagged projections before excluding them. A strut sweeping across the field, an electronic column offset, a partly obscured detector, and motion of a vertically uniform specimen can all raise `score` above `0.5`, while a short obstruction confined to one detector band can go unflagged. Once you confirm that an obstruction crosses the specimen, pass its half-open index ranges to `AlignConfig(exclude_views=...)`:

```python
# Exclude confirmed views, e.g. ((50, 60),) for views 50 through 59 inclusive,
# or tuple(map(tuple, report["ranges"])) after inspecting every flagged interval.
excluded = tuple(map(tuple, report["ranges"]))
result = tj.align(scan, config=AlignConfig(exclude_views=excluded))
```

Only the retained views enter the image and geometry solve (you must keep at least two views total and at least one view in every trajectory). Excluded views keep their input poses and receive a pose increment interpolated in acquisition time within their own trajectory, or the nearest retained increment at an unbracketed end. A slip inside an excluded gap cannot be recovered from the remaining views.

`result.scan` keeps every projection so you choose how to reconstruct:

- Reconstruct `result.scan` to keep every measured ray with those interpolated poses.
- Reconstruct `result.scan.selected(result.info["fit_views"])` to omit the obstructed projections from the reconstruction as well (a wide contiguous angular gap adds directional streaks, so compare both slices on the same grid and gray scale).

Whenever at least one view is excluded, `result.info["fit_views"]` lists the retained input indices. `result.info["report"]["isolated_views"]` and `unusual_views` still report original input indices, whereas per-fit tables such as `result.info["offsets"]` index the retained views. For abrupt drops in mean flux (such as a shutter closing), use `RejectViews()` during correction instead; it drops those exposures before alignment.

On the CLI, put `exclude_views = [[50, 60]]` in a TOML file (say `fit.toml`) and run `tomojax align scan.nxs -o aligned.nxs --config fit.toml`. In the worker pass `config={"type": "AlignConfig", "exclude_views": [[50, 60]]}`; in MCP `align` the `"type"` key is optional (`config={"exclude_views": [[50, 60]]}`). All three surfaces report the crossing angles and review message.

### Detector column errors and partial coverage

Two optional `AlignConfig` settings handle residual column artifacts and partial detector coverage during a joint fit. Both default to off and leave the measured projections in `result.scan.projections` untouched; because they act on the alignment objective, they change the fitted geometry and poses that a later `tj.reconstruct(result.scan)` uses:

- **`detector_columns` (`"none"`, `"fixed"`, `"transient"`, or `"both"`):** set `"fixed"` when stationary detector stripes were not removed before alignment, `"transient"` when time-varying column shadows or column drift bias poses, or `"both"` for both. Fixed stripes are estimated from repeated curvature across rows and views, anchored by faint rays. Transient column signals are estimated from faint rays after removing measured row contrasts, using the covariance between the top and bottom quarters of the detector to set both the working correction and the column-residual uncertainty carried into the image and pose fit. Row differences within each column and the mean of each view keep their measured precision. A specimen that fills every detector row produces the same column signal as a detector offset; separating them requires an independent flat field or motion of the specimen across that column.
- **`image_tv_weight="coverage"` (default `0.0`):** use this when the specimen extends past or shifts across detector edges, where jumps in how many views see adjacent voxels can create artificial steps in the working volume and pull pose estimates. `"coverage"` scales local total variation on the working volume by faint-ray noise and the RMS change in each voxel's in-detector footprint between neighboring voxels, smoothing across coverage transitions without over-regularizing well-observed interiors. Passing a positive number instead sets uniform TV regularization over the working volume.

```python
from tomojax.alignment import AlignConfig

config = AlignConfig(detector_columns="both", image_tv_weight="coverage")
result = tj.align(scan, config=config)
```

Both settings work in CLI `--config` TOML files (`detector_columns = "both"`, `image_tv_weight = "coverage"`), worker `run.align`, and MCP `align`.

### Working grid and per-view background

On a full-turn laminography scan, the default joint fit measures the depth range of the specimen from texture seen at different angles, and from the depths at which views half a turn apart line up. The second finds smooth material whose edges lie far from the textured layer, such as the walls of a large bubble. When the material reaches deeper than the textured layer, the working grid keeps the textured layer's number of depth samples and spaces them further apart, so the fit costs about the same. On Diamond K11 scan 54013, a ruby sphere beside a bubble, this finds the bubble's walls about 150 detector pixels either side of the sphere's layer; a free tilt (`fit=(..., "tilt")`) then lands at −35.17° for an instrument value of −35.2°, where a grid limited to the texture gave −37.2°. The fit traces the detector footprint through the depth range to choose the working grid. This matters for wide mesh and plate samples, where the edge rays can cross the specimen outside the reconstruction box. The survey uses up to 96 views. The returned scan keeps its reconstruction grid.

Two families of long, straight features at different depths can produce exactly the same projections as a different depth separation combined with periodic detector movement. When those features give no independent depth reference, the fit apportions the ambiguous shift between the detector axes according to the motion it measures at other angular frequencies. `result.info["depth_reference"]` gives the number of unresolved directions and an estimated motion uncertainty in native detector pixels for each. Those uncertainties depend on the chosen motion reference.

By default, a joint fit targets a working grid of at most 16 million voxels and a working detector of at most 320 pixels along its longest side (a thin detector or an explicit fine `grid=` can exceed 320 pixels, and passing `grid=` bypasses the voxel cap and adjusts binning to match). Detector binning stays no coarser than one voxel at the object. The working volume extends slightly above and below the grid to hold shifted material, then crops back and rescales on return. Inside the objective, observations and forward predictions are filtered with `[1, 2, 1] / 4` along detector rows and columns to suppress Nyquist mismatch; `result.image` is the cropped working-grid volume itself and can retain finest-scale texture outside that filtered band. Reconstruct `result.scan` to get a full-resolution volume. Direct parallel `fit="center"` and `method="opposite-views"` leave `result.image` and `result.grid` as `None`.

On densely sampled scans, the joint fit builds the working image from an evenly spaced subset of views along each connected arc, chosen so motion between consecutive sampled views stays within about one working detector pixel (keeping arc endpoints and unresolved gaps). It measures short-range shifts directly between neighboring views, accounts for attenuation outside the working grid on truncated scans, and suppresses column-wide changes shared across distant detector rows (such as a rig crossing the beam). It then updates every individual view's pose against the fitted working image across the available GPUs, profiling each view's offset and vertical ramp under Tukey's biweight loss (zero weight beyond `4.685 × delta`, budgeted by `iterations`, independent of `refine_iterations`). Raising `resolution=` increases both detector detail and the number of views entering the image fit. Read `result.info["image_view_count"]` for how many views entered the image fit and `result.info["measured_poses"]` for the final per-view pose pass (`None` when every view enters the image fit directly).

The fit prepares all working resolutions and collects its noise samples in one pass. After a row-fitted correction such as `Rings()`, it reads each corrected detector row once in detector order. On other raw scans loaded with `tj.load` or `Frames.corrected(...)`, it reads batches of views (overlapping the next read with correction), bins each corrected batch on its device, and transfers only the smaller working levels and the native samples used to estimate noise and scale. The fit sums finite blocks in `float64`. Where detector pixels are missing, it averages the observed samples and stores their fraction as the weight. It releases ordinary memory-mapped input pages as each batch finishes. A scan supplied as a resident NumPy array stays in RAM. Both remain available through `result.scan`.

When projections are held in a temporary file (for example via `scan.held()`), allow four bytes of disk space per native detector pixel in every view. For an 8,000-view scan of 2,160 × 2,560 pixels that is 164.8 GiB. Temporary files use the same directory as reconstruction. If the scheduler sets `TMPDIR` to node-local disk with enough free space, leave it in place. To choose a different disk, set `TMPDIR` before starting Python. The file occupies that space for as long as the held scan, the alignment result, or another reference retains those projections.

TomoJAX uses the host or job memory limit when choosing between RAM and disk. On a real 8,000-view scan, a Studio joint fit finishes in under 7 minutes. [Large scans](large-scans.md) · [Alignment measurements](measurements.md#alignment)

Small working levels use one GPU. Before placing the resident stacks on the GPU, the solver compiles its projection linearization, small pose solves, image curvature, and refinement anchor while free device memory is available, and accounts for their execution workspaces in stack placement. On CUDA parallel and laminography scans, each pass reuses one transposed working volume across all view batches. On larger levels the image solver projects batches of views across the visible GPUs and accumulates their backprojections in acquisition order. For cubic interpolation on CUDA, each GPU backprojects its own slab of voxels. When a second GPU has room for the level's binned data, it can accumulate the shared offset and ramp during linearization, evaluate a line-search trial, and measure residual consistency during final refinement. On densely sampled scans, the final per-view pose pass also distributes views across the visible GPUs. `result.info["placement"]["devices"]` lists the devices that worked on the fit.

Inside every joint step, the solver profiles out each view's offset and vertical row ramp relative to the scan-wide mean level so flux fluctuations or phase offsets do not mimic vertical motion (the data themselves are untouched; `info["offsets"]` records the fitted pairs). The shared mean level stays in the residual because removing it lets the solver invent a constant-projection disc.

## Settings

For a center-only fit, specify `method="joint"` or `--method joint` when using these settings, a grid, a shape or a region. Pass the six common settings as keywords to `tj.align` (`motion`, `iterations`, `image_iterations`, `tolerance`, `interpolation`, `resolution`) and any remaining settings via `config=AlignConfig(...)` from `tomojax.alignment`. Keywords override matching fields in `config`, and `result.info["config"]` records all resolved values. Save a fit with `tj.save("aligned.nxs", result)` and read it back with `tj.load_alignment("aligned.nxs")`. On the CLI, pass `--motion`, `--iterations`, `--image-iterations`, `--tolerance`, `--interpolation`, and `--resolution`, or a `--config` TOML file (`tomojax align --config-keys` lists every key, and `--dry-run` prints the planned config, leaving default `interpolation` as `null` until fit-time resolution).

```python
from tomojax.alignment import AlignConfig

config = AlignConfig(levels=(1,), refine_iterations=0)
result = tj.align(scan, fit="translations", iterations=12, config=config)
```

| Setting | Default | What it controls | When to change it |
| --- | --- | --- | --- |
| `motion` | `"independent"` | Free per-view motion (`"independent"`) or smooth drift with slips (`"smooth"`) | Set `"smooth"` for a steady stage |
| `iterations` | 8 | Gauss-Newton iterations at the working resolution | Raise if `info["levels"][-1]["status"] == "step_budget_reached"` |
| `coarse_iterations` | 12 | Gauss-Newton iterations at coarser pyramid levels | Same trade-off at coarse levels |
| `levels` | `(2, 1)` | Detector binning factors from coarsest to finest | `(1,)` for small motion; `(4, 2, 1)` for large shifts |
| `image_iterations` | 16 | CG image-solve iterations per Gauss-Newton step | Lower for faster translation fits; keep 16+ for angle fits |
| `image_tolerance` | 0.03 | Early-stop tolerance for each image solve | Lower for tighter solves |
| `tolerance` | 0.01 working pixels | Stop a level when two successive pose updates move less than this | `0` runs the full budget; higher stops sooner |
| `min_iterations` | 4 | Minimum iterations before `tolerance` can stop a level | Raise alongside `tolerance` to prevent early stopping |
| `resolution` | 320 pixels | Longest side of the working detector | Raise for small motion on large detectors; lower for speed |
| `max_voxels` | 16 000 000 | Working grid voxel cap | Trade VRAM against resolution |
| `interpolation` | cubic for parallel angle fits, else linear | Projector interpolation kernel during alignment | `"cubic"` for sharp objects and highest accuracy (~3× slower on parallel scans) |
| `refine_iterations` | 5 | Fixed-image pose refinement on image-solve views | `0` to skip image-view refinement (dense-scan `measured_poses` still uses `iterations`) |
| `initial_image_iterations` | 5 | FISTA iterations for the initial volume | Raise on difficult scans |
| `slip_scale` | 0.02 native pixels | Under `motion="smooth"`, step scale of maximum neighbor pull; larger jumps pass as slips | Rarely |
| `knot_spacing` | 10 views | Under `motion="smooth"`, spline stiffness for drift | Match faster or slower drift |
| `rotation_sigma` | 0.5 degrees | Prior scale on per-view rotations | Match known stage wobble |
| `loss_width` | 2.5 noise deviations | Robust loss transition from quadratic core to logarithmic tail (and Tukey biweight cutoff `4.685 × delta` in `measured_poses`) | Lower for heavy outliers (zingers, diffraction) |
| `loss_contrast_floor` | 0.5 of contrast | Minimum loss width on low-noise scans | Tune alongside `loss_width` |
| `exclude_views` | `()` | Input index intervals omitted from the fit | Exclude confirmed obstructions using half-open ranges |
| `detector_columns` | `"none"` | Fixed offsets, transient column structure, or both | Choose `"fixed"`, `"transient"`, or `"both"` when column errors affect pose recovery |
| `image_tv_weight`, `image_tv_huber` | 0, 1.0 | Total variation on the working image | `"coverage"` scales by faint-ray noise and local detector coverage; a positive number sets uniform strength |
| `margin` | 1/16 of height | Vertical padding above and below the grid during fitting | Raise if large vertical shifts bring outside material into view |
| `refine_smoothing`, `refine_neighbors` | 8 native pixels, 5 views | Edge filter width and neighborhood for refinement | Rarely |

`region=` restricts the fitting region just as in `tj.reconstruct` (`"auto"`, `"bbox"`, `"cube"`, `"cyl"`, or a `RegionEstimate`). Each level's resolved budgets, step count, and status are recorded in `info["levels"][i]`.

`checkpoint="align.ckpt"` (`--checkpoint DIR` on the CLI, or `checkpoint` on the worker and MCP `align` operations) saves each finished resolution level, the volume and poses within a level at Gauss-Newton step boundaries, and the poses during refinement. Canceling a checkpointed fit (Ctrl-C, `Control.cancel()`, worker `control`, or `SIGTERM`) saves before stopping, and running the same call again with that directory resumes and returns what an uninterrupted fit returns (cone-beam pose derivatives accumulate with floating-point atomics, so two cone fits can still differ in the last bits). Direct axial center fits (`fit="center"` on unposed, unrolled axial parallel half turns or full turns, and `method="opposite-views"`) have no iterative loop to checkpoint. See [Resume a run after a kill](large-scans.md#resume-a-run-after-a-kill) for save frequency, `SIGTERM` handling, and a Slurm script.

## How the figures were made

Both phantoms are closed meshes simulated with gVXR at 120 keV and 10⁴ photons per pixel, reconstructed with FBP on a 384³ grid from 720 views of 384 × 384 pixels (0.135 mm pitch). The watch uses 35° laminography; the spark plug (steel, nickel, copper, alumina, conductive glass, talc, carbon, iridium, platinum) uses parallel beam. Center errors are injected into declared geometry; drift, slips, rotations, roll, and tilt are rendered into the projections. Landmark RMS errors (in 0.135 mm pixels) compare projected landmarks against true detector coordinates after removing one global rigid motion; image differences compare against a true-geometry FBP reconstruction. Timings are on an RTX 4070 Laptop GPU. Reproducing the figures from scratch requires the Blender executable and gVXR Python environment documented in [bench/README.md](../bench/README.md):

```bash
uv run --no-project --with numpy --with scipy --with scikit-image \
    python bench/phantoms/spark_plug.py PLUG_MESHES
uv run python examples/gallery/alignment_ladder.py PLUG_MESHES docs/images
```

The center sweep uses tomocupy's test scan from APS 2-BM (720 views over a half turn on 22 rows of 1536 pixels), which records no rotation center:

```bash
uv run --with matplotlib python examples/gallery/center_sweep.py test_data.h5 \
    docs/images/center-sweep-aps.png
```

See [bench/README.md](../bench/README.md#alignment-fit-settings) for analytic verification of each `fit=` setting.
