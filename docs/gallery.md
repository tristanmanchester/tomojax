# Gallery

The scripts in [examples/gallery](../examples/gallery) reproduce these figures. The synthetic chip, sandstone, battery, and lattice reconstructions below used TomoJAX 1.0.0rc20 on one RTX PRO 6000 Blackwell GPU at Diamond. The other figures used an RTX 4070 Laptop GPU (8 GB).

Synthetic phantoms come from [bench/phantoms](../bench/phantoms): the parallel half-acquisition figure computes analytic line integrals, the chip package is rendered from STL meshes with gVXR, and the sandstone, battery, and lattice phantoms are voxelized on a 1.5× finer grid than the reconstruction grid and projected with `tj.project`. For these three voxelized phantoms, the reference value in each reconstruction voxel is the volume-weighted average of the fine voxels it overlaps. Reconstruction errors are relative L2 over each script's mask.

Install Matplotlib and CUDA dependencies with `uv sync --locked --extra cuda12 --group examples --no-dev` (or `--extra cpu` for CPU-only scripts). Real-scan scripts take local acquisition files (Diamond K11, Zeiss Xradia, and Diamond I12) that are not bundled in the repository.

## Ruby sphere in a real laminography scan

![Three orthogonal planes through a ruby sphere at 2.16 µm. In the in-plane slice the sphere is round; in the two vertical planes it is lens-shaped, pointed at the top and bottom.](../images/gallery/k11-ruby-sphere.png)

A ruby sphere in Diamond K11 laminography scan 54013, aligned with `tj.align(scan)` and reconstructed by FBP at the detector's 2.16 µm pitch across three orthogonal planes (shared gray scale, 200 µm scale bars). The sphere appears lens-shaped vertically because laminography leaves a cone of frequencies around the rotation axis unmeasured.

```bash
uv run python examples/gallery/k11_ruby_sphere.py k11-54013.nxs k11-ruby-sphere.png
```

## Aligning a real laminography scan

![Two slices through a ruby sphere and a bubble beside it, as loaded and after tj.align(scan), each with an enlarged region where they meet.](images/alignment-k11-sphere.png)

Diamond K11 scan 54013 aligned with `tj.align(scan)` on a 6.48 µm working grid and reconstructed by FBP at 2.16 µm, shown through the sphere's equator and 78 µm lower. Alignment sharpens the doubled sphere and bubble edges into single crisp boundaries.

```bash
uv run python examples/gallery/k11_sphere_alignment.py k11-54013.nxs alignment-k11-sphere.png
```

## Glass spheres between PEKK plates

![An in-plane slice through a layer of glass spheres, beside two vertical sections through the PEKK plates in which each sphere is lens-shaped.](../images/gallery/k11-glass-layer.png)

Glass spheres between PEKK plates in Diamond K11 laminography scan 54286, aligned with `tj.align(scan)` and reconstructed by FBP at 2.16 µm (shared gray scale, 200 µm scale bars), showing the same vertical missing-cone elongation as the ruby sphere.

```bash
uv run python examples/gallery/k11_glass_layer.py k11-54286.nxs k11-glass-layer.png
```

![FBP and FISTA-TV on the same K11 glass layer, shown in-plane and in vertical section. The haze around the layer is weaker under TV regularization.](images/k11-fbp-fista.png)

On a 6.48 µm grid, FBP and 100-iteration nonnegative FISTA-TV use separate display ranges. [Scan and reconstruction settings](real-laminography.md#reconstruct-with-the-recorded-geometry)

## A snail shell from a lab cone-beam scan

![A snail shell drawn from outside and cut open along its axis, beside a slice through the axis showing every whorl and a slice across the spire showing the wall as a spiral.](../images/gallery/zeiss-shell.png)

A 12 mm snail shell scanned on a Zeiss Xradia (1601 views of 1024 × 1024 pixels over a full turn), loaded from its `.txrm` file with the recorded center and per-view shifts and reconstructed by FDK on 512³ voxels of 30 µm, without alignment. The cut-open view and the slice through the axis show each earlier whorl inside the last.

```bash
uv run python examples/gallery/zeiss_shell.py S_1_tomo-A.txrm zeiss-shell.png
```

## Laminography alignment of a chip package

![Solder-ball and die slices of the phantom, a nominal-geometry reconstruction and an aligned one, above recovered and true per-view shifts.](../images/gallery/chip-laminography.png)

In this 25 keV, 30° laminography scan, gVXR simulates phase contrast, detector blur, Poisson noise, and flat fields. The detector is offset 3.20 px from the rotation axis. The sample wobbles once per turn along detector x, with added jitter and rotations of about 0.1°. `tj.align` took 86 s and found a center of 3.18 px. After matching the reconstructed object's origin to the phantom with one shared 3D translation, the RMS shift errors were 0.04 px in detector x and 0.06 px in detector z. The scatter plots show the full simulated shifts, including the wobble.

The aligned FISTA-TV reconstruction resolves the three solder-ball voids. Display intensity is clipped at 1.2 mm⁻¹, saturating copper and gold (16 and 85 mm⁻¹). Because laminography does not measure slowly varying components along the sample normal, surrounding copper layers bleed into the die slice even with exact poses. Reproducing the gVXR build requires Blender and the gVXR environment with `xraylib` described in [bench/README.md](../bench/README.md#multi-material-chip-package-phantom).

```bash
uv run python bench/phantoms/chip_package.py build DATA   # gVXR environment, ~20 minutes
uv run python examples/gallery/chip_laminography.py DATA chip-laminography.png
```

## Ring removal on a real synchrotron scan

![Diamond I12 slice reconstructed without and with ring correction beside the authors' reconstruction, with close-ups of the rotation axis.](../images/gallery/diamond-rings.png)

Diamond I12 scan of Vo et al. (Zenodo 3339629, 1801 views on a 2560-pixel detector) from raw counts. `tj.align(scan, fit="center")` measures the rotation axis and `Rings()` corrects the detector: the tight rings round the axis disappear, the large half ring left by one detector column remains but fainter, and correlation with the authors' Savu slice inside the sample rises from 0.861 to 0.865.

```bash
uv run python examples/gallery/diamond_rings.py full_rows1048-1111.nxs Before_correction/rec_01050.tif diamond-rings.png
```

## Few-view micro-CT of sandstone

![Sandstone slice and close-up: phantom, FBP, CGLS and FISTA-TV from 90 views.](../images/gallery/rock-few-views.png)

A 1 mm sandstone plug (quartz and feldspar grains, clay seams, pyrite, cracks) in 90-view, 180° parallel beam at 30 keV. FBP (error 0.277) and 20 CGLS iterations (0.197) stay noisy. FISTA-TV (`tv_weight=1e-4`, error 0.127) suppresses noise and smooths some of the fine cracks visible in the phantom.

```bash
uv run python examples/gallery/rock_few_views.py rock-few-views.png
```

## Parallel half-acquisition

![Parallel-beam diagrams and coverage maps for a centered half turn and an offset full turn, above the porous phantom and its two reconstructions.](../images/gallery/parallel-offset-detector.png)

A 256-column detector with 32 overlapping columns covers a 480-pixel diameter. The centered reference uses 512 columns and 480 views over a half turn, while the offset scan uses 960 views over a full turn. Both Fourier inversions use analytic line integrals and the same display range. See [half-acquisition with an offset parallel detector](beamline-exports.md#half-acquisition-with-an-offset-parallel-detector) for the full workflow.

```bash
uv run python examples/gallery/parallel_offset_detector.py parallel-offset-detector.png
```

## A cell wider than the detector

![Two drawings of the scan from above, with the full detector and with one 60% as wide and offset, each beside the cell colored by the share of the turn in which the detector sees each point; below, cross-sections and vertical slices of the phantom and of both reconstructions.](../images/gallery/battery-offset-detector.png)

A scaled 18650 lithium-ion cell, 8.5 mm across, in lab cone beam at 8× magnification. A detector 60% as wide, shifted to reach 1.16 mm past the rotation axis, still sees every point of the cell for more than half the turn, and FDK weights the rays near the axis that it measures twice. Evaluated over a cylinder spanning all `z` slices, the offset detector reconstructs at 0.181 relative L2 error, against 0.172 with the full detector.

```bash
uv run python examples/gallery/battery_offset_detector.py battery-offset-detector.png
```

## Wide-cone artifacts on a lattice part

![Vertical and top-skin slices of a titanium lattice part: phantom, FDK and CGLS.](../images/gallery/lattice-cone.png)

An additively manufactured Ti-6Al-4V octet lattice containing pores, a lack-of-fusion flaw, and a tungsten inclusion, scanned with the source 36 mm from the rotation axis. FDK darkens the top skin and smears the horizontal plates. After 30 CGLS iterations starting from FDK, the skin is more uniform and the relative L2 error falls from 0.245 to 0.183. Both scores use a cylinder of radius 5.2 mm and height 10.4 mm centered on the part's build axis.

```bash
uv run python examples/gallery/lattice_cone.py lattice-cone.png
```
