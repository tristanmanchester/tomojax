# Gallery

The scripts in [examples/gallery](../examples/gallery) reproduce these figures. The synthetic sandstone, battery, and lattice reconstructions below used TomoJAX 1.0.0rc20 on one RTX PRO 6000 Blackwell GPU at Diamond. The other figures used an RTX 4070 Laptop GPU (8 GB).

The [built-in benchmark phantoms](../bench/phantoms) use several simulation methods. The parallel half-acquisition figure uses analytic line integrals. The chip simulator integrates X-ray paths through closed meshes and checks two views against gVXR. The sandstone, battery, and lattice phantoms are voxelized on a grid 1.5× finer than the reconstruction grid and projected with `tj.project`. Their reference voxels are volume-weighted averages of the fine voxels they overlap. Reconstruction errors are relative L2 over each script's mask.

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

![The TXJ100 package with its cap removed and its layers separated, showing the gold wire bonds, silicon die, copper routing and solder balls.](../images/gallery/chip-package.webp)

The [TXJ100 phantom](../bench/phantoms/bga100/README.md) models a 5 mm package with 100 gold bond wires and 100 solder balls. The Blender views above and the simulated X-rays use the same meshes. The 54 keV scan has 960 views, a 35° tilt and 6.25 µm detector pixels.

![Three FBP crops of solder balls and wire bonds at nominal geometry, after fitting the center and after correcting motion. Two plots compare fitted and simulated shifts over a full turn.](../images/gallery/chip-laminography.png)

The first `tj.align` call recovers a center offset of 3.67 px against a simulated 3.65 px. The wire bonds still look blurred. The specimen slipped near 205°, so the second call fits per-view translations. After matching the object origin with one shared 3D translation, the RMS shift errors are 0.028 px horizontally and 0.046 px vertically. Each row uses the same slice and display limits across the three FBP reconstructions.

The [RAM 2 tutorial](learned-reconstruction.md#compare-45-views-of-a-chip) uses the same package meshes to compare sparse views, limited angles and photon counts in individual layers.

### Measuring voids in the solder balls

![A reconstructed solder layer with seven affected balls circled, measured diameters against mesh diameters, and the number of enclosed voids at five thresholds.](../images/gallery/chip-voids.png)

A 20-iteration CGLS reconstruction uses every fourth view to fit on an 8 GB GPU. The circles mark balls with enclosed voids detected in 3D. At 2.0 mm⁻¹ the segmentation recovers all ten voids in the correct seven balls. The larger pocket in H6 measures 117.1 µm in equivalent sphere diameter, compared with 117.0 µm in the model.

We calibrated the thresholds on this phantom. At higher cutoffs, thin walls disappear and some pockets connect to the exterior. The count drops from ten to one even though the reconstruction stays the same.

Follow the [scan generation and verification steps](../bench/phantoms/bga100/README.md#reproduce-the-scan), then run the gallery script. Only the package illustration needs Blender.

```bash
uv run --no-sync examples/gallery/chip_laminography.py .artifacts/txj100 images/gallery
```

## Ring removal on a real synchrotron scan

![Diamond I12 slice reconstructed without and with ring correction beside the authors' reconstruction, with close-ups of the rotation axis.](../images/gallery/diamond-rings.png)

Diamond I12 scan of Vo et al. (Zenodo 3339629, 1801 views on a 2560-pixel detector) from raw counts. `tj.align(scan, fit="center")` locates the rotation axis and `Rings()` removes the concentric rings around the axis automatically, raising correlation with the authors' Savu slice inside the sample from 0.861 to 0.865.

```bash
uv run python examples/gallery/diamond_rings.py full_rows1048-1111.nxs Before_correction/rec_01050.tif diamond-rings.png
```

## Microstructures from morphoGen

![Four FISTA-TV reconstructions. A gold cut crosses a teal gyroid, orange branches pass in front of blue ones, gold struts form an open foam and violet fibers curl around one another.](../images/gallery/microstructure-atlas.webp)

Each cube is 1.92 mm across. [Justin Dirrenberger’s morphoGen](https://github.com/jdirr/morphoGen) generated the specimens. TomoJAX fitted the rotation center and reconstructed each volume from 90 noisy parallel-beam views. The colors help you follow the shapes through the volume.

On the [interactive gallery](https://tomojax.dev/gallery/#microstructures-from-morphogen), select **Explore in 3D**. Drag or use the arrow keys to rotate. Try these two views.

- **Gyroid** — Move the slice through the sheet. Gold marks the cut face. Compare the section with the reference using **Swap**. Blue marks where the reconstruction underestimates attenuation and orange where it overestimates it.
- **Branches** — Follow an orange branch as you rotate it away from you. In **Depth** it turns blue, then violet. Switch to **X-ray** to see how branches at different depths overlap in a projection of the reconstruction.

[Reproduce the scans and compare FBP, CGLS and FISTA-TV](synthetic-tomography.md#reconstruct-microstructures-from-morphogen). The example also shows what happens to a thin sheet when you increase the TV weight.

## Few-view micro-CT of sandstone

![Sandstone slice and close-up: phantom, FBP, CGLS and FISTA-TV from 90 views.](../images/gallery/rock-few-views.png)

A 1 mm sandstone plug (quartz and feldspar grains, clay seams, pyrite, cracks) in 90-view, 180° parallel beam at 30 keV. FISTA-TV (`tv_weight=1e-4`) cuts relative error more than **2×** over FBP — from **0.277** (FBP) and **0.197** (20 CGLS iterations) down to **0.127** — clearing view-starvation noise while preserving the grain structure.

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
