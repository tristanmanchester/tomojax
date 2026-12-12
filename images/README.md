# Image provenance

## Calibre 11.5

The [README animation](calibre-115.webp) pairs two simulations of the same watch. On the left, the [cased watch](../bench/phantoms/watch_case_blender.py) advances 12 hours during one turn in a 120 keV parallel beam. The hands return to their starting positions after 12 hours. The loop resets the mainspring and calendar when the case is edge-on at 270°. The blue display compensates for longer ray paths at oblique angles and enhances local contrast.

The right panel shows the [bare movement](../bench/phantoms/watch_blender.py), reconstructed from a separate 600-view scan with FISTA-TV. The renderer integrates color and opacity through the reconstructed volume. The [scan record](calibre-115.json) includes the acquisition settings and color scales.

The [examples](../examples/README.md#reproduce-the-readme-figures) reconstruct the movement and generate the two comparison figures below. gVXR traces the rays through the Blender meshes independently of TomoJAX’s projector.

## Guide figures

The six rc20 plots in the cone-beam, TV and axial-center sections of [measurements](../docs/measurements.md) come from the [Diamond figures at cd941f14](https://github.com/tristanmanchester/tomojax-diamond/tree/cd941f14fb0bc52d2bd7be6948faf3274f288b77/results/2026-12-08/rc20/figures). The 512 × 512 × 128 laminography SIRT plot uses the same `comparisons/scripts/report20.py` curves and target, with elapsed-time labels at 20, 50, 100, 200 and 300 seconds to fit the guide. The [PyTorch chart script](../examples/gallery/torch_bridge.py) reads `comparisons/json/torch/speed.json` from the same revision.

The [MCP pointing example](../docs/mcp.md#point-at-a-feature) uses the published `full_AGD_50` volume from FIPS Walnut 1. On a ticked axial render of plane 250 (960 × 820 px), the worker resolved pixel (493, 156) and returned both marks shown in the 53 × 53 voxel enlargement (rows 74–126, columns 224–276, `snap="peak"`, `within=8`). The indices are on the original 501³ grid.

## Earlier static rendering

![A simulated mechanical watch movement reconstructed by TomoJAX and drawn by direct volume rendering.](watch-render.png)

[watch-render.png](watch-render.png) comes from
[render_watch.py](../examples/render_watch.py): a FISTA-TV reconstruction (weight
1e-5) of 600 noisy views on 38.5 µm voxels, drawn by ray casting through the volume with
a transfer function of the reconstructed attenuation. Color and opacity are
display choices recorded in [watch-render.json](watch-render.json); the shapes
are the reconstruction's.

## Few-view reconstruction

![Truth, FBP and FISTA-TV slices through the hairspring, full and close up.](reconstruction-example.png)

[reconstruction-example.png](reconstruction-example.png) comes from
[reconstruct_watch.py](../examples/reconstruct_watch.py): 200 views with
10⁴ photons per pixel, a 32-slice slab on 38.5 µm voxels, FBP with a Hann
filter and FISTA-TV (weight 1e-5). Every panel shares one gray scale, 0 to 0.36 mm⁻¹
(steel at 0.2102 mm⁻¹ and brass at 0.3323 mm⁻¹ stay within range; gold at 4.0475 mm⁻¹
saturates). Errors are relative L2 over the whole 32-slice slab against the
reference voxelized by exact `z` integration across 4 × 4 `x–y` sub-columns per
voxel, recorded in [reconstruction-example.json](reconstruction-example.json).

## Joint alignment of a moving scan

![Nominal-geometry, aligned and true slices of the movement with recovered and true per-view shifts.](alignment-example.png)

[alignment-example.png](alignment-example.png) comes from
[align_watch.py](../examples/align_watch.py): 400 views on 77 µm voxels with
the axis 5.3 px off center and per-view wobble and jitter, aligned with
`tj.align(scan, fit=("center", "translations", "rotations"))`. Both volumes are
FISTA-TV reconstructions with TV weight 1e-5, which keeps the hairspring, and every panel shares one gray scale.
A rigid registration brings the reference volume and poses into the fitted frame.
[alignment-example.json](alignment-example.json) records that transform and the errors.

## Archived real-data illustrations

![Archived DIAD laminography slices showing original, COR-only, and full-correction reconstructions of a layer of ruby spheres.](figure_minimal_original_cor_full.png)

Qualitative DIAD beamline slices of 100 µm ruby spheres (original, COR-only, and full correction) with their accompanying [per-projection pose-adjustment plot](projection_pose_corrections_3d_zoomed.png). The raw acquisition is not bundled.

## Other archived assets

| Group | Files |
| --- | --- |
| Synthetic alignment panels | [Canonical misalignments](tomojax-canonical-misalignment-grid.png), [before/after alignment](tomojax-alignment-before-after.png), [phantom orthoslices](tomojax-phantom94-orthoslices.png) |
| Static phantom and reconstruction | [Phantom slice](phantom_slice.png), [phantom volume](phantom_volume.png), [reconstruction slice](recon_slice.png), [reconstruction volume](recon_volume.png) |
| Sinograms | [Original](sinogram.png), [misaligned](misaligned_sinogram.png), [noisy](noisy_sinogram.png) |
| Alignment animations | [Misaligned](alignment_process_misaligned.gif), [noisy](alignment_process_noisy.gif) |
| Projection animations | [Projections](projections.gif), [misaligned spin](spin_projections_misaligned.gif), [noisy spin](spin_projections_noisy.gif) |
| Slice animation | [Montage](montage_scroll.gif) |
