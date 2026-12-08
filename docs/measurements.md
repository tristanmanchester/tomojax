# Measurements

Speed, accuracy, scaling, and memory of TomoJAX on parallel-beam, laminography, and cone-beam CT scans. Benchmark scripts are in [bench/](../bench/README.md) and [examples/](../examples/README.md).

## Full-volume speed on a synchrotron scan

Diamond K11 (DIAD) scan `k11-52544` (8,000 views of 2,160 × 2,560 pixels, 0.54 µm pitch) was reconstructed to a 56.6 GB single-precision volume on exclusive 40-core nodes with Tesla V100S 32 GB or RTX PRO 6000 Blackwell 96 GB GPUs. Each time is the median of three fresh launches from startup until the volume is flushed to disk, with pre-warmed files and fresh caches; TomoJAX and httomo read the original HDF5 layout, while the other libraries read a row-chunked copy whose 96.0 s conversion is excluded. TomoJAX runs as one process on all of a node's GPUs. Its headline rows write the volume with `tomojax reconstruct scan.nxs -o volume.nxs`, the route [large scans](large-scans.md#reconstruct-a-volume-larger-than-the-gpu) recommends for a full volume; the `out=` rows pass a NumPy memmap to `tj.reconstruct`. The other libraries run one process per GPU, except httomo, which uses one MPI rank per GPU.

![Four-panel log-scale chart of full-volume times (medians and repeat ranges) for nine libraries on 1 and 4 V100S and 1 and 8 Blackwell GPUs, Fourier methods above the line and FBP below.](images/speed-comparison.png)

*Full-volume times on Diamond `k11-52544` across four GPU setups, median and three-repeat range from launch to final flush, excluding input conversion.*

| Library and method | 1 V100S (s) | 4 V100S (s) | 1 Blackwell (s) | 8 Blackwell (s) |
| --- | ---: | ---: | ---: | ---: |
| TomoJAX Fourier (`-o volume.nxs`) | 47.14 | 35.35 | 21.71 | 24.35 |
| TomoJAX FBP (`-o volume.nxs`) | 207.5 | 66.56 | 61.11 | 26.09 |
| TomoJAX Fourier (`out=` memmap) | 46.18 | 43.50 | 20.15 | 22.48 |
| TomoJAX FBP (`out=` memmap) | 203.6 | 60.77 | 58.33 | 24.01 |
| tomocupy (`fourierrec` / `linerec`) | 109.8 `fourierrec` | 66.35 `fourierrec` | 69.71 `fourierrec` | 45.77 `linerec` |
| TomoPy `gridrec` (40 CPU cores) | 430.4 | — | 143.9 | — |
| TIGRE FBP | 558.3 | 172.3 | 180.5 | 48.91 |
| Nabu FBP | 591.8 | 184.8 | 186.8 | 71.49 |
| httomo (`LPRec` / FBP) | 722.5 `LPRec` | 461.7 `LPRec` | 198.5 `LPRec` | 132.5 FBP |
| LEAP FBP | 753.3 | 198.2 | 227.7 | 51.28 |
| ASTRA FBP | 768.6 | 199.6 | 182.0 | 46.21 |
| CIL FBP (TIGRE backend) | 1240 | 320.2 | 360.4 | 80.02 |

TomoJAX had the lowest full-volume median in all four setups: 2.3 times faster than the next library, tomocupy, on one V100S, 1.9 times on four V100S, 3.2 times on one Blackwell and 1.9 times on eight. Its runs used under 30 GiB of host RAM and at most 8.6 GiB of VRAM per GPU.

- **Output route:** on GPFS, writes into a memory-mapped NumPy file run at about a quarter of the speed of the command line's NeXus writes, so full-volume Fourier on four V100S takes 43.50 s through `out=` and 35.35 s through the command line in the table above. In the table, the command line calibrated the whole detector before reconstructing; recording corrections after reconstructing and skipping alignment imports brings a NeXus band to 11.79 s on one V100S and 8.51 s on one Blackwell (within 0.5–1.4 s of `out=`) and four-V100S full Fourier to 31.46 s.
- **Fourier beyond one Blackwell card:** Fourier takes 21.71 s on one card and 24.35 s on eight. FBP drops from 61.11 s to 26.09 s.
- **256-row band on eight Blackwell cards:** in the comparison above, LEAP FBP finished in 9.24 s against TomoJAX Fourier's 9.83 s through `out=` (12.99 s through the command line), while ASTRA took 10.86 s and TIGRE 11.75 s on the row-chunked copy. With parallel block writes, background GPU opening, overlapped Fourier kernel compilation, and kept FFT plans, Fourier through `out=` takes 5.17 s on one Blackwell card and 7.39 s on eight (against LEAP FBP's 8.19 s). TomoJAX led the band on the other three setups.

## Reconstruction accuracy

### Fourier inverse and filtered backprojection

Tested on DIAD `k11-52544` row 1080 and an analytic disk phantom of matching width and view count (50,000 photons per bin).

ASTRA, CIL, and TIGRE FBP match TomoJAX FBP to correlation 0.9999 after resolving orientation and units. Native Fourier keeps sharper edges than FBP and passes more noise, giving correlation 0.981 on the real slice. Passing `filter="ramp"` matches FBP's detector response at the same full-volume speed and VRAM, raising correlation to 0.994.

| Method | Clean rel. L2 | Noisy rel. L2 | Central / outer edge (px) |
| --- | ---: | ---: | ---: |
| TomoJAX Fourier (`filter=None`) | 0.42% | 17% | 1.04 / 1.11 |
| TomoJAX FBP (`filter="ramp"`) | 0.35% | 12% | 1.36 / 1.37 |
| TomoJAX Fourier (`filter="ramp"`) | 0.40% | 11% | 1.36 / 1.40 |

### Cone-beam CT against ASTRA and TIGRE

Convergence uses three-orbit FIPS Walnut 1 (2×2 binned, 501³ grid) and a noise-free 501³ ellipsoid phantom on one Blackwell GPU. FDK and SIRT timings are warm, host to host, on an 8 GB RTX 4070 Laptop GPU.

| Library | Walnut CGLS best held-out (time) | Phantom CGLS error (best → 1,280) | Phantom SIRT error |
| --- | ---: | ---: | ---: |
| TomoJAX | 0.0220 at 40 iters (30.3 s) | 0.076 → 0.11 | 0.012 |
| ASTRA | 0.0220 at 57 iters (34.9 s) | 0.081 → 0.33 | 0.012 |
| TIGRE | 0.0221 at 40 iters (55.1 s) | 0.078 (stopped early) | 0.021 |

All three CGLS solvers reach the same best held-out residual within 0.5% and semi-converge past it. Because ASTRA's backprojector is approximate, its fitted residual rises after 226 updates and its phantom error quadruples by 1,280. TIGRE stops early after detecting divergence.

Warm FDK on one walnut orbit takes 1.02 s in TomoJAX versus 1.71 s in ASTRA at matched error (0.091). On a 1024³ scan, FDK from host memory back to host memory takes 8.0 s warm versus 20.3 s in ASTRA and 30.7 s in TIGRE. Twelve iterations of accelerated nonnegative SIRT beat 24 iterations in ASTRA and TIGRE at equal or lower residual across four real scans.

![Warm SIRT times of TomoJAX, ASTRA and TIGRE on the walnut with one and three orbits, the Nikon seeds and the Zeiss HDtomo scan, each with its common-projector residual.](images/sirt-times.png)

- **Per-iteration cost against ASTRA:** on the three-orbit walnut on one Blackwell card, a CGLS or SIRT iteration takes 1.30 s in TomoJAX and 1.28 s in ASTRA, whose backprojector is approximate. A 16-subset sweep takes 1.39 s for OS-SART and 1.34 s for OSEM in TomoJAX, against 2.10 s and 1.83 s in ASTRA with its column norms held on the GPU. With `exterior="zero"`, ten CGLS iterations from FDK finish in 15.6 s against ASTRA's 15.9 s; the default cylinder exterior adds 4.5 s to the first solve of a scan and 2.2 s to each later solve of the same pixels, which reuses its fit, and its OSEM update backprojects two images per subset.
- **Over-resolved detectors:** on one unbinned walnut orbit, a CGLS iteration takes 1.39 s in TomoJAX and 1.15 s in ASTRA on a 501³ grid, and 3.47 s and 3.37 s on a 1001³ grid. 2×2 binning (`scan.binned(2)`) preserves NNLS accuracy and speeds up TomoJAX 3.5×.
- **512³ and 1024³ cone scans on one 32 GB V100S:** warm host-to-host FDK takes 0.61–0.65 s at 512³, 5.66 s at 1024³ (against TIGRE's 7.54 s), and 1.41 s on the walnut (against LEAP's 2.98 s). Twenty CGLS iterations stay on the GPU at 1024³ in 298.5 s (against ASTRA's 364.8 s) and take 18.88 s at 512³ (against ASTRA's 23.32 s). Fifty plain SIRT iterations keep projections on the GPU at 1024³ and finish in 747.3 s at 18.2 GB peak VRAM (matching ASTRA's 0.101 error in 854.7 s; TIGRE reaches 0.170 in 782 s).

### TV regularization and laminography

Tested on a noisy 128³ parallel phantom (50 iterations, RTX 4070 Laptop GPU) and simulated laminography scans with independent fine-mesh truths.

TomoJAX FISTA-TV reaches 0.075 relative L2 error in 0.32 s warm. TIGRE FISTA reaches 0.10 in 9.1 s.

In laminography, automatic nonnegative FISTA-TV cuts FBP's measured-band error roughly in half (0.17 to 0.074 on rock). It also lowers missing-cone error from 0.32 to 0.18.

On detector row 1080 of DIAD scan 52567, default SPDHG-TV and FISTA-TV predicted 192 withheld views with nearly equal error. The ratio of their mean squared errors (SPDHG/FISTA) was 1.000 with 1,000 training views and 0.999 with 7,000. On one RTX PRO 6000 Blackwell, SPDHG-TV and FISTA-TV took 6.81 s and 8.45 s for 1,000 views, and 18.79 s and 64.18 s for all 8,000. Times are medians of three warm solves and exclude reading the data and fitting the shared exterior.

## Scaling and memory

### Raw file to flushed volume on several GPUs

K11-52544 has 8,000 views. Reconstructing the full volume reads 88.47 GB of sample counts and writes 56.62 GB of float32 voxels. The central 256 detector rows read 10.49 GB and write 6.71 GB. Both methods also read the flat and dark exposures, fit the default view-based flat weights and use cylinder continuation.

The table gives medians in seconds over three fresh launches on exclusive 40-core nodes, with one process using all the listed GPUs.

| Region, method and output | 1 V100S | 4 V100S | 1 Blackwell | 8 Blackwell |
| --- | ---: | ---: | ---: | ---: |
| Full, Fourier, `-o volume.nxs` | 47.14 | 35.35 | 21.71 | 24.35 |
| Full, Fourier, `out=` memmap | 46.18 | 43.50 | 20.15 | 22.48 |
| Full, FBP, `-o volume.nxs` | 207.5 | 66.56 | 61.11 | 26.09 |
| Full, FBP, `out=` memmap | 203.6 | 60.77 | 58.33 | 24.01 |
| 256 rows, Fourier, `-o volume.nxs` | 17.67 | 17.52 | 9.66 | 12.99 |
| 256 rows, Fourier, `out=` memmap | 12.22 | 11.85 | 8.04 | 9.83 |
| 256 rows, FBP, `-o volume.nxs` | 35.99 | 21.26 | 14.33 | 15.32 |
| 256 rows, FBP, `out=` memmap | 30.61 | 15.23 | 11.12 | 10.88 |

Through the command line, full-volume FBP runs 3.1 times faster on four V100S than on one and 2.3 times faster on eight Blackwell cards than on one. Fourier gains less from more GPUs because reading the counts and writing the volume dominate it. On four V100S the command line's NeXus writes bring it from 47.14 to 35.35 s, while writes into the memory-mapped `out=` file run at 1.7 GiB/s against 6.4 GiB/s for an unmapped file and hold it at 43.50 s. On Blackwell, Fourier takes slightly longer on eight cards than on one.

The command-line rows in the table above included a 6.0 s whole-detector calibration on V100S. Recording corrections after reconstructing and skipping alignment imports calibrates a band only on its own rows: a 256-row Fourier band saved as NeXus takes 11.79 s on one V100S (against 11.29 s through `out=`) and 8.51 s on one Blackwell (against 7.73 s through `out=`), and full-volume Fourier on four V100S takes 31.46 s. Full volumes used 25–30 GiB of host RAM and bands 11–16 GiB; each GPU held at most 8.6 GiB for FBP and 6.7 GiB for Fourier.

### Multiple GPUs

Warm scaling with `devices=` on Diamond `k11-52567` (64 × 2,560 × 2,560, 50 iterations, PCIe V100S) and binned Walnut 1 (501³, 20 iterations, NVLink H100).

| Scan, method, and interconnect | 1 GPU (s) | 2 GPUs (speedup) | 4 GPUs (speedup) |
| --- | ---: | ---: | ---: |
| K11-52567 CGLS (V100S PCIe) | 223.2 | 122.2 (1.83×) | 73.70 (3.03×) |
| K11-52567 nonnegative FISTA-TV (V100S PCIe) | 249.1 | 145.2 (1.72×) | 86.06 (2.89×) |
| Walnut 1 nonnegative FISTA-TV (H100 NVLink) | 24.8 | 13.6 (1.83×) | 7.4 (3.34×) |

- **PCIe collectives:** volume all-reduces take 0.288 s on four V100S cards (5.83 GB/s), accounting for about 19% of wall time.
- **Short solves:** host setup limits scaling on small jobs, where a 10-iteration cone FISTA solve drops from 4.71 s on one V100S to 2.57 s on four.

### Large volumes, memory, and checkpointing

Volumes larger than GPU memory are reconstructed in slabs and streamed to host memory or disk ([large scans](large-scans.md)).

| Scan and workflow | Hardware | Time | Peak GPU / host RAM |
| --- | --- | ---: | ---: |
| DIAD `k11-52544` Fourier written by `tomojax reconstruct` (56.6 GB) | 1 Blackwell / 1 V100S | 21.71 s / 47.14 s | 6.5 / 25.2 GiB (Blackwell) |
| Diamond I12, SIRT in slabs written to disk (56.6 GB) | RTX 4070 Laptop (8 GB) | 1436 s | 1.41 GB / 3.7 GB |
| Zeiss CuO2, FDK in slabs written to disk (31 GiB) | RTX 4070 Laptop (8 GB) | 1054 s | 4.39 GiB / 14.2 GB |
| 1024³ laminography, FBP in two slabs (4.3 GB) | RTX 4070 Laptop (8 GB) | 37 s | — |

Resident iterative solves on Diamond K11-54013 on an 8 GB GPU use 2.4–4.6 GiB VRAM across SPDHG-TV, SIRT, FISTA-TV, CGLS, and MLEM. SPDHG-TV holds five volumes in VRAM and cannot stream to host slabs.

Checkpointing (`checkpoint=DIR`) a 64-row CGLS run on one V100S adds 1.6% wall time and no extra VRAM. Each periodic save writes 9.6 GiB in 9.4 s (1.7 GiB extra host memory), and resumed outputs match uninterrupted runs bit for bit across kills.

## Alignment

### Known-pose twins and real scans

`tj.align` with its default settings on one GPU; times start once the scan is decoded. Native-pitch twins add drift, slips, 0.1° angular jitter, column offsets, and 20,000-photon noise; landmark RMS is in native pixels after removing one rigid gauge.

| Scan and fit | GPU | Time (s) | Accuracy |
| --- | --- | ---: | --- |
| Parallel twin, translations + rotations | V100S | 1488 | 4.0 → 0.93 px RMS |
| Laminography twin, tilt + translations | Blackwell | 145 | 10 → 0.48 px RMS; tilt 34.50° vs 34.5° |
| Cone twin, translations + rotations | Blackwell | 139 | 3.7 → 0.62 px RMS |
| K11 `54013` ruby sphere, center + tilt | V100S | 783 | Within 0.14° and 0.29 px of sphere track |
| FIPS Walnut 1, 3 orbits, translations | Blackwell | 140 | Heights −0.385, −0.753 mm vs −0.397, −0.794 mm |

On Walnut 1, alignment lowers FDK support error from 0.26 to 0.11, matching the authors' geometry. Across all 42 FIPS walnuts, median orbit-height disagreement is under a fifth of a voxel.

![Vertical and axial slices of the walnut reconstructed with the published, original, TomoJAX-aligned and corrected geometries](images/walnut_alignment_slices.png)

![Each orbit's height relative to orbit 1, recovered by tj.align, against the authors' correction](images/walnut_alignment_heights.png)

- On a real 8,000-view scan, a Studio joint fit finishes in under 7 minutes by fitting the working image on a subset of views spaced within about one working detector pixel, measuring neighbor shifts directly, and updating every view's pose across the allocated GPUs.
- **Laminography tilt and damped pose fits:** across 24 synthetic laminography tilt cases (beads, plate, inclined, and truncated specimens at 1% and 5% noise, starting up to 2° from the true tilt), every fit lands within 0.058° of the true tilt. On Diamond K11 scan `54013` (a ruby sphere beside a large bubble), a free tilt fit lands at −35.17° for an instrument value of −35.2°; on K11 `67208` (a TEM grid), free tilt lands at 34.89°. On synthetic scans of a truncated specimen in smooth haze and a specimen with a rig crossing the beam, pose error is 2.54 px RMS (3.86 px worst) and 0.75 px RMS (5.91 px worst).
- **Crossing shadows:** on densely sampled scans, the joint fit accounts for column-wide attenuation changes shared across distant detector rows so a rig crossing the beam does not pull horizontal translations. On sparser scans, crossing attenuation can still pull poses; `result.info["disturbed_views"]` flags those views and `AlignConfig(exclude_views=...)` omits them from the fit.
- **Axial rotations:** per-view rotations are weakly determined on axial parallel scans, worsening 5 of 13 synthetic scans and raising held-out error by 2% on a real 8,000-view parallel scan.

### Axial rotation center

Direct `tj.align(scan, fit="center")` on unposed axial parallel half-turns recovers the axis under severe detector defects. Across 80 low-contrast 512-column scans with rings, streaks, and flat drift, its median error was 0.32 px (worst 2.4 px). Seeded joint fitting had 3.3 px median error (19 of 80 within 1 px, against 71 for the direct fit), and opposite-views registration had 104 px. On 120 held-out synthetic scans and 96 crops of real DIAD and I13 scans, the joint fit was further from the axis than the direct fit in 106 cases and closer in 22, by at most 1.2 px. On 22 real DIAD specimen bands, direct centering agreed with opposite-views registration to 0.020 px median.

On a corrected synthetic scan the size of a DIAD scan (8,000 views of 2,160 × 2,560 pixels, `bench/synthetic_scan.py`), the fit takes 3.5 s in a fresh process and 1.3 s after the first, on a node with one V100S and 10 cores. Correcting that scan from its raw file first takes 110 s.

- **Limits:** smooth, nearly stationary objects with defects reached 3.3 px error, spoiled-flat setup scans missed ±120 px crops by up to 11 px, and dark bands return arbitrary offsets.

## Automatic corrections

| Correction | Measured effect | Cost and limit |
| --- | --- | --- |
| Analytic cylinder continuation | On truncated phantoms, offset 4–99% → 0.1–6%, rim 60–1024% → 0.3–6%. Cropped Walnut 1 FDK rim: 548% → 23% | Negligible on V100S, up to 5% on Blackwell. Non-cylindrical exteriors keep partial cupping |
| Iterative cylinder exterior | On 16-row DIAD bands reconstructed from 1,000 views, fitting the exterior reduced SPDHG-TV error against all-view FBP from 0.240 to 0.159 on scan 52567 and from 0.733 to 0.405 on 52579 (central slice, NRMSE inside 90% of the field radius). On three-orbit FIPS Walnut 1, 10-iteration CGLS reaches 0.067 relative error against the authors' reference (0.037 inside the walnut); on a truncated cone-beam phantom, CGLS error inside the field is 0.041 | Gaussian solvers subtract only the calibrated exterior once per fit and reuse the coarse fit across later solves of the same pixels and geometry in the session (on three-orbit Walnut 1 on one Blackwell GPU, 4.5 s on the first solve and 2.2 s on later ones). On scan 52567, each subsequent SIRT update took about 0.53 s on V100S and 0.125 s on Blackwell with either exterior setting. MLEM includes the nonnegative estimate in each Poisson update |
| Bracketing flat fields (`flat_weights="views"`) | Halves RMS error on stage-shadowed DIAD flats while leaving clean scans unchanged. Beat position interpolation in 618 of 1,056 fault simulations (355 ties, 83 losses) | Adds ~2 s on an 8,000-view DIAD scan. Worst loss (0.34 SD) occurs under broad shadows with little open beam |
| Ring correction (`Rings()`) | Halves median fine-ring RMS on DIAD half-turns (0.29 → 0.13) and I13 full-turns (0.27 → 0.14). Alters off-axis structure far less than Algotom 1.7 | Adds ~10 s (half turn) or ~20 s (full turn) on V100S, 15 MiB VRAM. Swirls remain; features within 15 px of the axis are ambiguous with detector offsets |

### Correcting a raw scan on its own

DIAD `k11-52567` has 8,000 views of 2,160 × 2,560 uint16 counts (88 GB); its corrected line integrals take 177 GB. Each job had four V100S, 40 cores and 120 GB of memory, so the corrected scan was held in a temporary file on Diamond's GPFS staging area, as in a Studio job. Flat weights came from the views.

`Frames.corrected(Rings())`, the call a Studio or MCP `correct` job makes, took 102.7 s:

| Stage | Time (s) |
| --- | ---: |
| Flat and dark fields, flat weights from the views | 6 |
| Ring fit on blocks of rows (reads the counts once) | 23 |
| Calibration, log and ring inversion by views (reads the counts again, writes the result) | 73 |

Across ten full runs the ring fit took 23–70 s, depending on how much of the file the node's GPFS cache already held. The same job took about 20 hours as a Studio job before 1.0.0rc11. On the same node type, reading the counts alone took 24.7 s, writing a 165 GiB file alone 39.2 s, and both together 44.9 s.

| Correction of `k11-52567` | Time (s) |
| --- | ---: |
| Ring correction in Python | 102.7 |
| Ring correction through Studio's worker | 111 |
| Ring correction on the CLI, then saving 177 GB | 124 + 38 |
| Flat, dark, and log only | 80 |
| Ring correction with 2×2 binning | 114 |
| Zinger and ring correction | 139 |
| Ring correction and view rejection | 295 |

`RejectViews` needs every corrected view before it can choose, so with it the corrected stack is written first; the ring fit, the ring inversion, the selection statistic and the copy of the kept views each read it back. The corrected values match the earlier code bit for bit on rows 1000–1015 with `Rings()`, `Rings(views=None)`, `Zingers(), Rings()` and no steps, and in the file `tomojax correct` writes.
