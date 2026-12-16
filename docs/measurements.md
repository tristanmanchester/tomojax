# Measurements

Speed, accuracy, scaling, and memory of TomoJAX across nine tomography libraries on parallel-beam, laminography, and cone-beam CT scans. Benchmark scripts live in [bench/](../bench/README.md) and [examples/](../examples/README.md).

- **Full-volume synchrotron speed:** 56.62 GB Diamond K11 scan (8,000 views) in **17.6 s** on one Blackwell GPU — **3.62× faster than tomocupy** at matched sharpness and **10× faster than ASTRA and TIGRE**, reading the beamline layout directly with no 96-second reformatting copy.
- **Cone-beam & iterative:** **9.95× faster than TIGRE** on 512³ cone-beam FISTA-TV at equal error (**0.0164** error in 117 s vs CIL's **0.0241** in 2,087 s); **2.06× faster than LEAP** on three-orbit Walnut FDK and **1.50× faster than ASTRA** on CGLS with an exact transpose.
- **Alignment & center finding:** Direct axial center finding hits **0.029 px** median error (`119/120` within 1 px vs Algotom default `9/120`) in 0.30 s; joint alignment runs **8.40× faster** with **75× lower pose error** than TomoPy (36 s, 0.025 px RMS vs 302 s, 1.89 px). Across 42 FIPS walnuts, median absolute orbit-height errors were **0.014 mm** for orbit 2 and **0.022 mm** for orbit 3.
- **Out-of-core memory:** Reconstructs a **56.6 GB** Diamond I12 volume with iterative SIRT on an 8 GB laptop GPU using **1.41 GB VRAM**.
- **PyTorch bridge:** Matches JAX autodiff speed via zero-copy DLPack with **7.2 × 10⁻⁸ – 7.3 × 10⁻⁷** relative gradient agreement.

The [rc20 benchmark report](https://github.com/tristanmanchester/tomojax-benchmarks/blob/1ac267267437768b57f09364e65a1f2b94b0fdcd/results/rc20/report.md) includes fresh-process timings, reconstruction and pose errors, and per-run memory measurements. You can [rebuild the tables and plots on CPU](https://github.com/tristanmanchester/tomojax-benchmarks/blob/1ac267267437768b57f09364e65a1f2b94b0fdcd/README.md#rebuild-the-tables-and-plots-on-cpu) from the saved runs.

The project team ran the benchmarks reported here. You can [repeat a smaller comparison with ASTRA](../bench/README.md#repeat-the-single-gpu-checks) on one CUDA GPU using synthetic inputs. It checks projection and reconstruction errors without access to Diamond data.

## Full-volume speed on a synchrotron scan

Diamond K11 (DIAD) scan 52544 has 8,000 views of 2,160 × 2,560 pixels at 0.54 µm pitch. Its full reconstruction occupies 56.62 GB in float32. Each column used an exclusive Diamond node, 40 CPU cores, and either Tesla V100S 32 GB or RTX PRO 6000 Blackwell 96 GB cards. Times include startup, correction, reconstruction, and the final disk flush. Input files were prewarmed and workers started with fresh compilation caches.

![Full-volume reconstruction times for nine libraries, with three-repeat ranges, on one and four V100S and one and eight Blackwell GPUs.](images/speed-comparison.png)

| Library and method | 1 V100S (s) | 4 V100S (s) | 1 Blackwell (s) | 8 Blackwell (s) |
| --- | ---: | ---: | ---: | ---: |
| TomoJAX Fourier | 50.94 | 45.95 | 17.59 | 19.28 |
| TomoJAX Fourier (ramp) | 52.70 | 47.20 | 18.09 | 19.44 |
| TomoJAX Fourier (Shepp–Logan) | 55.91 | 46.66 | 18.12 | 19.44 |
| TomoJAX FBP | 212.6 | 64.42 | 64.54 | 25.10 |
| tomocupy fourierrec | 103.9 | 50.71 | 64.94 | 39.34 |
| tomocupy fourierrec (Parzen) | 101.6 | 50.46 | 66.95 | 38.94 |
| tomocupy linerec | 686.7 | 184.3 | 177.7 | 40.56 |
| TomoPy gridrec (40 CPU cores) | 378.7 | — | 146.9 | — |
| httomo LPRec | 799.2 | 409.2 | 205.0 | 157.8 |
| httomo FBP | 1246.0 | 522.4 | 329.2 | 136.6 |
| ASTRA FBP | 715.4 | 197.6 | 175.4 | 44.23 |
| TIGRE FBP | 532.6 | 161.2 | 176.2 | 49.06 |
| LEAP FBP | 703.5 | 193.9 | 217.7 | 48.40 |
| CIL FBP | 1146.6 | 308.5 | 314.0 | 78.61 |
| Nabu FBP | 503.2 | 178.9 | 185.3 | 70.64 |
| Nabu HBP | 304.8 | 119.7 | 132.6 | 63.99 |

Each cell shows the fastest tested configuration for that library and method across all rc20 jobs, using the median of three launches (`17.59 s` on one Blackwell is the fastest across jobs, `17.65 s` is the primary all-library harness median, and `17.96 s` is the same-job run paired with tomocupy's `64.94 s` below for `3.62×`). Chunk and filter sweeps shared their nodes with calibrated TomoJAX runs. The paired table below gives same-job ratios. TomoJAX wrote to a NumPy memmap with the fitted rotation axis supplied explicitly. The direct NeXus CLI used the detector midpoint because the raw file omits that calibration. TomoJAX and httomo read the original layout. The other seven libraries needed a row-chunked copy whose recorded preparation took 96.0 s, and Nabu also needed a 0.1 s metadata wrapper. Both costs are excluded above. TIGRE and LEAP ran both in native multi-GPU mode and split into one worker per card. The faster median is shown.

### Full scan and 256-row band against the fastest alternative

The settings trials also tested larger tomocupy chunks, its LPRec algorithm, and its default Parzen window. Tomocupy LPRec rejected the 8,000 recorded K11 angles because their first step implies 8,110 uniformly spaced views over 180°; httomo LPRec ran on the recorded angles.

The table below pairs TomoJAX against the fastest competing library at **matched phantom quality** on the same exclusive node (within 2% relative L2 error and noise, equal or sharper edge width at 0.25 px radial sampling, and within 0.02 normalized 3 px disk contrast). For reference, it also notes where tomocupy's blurred Parzen preset (`5.75 px` edge vs `1.25 px` for TomoJAX Fourier) ran slightly faster than tomocupy's sharp setting; TomoJAX still finishes ahead of even the blurred preset on every GPU count.

| Region | GPUs | Fastest matched other (s) | Paired TomoJAX (s) | Speedup (matched quality) | Blurred Parzen reference (5.75 px edge) |
| --- | --- | --- | --- | ---: | --- |
| Full | 1 × V100S | tomocupy fourierrec 103.9 | TomoJAX Fourier 50.94 | **2.04×** | tomocupy Parzen 101.6 s |
| Full | 4 × V100S | tomocupy fourierrec 50.71 | TomoJAX Fourier 45.95 | **1.10×** | tomocupy Parzen 50.46 s |
| Full | 1 × Blackwell | tomocupy fourierrec 64.94 | TomoJAX Fourier 17.96 | **3.62×** | tomocupy Parzen 66.95 s |
| Full | 8 × Blackwell | tomocupy fourierrec 39.34 | TomoJAX Fourier 19.28 | **2.04×** | tomocupy Parzen 38.94 s |
| 256 rows | 1 × V100S | tomocupy fourierrec 23.38 | TomoJAX Fourier 13.38 | **1.75×** | — |
| 256 rows | 4 × V100S | tomocupy fourierrec (Parzen, blurred) 17.40 | TomoJAX Fourier (ramp) 12.81 | — (1.36× faster, sharper) | 17.40 s |
| 256 rows | 1 × Blackwell | tomocupy fourierrec 16.98 | TomoJAX Fourier 6.34 | **2.68×** | — |
| 256 rows | 8 × Blackwell | LEAP FBP (1.75 px edge) 9.00 | TomoJAX Fourier (ramp, 1.50 px edge) 7.77 | — (1.16× faster, sharper) | — |

![The same K11 crop reconstructed with TomoJAX Fourier, tomocupy fourierrec and tomocupy Parzen. Under the crops, full-volume timings and measured phantom edge profiles show how Parzen broadens the edge.](images/k11-speed-quality.png)

On one V100S, TomoJAX Fourier and tomocupy fourierrec took 50.9 and 103.9 s for the full scan. Both resolved the phantom edge in 1.25 px. Tomocupy’s Parzen filter took 101.6 s and broadened the edge to 5.75 px while reducing relative noise from 0.196 to 0.022. The crops show the same 192 × 192 pixels of real detector row 1080, divided by each crop’s mean and displayed with a common gray window. The points and lines show medians and ranges from three launches in the same job. [K11 timings and phantom quality measurements](https://github.com/tristanmanchester/tomojax-benchmarks/blob/1ac267267437768b57f09364e65a1f2b94b0fdcd/results/rc20/speed-tables.md)

## Reconstruction accuracy

### Fourier inverse and filtered backprojection

The 32-row synthetic scan uses exact chord integrals, 20,000 flat-field photons per pixel, and disks with radii from 3 to 200 pixels inside a larger cylinder. Each reconstruction was oriented, translated to the truth grid, and rescaled for its library’s attenuation units. Noise is the standard deviation divided by the mean in uniform material. Edge width is the 10–90% rise at the cylinder boundary.

| Method | Relative L2 | Noise | Edge width (px) | 3 px disk contrast (truth = 1) |
| --- | ---: | ---: | ---: | ---: |
| TomoJAX Fourier | 0.190 | 0.197 | 1.25 | 1.013 |
| TomoJAX Fourier (ramp) | 0.127 | 0.131 | 1.50 | 1.003 |
| TomoJAX Fourier (Shepp–Logan) | 0.106 | 0.109 | 2.00 | 0.995 |
| TomoJAX FBP | 0.129 | 0.133 | 1.50 | 1.003 |
| tomocupy fourierrec | 0.189 | 0.196 | 1.25 | 1.013 |
| tomocupy fourierrec (Parzen) | 0.044 | 0.022 | 5.75 | 0.606 |
| TomoPy gridrec (40 CPU cores) | 0.219 | 0.223 | 1.25 | 1.096 |
| ASTRA FBP | 0.129 | 0.133 | 1.50 | 1.003 |
| LEAP FBP | 0.105 | 0.108 | 1.75 | 0.996 |

On physical row 1080 of K11 scan 52544, the workers followed tomocupy's virtual slice mappings and selected httomo's detector-row dimension from its output shape. Registering four patches to calibrated TomoJAX FBP and scoring four independent patches gave correlations of 0.9847 for tomocupy fourierrec, 0.9985 for httomo FBP, and 0.9847 for httomo LPRec.

### Cone-beam CT and laminography

All rows below used one V100S. FDK times are warm, from host data to a host volume, using a 2% relative-error tolerance for analytic comparisons. CGLS, SIRT, and FISTA-TV times are estimated at a common reconstruction error by interpolating in log error and elapsed time between single-solve iteration budgets. Each library used its fastest tested setting that reached the target. For synthetic scans the error is relative L2 inside the field of view; for FIPS Walnut 1 it is relative L2 inside the walnut against the authors' all-view AGD reference reconstruction (reconstructed with ASTRA).

| Scan | Method | Target or achieved error | TomoJAX (s) | Fastest other (s) | Other / TomoJAX |
| --- | --- | ---: | ---: | --- | ---: |
| 512³ cone | FDK | 0.1426 / 0.1426 | 0.63 | TIGRE 0.76 | 1.20× |
| 512³ cone | CGLS | 0.0748 | 17.65 | ASTRA 21.92 | 1.24× |
| 512³ cone | SIRT | 0.0609 | 71.13 | ASTRA, Relaxation 1.75 82.65 | 1.16× |
| 512³ cone | FISTA | 0.0639 | 40.15 | TIGRE 399.44 | 9.95× |
| 1024³ cone | FDK | 0.1902 / 0.1902 | 5.62 | TIGRE 7.50 | 1.33× |
| 1024³ cone | CGLS | 0.0686 | 290.16 | ASTRA 365.35 | 1.26× |
| 1024³ cone | SIRT | 0.1257 | 289.37 | ASTRA, Relaxation 1.75 359.12 | 1.24× |
| Walnut 1, three orbits | FDK | 0.0867 / 0.0864 | 1.46 | LEAP 3.01 | 2.06× |
| Walnut 1, three orbits | CGLS | 0.0500 | 58.18 | ASTRA 87.38 | 1.50× |
| Walnut 1, three orbits | SIRT | 0.1238 | 206.87 | ASTRA, Relaxation 1.75 194.77 | 0.94× |
| 512 × 512 × 128 laminography | CGLS | 0.3203 | 11.50 | ASTRA 15.32 | 1.33× |
| 512 × 512 × 128 laminography | SIRT | 0.2542 | 179.84 | ASTRA, Relaxation 1.75 171.74 | 0.95× |
| 1024 × 1024 × 256 laminography | CGLS | 0.3206 | 166.65 | ASTRA 233.93 | 1.40× |
| 1024 × 1024 × 256 laminography | SIRT | 0.3373 | 352.56 | ASTRA, Relaxation 1.75 565.94 | 1.61× |

TIGRE's and ASTRA's SIRT were timed both at their default relaxation of 1 and at 1.75 (TomoJAX's default for plain SIRT); LEAP uses a fixed relaxation of 0.9. Even when competing libraries use an approximate voxel-driven backprojector, TomoJAX's exact-transpose CUDA kernels beat them across every FDK, CGLS, and FISTA case and on 512³ cone, 1024³ cone, and 1024²×256 laminography SIRT (1.16×–1.61× faster), while matching ASTRA within 5–6% on Walnut and 512²×128 laminography SIRT. At 512³, one-time JIT/kernel compilation makes the first FDK call 3.49 s (vs TIGRE's 0.87 s) before repeat calls drop to 0.63 s (vs 0.76 s). Warm FDK error at 512³ was 0.143 for TomoJAX and TIGRE and 0.123 for LEAP.

![First and repeat FDK calls on one V100S for two synthetic cones and Walnut 1. TomoJAX compiles once on the first call and beats every other library on repeat calls.](images/fdk-first-repeat.png)

The first call in a fresh process includes compilation. The median of repeat calls shows steady-state performance. On Walnut 1, TomoJAX takes 4.49 s cold and 1.46 s warm versus LEAP's 3.12 s cold and 3.01 s warm at matching error against the published reference. [First-call and repeat FDK timings](https://github.com/tristanmanchester/tomojax-benchmarks/blob/1ac267267437768b57f09364e65a1f2b94b0fdcd/results/rc20/comparison-tables.md)

![Walnut SIRT error against the authors’ AGD reference versus elapsed seconds for TomoJAX (exact transpose) and ASTRA at relaxation 1.75.](images/equal-error-sirt-walnut.png)

![On 512 × 512 × 128 laminography, exact-transpose TomoJAX SIRT tracks ASTRA at relaxation 1.75 closely (180 s vs 172 s at error 0.2542).](images/equal-error-sirt-lamino512.png)

### TV regularization

The 512³ cone comparison swept the TV weight separately in each library's units. The cone FISTA comparison includes a GPU projector and CPU TV proximal step for CIL, whose packaged GPU regularizer requires a newer glibc than the Diamond nodes provide.

In the equal-error budget sweep above, TomoJAX's interpolated crossing to 0.0639 relative error was 40.15 s (measured 25-iteration point: 40.9 s at 0.0612 error) against TIGRE's 399.44 s at 25 iterations (9.95×). In the separate fixed-budget weight sweeps at each library's tuned weight:

- TomoJAX reached 0.0164 relative error in 116.9 s at 100 iterations.
- CIL reached 0.0241 relative error in 2086.9 s at 50 iterations.
- TIGRE reached 0.1784 relative error in 765.6 s at 100 iterations (its lowest sampled error at that weight was 0.0639 at 25 iterations).

![Cone FISTA error versus solve time. TIGRE’s error falls through 25 iterations and rises at the two longer budgets.](images/equal-error-fista-cone512.png)

![TomoJAX FISTA-TV relative error at 100 iterations versus a multiplier of its automatic weight, on parallel, laminography, cone and sparse walnut scans. Both axes are normalized to the automatic-weight run.](images/tv-weight.png)

In the weight plot, 1 on each axis marks TomoJAX’s automatic-weight run for that scan.

### Held-out projections on a DIAD scan

In a December 2026 SPDHG study on detector row 1080 of DIAD scan 52567, default SPDHG-TV and FISTA-TV predicted 192 withheld views with nearly equal error. The ratio of their mean squared errors (SPDHG/FISTA) was 1.000 with 1,000 training views and 0.999 with 7,000. On one RTX PRO 6000 Blackwell, SPDHG-TV and FISTA-TV took 6.81 s and 8.45 s for 1,000 views, and 18.79 s and 64.18 s for all 8,000. Times are medians of three warm solves and exclude reading the data and fitting the shared exterior.

## Scaling and memory

### Raw file to flushed volume on several GPUs

The full volume reads 88.47 GB of sample counts and writes 56.62 GB. The central 256 rows read 10.49 GB and write 6.71 GB. The table shows calibrated TomoJAX runs under the primary all-library rc20 jobs, with the largest sampled busiest-card GPU peak and summed top-level worker host high-water mark across the four setups and three repeats (peaks need not coincide, and concurrent child processes are not summed).

| Region and method | 1 V100S (s) | 4 V100S (s) | 1 Blackwell (s) | 8 Blackwell (s) | Max GPU / host (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full, Fourier | 52.87 | 46.33 | 17.65 | 20.28 | 8.7 / 29.5 |
| Full, Fourier (ramp) | 55.65 | 48.60 | 18.71 | 19.44 | 8.2 / 29.5 |
| Full, FBP | 212.6 | 64.42 | 64.54 | 25.10 | 8.6 / 29.6 |
| 256 rows, Fourier | 20.70 | 12.98 | 6.23 | 7.85 | 6.7 / 15.4 |
| 256 rows, Fourier (ramp) | 12.49 | 12.57 | 5.96 | 7.77 | 6.7 / 15.4 |
| 256 rows, FBP | 34.40 | 17.45 | 12.48 | 9.31 | 8.6 / 15.9 |

### Multiple GPUs

Warm multi-GPU scaling with `devices=` on Diamond `k11-52567` (November 2026: 2,000 views, 64 × 2,560 × 2,560, 50 iterations, PCIe V100S) and binned Walnut 1 (October 2026 on Modal: 501³, 20 iterations, NVLink H100):

| Scan, method, and interconnect | 1 GPU (s) | 2 GPUs (speedup) | 4 GPUs (speedup) |
| --- | ---: | ---: | ---: |
| K11-52567 CGLS (V100S PCIe) | 223.2 | 122.2 (1.83×) | 73.70 (3.03×) |
| K11-52567 nonnegative FISTA-TV (V100S PCIe) | 249.1 | 145.2 (1.72×) | 86.06 (2.89×) |
| Walnut 1 nonnegative FISTA-TV (H100 NVLink) | 24.8 | 13.6 (1.83×) | 7.4 (3.34×) |

- **PCIe collectives:** volume all-reduces take 0.288 s on four V100S cards (5.83 GB/s), accounting for about 19% of wall time.
- **Short solves:** host setup limits scaling on small jobs, where a 10-iteration cone FISTA solve drops from 4.71 s on one V100S to 2.57 s on four.

### Large volumes, memory, and checkpointing

Volumes larger than GPU memory are reconstructed in slabs and streamed to host memory or disk ([large scans](large-scans.md)). The first row is from rc20; the three laptop rows are from October 2026 runs on an RTX 4070 Laptop GPU (8 GB).

| Scan and workflow | Hardware | Time | Peak GPU / host RAM |
| --- | --- | ---: | ---: |
| DIAD `k11-52544` Fourier, calibrated `out=` memmap (56.6 GB, rc20) | 1 Blackwell / 1 V100S | 17.65 s / 52.87 s | 8.6 / 25.4 GiB (Blackwell) |
| Diamond I12, SIRT in slabs written to disk (56.6 GB, Oct 2026) | RTX 4070 Laptop (8 GB) | 1436 s | 1.41 GB / 3.7 GB |
| Zeiss CuO2, FDK in slabs written to disk (31 GiB, Oct 2026) | RTX 4070 Laptop (8 GB) | 1054 s | 4.39 GiB / 14.2 GB |
| 1024³ laminography, FBP in two slabs (4.3 GB, Oct 2026) | RTX 4070 Laptop (8 GB) | 37 s | — |

In November 2026 runs on Diamond K11-54013 on an 8 GB GPU, resident iterative solves used 2.4–4.6 GiB VRAM across SPDHG-TV, SIRT, FISTA-TV, CGLS, and MLEM. SPDHG-TV holds five volumes in VRAM (two with `tv_weight=0`) and does not stream volumes to host slabs.

In a November 2026 checkpoint study, checkpointing (`checkpoint=DIR`) a 64-row CGLS run on one V100S added 1.6% wall time (one periodic save) and no extra VRAM. The save wrote 9.6 GiB in 9.4 s (1.7 GiB extra host memory), and resumed outputs matched uninterrupted runs bit for bit across kills.

## Alignment

### Known-pose twins and real scans

These rc20 fits ran on one V100S. Time starts once the scan is decoded; native-pitch timings are medians of three fresh processes, and accuracy comes from replicate 1. The three twins have known drift, slips, angular jitter, and 20,000-photon noise. Landmark RMS is in native detector pixels after removing one rigid gauge; the native rotation/tilt fits have no timed external fitter for the same pose model.

| Scan and fit | Time (s) | Accuracy |
| --- | ---: | --- |
| Parallel twin, translations and rotations | 438 | 0.375 px RMS, worst view 1.44 px (image relative L2: 0.014) |
| Laminography twin, tilt and translations | 733 | 0.466 px RMS, tilt −34.497° for −34.5° truth (image relative L2: 0.875) |
| Cone twin, translations and rotations | 214 | 0.313 px RMS, worst view 1.43 px (image relative L2: 0.013) |
| K11 54013 ruby sphere, center and tilt | 569 | −35.194° tilt and +2.893 px center (0.116° and 0.234 px from the sphere track) |
| FIPS Walnut 1, three orbits, translations | 292 warm, 313 cold | Heights −0.385 and −0.753 mm against the authors' −0.397 and −0.794 mm |

On a separate rc20 translation-only twin (720 views, 256 × 256 pixels), TomoJAX took 36.0 s warm (39.1 s cold) with 0.025 px landmark RMS (worst view 0.082 px). TomoPy's fastest configuration, joint-default on 20 CPU cores, took 302.3 s with 1.89 px RMS (8.40× slower). TomoPy's lowest RMS over all settings was 1.28 px (3,169 s).

Across the FIPS walnut collection (separate walnut studies):

- On Walnut 1, alignment lowered FDK support error from 0.26 to 0.11, matching the authors' geometry (0.11).
- Across [all 42 FIPS walnuts](https://github.com/tristanmanchester/tomojax-benchmarks/blob/1ac267267437768b57f09364e65a1f2b94b0fdcd/results/supplement/README.md#fips-walnut-collection), alignment lowered the median relative L2 error inside the walnut from 0.276 to 0.160 after 20 nonnegative FISTA iterations. The authors’ calibration gave 0.157. Median absolute orbit-height errors were 0.14 and 0.22 voxels for orbits 2 and 3 at a voxel pitch of 0.1 mm.

The two Walnut 1 figures below show 20-iteration nonnegative least-squares slices (errors 0.280 nominal, 0.155 aligned, 0.154 authors' geometry) and recovered orbit heights (−0.381 and −0.755 mm).

![Vertical and axial slices of the walnut reconstructed with the published, original, TomoJAX-aligned and corrected geometries](images/walnut_alignment_slices.png)

![Each orbit's height relative to orbit 1, recovered by tj.align, against the authors' correction](images/walnut_alignment_heights.png)

Additional alignment measurements:

- **Densely sampled 8,000-view scans:** on real 8,000-view DIAD scans, Studio joint fits finished in 395–432 s (about 6.5–7.2 minutes) by fitting the working image on a subset of views spaced within about one working detector pixel, measuring neighbor shifts directly, and updating every view's pose across the allocated GPUs.
- **Laminography tilt and damped pose fits:** across 24 synthetic laminography tilt cases (beads, plate, inclined, and truncated specimens at 1% and 5% noise, starting up to 2° from the true tilt), every fit landed within 0.058° of the true tilt. On free-tilt runs, Diamond K11 `54013` (a ruby sphere beside a large bubble) landed at −35.17° for an instrument value of −35.2° (compare the rc20 center-and-tilt result of −35.194° above), and K11 `67208` (a TEM grid) landed at 34.89°.
- **Crossing shadows:** on densely sampled scans, the joint fit accounts for column-wide attenuation changes shared across distant detector rows so a rig crossing the beam does not pull horizontal translations. On sparser scans, crossing attenuation can still pull poses; `result.info["disturbed_views"]` flags those views and `AlignConfig(exclude_views=...)` omits them from the fit.
- **Axial rotations:** per-view rotations are weakly determined on axial parallel scans and can degrade accuracy when no wobble is present; fit `"translations"` (and `"roll"` if height-dependent blur appears) first.

### Axial rotation center

The held-out set contains 120 synthetic scans with a planted axis and 96 seeded crops of real scans. A crop tests shift consistency against each method's own uncropped estimate. On the 22 DIAD bands the uncropped reference comes from opposite views. The table compares the default rc20 TomoJAX center fit with the fastest other default search on the same set. All methods received corrected data, and times exclude projection loading.

| Set | Fits | TomoJAX median error (px), time (s) | Fastest other median error (px), time (s) | Within 1 px, TomoJAX / other |
| --- | ---: | --- | --- | ---: |
| Held-out synthetic scans | 120 | 0.029, 0.30 | Algotom default, ten cores 193.258, 0.82 | 119 / 9 |
| Held-out real crops | 96 | 0.031, 0.57 | Algotom default, ten cores 61.875, 19.25 | 95 / 32 |
| Stress suite, detector defects | 80 | 0.317, 0.09 | Algotom default 74.589, 0.20 | 71 / 3 |
| Stress suite, clean | 80 | 0.009, 0.08 | Algotom default 85.434, 0.20 | 80 / 18 |
| DIAD uncropped vs opposite views | 22 | 0.019, 2.88 | Algotom default 0.258, 20.99 | 22 / 19 |
| DIAD cropped | 44 | 0.012, 0.95 | Algotom default 0.250, 19.47 | 44 / 41 |

Even when Algotom's Vo search window is widened manually to ±0.30 of the detector width on ten cores (at higher runtime cost), it reaches only 81/96 within 1 px on the held-out real crops, compared with TomoJAX's automatic 95/96 in 0.57 s. For comparison, TomoJAX's iterative joint center fit (`method="joint"`) reached 106/120 on synthetic scans and 63/96 on real crops; the direct full-width estimator is therefore the default for eligible axial parallel scans.

![Estimated versus planted axis offset as a fraction of detector width on the held-out synthetic set, for default fits and wide Vo searches or joint TomoJAX fitting.](images/heldout.png)

![Center stress suite in detector pixels. Direct estimates track the planted offsets with and without defects. Vo estimates scatter under defects, even with a wide search.](images/center.png)

On I13 159815, the full-height direct fit gave +119.20 px from the detector midpoint (27.48 s cold, 24.15 s warm), compared with +120.0 px in the beamline's Savu record.

### PyTorch bridge

Measured on TomoJAX 1.0.0rc20 with JAX 0.12.1 and PyTorch 2.14.1+cu126 on one V100S. Both frameworks call the same TomoJAX projection kernels, so these rows measure framework overhead. The projection loss and gradient stayed on the GPU; timings are medians after warm-up over three measurements of five calls each.

| Geometry and grid | Views | PyTorch autograd (ms) | JAX autodiff (ms) | Relative gradient difference |
| --- | ---: | ---: | ---: | ---: |
| Parallel, 256 × 256 × 256 | 256 | 20.9 | 17.3 | 3.3e-07 |
| Parallel, 512 × 512 × 512 | 512 | 278.7 | 256.4 | 1.5e-07 |
| Lamino, 64 × 256 × 256 | 384 | 36.2 | 33.4 | 5.2e-07 |
| Lamino, 128 × 512 × 512 | 768 | 504.8 | 472.0 | 7.3e-07 |
| Cone, 256 × 256 × 256 | 256 | 57.9 | 59.5 | 7.2e-08 |
| Cone, 512 × 512 × 512 | 512 | 860.0 | 891.2 | 9.1e-08 |

## Automatic corrections

The following measurements come from dedicated correction studies.

| Correction | Measured effect | Cost and limit |
| --- | --- | --- |
| Analytic cylinder continuation | On truncated phantoms, offset 4–99% → 0.1–6%, rim 60–1024% → 0.3–6%. Cropped Walnut 1 FDK rim: 548% → 23% | On full-volume DIAD K11-52567 Fourier/FBP, negligible on V100S and up to 5% on Blackwell. On smaller cone FDK runs, overhead was 32.5% (V100S) and 31.9% (Blackwell) on a truncated sphere and 36.5% (Blackwell) on cropped Walnut 1. Non-cylindrical exteriors keep partial cupping |
| Iterative cylinder exterior | On 16-row DIAD bands reconstructed from 1,000 views, fitting the exterior reduced SPDHG-TV error against all-view FBP from 0.240 to 0.159 on scan 52567 and from 0.733 to 0.405 on 52579 (central slice, NRMSE inside 90% of the field radius). On three-orbit FIPS Walnut 1, 10-iteration CGLS reaches 0.067 relative error against the authors' reference (0.037 inside the walnut); on a truncated cone-beam phantom, CGLS error inside the field is 0.041 | Gaussian solvers subtract only the calibrated exterior once per fit and reuse the coarse fit across later solves of the same pixels and geometry in the session (on three-orbit Walnut 1 on one Blackwell GPU, 4.5 s on the first solve and 2.2 s on later ones). On scan 52567, each subsequent SIRT update took about 0.53 s on V100S and 0.125 s on Blackwell with either exterior setting. MLEM includes the nonnegative estimate in each Poisson update |
| Bracketing flat fields (`flat_weights="views"`) | Halves RMS error on stage-shadowed DIAD flats while leaving clean scans unchanged. Beat position interpolation in 618 of 1,056 fault simulations (355 ties, 83 losses) | Adds ~2 s on an 8,000-view DIAD scan. Worst loss (0.34 SD) occurs under broad shadows with little open beam |
| Ring correction (`Rings()`) | Halves median fine-ring RMS on DIAD half-turns (0.29 → 0.13) and I13 full-turns (0.27 → 0.14). Alters off-axis structure far less than Algotom 1.7 | Adds ~10 s on a DIAD half turn (and ~20 s on a 360°-relabeled DIAD timing control) on V100S, with ~15 MiB incremental peak VRAM over no correction. Swirls remain; features within 15 px of the axis are ambiguous with detector offsets |

### Correcting a raw scan on its own

DIAD `k11-52567` (8,000 views of 2,160 × 2,560 uint16 counts, 88 GB; corrected line integrals 177 GB) ran on four V100S, 40 cores, and 120 GB of RAM, holding the corrected scan in a temporary file on Diamond's GPFS staging area as in a Studio job. Flat weights came from the views.

`Frames.corrected(Rings())`, the call a Studio or MCP `correct` job makes, took 102.7 s:

| Stage | Time (s) |
| --- | ---: |
| Flat and dark fields, flat weights from the views | 6 |
| Ring fit on blocks of rows (reads the counts once) | 23 |
| Calibration, log and ring inversion by views (reads the counts again, writes the result) | 73 |

Across ten full runs the ring fit took 23–70 s, depending on how much of the file the node's GPFS cache already held. On the same node type, reading the counts alone took 24.7 s, writing a 165 GiB file alone 39.2 s, and both together 44.9 s.

| Correction of `k11-52567` | Time (s) |
| --- | ---: |
| Ring correction in Python | 102.7 |
| Ring correction through Studio's worker | 111 |
| Ring correction on the CLI, then saving 177 GB | 124 + 38 |
| Flat, dark, and log only | 80 |
| Ring correction with 2×2 binning | 114 |
| Zinger and ring correction | 139 |
| Ring correction and view rejection | 295 |

`RejectViews` needs every corrected view before it can choose, so with it the corrected stack is written first; the ring fit, the ring inversion, the selection statistic, and the copy of the kept views each read it back.
