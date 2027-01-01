# Learned CT reconstruction with RAM 2

In this simulated scan, the watch moves by a few pixels during a half turn. Compare the teeth on the upper wheel before and after correcting the horizontal shift of each view.

![The CAD wheel train, a streaked reconstruction and the same scan reconstructed with estimated shifts. The estimates follow the simulated drift, jitter and slip over 120 views.](images/ram2-motion.png)

Both reconstructions use the same projections and the same pretrained [RAM 2](https://github.com/BlurLabsAI/blurlabs) weights. The only change is the geometry. Estimating the motion from the projections reduces the relative image error from **50.6% to 10.4%**.

RAM 2 uses the measurements, a model of how the scanner acquired them, and a noise estimate. TomoJAX supplies the forward projector and its exact transpose through [DeepInverse](pytorch.md#use-a-tomojax-projector-in-deepinverse). You can change the angles, detector or per-view poses and reuse the trained network.

## Set up the watch experiment

Work from the root of a [TomoJAX checkout](https://github.com/tristanmanchester/tomojax) on Linux with an NVIDIA GPU, CUDA 12 support and EGL. The figures used an 8 GB RTX 4070 Laptop GPU.

1. Request access to the [RAM 2 weights](https://huggingface.co/blurlabs/ram2).
2. Extract [Blender 4.5.14 for Linux x64](https://download.blender.org/release/Blender4.5/) under `.artifacts/tools/blender/`. The example runs `.artifacts/tools/blender/blender-4.5.14-linux-x64/blender` to build the watch.
3. Install the reconstruction tools and the gVXR simulator in separate environments with [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12 .artifacts/gvxr-env
uv pip install --python .artifacts/gvxr-env/bin/python gvxr==2.1.0 numpy==2.5.3

uv venv --python 3.12 .artifacts/ram2
source .artifacts/ram2/bin/activate
uv pip install --torch-backend cu128 '.[cuda12]' jax==0.11.2 \
  torch==2.10.0 torchvision==0.25.0 huggingface_hub \
  'deepinv @ git+https://github.com/deepinv/deepinv.git@79efc850f32a70867ce9ce80263876090ef160d3'
uv pip install --no-deps \
  'blurlabs @ git+https://github.com/BlurLabsAI/blurlabs.git@0c965c86d9a8c70e8eb58ecf37cc49ca111006f8'
hf auth login
```

Installing Blur Labs with `--no-deps` keeps the DeepInverse revision used for these figures. Run the Python blocks below in one session with the RAM 2 environment active. If you already have the weights, skip `hf auth login` and replace `"download"` with the path to `ram2.pth`.

## Reconstruct the moving watch

The [example](../examples/gallery/ram2_ct.py) simulates 120 parallel views of the [Calibre 11.5 movement](../bench/README.md#watch-movement-phantom) at 120 keV. The watch drifts, jitters and slips once. The scan records the nominal angles. The first call to `watch_scan()` builds the meshes in Blender and caches the simulated projections under `.artifacts/figures/watch/`. Keep the known shifts and CAD slice for scoring.

```python
import numpy as np
import torch
from blurlabs.models import RAM2
from examples.gallery.ram2_ct import error, watch_scan
from tomojax.torch import Projector

scan, reference, injected = watch_scan()
model = RAM2(pretrained="download").cuda().eval()

data = np.asarray(scan.projections)[:, 0, :]
y = torch.tensor(data, device="cuda")[None, None]
print(y.shape)  # torch.Size([1, 1, 120, 560])
```

[gVXR](../bench/phantoms/gvxr_transmission.py) traces 16 rays per detector pixel through the 3D meshes. Each line integral is the negative logarithm of their mean transmission. A separate [voxelizer](../bench/phantoms/mesh_voxels.py) computes the reference slice from the fraction of each voxel occupied by each material.

The two leading axes of `y` are batch and channel. Each of the 120 rows contains 560 line integrals. The simulation adds Gaussian noise with standard deviation 0.008 to these integrals. Set `rescale_inputs` to 0.34 mm⁻¹, near the attenuation of the brass wheels, to bring the image values into the model's training range.

```python
@torch.no_grad()
def reconstruct(geometry):
    physics = Projector(geometry).as_deepinv()
    torch.manual_seed(11)
    image = model(y, physics, sigma=0.008, rescale_inputs=0.34)
    return image[0, 0].cpu().numpy()

before = reconstruct(scan.geometry)
print(f"{error(before, reference):.1%}")  # 50.6%
```

The score is the L2 norm of the difference from the CAD slice divided by the L2 norm of that slice. It covers all 384 × 384 pixels. Lower is better.

## Estimate the motion from the sinogram

In a full-width parallel scan, the center of mass of a stationary object traces a sinusoid across the detector as the stage turns. A horizontal translation shifts the whole projection by the same amount. Fit the sinusoid and use the residual as the shift in detector pixels.

```python
columns = np.arange(data.shape[1]) - (data.shape[1] - 1) / 2
profiles = data.astype(float)
centroid = profiles @ columns / profiles.sum(axis=1)
phi = np.deg2rad(scan.angles)
basis = np.column_stack((np.cos(phi), np.sin(phi)))
coefficients = np.linalg.lstsq(basis, centroid, rcond=None)[0]
shift = centroid - basis @ coefficients

print(f"{np.sqrt(np.mean((shift - injected)**2)):.3f} pixels RMS")  # 0.098 pixels RMS
```

A change in the object origin also produces a sinusoid. The projections alone cannot distinguish that component of motion from a change of origin. The fit assigns it to the object position, and the simulator removes the same component from the shifts before simulating the scan.

TomoJAX stores translations in physical units. Multiply by the detector pitch to convert pixels to millimeters. The fourth column (`poses[:, 3]`) holds the horizontal translation.

```python
poses = np.zeros((len(shift), 6))
poses[:, 3] = shift * scan.detector.du
corrected = scan.with_poses(poses)
after = reconstruct(corrected.geometry)
print(f"{error(after, reference):.1%}")  # 10.4%
```

Compare the wheel teeth at a fixed intensity scale.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
for ax, image, title in zip(axes, [reference, before, after], ["CAD", "Before", "After"]):
    ax.imshow(image, origin="lower", cmap="gray", vmin=0, vmax=0.34)
    ax.set_title(title)
    ax.set_axis_off()
fig.savefig("watch-motion.png", dpi=160)
```

The second call to `reconstruct` uses the original `y`. TomoJAX moves the rays in the projector and its transpose, keeping each measurement on its original detector pixel. For a fixed axis offset, use [`tj.align(scan, fit="center")`](align-a-scan.md#the-rotation-center) and pass the fitted scan's geometry to `reconstruct`.

To refine the shifts with the reconstructed image held fixed, continue with [Refine motion with Adam](pytorch.md#refine-motion-with-adam) in the same session.

## Compare 45 views of a chip

Follow the thin copper tracks from the outer pads toward the center of the [TXJ100 package](../bench/phantoms/bga100/README.md). With one view every 4°, filtered backprojection (FBP) spreads streaks across the gaps between tracks. RAM 2 resolves individual connections through much of the routing layer.

![CAD copper tracks and three reconstructions from 45 views. FBP shows radial streaks, FISTA-TV separates the pads, and RAM 2 traces the narrow tracks toward the center.](images/ram2-routing.png)

Whole-slice error is **114.0%** for FBP, **27.3%** for FISTA-TV, and **13.7%** for RAM 2. The chip simulations use a 54 keV parallel beam. For FISTA with total variation regularization (FISTA-TV), the example runs 160 nonnegative updates at each of eight weights. It uses the CAD section to select the lowest-error result. The RAM 2 run uses the copper attenuation scale of 1.9 mm⁻¹.

### Keep the view count fixed and change the angles

With 72 views, compare a half turn with a 108° sweep. The sinograms at the top use the same angular scale. In the shorter sweep, the stage samples the available directions more densely. Follow the tracks at the upper left and lower right to see where the missing directions matter.

![Two sinograms and RAM 2 reconstructions of the same copper layer. Over 180° the image error is 11.4%. Over 108° some tracks fade into streaks and the error rises to 28.9%.](images/ram2-angles.png)

## Choose an intensity scale for several materials

A second watch section cuts through the mainspring at the top and the balance wheel at the lower left. Twelve gold timing screws surround the balance. Their attenuation at 120 keV is almost twelve times that of the mainspring alloy.

![The watch section and three reconstructions. The spring scale separates several coils in the upper barrel. The gold scale gives the lower whole-image error.](images/ram2-spring.png)

The two RAM 2 runs use the same 45 views. Setting `rescale_inputs` to the gold attenuation lowers the error from **51.3% to 25.2%**. The spring scale preserves more of the individual turns in the upper barrel. FISTA-TV gives the lowest whole-image error here at **22.0%**.

Use a common display window when choosing a scale. This figure shows 0 to 0.35 mm⁻¹ in all four panels and scores the original floating-point values.

## Measure a gas pocket as photon counts fall

The circled solder joint, H6, contains a gas pocket about 117 µm across. The two RAM 2 reconstructions use the same 120 angles and different incident photon counts per detector pixel.

![The CAD solder array and two RAM 2 images with enlarged views of H6. A dark round pocket is visible at 50,000 photons. At 1,500 photons the joint appears nearly uniform.](images/ram2-solder.png)

The gold bars span 100 µm. At 50,000 incident photons, 17.2% of detector readings were zero. At 1,500 photons, that fraction rose to 44.9%.

The example draws Poisson counts from the transmitted intensity. It uses half a count for zeros when taking the logarithm and passes RAM 2 a noise estimate for every ray. For a count `n`, the estimated standard deviation of the line integral is `1 / sqrt(max(n, 1))`.

To measure contrast, subtract the mean attenuation within 32 µm of the pocket center from the mean in a surrounding ring of radii 68 to 87 µm. Divide by the attenuation of solid solder. The CAD section gives 100% contrast. The reconstructions retain **83.7%** and **2.5%**, respectively.

## Reproduce the figures

Run the following commands from the checkout with the RAM 2 environment active. The first builds the chip meshes. The second generates all five figures. It uses seed 42 for watch jitter and seed 11 for measurement noise and RAM 2. Omit `--chip` to generate just the watch figures. For local weights, append `--weights /path/to/ram2.pth` to the second command.

```bash
uv run --no-project --python 3.12 --with trimesh==5.2.5 --with manifold3d==4.0.0 \
  --with shapely==2.2.0 --with mapbox-earcut --with scipy \
  bench/phantoms/bga100/model.py .artifacts/ram2-chip
python -m examples.gallery.ram2_ct .artifacts/ram2-figures --chip .artifacts/ram2-chip
```

For measured fan-beam data, run the [RAM 2 benchmark on 2DeteCT](../bench/README.md#pretrained-ram-2-on-2detect). It uses the same DeepInverse adapter with a single detector row and the scanner's source and detector distances.
