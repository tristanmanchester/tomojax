# Find a misplaced rotation center

A sharp edge can split into two when the reconstruction uses the wrong rotation center. In this ten-minute exercise, you'll introduce a three-pixel error, estimate the center from the projections, and compare the result with the original object.

## Make a scan on the CPU

In a new directory on Linux or Apple silicon macOS, use [uv](https://docs.astral.sh/uv/) to install the CPU package and start Python.

```bash
uv venv --python 3.14
source .venv/bin/activate
uv pip install "tomojax[cpu]"
python
```

Run the Python blocks in order in the same session. The last block writes two PNG files in the current directory.

```python
from dataclasses import replace

import numpy as np
from PIL import Image
import tomojax as tj

scan, truth = tj.simulate("shepp", size=48, n_views=90)
print(scan.projections.shape, truth.shape)
print(scan.detector.center)
```

The first shape, `(90, 48, 48)`, describes 90 X-ray views with 48 detector rows and 48 columns each. The second, `(48, 48, 48)`, describes the simulated object, or *phantom*, in `(z, y, x)` order. We know the true center is `(0.0, 0.0)` because we made the scan.

![First projection of the phantom. The long axis is vertical and the center is brighter where more material lies along the beam.](images/tutorial-projection.png)

The first projection shows the object from one angle. The brightest pixels lie along rays that crossed the most attenuating material.

## Reconstruct the object

```python
reference = tj.reconstruct(scan)
print(reference.method)
```

TomoJAX chooses `fourier` for this parallel scan over half a turn. Each projection records how much material the X-rays crossed. Reconstruction combines the views to estimate how much each voxel contributed.

## Move the center three pixels

Keep the measured projections and change only the geometry. The horizontal detector pitch is one length unit per pixel, so an offset of 3 units corresponds to 3 pixels.

```python
detector = replace(scan.detector, center=(3.0, 0.0))
geometry = tj.ParallelGeometry(scan.grid, detector, scan.angles)
misplaced = tj.Scan(scan.projections, geometry)
blurred = tj.reconstruct(misplaced)
```

Reconstruction takes the supplied center as given. To estimate it from the views, fit the center and reconstruct the scan returned by the fit.

```python
fit = tj.align(misplaced, fit="center")
print(fit.scan.detector.center)
corrected = tj.reconstruct(fit.scan)
```

The first coordinate should be within 0.1 pixel of zero. On this scan the fit measures the center directly from the projections.

## Compare the slices

The simulation lets you measure the difference from the true object. Divide the size of the error by the size of the phantom so the result is independent of the attenuation scale.

```python
volumes = [np.asarray(r.volume) for r in (reference, blurred, corrected)]
errors = [np.linalg.norm(v - truth) / np.linalg.norm(truth) for v in volumes]
print(np.round(errors, 2))
```

Expect roughly `[0.11, 0.61, 0.11]`. The corrected reconstruction should come close to the original reconstruction. Even with the correct center, a finite set of views leaves some error.

Save the first projection and a strip of four central slices. All four slices use the same gray scale.

```python
projection = np.asarray(scan.projections[0])
slices = np.concatenate([np.asarray(v[24]) for v in [truth, *volumes]], axis=1)

def save_image(name, pixels, white):
    gray = np.clip(pixels * (255 / white), 0, 255).astype(np.uint8)
    image = Image.fromarray(gray)
    image.resize((image.width * 6, image.height * 6), Image.Resampling.NEAREST).save(name)

save_image("projection.png", projection, projection.max())
save_image("slices.png", slices, np.max(truth))
```

![Four central slices. The third has a smeared outer rim and a blurred central feature. Both sharpen after fitting the center in the fourth.](images/tutorial-slices.png)

Open `slices.png`. From left to right, the strip shows the phantom, the original reconstruction, the reconstruction with the misplaced center, and the corrected result. Follow the bright outer rim across the strip. It spreads out in the third panel and narrows again in the fourth.

On a real scan you rarely know the true object. Compare the same edges before and after the fit, then check another slice away from the middle. See [align a scan](align-a-scan.md) for other causes of doubled edges or [reconstruct a scan file](quickstart.md) to work with your own data.
