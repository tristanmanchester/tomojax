# Differentiable projection in PyTorch

Use `tomojax.torch.Projector` to differentiate a projection loss with respect to the volume, the motion of each view, or both. The volume gradient uses the exact transpose of the forward projector. PyTorch and JAX share CUDA tensor storage through DLPack.

Install `tomojax[cuda12]` and a CUDA build of PyTorch in the same environment. Import `tomojax` before the first JAX operation so JAX [allocates GPU memory on demand](large-scans.md#gpu-allocator). An explicit allocator setting takes precedence.

```python
import numpy as np
import torch
import tomojax as tj
from tomojax.torch import Projector

geometry = tj.ParallelGeometry(
    tj.Grid(64, 64, 64, 1.0, 1.0, 1.0),
    tj.Detector(64, 64, 1.0, 1.0),
    np.linspace(0, 180, 90, endpoint=False),
)
operator = Projector(geometry)
volume = torch.ones((64, 64, 64), device="cuda", requires_grad=True)
projections = operator(volume)            # (view, v, u)
loss = projections.square().mean()
loss.backward()                           # writes the volume gradient to volume.grad
backprojection = operator.adjoint(projections)
```

`Projector(geometry, grid=...)` accepts parallel, laminography, and cone-beam geometries, including calibrated poses, with an optional `grid=` override. Volumes use `(z, y, x)` order and all geometry lengths share one physical unit. For single-slice 2D problems (`grid.nz == 1` and `detector.nv == 1`), `Projector` also accepts 2D `(ny, nx)` volumes and `(views, nu)` projections. Both directions accept per-view corrections through [`poses=`](#refine-motion-with-adam).

Pass contiguous `float32` tensors on a CUDA device visible to JAX. Standard PyTorch allocations meet the 16-byte alignment requirement. For a strided or unaligned slice, use `tensor.clone(memory_format=torch.contiguous_format)`. The bridge packs strided upstream gradients automatically. Keep the inputs unchanged until backpropagation finishes.

![Warm loss and gradient times on one V100S. Torch takes 20.9 versus 17.3 ms on the small parallel grid and 860.0 versus 891.2 ms on the large cone grid.](images/torch-jax-times.png)

The [fixed-geometry benchmark](measurements.md#pytorch-bridge) measured relative differences of 7.2 × 10⁻⁸ to 7.3 × 10⁻⁷ between PyTorch and JAX volume gradients.

## Refine motion with Adam

Use `operator(volume, poses=q)` to fit motion against measured projections.
Pass a contiguous `(views, 6)` table on the same CUDA device as the volume.
Each row corrects one view of the geometry you passed to `Projector`.
A zero table keeps that geometry, including any calibration and motion it
already carries. The columns follow [`Scan.poses`](align-a-scan.md).

| Columns | Parameters | Units |
| --- | --- | --- |
| 0, 1, 2 | Object rotations α, β, φ | Degrees |
| 3, 4, 5 | Lab translations x, z, y | Geometry length unit |

For each view, the new rotation is `R @ Ry(β) @ Rx(α) @ Rz(φ)`, where `R` is the rotation in the constructor geometry. Translations add in the lab frame. To replace the entire correction table, use `scan.with_poses(table)` and construct a projector from the resulting geometry.

The [moving watch](learned-reconstruction.md#estimate-the-motion-from-the-sinogram)
has a horizontal shift estimate for each view. Continue that example with
the original `scan`, the centroid estimates `shift` in pixels, and the RAM 2
image `after`. Hold the image fixed while Adam updates just the shifts.

```python
watch_operator = Projector(scan.geometry)
image = torch.as_tensor(after, dtype=torch.float32, device="cuda").contiguous()
measured = torch.as_tensor(data, dtype=torch.float32, device="cuda").contiguous()
dx = torch.nn.Parameter(torch.tensor(shift, dtype=torch.float32, device="cuda"))
optimizer = torch.optim.Adam([dx], lr=0.02)

def pose_table(dx):
    zero = torch.zeros_like(dx)
    return torch.stack([zero, zero, zero, dx * scan.detector.du, zero, zero], dim=1)

for _ in range(32):
    optimizer.zero_grad()
    prediction = watch_operator(image, poses=pose_table(dx))
    loss = (prediction - measured).square().mean()
    loss.backward()
    optimizer.step()

refined = scan.with_poses(pose_table(dx).detach().cpu().numpy())
refit = reconstruct(refined.geometry)
rms = np.sqrt(np.mean((dx.detach().cpu().numpy() - injected) ** 2))
print(f"{rms:.3f} pixels RMS, image error {error(refit, reference):.1%}")
```

On this simulated watch, 32 Adam steps reduce the RMS shift error from **0.098 to 0.031 pixels**. Reconstructing with those shifts reduces the relative image error from **10.4% to 10.2%**. The optimization uses the measured projections and the fixed image. The injected shifts and CAD slice enter only when scoring the result.

Both `watch_operator(image, poses=q)` and `watch_operator.adjoint(measured, poses=q)`
give first-order gradients for the data and the pose table. The derivatives
use the interpolation cell and dominant ray axis selected by the forward
pass. Reuse the operator across updates to compile each direction once.
Omit `poses` for higher-order derivatives with respect to the image at fixed geometry.

## Use a TomoJAX projector in DeepInverse

Install [DeepInverse](https://github.com/deepinv/deepinv) alongside PyTorch.
Call `as_deepinv()` to get a `deepinv.physics.LinearPhysics` object.
For example, given the `operator` and `volume` above, add batch and channel axes
to apply the normal operator.

```python
physics = operator.as_deepinv()
x = volume[None, None]
y = physics.A(x)                 # (1, 1, 64, 90, 64)
normal = physics.A_adjoint(y)    # same shape as x
```

| Geometry | Image | Measurements |
| --- | --- | --- |
| One slice and one detector row | `(B, C, y, x)` | `(B, C, views, u)` |
| All other cases | `(B, C, z, y, x)` | `(B, C, v, views, u)` |

The measurement axes follow DeepInverse's `TomographyWithAstra` convention.
DeepInverse's 2D `Tomography` uses the opposite order for the last two axes.
Check the angle convention and scaling before reusing sinograms. TomoJAX
keeps physical line integrals and does not normalise the operator.

Use `operator.as_deepinv(poses=q)` to bind a pose table for a complete
reconstruction. Pass `poses=` to `physics.A` or `physics.A_adjoint` to
override it for one call. Pass `poses=None` to use the constructor geometry alone.
All batch members and channels share the table. The adapter packs strided or
misaligned images and sinograms on the GPU when needed. For
simulated measurements, pass a DeepInverse noise model to
`as_deepinv(noise_model=...)` and call `physics(x)`. The methods `A` and
`A_adjoint` always use the noise-free operator.

[Reconstruct a moving watch with RAM 2](learned-reconstruction.md) to see how
per-view poses change a learned reconstruction from the same measurements.

For a real-data example, the
[RAM 2 benchmark](https://github.com/tristanmanchester/tomojax/blob/main/bench/deepinv_ram.py)
passes measured 2DeteCT fan-beam sinograms to a pretrained 2D reconstructor.
