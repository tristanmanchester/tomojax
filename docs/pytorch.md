# Differentiable projection in PyTorch

Drop TomoJAX's exact-transpose CUDA projectors straight into any PyTorch training loop, unrolled network, or learned reconstruction pipeline. `tomojax.torch.Projector` wraps the CUDA forward and adjoint projectors as a native PyTorch autograd operator over DLPack with **zero host copies**, running at JAX kernel speed with `7 × 10⁻⁸` to `7 × 10⁻⁷` gradient agreement. Install `tomojax[cuda12]` alongside a matching CUDA build of PyTorch.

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
loss.backward()                           # exact transpose, not FBP
backprojection = operator.adjoint(projections)
```

`Projector(geometry, grid=...)` accepts parallel, laminography, and cone-beam geometries, including calibrated poses, with an optional `grid=` override. Volumes use `(z, y, x)` order and all geometry lengths share one physical unit. For single-slice 2D problems (`grid.nz == 1` and `detector.nv == 1`), `Projector` also accepts 2D `(ny, nx)` volumes and `(views, nu)` projections. Both `operator(volume)` and `operator.adjoint(projections)` support autograd with respect to tensor inputs (geometry and poses are fixed at construction).

Inputs must be contiguous CUDA `float32` tensors with 16-byte-aligned storage on a CUDA device visible to JAX; standard PyTorch allocations satisfy alignment, and `.clone()` fixes an unaligned slice view before passing it. Strided or broadcast upstream gradients from PyTorch are copied contiguous automatically for the backward pass. Do not modify an input tensor while a projection is running. Each direction compiles on its first call and reuses the compiled kernel thereafter.

![Warm loss and gradient times on one V100S. Torch takes 20.9 versus 17.3 ms on the small parallel grid and 860.0 versus 891.2 ms on the large cone grid.](images/torch-jax-times.png)

Both frameworks use the same TomoJAX kernels. Relative gradient differences ranged from 7.2 × 10⁻⁸ to 7.3 × 10⁻⁷. [rc20 timings and gradients](measurements.md#pytorch-bridge)

Because JAX and PyTorch share GPU memory, importing `tomojax` sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` (unless already set) so JAX allocates on demand instead of reserving 75% of the GPU up front. Import `tomojax` before JAX runs its first operation; see [GPU allocator](large-scans.md#gpu-allocator) and [PyTorch bridge measurements](measurements.md#pytorch-bridge) for details.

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

Each batch member and channel runs separately on the same geometry. The
adapter packs strided or misaligned inputs on the GPU when needed. For
simulated measurements, pass a DeepInverse noise model to
`as_deepinv(noise_model=...)` and call `physics(x)`. The methods `A` and
`A_adjoint` always use the noise-free operator.

For a real-data example, the
[RAM 2 benchmark](https://github.com/tristanmanchester/tomojax/blob/main/bench/deepinv_ram.py)
passes measured 2DeteCT fan-beam sinograms to a pretrained 2D reconstructor.
