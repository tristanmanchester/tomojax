# tomojax.forward

## Purpose

`tomojax.forward` provides differentiable projection, projection-domain
residuals, and geometry-parameter reductions.

## Public API

From `tomojax.forward` (parallel-ray Joseph projection and fused pose derivatives):

- `project_joseph`
- `joseph_l2_value_and_grad`
- `joseph_pose_normal_equations`

From `tomojax.forward.api` (expert residual filtering and loss helpers, alongside the three Joseph functions above):

- `apply_residual_filter`
- `apply_residual_filter_schedule`
- `ResidualFilterConfig`
- `ResidualFilterKind`
- `ResidualFilterResult`
- `ResidualLossMode`
- `masked_whitened_residual`
- `pseudo_huber_loss`
- `pseudo_huber_weights`
- `residual_loss`
- `robust_residual_scale`
- `ResidualResult`

## Plane-sampled projection

`project_joseph(volume, poses, grid, detector, backend="jax")` exposes the
linear Joseph discretization the reconstruction solvers use.
Set `interpolation="cubic"` on either Joseph function for Keys cubic convolution
with parameter -1/2. The 4-by-4 transverse stencil has continuous first
coordinate derivatives and includes negative weights. It is more expensive and
can overshoot nonnegative data. Both models have matching CUDA volume/pose
derivatives and a matched volume transpose; dominant-axis switches remain
nonsmooth. To reconstruct with the cubic model, use
`CGLSConfig(interpolation="cubic")`.
By default it samples voxel-center planes along the dominant ray direction,
bilinearly interpolates the other two coordinates with zero extension, and multiplies by
physical path length between planes. Supply finite rigid world-from-object matrices `(views, 4, 4)`;
voxel origins and detector centers retain their physical units.

![A ray crosses voxel-center planes along the fastest-changing index coordinate. Each crossing has four bilinear weights scaled by the physical ray step; backprojection uses the same coefficients.](../../../docs/images/joseph-planes.svg)

The explicit `backend="cuda"` runs on NVIDIA CUDA and supports first-order
`jax.grad`, `jax.jvp`, `jax.jacfwd`, `jax.jacrev`, `jax.linearize`, transposing
that linearization, and `jax.vmap`. The input volume and geometry are retained
for reverse mode; the kernel recomputes sample derivatives without saving a
ray-by-plane tape. Use the JAX backend for higher derivatives; its reference
transpose also recomputes interpolation indices and weights per plane instead of
saving a ray-by-plane tape. Interpolation
knots for the linear model and dominant-axis changes are nonsmooth (one-sided
derivatives can differ across an axis switch, and the floor convention selects
the right cell at an integer knot); derivatives follow the branch selected at
the supplied pose and differentiate both the transverse interpolation weights
and the physical path length ([pose derivatives](../../../formal/README.md#pose-derivatives)).
Backend selection does not silently fall back.

For raw least squares, the fused operation avoids a separate projection pass
when computing pose gradients:

```python
import jax
from tomojax.forward import joseph_l2_value_and_grad, project_joseph

project = jax.jit(
    lambda volume, poses: project_joseph(volume, poses, grid, detector, backend="cuda")
)
loss_and_grad = jax.jit(
    lambda volume, poses, data: joseph_l2_value_and_grad(
        volume, poses, data, grid, detector, backend="cuda"
    )
)
prediction = project(volume, poses)
loss, (volume_grad, matrix_grad) = loss_and_grad(volume, poses, data)
```

The loss is `0.5 * sum((prediction - data)**2)`, without mean normalization,
masking, or fitted scale. To optimize rigid pose parameters, pull `matrix_grad`
through the function that builds your pose matrices; matrix entries themselves
are not unconstrained rigid-pose parameters. Other differentiable losses can
compose `project_joseph` with ordinary JAX operations. Joint alignment uses the
same Joseph plane-sampling model (selecting cubic interpolation by default for
parallel-ray angle fits involving `tilt`, `roll`, or `rotations`, and linear
otherwise), without calling these fused functions directly.


`joseph_pose_normal_equations(volume, poses, pose_directions, data, grid, detector,
backend="cuda", interpolation="cubic")` computes per-view raw least-squares
loss, parameter gradient, Gauss–Newton matrix and residual images. Supply
`pose_directions` as `(views, 4, 4, P)`, for 1–16 matrix-pose directions in your
parameter units. For a function `make_pose(parameters, nominal_pose)`,
`jax.vmap(jax.jacfwd(make_pose))(parameters, nominal_poses)` provides those
directions. The outputs have shapes `(views,)`, `(views, P)`, `(views, P, P)`
and `(views, nv, nu)`.

The CUDA kernel computes the small normal matrices directly while traversing
planes. It retains a residual for line search, without storing a full projection
Jacobian or a ray-by-plane tape. This returns `J.T @ J`, not the full loss Hessian.
Damping, parameter steps, priors and gauge constraints remain caller choices.
Shared global parameters can sum these per-view contributions. CUDA supplies
first-order information; the ordinary JAX reference supports further AD.

## Dependencies

Allowed: `tomojax.core`, `tomojax.geometry`, `tomojax.motion`,
`tomojax.nuisance`, `tomojax.backends`.

Forbidden: private files from other modules, reconstruction/alignment
orchestration, CUDA fast paths without JAX-reference equivalence tests.

## Invariants

- Projection residuals support masks and robust whitening.
- Backend fast paths report provenance and compare against the reference path.
- Supported DOFs: nominal theta, theta scale/offset, per-view alpha/beta/phi
  residuals, detector u/v shift, detector roll, axis x/y tilt, per-view dx/dz.
- Detector roll applies around the zero-center detector plane; detector center
  offsets are independent.
- Axis rotations use the core rotation-axis pose convention: nominal axis from
  acquisition metadata, x/y setup corrections on top, `T_all` built with
  `axis_pose_stack`.
- Alpha/beta pose rotations compose after nominal axis/theta in object
  coordinates.
- Parallel laminography uses a tilted nominal rotation axis with the same
  projector.
- Residual filter policies: `raw`, `lowpass_gaussian`,
  `bandpass_difference_of_gaussians`.

## Tests

- `tests/test_product_surface.py` verifies the public module import surface.
- `tests/test_joseph_forward.py`, `tests/test_joseph_derivatives.py`,
  `tests/test_joseph_projector.py`, and `tests/test_formal_pose.py` cover the
  public plane model, independent physical matrices and finite differences,
  first-order transformations, CUDA equivalence, and the [formal proofs](../../../formal/README.md#pose-derivatives).
