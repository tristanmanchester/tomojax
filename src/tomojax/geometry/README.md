# tomojax.geometry

`tomojax.geometry` describes a scan: the reconstruction `Grid`, the `Detector`,
the geometry classes `ParallelGeometry`, `LaminographyGeometry`,
`ConeGeometry` (with `ConeBeam`) and `ConeSegments`.

`tomojax.geometry.api` holds the expert helpers alignment, IO and the solvers
build on: calibration state (`CalibrationState`, `GeometryState`, `validate_calibration_gauges`),
axis poses and detector grids.

Import from these two modules, not from private implementation files.

## Start with a volume array

Use `Grid.from_shape` for a centered grid when you know the array shape and voxel pitches. Give both in array order, from the first axis to the last.

```python
import tomojax as tj

grid = tj.Grid.from_shape(shape=(8, 64, 96), spacing=(0.5, 0.2, 0.1))
assert grid == tj.Grid(96, 64, 8, 0.1, 0.2, 0.5)
```

This volume has eight slices spaced 0.5 units apart. Use the same length unit for detector pixels and voxels. To place the grid off center, use the constructor with `vol_origin` or `vol_center` in physical order.

## Frames and positive angles

Physical coordinates are `(x, y, z)`, independent of array storage order.
In the fixed detector frame, the unrotated detector columns (`u`) point along
`+x`, rows (`v`) along `+z`, and the beam travels towards `+y`. The cone source
is at `(0, -source_to_axis, source_height)` before detector/axis offsets.
`Grid(nx, ny, nz, vx, vy, vz)` takes counts and pitches in physical order. Projection arrays are
`(view, v, u)`.

Angles are in degrees and rotate the **object**, not the source/detector.
For an untilted axis, angle zero aligns object and detector-frame axes; positive
angles use the right-hand rule about `+z`: `+x` turns towards `+y`. Thus an
object point `(x, y, z)` has detector-frame horizontal coordinate
`x*cos(angle) - y*sin(angle)` before cone magnification and offsets. Looking
from `+z` towards the origin, positive rotation is counterclockwise.

For laminography or a tilted cone axis, angle zero includes the fixed alignment
`S` that maps the object's `+z` to the declared lab-frame rotation axis. The
world-from-object rotation is `S @ Rz(angle)`. Detector roll, pitch and yaw
change the detector axes, not the definition or sign of the view angle.

ASTRA and TIGRE keep the object fixed and move the source/detector. Exported
rays therefore use the inverse object pose: an object turn of `+angle` gives
a beam turn of `-angle`. `Scan.to_astra()` supplies the physical vectors; the
benchmark TIGRE adapter represents those same vectors as TIGRE's source,
detector offsets and intrinsic ZYZ angles. Do not negate stored scan angles
or mirror a sinogram in addition to this conversion.

![An axial point rotates counterclockwise from +x toward +y in lab coordinates. In object coordinates the beam rotates clockwise. A separate detector sketch shows the rotated cone pixel basis.](../../../docs/images/rotation-frames.svg)

## Single slices

A two-dimensional image has shape `(ny, nx)` and its sinogram `(view, nu)`.
With `grid.nz == detector.nv == 1`, `Projector`, `tj.project`, `tj.backproject`
and the PyTorch bridge accept these squeezed arrays. Their results have the
same rank as their inputs: a 2D image produces a 2D sinogram and its adjoint is
2D; explicit `(1, ny, nx)` and `(view, 1, nu)` inputs keep their singleton axes.
There is no separate 2D projector or interpolation rule.

`Scan` accepts a `(view, nu)` sinogram and stores it as `(view, 1, nu)`;
`tj.load` normalizes a single sinogram in the same way. A grid inferred from a
single detector row has one z slice. Explicit geometry remains authoritative.
The containers always have fixed rank: `Scan.projections` is `(view, v, u)` and
`Reconstruction.volume` is `(z, y, x)`. After reconstructing a single slice,
use `recon.volume[0]` for its `(y, x)` image. Saving, loading, corrections and
alignment therefore use the same array convention for 2D and 3D scans.
