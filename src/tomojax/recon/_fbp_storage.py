"""Where an FBP/FDK volume is made: on the device, or in host slabs."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
import logging
from typing import TYPE_CHECKING

from tomojax.core.projections import ProjectionSource

if TYPE_CHECKING:
    import jax.numpy as jnp
    import numpy as np

    from tomojax.core.host_volume import HostStack
    from tomojax.geometry import Detector, Geometry, Grid

    from .fbp import FBPConfig
    from .fdk import FDKConfig


def fbp_volume(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    projections: jnp.ndarray | np.ndarray | ProjectionSource,
    config: FBPConfig,
    det_grid: tuple[jnp.ndarray, jnp.ndarray] | None,
    out: HostStack | None,
    *,
    slab_planes: int | None = None,
) -> tuple[jnp.ndarray | HostStack, dict[str, object]]:
    """FBP (FDK for cone beams) and its record, in ``out`` or host slabs when too large.

    ``slab_planes`` fixes the depth of host FDK slabs; None sizes them from free memory.
    """
    from .fbp import fbp

    if out is not None and det_grid is not None:
        raise ValueError("host output does not support explicit detector grids")
    if (
        isinstance(projections, ProjectionSource)
        or out is not None
        or (det_grid is None and too_large_for_the_device(geometry, grid, config))
    ):
        volume = _host_fbp(
            geometry, grid, detector, projections, config, out=out, slab_planes=slab_planes
        )
        return volume, {"config": config, "host_slabs": True}
    volume = fbp(geometry, grid, detector, projections, config=config, det_grid=det_grid)
    return volume, {"config": config}


def first_device(cfg: object) -> AbstractContextManager[object]:
    """Make the configuration's first device the default, or leave JAX's own."""
    import jax

    from tomojax.core.devices import as_devices

    devices = as_devices(getattr(cfg, "devices", None))
    return jax.default_device(devices[0]) if devices else nullcontext()


def too_large_for_the_device(geometry: Geometry, grid: Grid, cfg: FBPConfig) -> bool:
    """Whether an FBP volume would take more than 40% of free device memory."""
    from tomojax.backends import device_free_memory_bytes

    # View-shared reconstruction holds the whole volume on every device.
    with first_device(cfg):
        free = device_free_memory_bytes()
    return needs_fbp_slabs(geometry, grid, free)


def needs_fbp_slabs(geometry: Geometry, grid: Grid, free: int | None) -> bool:
    """Use host slabs for a canonical detector when the volume exceeds its device budget."""
    return (
        not getattr(geometry, "detector_roll", 0)
        and free is not None
        and 4 * grid.nx * grid.ny * grid.nz > 0.4 * free
    )


def selected_slab(grid: Grid, index: int) -> tuple[Grid, int]:
    """The full solver's host slab containing an independent axial plane, and its z offset."""
    from dataclasses import replace

    from tomojax.geometry import grid_volume_origin

    from .fbp_host import axial_depth

    depth = axial_depth(grid.nz, None)
    first = index // depth * depth
    ox, oy, oz = grid_volume_origin(grid)
    slab = replace(
        grid,
        nz=min(depth, grid.nz - first),
        vol_origin=(ox, oy, oz + first * grid.vz),
        vol_center=None,
    )
    return slab, first


def check_host_fbp_samples(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    projections: jnp.ndarray | np.ndarray | ProjectionSource,
    cfg: FBPConfig,
    *,
    axial_index: int | None,
) -> None:
    """Check the measured rows each host slab will read, scanning overlapping windows once."""
    if not too_large_for_the_device(geometry, grid, cfg):
        return

    import numpy as np

    from tomojax.core.devices import as_devices
    from tomojax.core.geometry.cone import is_cone_beam
    from tomojax.core.geometry.views import stack_view_poses
    from tomojax.core.host_volume import gather_views

    from ._axial_slabs import independent_planes
    from ._host_arrays import check_measurements
    from .fbp_host import axial_depth, axial_row_starts, slab_layout

    poses = np.asarray(stack_view_poses(geometry, projections.shape[0]), np.float64)
    if is_cone_beam(geometry):
        from .fdk import host_slab_ranges, storage_rows

        slabs = host_slab_ranges(grid, as_devices(cfg.devices) or (None,), None)
        windows = [storage_rows(geometry, grid, detector, poses, lo, hi) for lo, hi in slabs]
    elif not getattr(geometry, "detector_roll", 0) and np.all(poses[:, 2, :3] == [0, 0, 1]):
        if axial_index is not None and independent_planes(geometry, grid, detector):
            grid, _ = selected_slab(grid, axial_index)
        depth = axial_depth(grid.nz, None)
        _, local, first, step, integer = slab_layout(grid, detector, depth, poses[:, 2, 3])
        starts = axial_row_starts(
            grid.nz, depth, detector.nv, local.nv, first, step, integer=integer
        )
        windows = [(row, min(row + local.nv, detector.nv)) for _, row, _ in starts]
    else:
        windows = [(0, detector.nv)]
    n, _, nu = projections.shape
    checked = 0
    for lower, upper in sorted(windows):
        start = max(lower, checked)
        if start < upper:
            # About 256 MiB of rows a read, so a mapped stack is read by position.
            group = max(1, (256 << 20) // (4 * (upper - start) * nu))
            for view in range(0, n, group):
                views = slice(view, view + group)
                rows = (
                    gather_views(projections, range(n)[views], slice(start, upper))
                    if isinstance(projections, np.ndarray)
                    else projections[views, start:upper]
                )
                check_measurements(rows, "fbp")
            checked = upper


def fdk_config(cfg: FBPConfig) -> FDKConfig:
    """FBP's filter, backend and devices for FDK on cone beams.

    FDK weights cone views exactly, so a constant ``scale`` is refused.
    """
    from tomojax.errors import InvalidParameter

    from .fdk import FDKConfig

    if cfg.scale is not None:
        raise InvalidParameter(
            "config.scale", "fbp: cone beams use FDK's exact view weights; leave scale as None"
        )
    return FDKConfig(
        exterior=cfg.exterior, filter=cfg.filter, backend=cfg.backend, devices=cfg.devices
    )


def _host_fbp(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    projections: jnp.ndarray | np.ndarray | ProjectionSource,
    cfg: FBPConfig,
    *,
    out: HostStack | None = None,
    slab_planes: int | None = None,
) -> HostStack:
    """Bounded slabs for either beam type, keeping the result on the host."""
    import numpy as np

    from tomojax.core.geometry.cone import is_cone_beam

    logging.getLogger(__name__).info(
        "Reconstructing %dx%dx%d in z-slabs on the host", grid.nx, grid.ny, grid.nz
    )
    if is_cone_beam(geometry):
        from .fdk import FDKHostConfig, fdk_into

        data = (
            projections
            if isinstance(projections, ProjectionSource)
            else np.asarray(projections, np.float32)
        )
        host = FDKHostConfig(slices_per_batch=slab_planes, fdk=fdk_config(cfg))
        return fdk_into(geometry, grid, detector, data, config=host, out=out)
    from .fbp_host import FBPHostConfig, fbp_into

    host = FBPHostConfig(fbp=cfg)
    # Slabs are not shared among devices; the first selected one does the work.
    with first_device(cfg):
        return fbp_into(geometry, grid, detector, projections, config=host, out=out)
