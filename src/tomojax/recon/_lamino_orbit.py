"""The detector footprint and repeated Fourier observations of a tilted circular orbit."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from tomojax.core.geometry.views import host_view_poses
from tomojax.core.host_volume import store
from tomojax.core.multires import scale_grid
from tomojax.geometry import (
    Detector,
    Grid,
    LaminographyGeometry,
    RotationAxisGeometry,
    grid_volume_origin,
)
from tomojax.geometry.coverage import detector_axes, full_rotation

from ._fbp_weights import fbp_weights
from .fbp import bilinear_detector

if TYPE_CHECKING:
    from tomojax.geometry import ScanGeometry

    from .fista_tv import FISTAConfig


def circular_oblique(geometry: ScanGeometry, config: FISTAConfig) -> bool:
    """Whether a full tilted orbit supplies both observations of a measured frequency."""
    base = getattr(geometry, "base", geometry)
    if not (
        isinstance(base, LaminographyGeometry | RotationAxisGeometry)
        and config.tv_weight is None
        and config.iterations > 0
        and config.regularizer == "tv"
        and config.support is None
        and config.data_term == "absolute"
    ):
        return False
    if type(geometry) in {LaminographyGeometry, RotationAxisGeometry}:
        elevation = abs(base.rotation_axis()[1])
        return 1e-6 < elevation < 1 - 1e-6 and full_rotation(np.asarray(geometry.angles))
    # With per-view poses, test the physical ray orbit in the sample frame.
    # Only a circle gives the two equal-weight Fourier observations used below.
    rays = np.array([geometry.pose_matrix(i)[1][:3] for i in range(len(geometry.angles))])
    return bool(
        np.ptp(rays[:, 2]) < 2e-6
        and 1e-6 < abs(rays[0, 2]) < 1 - 1e-6
        and full_rotation(np.rad2deg(np.arctan2(rays[:, 0], rays[:, 1])))
    )


@dataclass(frozen=True)
class Band:
    core: range
    context: range
    output: slice
    selected: range
    blend: int

    def write(self, volume: np.ndarray, pixels: np.ndarray, previous: int) -> int:
        """Join neighboring solutions across one coarse cell on the native depth axis."""
        a, b = self.output.start, self.output.stop
        shared = max(0, min(b, previous) - a)
        if shared:
            heights = np.asarray(self.selected[:shared])
            phase = (heights - self.core.start + 0.5) / (2 * self.blend)
            weight = np.asarray(0.5 + 0.5 * np.sin(np.pi * phase), np.float32)[:, None, None]
            earlier = volume[a : a + shared]
            earlier += weight * (pixels[:shared] - earlier)
        store(volume[a + shared : b], pixels[shared:])
        return b


@dataclass(frozen=True)
class Orbit:
    pixels: np.ndarray
    detector: Detector
    panel: Detector
    wide: Grid
    factor: int

    @classmethod
    def for_scan(
        cls, geometry: ScanGeometry, grid: Grid, detector: Detector, *, exterior: bool
    ) -> Orbit:
        """Fit the coarse model on the physical rays between the two depth faces."""
        poses = host_view_poses(geometry, len(geometry.angles))
        if poses is None:
            poses = np.asarray(
                [geometry.pose_matrix(i) for i in range(len(geometry.angles))], np.float32
            )
        roll = float(getattr(geometry, "detector_roll", 0.0))
        c, s = detector_axes(roll)
        # Work in the physical pixel axes with the detector center at zero.
        pixels = poses.copy()
        relative = poses[:, (0, 2), :].copy()
        relative[:, :, 3] -= detector.center
        pixels[:, 0] = c * relative[:, 0] + s * relative[:, 1]
        pixels[:, 2] = -s * relative[:, 0] + c * relative[:, 1]
        panel = replace(detector, center=(0.0, 0.0))
        # Two or more native samples per coarse cell. Bound the number of cells
        # on a large detector and preserve all six grid faces for odd dimensions.
        factor = max(2, math.ceil(max(detector.nu, detector.nv, grid.nx, grid.ny, grid.nz) / 80))
        nu, nv = math.ceil(detector.nu / factor), math.ceil(detector.nv / factor)
        coarse = replace(
            detector,
            nu=nu,
            nv=nv,
            du=detector.du * detector.nu / nu,
            dv=detector.dv * detector.nv / nv,
        )
        wide = scale_grid(grid, factor)
        if exterior:
            xyz = np.array([grid.nx * grid.vx, grid.ny * grid.vy, grid.nz * grid.vz])
            center = np.asarray(grid_volume_origin(grid)) + (xyz - [grid.vx, grid.vy, grid.vz]) / 2
            radii = xyz[:2] / 2
            # A grazing ray may never reach a depth face. The continued-cylinder
            # model extends at most one detector width beyond either panel edge.
            reach = 1.5 * math.hypot(detector.nu * detector.du, detector.nv * detector.dv)
            for u in (-0.5, 0.5):
                for v in (-0.5, 0.5):
                    point = (u * panel.nu * panel.du - pixels[:, 0, 3, None]) * pixels[:, 0, :3] + (
                        v * panel.nv * panel.dv - pixels[:, 2, 3, None]
                    ) * pixels[:, 2, :3]
                    rays = pixels[:, 1, :3]
                    for face in center[2] + np.array([-0.5, 0.5]) * xyz[2]:
                        with np.errstate(divide="ignore", invalid="ignore"):
                            ends = (
                                point[:, :2]
                                + (face - point[:, 2, None]) * rays[:, :2] / rays[:, 2, None]
                            )
                        radii = np.maximum(
                            radii,
                            np.minimum(
                                np.nan_to_num(abs(ends - center[:2]), nan=reach).max(axis=0), reach
                            ),
                        )
            nx, ny = (
                max(1, min(320, math.ceil(2 * r / h)))
                for r, h in zip(radii, (wide.vx, wide.vy), strict=True)
            )
            wide = replace(
                wide,
                nx=nx,
                ny=ny,
                vx=2 * radii[0] / nx,
                vy=2 * radii[1] / ny,
                vol_origin=None,
                vol_center=tuple(center),
            )
        return cls(pixels, replace(coarse, center=(0.0, 0.0)), panel, wide, factor)

    def lateral_margin(self, grid: Grid, depth: int) -> tuple[int, int]:
        """Native cells traversed across a band, within the fitted exterior."""
        rays = self.pixels[:, 1, :3].astype(np.float64)
        pitch = np.array([grid.vx, grid.vy])
        lateral, vertical = abs(rays[:, :2]), abs(rays[:, 2:])
        slope = np.divide(
            lateral, vertical, out=np.where(lateral > 0, np.inf, 0), where=vertical > 0
        )
        travel = depth * grid.vz * slope.max(axis=0)
        # The coarse model and the output have the same lateral center. Keep
        # their common faces when exterior attenuation was declared zero.
        width = np.array([self.wide.nx * self.wide.vx, self.wide.ny * self.wide.vy])
        available = np.maximum(0, np.floor((width / pitch - [grid.nx, grid.ny]) / 2))
        mx, my = np.minimum(np.ceil(travel / pitch), available)
        return int(mx), int(my)

    def samples(self, n: int) -> int:
        """Number of views resolving one coarse cell across the background diameter."""
        return min(n, math.ceil(math.pi * max(self.wide.nx, self.wide.ny)))

    def sections(self, cfg: FISTAConfig, depth: int, requested: range) -> list[Band]:
        """Include every domain contributing to a requested plane, including the overlap."""
        from ._fista_axial import band_sections

        halo = max(2 * self.factor, cfg.tv_prox_iterations)
        cores = [core for core, _ in band_sections(depth, cfg, range(depth))]
        blend = min((self.factor + 1) // 2, min(map(len, cores)) // 2)
        bands = []
        for core in cores:
            left, right = core.start - blend, core.stop + blend
            a = max(0, -((requested.start - left) // requested.step))
            b = min(len(requested), -((requested.start - right) // requested.step))
            if a < b:
                context = range(max(0, core.start - halo), min(depth, core.stop + halo))
                bands.append(Band(core, context, slice(a, b), requested[a:b], blend))
        return bands

    def tangents(self) -> np.ndarray:
        """Signed filter direction and angular widths for the two Fourier observations."""
        weights = fbp_weights(self.pixels)
        params = weights.params[:, [0, 1, 5]].copy()
        params[:, 2] *= len(params) / (2 * np.pi)
        return params.astype(np.float32)


def probe_points(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """Stratify voxel centers over the grid and keep their six native neighbors."""
    shape = np.array([grid.nx, grid.ny, grid.nz])
    counts = np.minimum([12, 12, 64], np.maximum(shape - 2, 1))
    axes = [
        np.minimum(n - 1, (2 * np.arange(k) + 1) * max(n - 2, 1) // (2 * k) + int(n > 2))
        for n, k in zip(shape, counts, strict=True)
    ]
    z, y, x = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    offsets = np.concatenate((np.zeros((1, 3)), np.eye(3), -np.eye(3)))
    cells = np.stack((x, y, z), axis=-1)[..., None, :] + offsets
    points = np.clip(cells, 0, shape - 1) * [grid.vx, grid.vy, grid.vz] + grid_volume_origin(grid)
    return points.astype(np.float32), axes[2]


def sample_scores(
    images: jax.Array, pixels: jax.Array, points: jax.Array, detector: Detector
) -> jax.Array:
    """Sample each detector at physical probe points for the noise diagnostic."""
    xyz = points.reshape(-1, 3).T

    def sample(image: jax.Array, pose: jax.Array) -> jax.Array:
        uv = pose[jnp.asarray([0, 2]), :3] @ xyz + pose[jnp.asarray([0, 2]), 3, None]
        return bilinear_detector(
            image,
            uv[0] / detector.du + (detector.nu - 1) % 2 / 2,
            uv[1] / detector.dv + (detector.nv - 1) % 2 / 2,
        )

    return jax.vmap(sample)(images, pixels).sum(0).reshape(points.shape[:-1])


def quadrature_residual(
    data: jax.Array, tangents: jax.Array, detector: Detector, *, horizontal: bool
) -> jax.Array:
    """Difference the two angular observations using the sign of the Fourier ramp."""
    fu = jnp.fft.rfftfreq(detector.nu, detector.du)
    if horizontal:
        # DC and a self-conjugate Nyquist coefficient have no Hilbert partner.
        h = -1j * jnp.sign(fu) * jnp.sign(tangents[:, 0, None, None])
        result = jnp.fft.irfft(h * jnp.fft.rfft(data), n=detector.nu)
    else:
        fv = jnp.fft.fftfreq(detector.nv, detector.dv)
        along = tangents[:, 0, None, None] * fu + tangents[:, 1, None, None] * fv[:, None]
        result = jnp.fft.irfft2(-1j * jnp.sign(along) * jnp.fft.rfft2(data), s=data.shape[1:])
    return result * tangents[:, 2, None, None]
