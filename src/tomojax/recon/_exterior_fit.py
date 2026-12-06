"""Fit a coarse volume to the physical measured and continued ray intervals."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
import hashlib
import math
import pickle
import sys
import threading
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from tomojax._typed_arrays import (
    Float32Array,
    Float64Array,
    max_float,
    numpy_float32_array,
    numpy_float64_array,
)
from tomojax.core import checkpoint
from tomojax.core.geometry.cone import cone_parts
from tomojax.core.geometry.views import host_view_poses
from tomojax.core.host_volume import host_array
from tomojax.geometry import Detector, Geometry, Grid, ParallelGeometry

from .cgls import CGLSConfig, cgls

if TYPE_CHECKING:
    from numpy.typing import NDArray


def view_poses(geometry: Geometry, views: int) -> Float32Array:
    poses = host_view_poses(geometry, views)
    if poses is None:
        from tomojax.core.geometry.views import stack_view_poses

        poses = np.asarray(stack_view_poses(geometry, views))
    return numpy_float32_array(poses)


def view_stride(geometry: Geometry, grid: Grid) -> int:
    """Largest angular stride moving a corner by at most one auxiliary voxel between views."""
    if type(geometry) is not ParallelGeometry or len(geometry.angles) < 2:
        return 1
    gap = max_float(np.abs(np.diff(np.unwrap(np.deg2rad(geometry.angles)))))
    distance = 0.5 * math.hypot(grid.nx * grid.vx, grid.ny * grid.vy)
    return max(1, math.floor(min(grid.vx, grid.vy) / (distance * gap))) if gap else 1


class _Runtime(NamedTuple):
    native: bool


class _Fits:
    """Finished coarse fits, most recent last, named by the exact bytes of all they read.

    A fit is a pure function of its geometry, lattices, completed rows and devices,
    so a repeated solve of the same scan, a Studio trial or a worker request gets the
    coefficients a fresh fit would give. A coarse volume is at most a few tens of
    megabytes; the most recent ones are kept within ``budget`` bytes.
    """

    def __init__(self, budget: int) -> None:
        self.budget = budget
        self.entries: OrderedDict[bytes, tuple[Float32Array, bool]] = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key: bytes) -> tuple[Float32Array, bool] | None:
        with self.lock:
            found = self.entries.get(key)
            if found is not None:
                self.entries.move_to_end(key)
            return found

    def add(self, key: bytes, fit: tuple[Float32Array, bool]) -> None:
        fit[0].flags.writeable = False  # shared by every later solve
        with self.lock:
            self.entries[key] = fit
            while sum(kept.nbytes for kept, _ in self.entries.values()) > self.budget:
                self.entries.popitem(last=False)


_FITS = _Fits(256 << 20)


def _fit_key(
    geometry: Geometry,
    wide: Grid,
    detector: Detector,
    full: np.ndarray,
    config: CGLSConfig,
    *,
    native: bool,
    axial: bool,
) -> bytes:
    """A digest of every input of a coarse fit, including the devices and kernels it runs on."""
    settings = (
        geometry,
        wide,
        detector,
        config,
        native,
        axial,
        _runtime(native=native),
        full.shape,
        full.dtype.str,
    )
    digest = hashlib.sha256(pickle.dumps(settings, protocol=5))
    digest.update(memoryview(np.ascontiguousarray(full)).cast("B"))
    return digest.digest()


def _runtime(*, native: bool) -> tuple[object, ...]:
    """The device a fit runs on and the settings that pick its kernels.

    A native fit runs on the CuPy device and must not start JAX; any other fit runs
    in JAX, whose devices it starts anyway.
    """
    settings: tuple[object, ...] = ()
    if "jax" in sys.modules:
        import jax

        settings = (str(jax.config.jax_default_device), str(jax.config.jax_platforms))
    if native:
        from ._cgls_cuda import array_module, native_device

        cp = array_module()
        with native_device(cp) as device:
            return (*settings, cp.cuda.runtime.getDeviceProperties(device.id)["name"])
    import jax

    from tomojax.core.cone import use_cuda_cone

    kinds = [device.device_kind for device in jax.devices()]
    return (*settings, jax.default_backend(), kinds, use_cuda_cone())


def _fit(
    geometry: Geometry,
    wide: Grid,
    detector: Detector,
    full: np.ndarray,
    config: CGLSConfig,
    *,
    native: bool,
    axial: bool,
) -> tuple[Float32Array, bool]:
    """Resume the coarse fit independently and retain its finished coefficients for the fine fit."""
    with checkpoint.scope("continued-exterior"), checkpoint.loop("volume") as fitted:
        if fitted.saved is not None:
            return fitted.saved.arrays[0], native and fitted.saved.scalars(_Runtime).native
        stride = view_stride(geometry, wide)
        if isinstance(geometry, ParallelGeometry) and stride > 1:
            geometry = replace(geometry, angles=np.asarray(geometry.angles)[::stride])
            full = np.ascontiguousarray(full[::stride])
        key = _fit_key(geometry, wide, detector, full, config, native=native, axial=axial)
        if (found := _FITS.get(key)) is None:
            found = _solve(geometry, wide, detector, full, config, native=native, axial=axial)
            _FITS.add(key, found)
        fitted.save((found[0],), _Runtime(found[1]))
        return found


def _solve(
    geometry: Geometry,
    wide: Grid,
    detector: Detector,
    full: np.ndarray,
    config: CGLSConfig,
    *,
    native: bool,
    axial: bool,
) -> tuple[Float32Array, bool]:
    """Fit the coarse volume, and whether native kernels reproject it as they fitted it."""
    from tomojax.geometry.detector_grid import detector_grid_from_geometry_inputs

    if axial:
        from ._exterior_cuda import axial_fit

        return axial_fit(view_poses(geometry, len(full)), wide, detector, full, config), native
    reconstruction, info = cgls(
        geometry,
        wide,
        detector,
        full,
        config=config,
        det_grid=detector_grid_from_geometry_inputs(detector, geometry),
    )
    if native and cone_parts(geometry, detector) is not None:
        from tomojax.core.cone import use_cuda_cone

        # Reproject the reference cone iterate with the same native kernel.
        # Its CGLS reductions determine the fitted low-frequency background.
        native = use_cuda_cone()
    else:
        native = info.get("execution_backend") == "cupy"
    return numpy_float32_array(reconstruction), native


def fitted_columns(first: int, stop: int, nu: int, edge: int | None) -> slice:
    """Measured and continued columns that enter the physical least-squares fit."""
    return slice(first if edge == 1 else 0, stop if edge == 0 else nu)


def _crop(detector: Detector, support: NDArray[np.bool_]) -> tuple[Detector, slice]:
    selected = np.flatnonzero(support)
    first, stop = selected.item(0), selected.item(-1) + 1
    center = detector.center[0] + (first + stop - detector.nu) * detector.du / 2
    return replace(detector, nu=stop - first, center=(center, detector.center[1])), slice(
        first, stop
    )


@dataclass(frozen=True)
class CompletedRows:
    data: Float32Array
    unseen: NDArray[np.bool_]
    support: NDArray[np.bool_] | None

    def mass(self) -> Float64Array:
        """Positive attenuation on virtual rays that no voxel of the requested grid can reach."""
        observed = numpy_float64_array(
            np.sum(self.data, axis=-1, where=self.unseen, dtype=np.float64)
        )
        views = len(self.data)
        uncertainty: Float64Array | float = (
            np.sqrt(np.mean(np.diff(observed, axis=0) ** 2, axis=0) / (2 * views))
            if views > 1
            else 0.0
        )
        return np.maximum(
            np.mean(observed, axis=0, dtype=np.float64)
            - math.sqrt(2 * math.log(2 * views)) * uncertainty,
            0.0,
        )

    @property
    def planes(self) -> bool:
        """Whether each detector row is fitted as its own plane."""
        return self.support is not None and self.support.ndim == 2

    def fit(
        self,
        geometry: Geometry,
        wide: Grid,
        detector: Detector,
        config: CGLSConfig,
        *,
        native: bool,
        axial: bool,
    ) -> tuple[Float32Array, bool]:
        if self.support is None:
            return _fit(geometry, wide, detector, self.data, config, native=native, axial=axial)
        if self.support.ndim == 1:
            panel, columns = _crop(detector, self.support)
            return _fit(
                geometry, wide, panel, self.data[..., columns], config, native=native, axial=axial
            )
        # On a rolled axial full turn each physical height has a different
        # measured interval. Each plane is independent under rotation about z.
        plane = replace(wide, nz=1, vol_center=(0.0, 0.0, 0.0))
        panel = replace(detector, nv=1, center=(detector.center[0], 0.0))
        volume = host_array(wide.shape)
        for row in range(detector.nv):
            measured = self.support[row : row + 1].reshape(-1)
            if measured.any():
                chord, columns = _crop(panel, measured)
                with checkpoint.scope(f"exterior-chord-{row}"):
                    fitted, _ = _fit(
                        geometry,
                        plane,
                        chord,
                        self.data[:, row : row + 1, columns],
                        config,
                        native=native,
                        axial=native,
                    )
                volume[row] = fitted[0]
        return volume, native
