"""Exterior profiles for a Fourier slab, with two shared radial transforms on CUDA."""

from __future__ import annotations

from functools import lru_cache, partial
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np

from ._continuation import Continuation, Rows, radius_views, row_fits
from ._fourier_grid import radial_coefficients

if TYPE_CHECKING:
    from collections.abc import Callable

    import jax

    from tomojax.core.cuda_types import CuPyValue
    from tomojax.geometry import Detector


class FourierExterior:
    """Fit each slice's two exterior profiles in the scan's original view ordering."""

    def __init__(
        self,
        xp: ModuleType,
        detector: Detector,
        views: int,
        order: np.ndarray | None,
        flipped: np.ndarray | tuple[int, ...],
        nfft: int,
        *,
        edge: int | None = None,
    ) -> None:
        self.xp, self.nfft = xp, nfft
        idx = np.arange(views, dtype=np.intp)
        if edge is not None:
            # Measured sides are separate circles, each in directed view order.
            orbit = np.concatenate((idx[::2], idx[1::2]))
            circles = np.stack((orbit, orbit + views))
        else:
            # At the half-turn boundary +u continues into -u. An opposing
            # exposure swaps the two ends at its folded direction.
            swap = np.asarray(flipped, dtype=np.bool_)
            circles = np.concatenate(
                (np.where(swap, idx, idx + views), np.where(swap, idx + views, idx))
            )[None, :]
        self.circles: Rows = xp.asarray(circles)
        self.restore: Rows = xp.asarray(np.argsort(circles.ravel()))
        self.fits = row_fits(detector, edge=edge)
        self.detector = detector
        self.sharing: Rows = xp.asarray(radius_views(views, order))
        if xp is not np:
            phase, taper, _ = radial_coefficients(3 * detector.nu, 3 * nfft, detector.du)
            self.tail_phase: Rows = xp.asarray(phase, dtype=np.complex64)
            self.tail_taper: Rows = xp.asarray(taper, dtype=np.float32)

    def transform(
        self, raw: Rows, redundancy: Rows | None = None, *, jax_rows: bool = False
    ) -> tuple[CuPyValue, tuple[CuPyValue, ...], CuPyValue]:
        """Form the continued NumPy rows or the two CUDA spectra and their view amplitudes."""
        xp = self.xp
        measured = raw if redundancy is None else raw * redundancy
        if jax_rows:
            import jax

            with jax.enable_x64(True):
                arrays = (
                    raw,
                    self.sharing,
                    self.circles,
                    self.restore,
                    self.tail_taper,
                    self.tail_phase,
                )
                basis, amplitudes, mass = _device_exterior(
                    self.detector, self.nfft, edge=self.fits.edge
                )(*(jax.dlpack.from_dlpack(a) for a in arrays))
                return (
                    measured,
                    (xp.from_dlpack(basis), xp.from_dlpack(amplitudes)),
                    xp.from_dlpack(mass),
                )
        if xp is not np:
            basis, amplitudes, mass = _spectra(
                xp,
                self.fits,
                self.nfft,
                raw,
                self.sharing,
                self.circles,
                self.restore,
                self.tail_taper,
                self.tail_phase,
            )
            return measured, (basis, amplitudes), mass
        radius, low, high = _fit(xp, self.fits, raw, self.sharing, self.circles, self.restore)
        before, after = self.fits.tails(partial(xp.asarray, dtype=raw.dtype), low, high, radius)
        return xp.concatenate([before, measured, after], axis=-1), (), None


def _angular_mean(
    xp: ModuleType,
    circles: Rows,
    restore: Rows,
    low: np.ndarray | CuPyValue,
    high: np.ndarray | CuPyValue,
) -> tuple[np.ndarray | CuPyValue, np.ndarray | CuPyValue]:
    """Average each edge's continuation amplitudes over a sixteenth of the half turn.

    The Cartesian samples near zero frequency each take two views of the
    many that cross them, so a continuation whose amplitude scatters from
    view to view would reach the image as low-frequency error. Averaging
    over neighbouring views costs the image nothing it resolves in a term
    this smooth. The +u edge of the sorted half turn runs on into the -u
    edge at its start, and a view sorted from the opposing half turn has
    its edges exchanged.
    """
    views = int(low.shape[-2])
    reach = views // 32
    if reach == 0:
        return low, high
    edges = xp.concatenate((low[..., 0], high[..., 0]), axis=1)
    ring = edges[:, circles]
    ring = xp.concatenate((ring[..., -reach - 1 :], ring, ring[..., :reach]), axis=-1)
    summed = ring.cumsum(axis=-1, dtype=np.float64)
    window = 2 * reach + 1
    mean = xp.multiply(summed[..., window:] - summed[..., :-window], 1 / window).astype(low.dtype)
    ordered = mean.reshape(len(low), 2 * views)[:, restore]
    return ordered[:, :views, None], ordered[:, views:, None]


def _fit(
    xp: ModuleType, fits: Continuation, raw: Rows, sharing: Rows, circles: Rows, restore: Rows
) -> tuple[Rows, Rows, Rows]:
    first, last = raw[..., : fits.window], raw[..., -fits.window :]
    place = partial(xp.asarray, dtype=raw.dtype)
    radius = fits.radius(place, first[:, sharing], last[:, sharing])
    low, high = _angular_mean(xp, circles, restore, *fits.amplitudes(place, first, last, radius))
    return radius, low, high


def _spectra(
    xp: ModuleType,
    fits: Continuation,
    nfft: int,
    raw: Rows,
    sharing: Rows,
    circles: Rows,
    restore: Rows,
    taper: Rows,
    phase: Rows,
) -> tuple[Rows, Rows, Rows]:
    radius, low, high = _fit(xp, fits, raw, sharing, circles, restore)
    unit = xp.ones_like(radius)
    left, right = fits.tails(partial(xp.asarray, dtype=raw.dtype), unit, unit, radius)
    mass = (
        left.sum(axis=-1, dtype=np.float64) * low[..., 0]
        + right.sum(axis=-1, dtype=np.float64) * high[..., 0]
    )
    # Both profiles use the original, three-width centered coordinate.
    pair = xp.concatenate(
        [
            xp.pad(left, ((0, 0), (0, 0), (0, 2 * fits.nu))),
            xp.pad(right, ((0, 0), (0, 0), (2 * fits.nu, 0))),
        ],
        axis=1,
    )
    basis = xp.fft.rfft(pair * taper, n=3 * nfft) * phase
    return basis, xp.concatenate([low, high], axis=-1), mass


@lru_cache(maxsize=16)
def _device_exterior(
    detector: Detector, nfft: int, *, edge: int | None
) -> Callable[
    [jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array],
]:
    """Compile the complete edge fit once for device-resident corrected rows."""
    import jax
    import jax.numpy as jnp

    fits = row_fits(detector, edge=edge)

    @jax.jit
    def spectra(
        raw: jax.Array,
        sharing: jax.Array,
        circles: jax.Array,
        restore: jax.Array,
        taper: jax.Array,
        phase: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        basis, amplitudes, mass = _spectra(
            jnp, fits, nfft, raw, sharing, circles, restore, taper, phase
        )
        return jnp.asarray(basis), jnp.asarray(amplitudes), jnp.asarray(mass)

    return spectra
