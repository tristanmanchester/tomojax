"""Axial distributions of texture measured on a tilted parallel-ray orbit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal.windows import tukey
from scipy.stats import norm

# Quadrature over the measured transverse spectrum, stratified by its power.
SPECTRAL_SAMPLES = 192
PATCH_SIDE = 144
# Opposite-view matching. Texture is what remains after removing smooth projected mass on a
# scale this fraction of the shorter frame side. Every lag is a multiple of that scale: the
# misregistration tolerated across an epipolar line, and the shifts along the line whose
# correlation is the background for each depth.
TEXTURE_FRACTION = 0.03
EPIPOLAR_BAND = 0.4
BACKGROUND_SHIFTS = (-3.0, -2.0, -1.25, 1.25, 2.0, 3.0)
# Probability of reporting material at some depth where there is none.
FALSE_DEPTH_RATE = 1e-3


@dataclass(frozen=True)
class PatchSpectrum:
    """Fourier coefficients in sample-plane coordinates, one spectrum per measured view."""

    frequency: np.ndarray
    values: np.ndarray
    power: np.ndarray

    @classmethod
    def measure(
        cls,
        frames: np.ndarray,
        panel: np.ndarray,
        v_over_u: float,
        center: np.ndarray,
        width: float,
    ) -> PatchSpectrum:
        """Rectify the same patch of the nominal plane onto each physical detector."""
        count, rows, columns = frames.shape
        side = 2 * max(1, min(PATCH_SIDE // 2, int(width) // 2))
        y, x = np.mgrid[:side, :side] - (side - 1) / 2
        xy = np.stack((x + center[0], y + center[1])).reshape(2, -1)
        taper = tukey(side, 0.5)
        window = taper[:, None] * taper
        norm = window.sum()
        ky, kx = np.meshgrid(np.fft.fftfreq(side), np.fft.rfftfreq(side), indexing="ij")
        radius = np.hypot(kx, ky)
        # Exclude the window's central lobe and frequencies lost to rectification.
        resolved = (radius >= 2 / side) & (radius < 0.35)
        values = np.empty((count, np.count_nonzero(resolved)), np.complex64)
        for i, (frame, pose) in enumerate(zip(frames, panel, strict=True)):
            u, v = pose[:, :2] @ xy + pose[:, 3:4]
            sample = map_coordinates(
                frame, [v / v_over_u + (rows - 1) / 2, u + (columns - 1) / 2], order=1
            ).reshape(side, side)
            values[i] = np.fft.rfft2((sample - np.sum(sample * window) / norm) * window)[resolved]
        return cls(
            np.column_stack((kx[resolved], ky[resolved])), values, np.mean(abs(values) ** 2, axis=0)
        )

    def bounds(self, slopes: np.ndarray, span: float) -> np.ndarray:
        """Enclose 98% of the measured axial power, in survey detector pixels.

        A transverse frequency k observes the axial frequency q = k · B at ray
        slope B. A translation changes its phase. Its magnitude still measures
        the spread in depth. Estimate that spread independently on the two
        angular branches and place it at the peak of their coherent sum.
        """
        cdf = np.cumsum(self.power, dtype=np.float64)
        if not len(cdf) or cdf[-1] == 0:
            return np.array([-span, span]) / 2
        samples = (np.arange(SPECTRAL_SAMPLES) + 0.5) * cdf[-1] / SPECTRAL_SAMPLES
        modes, counts = np.unique(np.searchsorted(cdf, samples), return_counts=True)
        k = self.frequency[modes]
        q = slopes @ k.T
        step = 1.0 / max(1.0, np.max(abs(q)) / 0.49)
        # The survey measures a finite axial field. Its outer half estimates background.
        nz = 1 << max(1, int(np.ceil(np.log2(2 * span / step))))
        fq = np.fft.fftshift(np.fft.fftfreq(nz, step))
        z = (np.arange(nz) - nz // 2) * step
        field = np.flatnonzero(abs(z) < span / 2)
        curve = np.zeros(nz)
        branch = slopes[:, 1, None] * k[:, 0] - slopes[:, 0, None] * k[:, 1]
        for j, mode in enumerate(modes):
            plus = np.flatnonzero(branch[:, j] >= 0)
            minus = np.flatnonzero(branch[:, j] < 0)
            if min(len(plus), len(minus)) < 2:
                continue
            axial = q[:, j]
            low = max(axial[plus].min(), axial[minus].min())
            high = min(axial[plus].max(), axial[minus].max())
            use = np.flatnonzero((fq > low) & (fq < high))
            if len(use) < 3:
                continue
            window = np.sin(np.pi * (fq[use] - low) / (high - low))
            focus = np.zeros(nz, np.complex128)
            magnitudes = []
            for group in (plus, minus):
                take = group[np.argsort(axial[group])]
                coefficient = np.interp(fq[use], axial[take], self.values[take, mode])
                spectrum = np.zeros(nz, np.complex128)
                spectrum[use] = coefficient * window
                focus += np.fft.fftshift(np.fft.ifft(spectrum))
                spectrum[use] = abs(coefficient) * window
                magnitudes.append(np.fft.fftshift(np.fft.ifft(spectrum)))
            center = field[np.argmax(abs(focus[field]))] - nz // 2
            shared = (magnitudes[0] * magnitudes[1].conj()).real
            curve += (counts[j] / float(self.power[mode])) * np.roll(shared, center)
        power = np.maximum(0, curve[field] - np.median(curve[abs(z) >= span / 2]))
        if not power.any():
            return np.array([-span, span]) / 2
        return np.interp([0.01, 0.99], np.cumsum(power) / power.sum(), z[field])


def matched_depths(
    frames: np.ndarray, panel: np.ndarray, v_over_u: float, span: float
) -> tuple[float, float] | None:
    """Return the depth interval where opposite views of the same material line up.

    Mapping one view onto its opposite through the plane at depth zero leaves
    material at depth z displaced by z times a fixed detector vector, along the
    epipolar line. Material at depth z makes the two views correlate more at
    that lag than at nearby lags along the line, whether its texture is fine or
    coarse. The aliases of periodic texture move with the viewing angle and
    raise every lag alike. Depths are in survey detector pixels; None means no
    depth stands out from the background.
    """
    _, rows, columns = frames.shape
    azimuth = np.arctan2(panel[:, 0, 1], panel[:, 0, 0])
    turn = np.angle(np.exp(1j * (azimuth[None, :] - azimuth[:, None] - np.pi)))
    partner = np.argmin(abs(turn), axis=1)
    pairs = sorted({(min(i, j), max(i, j)) for i, j in enumerate(partner) if i != j})
    if len(pairs) < 3:
        return None
    scale = TEXTURE_FRACTION * min(rows, columns)
    texture = frames - gaussian_filter(frames, (0, scale, scale))
    window = tukey(rows, 0.3)[:, None] * tukey(columns, 0.3)[None]
    y, x = np.mgrid[:rows, :columns].astype(float)
    detector = np.stack((x - (columns - 1) / 2, (y - (rows - 1) / 2) * v_over_u)).reshape(2, -1)
    depth = np.arange(-np.floor(span / 2), np.floor(span / 2) + 1)
    shape = (2 * rows, 2 * columns)
    excess = np.empty((len(pairs), len(depth)))
    outside = np.zeros(len(depth), bool)
    for n, (i, j) in enumerate(pairs):
        plane = panel[j, :, :2] @ np.linalg.inv(panel[i, :, :2])
        shift = panel[j, :, 3] - plane @ panel[i, :, 3]
        step = np.linalg.solve(plane, panel[j, :, 2] - plane @ panel[i, :, 2])
        u, v = plane @ detector + shift[:, None]
        coordinates = [v / v_over_u + (rows - 1) / 2, u + (columns - 1) / 2]
        moved = map_coordinates(texture[j], coordinates, order=1).reshape(rows, columns)
        first, second = texture[i] * window, moved * window
        spectrum = np.conj(np.fft.rfft2(first, shape)) * np.fft.rfft2(second, shape)
        correlation = np.fft.fftshift(np.fft.irfft2(spectrum, shape))
        correlation /= np.sqrt(np.sum(first**2) * np.sum(second**2)) or 1.0
        # Lags in (row, column) pixels: along the epipolar line, shifted along it for the
        # background, and spread across it by the tolerated misregistration.
        along = np.array([step[1] / v_over_u, step[0]])
        unit = along / np.linalg.norm(along)
        across = np.array([-unit[1], unit[0]])
        shifts = scale * np.array((0, *BACKGROUND_SHIFTS))
        band = scale * EPIPOLAR_BAND * np.linspace(-1, 1, 7)
        lag = (
            depth[None, None, :, None] * along[:, None, None, None]
            + shifts[None, :, None, None] * unit[:, None, None, None]
            + band[None, None, None, :] * across[:, None, None, None]
        )
        # Compare lines only at depths where all of them lie inside the correlation.
        outside |= np.any(abs(lag) > np.array(shape)[:, None, None, None] / 2 - 1, axis=(0, 1, 3))
        values = map_coordinates(
            correlation, lag + np.array(shape)[:, None, None, None] / 2, order=1
        )
        lines = values.max(axis=-1)
        excess[n] = lines[0] - np.median(lines[1:], axis=0)
    depth, excess = depth[~outside], excess[:, ~outside]
    spread = excess.std(axis=0, ddof=1)
    score = excess.mean(axis=0) / np.where(spread > 0, spread, np.inf)
    # Neighbouring pairs see nearly the same views, so the scores of the depths,
    # most of them empty, calibrate the background instead of the pair count.
    middle = np.median(score)
    width = 1.4826 * np.median(abs(score - middle))
    found = depth[score - middle > norm.isf(FALSE_DEPTH_RATE / len(depth)) * width]
    return (float(found.min()), float(found.max())) if len(found) else None
