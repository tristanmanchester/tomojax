"""Translation patterns that can be exchanged for specimen depth on an oblique orbit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve1d
from scipy.special import softmax

from .depth_profile import PatchSpectrum


@dataclass(frozen=True)
class DepthReference:
    """Measured depth-shear directions and the detector axes fixing their coordinates."""

    shears: np.ndarray
    axis_weights: np.ndarray
    motion_sd: np.ndarray

    def columns(
        self, poses: np.ndarray, pitch: tuple[float, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Additional gauge tangents and constraints in the joint fit's native pixel units."""
        motion = shear_motion(poses[:, [0, 2], :3], self.shears, pitch)
        norms = np.sum(motion**2, axis=0)
        weights = np.divide(self.axis_weights, norms, out=np.zeros_like(norms), where=norms > 0)
        tangents = np.zeros((len(poses), 5, len(self.shears)))
        tangents[:, 3:5] = motion
        constraints = tangents.copy()
        constraints[:, 3:5] *= weights
        return tangents.reshape(len(poses) * 5, -1), constraints.reshape(len(poses) * 5, -1)


def shear_motion(panel: np.ndarray, shears: np.ndarray, pitch: tuple[float, float]) -> np.ndarray:
    """Project a change of directional layer depth onto each view's two translations."""
    xy = panel[:, :, :2]
    slope = np.linalg.solve(xy, panel[:, :, 2:])
    motion = (xy[:, None] @ shears @ slope[:, None])[..., 0].transpose(0, 2, 1)
    scale = np.array([1.0, pitch[0] / pitch[1]])
    motion = (motion * scale[None, :, None]).reshape(2 * len(panel), len(shears))
    rigid = (panel * scale[None, :, None]).reshape(-1, 3)
    motion -= rigid @ np.linalg.lstsq(rigid, motion, rcond=None)[0]
    return motion.reshape(len(panel), 2, len(shears))


def directional_curvature(
    frames: np.ndarray, panel: np.ndarray, v_over_u: float, noise: np.ndarray
) -> np.ndarray:
    """Measure which mixed spatial derivatives survive across the orbit.

    For two independent straight textures the second derivative along one
    texture and then the other vanishes, including where they cross. Finite
    marks and bonded junctions contribute to that derivative.
    """
    gram = np.zeros((3, 3))
    for scale in (1.5, 2.5, 4.0, 7.0):
        radius = round(4 * scale)
        if min(frames.shape[1:]) <= 2 * radius:
            continue
        x = np.arange(-radius, radius + 1)
        smooth = np.exp(-0.5 * (x / scale) ** 2)
        smooth /= smooth.sum()
        first = smooth * x / scale**2
        second = smooth * ((x / scale) ** 2 - 1) / scale**2
        second -= smooth * second.sum()
        filters = ((smooth, second), (first, first), (second, smooth))
        kernels = np.array([np.outer(y, u).ravel() for y, u in filters])
        covariance = kernels @ kernels.T
        interior = np.s_[radius:-radius:3, radius:-radius:3]
        for frame, transform, sd in zip(frames, panel, noise, strict=True):
            a, b = transform[0, :2]
            c, d = transform[1, :2] / v_over_u
            axes = np.array(
                [
                    [a * a, 2 * a * c, c * c],
                    [a * b, a * d + b * c, c * d],
                    [b * b, 2 * b * d, d * d],
                ]
            )
            # For a plane wave these rows give -sin(2φ), cos(2φ), 1 times its Laplacian.
            axes = np.stack((-2 * axes[1], axes[0] - axes[2], axes[0] + axes[2]))
            responses = np.array(
                [
                    convolve1d(convolve1d(frame, y, axis=0), u, axis=1)[interior].ravel()
                    for y, u in filters
                ],
                dtype=np.float64,
            )
            energy = responses @ responses.T / responses.shape[1] - sd**2 * covariance
            gram += scale**2 * axes @ energy @ axes.T
    return gram


def relative_trajectory(spectrum: PatchSpectrum, panel: np.ndarray) -> np.ndarray:
    """Register neighboring rectified views to measure the relative motion of the two axes."""
    selected = np.argsort(spectrum.power)[-512:]
    freq = spectrum.frequency[selected]
    wave = 2 * np.pi * freq
    values = spectrum.values[:, selected]
    cross = values * np.roll(values, 1, axis=0).conj()
    power = spectrum.power[selected]
    strength = np.divide(abs(cross), power, out=np.zeros_like(abs(cross)), where=power > 0)
    weights = np.minimum(1.0, strength)
    changes = np.zeros((len(values), 2))
    for step in range(10):
        weight = weights * np.exp(
            -((np.linalg.norm(freq, axis=1) / min(0.5, 0.05 * 1.6**step)) ** 4)
        )
        aligned = cross * np.exp(1j * (changes @ wave.T))
        hessian = np.einsum("nk,ki,kj->nij", weight * abs(cross), wave, wave)
        gradient = (weight * aligned.imag) @ wave
        changes -= (np.linalg.pinv(hessian, rcond=1e-6) @ gradient[:, :, None])[:, :, 0]
    position = np.cumsum(changes - changes.mean(axis=0), axis=0)
    apparent = (panel[:, :, :2] @ position[:, :, None])[:, :, 0].ravel()
    rigid = panel[:, :, :3].reshape(-1, 3)
    return (apparent - rigid @ np.linalg.lstsq(rigid, apparent, rcond=None)[0]).reshape(-1, 2)


def axis_reference(
    angles: np.ndarray, apparent: np.ndarray, pattern: np.ndarray
) -> tuple[np.ndarray, float]:
    """Average the two axis references under their independently measured motion powers."""
    n = len(angles)
    harmonic = np.exp(-2j * angles) * (2 / n)
    measured, response = harmonic @ apparent, harmonic @ pattern
    # The shear occupies the second angular harmonic. Its own power cannot tell
    # which axis moved. The other harmonics supply plausible variances for each.
    power = abs(np.fft.rfft(apparent, axis=0) * (2 / n)) ** 2
    floor = np.median(power[n // 4 :], axis=0) / (2 * np.log(2))
    variances = power[np.r_[1, 3 : min(len(power), 13)]] / 2 + np.maximum(
        floor, np.finfo(float).eps
    )
    u, v = np.meshgrid(variances[:, 0], variances[:, 1])
    precision = 1 / np.column_stack((u.ravel(), v.ravel()))
    information = precision * abs(response) ** 2
    total = information.sum(axis=1)
    if not np.any(total):
        return np.full(2, 0.5), 0.0
    score = precision @ (measured * response.conj()).real
    mean = -score / total
    log_weight = np.log(precision).sum(axis=1) - 0.5 * (
        np.log(total) + precision @ abs(measured) ** 2 + score * mean
    )
    weight = softmax(log_weight)
    sd = np.sqrt(weight @ (1 / total + (mean - weight @ mean) ** 2))
    return weight @ (information / total[:, None]), float(
        sd * np.sqrt(np.mean(np.sum(pattern**2, axis=1)))
    )


def depth_reference(
    spectrum: PatchSpectrum,
    frames: np.ndarray,
    panel: np.ndarray,
    lab: np.ndarray,
    noise: np.ndarray,
    pitch: tuple[float, float],
    native: tuple[float, float],
) -> DepthReference:
    """Find unresolved shears and choose a reproducible motion reference along them."""
    gram = directional_curvature(frames, panel, pitch[1] / pitch[0], noise)
    eig, directions = np.linalg.eigh(gram)
    basis = np.array([[[1, 0], [0, -1]], [[0, 1], [1, 0]], [[0, 1], [-1, 0]]])
    shears = np.einsum("jh,jab->hab", directions[:, (eig <= 0) & (eig[-1] > 0)], basis)
    weights = np.empty((2, len(shears)))
    sd = np.empty(len(shears))
    if len(shears):
        apparent = relative_trajectory(spectrum, panel) * pitch[0]
        # The rectified trajectory was projected into physical panel axes; return it to lab axes.
        relative = lab[:, :, :3] @ panel[:, :, :3].transpose(0, 2, 1)
        apparent = (relative @ apparent[:, :, None])[:, :, 0] / np.array(native)
        motions = shear_motion(lab[:, :, :3], shears, native)
        slopes = np.linalg.solve(lab[:, :, :2], lab[:, :, 2:3])[:, :, 0]
        angle = np.arctan2(slopes[:, 1], slopes[:, 0])
        for j in range(len(shears)):
            weights[:, j], sd[j] = axis_reference(angle, apparent, motions[:, :, j])
    return DepthReference(shears, weights, sd)
