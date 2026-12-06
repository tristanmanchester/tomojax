"""Measure short-lag detector motion independently of the attenuation image.

A local quadratic in projected corner travel predicts each exposure from the
same orbit. The residual measures detector translation and in-plane rotation.
A separate covariance for each exposure accounts for correlation within patches.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
import math
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, cg

from tomojax import progress
from tomojax.core.host_volume import usable_cores
from tomojax.core.robust import MAD_TO_SD

if TYPE_CHECKING:
    import jax

    from ._operators import Operators
    from ._pose import MotionPrior

SLAB_VIEWS = 32
MAX_REFERENCES = 49
_WIDTH = 1.5  # spatial derivative width, in working detector pixels


def _reference(pixels: np.ndarray, positions: np.ndarray) -> sparse.csr_matrix:
    """Predict smooth motion with a quadratic through nearby measured geometry."""
    n = len(positions)
    with np.errstate(invalid="ignore"):
        distance = np.sqrt(np.mean(np.sum(np.diff(pixels, axis=0) ** 2, axis=-1), axis=-1))
    breaks = (np.diff(positions) <= 0) | ~(distance <= _WIDTH)
    path = np.r_[0.0, np.cumsum(np.where(breaks, 0.0, distance))]
    ends = np.r_[0, np.flatnonzero(breaks) + 1, n]
    indices, values, offsets = [], [], [0]
    radius = 1.5 * _WIDTH
    for start, stop in pairwise(ends):
        arc = path[start:stop]
        for j, center in enumerate(arc):
            left = np.clip(center - radius, arc[0], max(arc[0], arc[-1] - 2 * radius))
            lo, hi = np.searchsorted(arc, left), np.searchsorted(arc, left + 2 * radius, "right")
            # Bound work per view even if the detector stands still for thousands of frames.
            nodes = np.linspace(lo, hi - 1, min(MAX_REFERENCES, hi - lo)).round().astype(int)
            if len(nodes) > 3:
                u = (arc[nodes] - center) / radius
                weights = np.linalg.pinv(np.column_stack((np.ones_like(u), u, u * u)))[0]
            else:
                nodes, weights = np.array([j]), [1.0]
            indices.extend(start + nodes)
            values.extend(weights)
            offsets.append(len(indices))
    return sparse.csr_matrix((values, indices, offsets), shape=(n, n))


def _normal(
    columns: np.ndarray, residual: np.ndarray, mass: np.ndarray, tiles: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Robust optical shift and sandwich covariance with independent detector patches."""
    n = len(columns)
    z = columns.astype(np.float64).reshape(n, 3, -1)
    r = residual.reshape(n, -1)
    base = mass.reshape(n, -1)
    weight = base
    observed = base > 0
    complete = observed.all()
    # With no observed pixels the normal matrix and patch scores are zero.
    # Give the MAD a defined sample in that case as well.
    observed[~observed.any(axis=1), 0] = True
    floor = np.maximum(np.finfo(np.float32).eps * np.max(np.abs(r), axis=1), np.finfo(float).eps)
    for iteration in range(3):
        gram = (z * weight[:, None]) @ z.transpose(0, 2, 1)
        inv = np.linalg.pinv(gram, rcond=1e-10, hermitian=True)
        shift = inv @ (z @ (r * weight)[:, :, None])
        err = r - (shift.transpose(0, 2, 1) @ z)[:, 0]
        if complete:
            mad = np.median(np.abs(err - np.median(err, axis=1, keepdims=True)), axis=1)
        else:
            samples = np.where(observed, err, np.nan)
            mad = np.nanmedian(
                np.abs(samples - np.nanmedian(samples, axis=1, keepdims=True)), axis=1
            )
        sigma = np.maximum(MAD_TO_SD * mad, floor)
        if iteration < 2:
            weight = base / np.maximum(1, np.abs(err) / (1.5 * sigma[:, None]))
    # Accumulate the three patch scores for every view in one reduction.
    index = tiles + 36 * np.arange(n)[:, None]
    weighted = weight * err
    scores = np.stack(
        [
            np.bincount(index.ravel(), (row * weighted).ravel(), minlength=36 * n).reshape(n, 36)
            for row in z.transpose(1, 0, 2)
        ],
        axis=1,
    )
    covariance = inv @ (scores @ scores.transpose(0, 2, 1) + gram * sigma[:, None, None] ** 2) @ inv
    observable = inv @ gram
    return shift[:, :, 0], covariance, (observable + observable.transpose(0, 2, 1)) * 0.5


def registration_workspace(views: int, area: int, gathered: int, threads: int) -> tuple[int, int]:
    """Workers and simultaneous bytes for filtered panels and their optical derivatives."""
    slab = min(SLAB_VIEWS, views)
    scratch = 4 * area * (3 * (gathered + slab) + 16 * slab)
    workers = min(threads, max(1, (512 << 20) // scratch), math.ceil(views / slab))
    return workers, workers * scratch


def _shifts(
    data: np.ndarray, weight: np.ndarray | None, ref: sparse.csr_matrix, pitch: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit detector u/v shifts and rotation about the beam in bounded, independent slabs."""
    n, h, w = data.shape
    v, u = np.ogrid[:h, :w]
    trim = min(math.ceil(2 * _WIDTH), (min(h, w) - 1) // 2)
    s = slice(trim, -trim if trim else None, 2)
    tiles = (v * 6 // h * 6 + u * 6 // w)[s, s].ravel()
    v, u = v - (h - 1) / 2, u - (w - 1) / 2
    footprint = (0, _WIDTH, _WIDTH)

    def slab(start: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        progress.check_canceled()
        end = min(start + SLAB_VIEWS, n)
        rows = ref[start:end]
        ids, inverse = np.unique(np.r_[rows.indices, np.arange(start, end)], return_inverse=True)
        gather = sparse.csr_matrix(
            (rows.data.astype(np.float32), inverse[: rows.nnz], rows.indptr),
            shape=(end - start, len(ids)),
        )
        den = None if weight is None else gaussian_filter(weight[ids], footprint, mode="nearest")
        signal = data[ids] if weight is None else data[ids] * weight[ids]
        signal = gaussian_filter(signal, footprint, mode="nearest")
        smoothed = (gather @ signal.reshape(len(ids), -1)).reshape(-1, h, w)
        observed = signal[inverse[rows.nnz :]]
        mass = np.ones_like(observed) if weight is None else weight[start:end].copy()
        if den is not None:
            at = den[inverse[rows.nnz :]]
            observed = np.divide(observed, at, out=np.zeros_like(observed), where=at > 0)
            ref_mass = (gather @ den.reshape(len(ids), -1)).reshape(-1, h, w)
            inside = ref_mass > np.sqrt(np.finfo(np.float32).eps)
            smoothed = np.divide(smoothed, ref_mass, out=np.zeros_like(smoothed), where=inside)
            mass *= inside
        gu = np.gradient(smoothed, axis=-1) if w > 1 else np.zeros_like(smoothed)
        gv = np.gradient(smoothed, axis=-2) if h > 1 else np.zeros_like(smoothed)
        columns = np.stack(
            (-gu, -gv, (u * gv * (pitch[0] / pitch[1]) - v * gu * (pitch[1] / pitch[0])) * (2 / w)),
            axis=1,
        )
        delta = observed - smoothed
        count = np.maximum(mass.sum(-1, keepdims=True), np.finfo(np.float32).tiny)
        delta -= (delta * mass).sum(-1, keepdims=True) / count
        columns -= (columns * mass[:, None]).sum(-1, keepdims=True) / count[:, None]
        return _normal(columns[:, :, s, s], delta[:, s, s], mass[:, s, s], tiles)

    # Each simultaneous slab holds its own filtered panels. Bound the total on
    # large hosts as well as respecting Slurm's CPU affinity.
    starts = range(0, n, SLAB_VIEWS)
    largest = max(len(np.unique(ref[start : start + SLAB_VIEWS].indices)) for start in starts)
    # The filtered numerator and optional denominator coexist with the slab's
    # value, derivatives and FP64 normal-equation inputs.
    workers, _ = registration_workspace(n, h * w, largest, usable_cores())
    with ThreadPoolExecutor(workers) as pool:
        result = []
        for part in pool.map(slab, starts):
            progress.check_canceled()
            result.append(part)
    shift, covariance, observable = zip(*result, strict=True)
    return np.concatenate(shift), np.concatenate(covariance), np.concatenate(observable)


def _absolute_scales(
    error: np.ndarray, covariance: np.ndarray, power: np.ndarray, observable: np.ndarray
) -> np.ndarray:
    """Infer the absolute model's three motion SDs from the observable disagreements.

    In a textureless direction the panel measures no motion. Along the edge of
    a wire it measures one component of motion. P diag(s²) P.T gives the
    corresponding marginal variances for either case, with P the measured
    column-space projector. A Student t score gives crossing features bounded
    influence on the calibration of the entire scan.
    """
    factor = power[:, None, None] * observable**2
    measured = factor.sum(axis=-1) > np.finfo(float).eps
    if not np.any(measured):
        return np.zeros(3)
    coeff = factor[measured]
    noise = np.maximum(
        covariance.diagonal(axis1=1, axis2=2)[measured], np.finfo(np.float32).eps ** 2
    )
    scores = np.einsum("nij,nj->ni", observable, error)[measured] ** 2
    estimates = scores / coeff.sum(axis=-1)
    upper = float(estimates.max())
    if not upper:
        return np.zeros(3)
    lower = min(upper, np.finfo(np.float32).eps ** 2)

    def loss(log_variance: np.ndarray) -> tuple[float, np.ndarray]:
        variance = np.exp(log_variance)
        total = noise + np.sum(coeff * variance, axis=1)
        derivative = (1 - 4 * scores / (3 * total + scores)) / total
        return float(np.mean(np.log(total) + 4 * np.log1p(scores / (3 * total)))), (
            np.mean(coeff * derivative[:, None], axis=0) * variance
        )

    initial = np.log(np.clip(np.median(estimates), lower, upper))
    fit = minimize(
        loss,
        np.full(3, initial),
        jac=True,
        method="L-BFGS-B",
        bounds=[(np.log(lower), np.log(upper))] * 3,
        options={"gtol": 1e-8, "ftol": 1e-12},
    )
    return np.exp(0.5 * fit.x)


class _MotionNormal(LinearOperator):
    """I + S H.T W H S for a relative-motion likelihood and absolute pose SDs S."""

    def __init__(self, high: sparse.csr_matrix, precision: np.ndarray, scale: np.ndarray) -> None:
        self.high, self.precision, self.scale = high, precision, scale
        size = 3 * len(precision)
        super().__init__(np.dtype(np.float64), (size, size))

    def rhs(self, residual: np.ndarray) -> np.ndarray:
        weighted = np.einsum("nij,nj->ni", self.precision, residual)
        return ((self.high.T @ weighted) * self.scale).ravel()

    def _matvec(self, x: np.ndarray) -> np.ndarray:
        return x + self.rhs(self.high @ (x.reshape(-1, 3) * self.scale))


@dataclass(frozen=True)
class NeighborMotion:
    """Short-lag detector motion, its observed directions and its angular reference."""

    reference: sparse.csr_matrix
    shift: np.ndarray
    covariance: np.ndarray
    observable: np.ndarray
    shape: tuple[int, int]

    @classmethod
    def measure(
        cls,
        data: np.ndarray,
        weight: np.ndarray | None,
        pixels: np.ndarray,
        positions: np.ndarray,
        pitch: tuple[float, float],
    ) -> NeighborMotion:
        """Register each actual detector panel against neighboring exposures of the same orbit."""
        ref = _reference(pixels, positions)
        shift, covariance, observable = _shifts(data, weight, ref, pitch)
        return cls(ref, shift, covariance, observable, data.shape[1:])

    def _update(self, error: np.ndarray) -> np.ndarray:
        """Combine relative and absolute measurements in their estimated precision."""
        high = sparse.eye(len(error), format="csr") - self.reference
        squared = high.power(2)
        power = np.asarray(squared.sum(axis=1)).ravel()
        scale = _absolute_scales(error, self.covariance, power, self.observable)
        cov = self.covariance + np.eye(3) * np.finfo(np.float32).eps ** 2
        precision = self.observable @ np.linalg.pinv(cov, hermitian=True) @ self.observable
        n = len(error)
        base = np.asarray(squared.T @ precision.reshape(n, 9)).reshape(n, 3, 3)
        inv = np.linalg.inv(np.eye(3) + scale[:, None] * base * scale)
        pre = sparse.bsr_matrix((inv, np.arange(n), np.arange(n + 1)), shape=(3 * n, 3 * n))
        op = _MotionNormal(high, precision, scale)
        rhs = op.rhs(error)
        result, status = cg(op, rhs, M=pre, rtol=3e-6, callback=lambda _: progress.check_canceled())
        if status != 0:
            raise RuntimeError(
                f"relative detector motion solve did not converge (CG status {status})"
            )
        return result.reshape(-1, 3) * scale

    def combine(self, state: jax.Array, ops: Operators, prior: MotionPrior) -> jax.Array:
        """Map measured image motion back to the requested rigid coordinates on the actual rays."""
        import jax
        import jax.numpy as jnp

        # The eight-corner maps and the temporal solve are small host arrays;
        # the devices still hold the registered volume and the measured panels.
        with jax.default_device(jax.devices("cpu")[0]):
            predicted, axes = self._detector_map(jnp.asarray(np.asarray(state)), ops)
        relative = self._update(self.shift - predicted)
        local = np.einsum("nij,nj->ni", axes, relative)
        size = ops.parameters.local_size
        return prior.project_gauge(state.at[:size].add(jax.device_put(local.ravel(), state.device)))

    def _detector_map(self, state: jax.Array, ops: Operators) -> tuple[np.ndarray, np.ndarray]:
        """Predicted high-pass motion and the map from detector motion to active pose axes."""
        import jax.numpy as jnp

        from ._quadrature import detector_corners

        n, parameters = ops.n, ops.parameters
        rows = parameters.expand(state)
        nominal = jnp.asarray(np.asarray(ops.nominal)[:n], jnp.float64)
        scales = jnp.asarray(np.asarray(ops.scales)[:n], jnp.float64)
        frames = (
            None if ops.frames is None else jnp.asarray(np.asarray(ops.frames)[:n], jnp.float64)
        )
        d = ops.detector
        h, w = self.shape
        pitch = np.array([d.du * d.nu / w, d.dv * d.nv / h])

        def corners(q: jax.Array) -> np.ndarray:
            posed, panel = parameters.geometry(
                nominal,
                q,
                scales,
                detector=d,
                native=ops.native,
                frames=frames,
                detector_roll=ops.detector_roll,
                detector_pivot=ops.detector_pivot,
            )
            points = detector_corners(
                ops.grid, np.asarray(posed), None if panel is None else np.asarray(panel), 0.0
            )
            return (points - (d.center if panel is None else 0)) / pitch

        points = corners(rows)
        finite = np.all(np.isfinite(points), axis=(1, 2))
        points[~finite] = 0
        reference = (self.reference @ points.reshape(n, -1)).reshape(points.shape)
        # Linearized image motion (u, v, rotation about the central ray) at
        # all eight corners, including magnification and parallax for a cone.
        rigid = np.zeros((*points.shape, 3))
        rigid[:, :, 0, 0] = rigid[:, :, 1, 1] = 1
        rigid[:, :, 0, 2] = reference[:, :, 1] * (2 / w) * pitch[1] / pitch[0]
        rigid[:, :, 1, 2] = -reference[:, :, 0] * (2 / w) * pitch[0] / pitch[1]
        field = rigid.reshape(n, -1, 3)
        predicted = np.einsum(
            "nij,nj->ni", np.linalg.pinv(field), (points - reference).reshape(n, -1)
        )
        # A centered difference of the small rigid maps uses double precision.
        directions = []
        for j in range(parameters.nlocal):
            delta = np.sqrt(np.sqrt(np.finfo(float).eps))
            change = corners(rows.at[:, j].add(delta)) - corners(rows.at[:, j].add(-delta))
            change[~np.isfinite(change)] = 0
            directions.append(change.reshape(n, -1) / (2 * delta))
        jacobian = np.stack(directions, axis=-1)
        return predicted, np.linalg.pinv(jacobian, rcond=1e-8) @ field
