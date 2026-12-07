"""Each view's weights of its two bracketing flat sets, measured from the views.

Two flat sets around a run of views differ either because the illumination changed
between them or because one of them does not show the illumination the views had
(something stood in the beam while it was taken). The acquisition times cannot tell
these apart. With ``L = log(later) - log(earlier)`` and a view whose
illumination is ``earlier * exp(w L)``, ``log(view) - log(earlier) = w L - p`` for the
line integrals ``p``. The fine structure of ``L`` along detector columns is unrelated
to the object, so regressing the view on it over a neighborhood measures ``w`` there.

A sample of views gives ``w`` through the interval around each detector cell, fitted
as a line in the views' positions between the sets. The flat sets' own noise is in
``L`` and in no view: its expected products are subtracted, so a difference that is
only noise or smooth across columns carries no information and the weights stay those
of linear interpolation in position.

A smooth change in incident flux and a change in object attenuation enter the logged
view with opposite signs. Their absolute levels cannot be separated using this fit.
Columns with little evidence of a change in texture provide a reference for a gain
common to their detector row. Interpolate that gain by position. Without such a
reference the absolute gain is unresolved. Views transmitting more than the inferred
beam give a lower bound on its level, averaged over each detector row band.

The weights describe the remaining structure. Where they change along a row while the
sets differ, blending the sets would put a step in the flat that neither the views
nor the weights support (the far side of an edge that only one set has). A level
term removes that step: it keeps the blended flat where a set matches the views or
the views say nothing, and lets the level carry across where neither set matches.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, replace
from functools import partial
import logging
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from tomojax import progress

from ._batches import view_batches

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ._fields import CalibrationFrames, Fields
    from ._records import Json
    from ._steps import Step

    type _Plane[T: np.generic] = np.ndarray[tuple[int, int], np.dtype[T]]
    type _Stack[T: np.generic] = np.ndarray[tuple[int, int, int], np.dtype[T]]
    type _CellSums = np.ndarray[tuple[int, int, int, int], np.dtype[np.float32]]

LOG = logging.getLogger(__name__)

# Detector pixels along each side of a weight cell; a weight is fitted to the 3 x 3 cells about it.
_CELL = 16
# Columns of the running mean that the high-pass along a detector row removes.
_WIDTH = 15
# Cells each way of the window whose weights set the flat's level.
_BROAD = 4
# Cells each way whose views a cell's weights and levels depend on: one for its own fit, then
# the broad weights and the scatter about them.
_REACH = 1 + 2 * _BROAD
# A weight known only to lie between 0 and 1 has variance 1/12.
_PRIOR_PRECISION = 12.0
# Linear interpolation in position: none of the later set at the earlier one, all of it at itself.
_LINEAR = np.array([0.0, 1.0]).reshape(2, 1, 1)
# Median of a chi-square variable with one degree of freedom.
_CHI2_MEDIAN = 0.4549
_VIEW_BYTES = 128 * 2**20
# Detector rows a calibration measures at a time, so the first rows are corrected soon after it
# starts. Each band refits the _REACH cells either side of it: 48 cells redo at most 38% of
# their fit, and a 256-row band of output is measured with its margins in one band.
_BAND_ROWS = 768
# A change of the flat, in log, that the views' weights make and a reconstruction shows.
_MOVED = 0.01
# The share of the detector over which such a change is news about the acquisition.
_NEWS = 0.01


@dataclass(frozen=True)
class FlatWeights:
    """What the views show of the later flat set at both ends of each interval.

    ``ends`` has shape ``(sets - 1, 2, cells_v, cells_u)``: row ``i`` holds the
    weights of set ``i + 1`` at set ``i`` and at set ``i + 1``, on cells of
    ``_CELL`` detector pixels. ``levels``, ``(sets - 1, 2, cells_v, columns)``, is
    the log factor on the blended flat at the same two ends. ``rows`` is the
    window of detector rows these are read through.
    """

    ends: np.ndarray
    levels: np.ndarray
    shape: tuple[int, int]
    rows: tuple[int, int]

    def window(self, rows: slice) -> FlatWeights:
        """The same weights seen through ``rows`` of the current window."""
        first, stop, _ = rows.indices(self.rows[1] - self.rows[0])
        return replace(self, rows=(self.rows[0] + first, self.rows[0] + stop))

    def at(self, rows: slice, earlier: np.ndarray | None = None) -> np.ndarray:
        """Both ends' weights, then levels, at every pixel of ``rows``.

        ``earlier`` are the earlier sets of the intervals wanted, by default every
        interval. One interval gives ``(4, rows, columns)``; several give
        ``(intervals, 4, rows, columns)`` in the order asked. Values are constant
        across the columns of a cell and linear between the cells' middle rows.
        """
        first, stop, _ = rows.indices(self.rows[1] - self.rows[0])
        cells = self.ends.shape[2]
        pixels = np.arange(self.rows[0] + first, self.rows[0] + stop)
        place = np.clip((pixels + 0.5) / _CELL - 0.5, 0, cells - 1)
        lower = np.minimum(place.astype(np.intp), max(cells - 2, 0))
        upper = np.minimum(lower + 1, cells - 1)
        a = (place - lower).astype(np.float32)[:, None]
        which = np.arange(len(self.ends)) if earlier is None else np.asarray(earlier)
        ends, levels = self.ends[which], self.levels[which]
        weights = _along_columns(ends[:, :, lower] * (1 - a) + ends[:, :, upper] * a, self.shape[1])
        level = levels[:, :, lower] * (1 - a) + levels[:, :, upper] * a
        found = np.concatenate([weights, level], axis=1).astype(np.float32)
        return np.ascontiguousarray(found[0] if len(found) == 1 else found)


def _along_columns[T: np.generic](cells: NDArray[T], cols: int) -> NDArray[T]:
    """Values on cells along the last axis, at every detector column of each cell."""
    return np.repeat(cells, _CELL, axis=-1)[..., :cols]


class ViewWeights:
    """The flat-set weights the views support on detector ``rows``, fitted a band at a time.

    ``fields`` hold the whole detector, measured near ``rows`` before :meth:`fit`
    reads their views. A cell's weights depend on the views within ``_REACH``
    cells of it, so only those rows of the views are read, and the weights are
    exactly those of a fit to the whole detector. Cells that ``rows`` (all by
    default) do not read keep the weights of linear interpolation by position.
    """

    def __init__(
        self,
        counts: CalibrationFrames,
        fields: Fields,
        interpolation: tuple[np.ndarray, ...],
        counts_steps: tuple[Step, ...] = (),
        rows: tuple[int, int] | None = None,
    ) -> None:
        self.counts, self.fields, self.steps = counts, fields, counts_steps
        self.interpolation = interpolation
        height, cols = fields.dark.shape
        self.rows = rows or (0, height)
        self.read, self.near = _cells_of(*self.rows, height)
        sets = len(fields.positions)
        cells = (-(-height // _CELL), -(-cols // _CELL))
        ends = np.zeros((sets - 1, 2, *cells), np.float32)
        ends[:, 1] = 1.0
        levels = np.zeros((sets - 1, 2, cells[0], cols), np.float32)
        self.weights = FlatWeights(ends, levels, (height, cols), (0, height))
        # Per interval of views: its sampled views, and their cell sums and flat ratio near rows.
        self.intervals: list[tuple[int, np.ndarray, _CellSums, _Plane[np.float64]]] | None = None
        self.summed, self.fitted = self.near.start, self.read.start
        self.tally = np.zeros(5)  # the views' share, unmatched energy, pixels, weights at each end

    def fit(self, stop: int) -> int:
        """Sum the views' cells measured through row ``stop``, fitting every cell they settle.

        Returns the row through which the weights of ``rows`` are final: interpolation
        reads a row's cell and its neighbours.
        """
        lo, hi, t, scales = self.interpolation
        fields, near, read = self.fields, self.near, self.read
        height, cols = fields.dark.shape
        summed = near.stop if stop >= min(height, near.stop * _CELL) else stop // _CELL
        if self.intervals is None:
            self.intervals = []
            for i in range(len(fields.positions) - 1):
                inside = np.flatnonzero((lo == i) & (hi == i + 1) & (t > 0) & (t < 1))
                # A set of one frame has no measured noise to tell its structure from.
                if (
                    not inside.size
                    or np.isnan(fields.noise[i : i + 2, near.start * _CELL, 0]).any()
                ):
                    continue
                count = min(inside.size, max(64, -(-inside.size // 64)))
                spaced = np.linspace(0, inside.size - 1, count).round().astype(np.intp)
                picks = inside[np.unique(spaced)]
                cells = (near.stop - near.start, -(-cols // _CELL))
                sums = np.zeros((7, len(picks), *cells), np.float32)
                self.intervals.append((i, picks, sums, np.zeros((cells[0], cols))))
        if summed > self.summed:
            band = slice(self.summed * _CELL, min(height, summed * _CELL))
            window, steps, local = _counts_window(self.counts, self.steps, band, (height, cols))
            cells = slice(self.summed - near.start, summed - near.start)
            for i, picks, sums, ratio in self.intervals:
                sums[:, :, cells], ratio[cells] = _sampled_sums(
                    window, fields.window(band), i, picks, scales[picks], steps, local
                )
            self.summed = summed
        final = read.stop if summed == near.stop else min(read.stop, summed - _REACH)
        if final > self.fitted:
            first = max(near.start, self.fitted - _REACH)
            around = slice(first - near.start, summed - near.start)
            new = slice(self.fitted - first, final - first)
            ends, levels = self.weights.ends, self.weights.levels
            for i, picks, sums, ratio in self.intervals:
                fitted, level, found = _fitted(
                    sums[:, :, around], t[picks].astype(np.float64), ratio[around]
                )
                ends[i, :, self.fitted : final] = fitted[:, new]
                levels[i, :, self.fitted : final] = level[:, new]
                self.tally += found[:, new].sum((1, 2))
            self.fitted = final
        return self.rows[1] if self.fitted == read.stop else (self.fitted - 1) * _CELL

    def found(self) -> dict[str, Json]:
        """What the views showed on ``rows``, once :meth:`fit` has reached their last row."""
        tally = self.tally
        if not self.intervals:
            return {}
        share = round(float(tally[0] / max(tally[2], np.finfo(np.float64).tiny)), 4)
        if not tally[0]:  # the views say nothing: every weight is linear interpolation
            return {"flat_weights_from_views": 0.0}
        start, end = (round(float(w / tally[0]), 4) for w in tally[3:])
        unmatched = float(f"{np.sqrt(tally[1] / tally[2]):.3g}")
        rows = slice(*self.rows)
        moved, there = _moved(self.fields.window(rows), self.weights.window(rows))
        if moved > _NEWS:
            LOG.warning(
                "The views do not follow the flat sets' positions over %.0f%% of the detector. "
                "They hold the later set at %.2f at the start and %.2f at the end, moving the "
                "flat by more than %g%% there. If a shadow covers both flat sets and no view "
                "sees open beam there, the incident intensity is uncertain. Use clean flats "
                "from a matching scan with flats=. To blend the recorded sets by position, use "
                'flat_weights="position".',
                100 * moved, *there, 100 * _MOVED,
            )  # fmt: skip
        elif moved:
            LOG.info(
                "flat sets weighted by the views: the flat moves by more than %g%% over %.2f%% of "
                "the detector", 100 * _MOVED, 100 * moved,
            )  # fmt: skip
        return {
            "flat_weights_from_views": share,
            "later_flat_weight": [start, end],
            "flat_structure_unmatched": unmatched,
            "flat_moved_by_views": round(moved, 4),
        }


def weight_bands(rows: slice) -> list[slice]:
    """Bands of whole cells covering ``rows``, as nearly equal as fit ``_BAND_ROWS`` each."""
    cells = -(-(rows.stop - rows.start) // _CELL)
    count = -(-cells // (_BAND_ROWS // _CELL))
    size = -(-cells // count) * _CELL
    return [slice(a, min(rows.stop, a + size)) for a in range(rows.start, rows.stop, size)]


def weight_rows(rows: tuple[int, int], height: int) -> slice:
    """The detector rows whose views and fields set the weights of ``rows``."""
    _, near = _cells_of(*rows, height)
    return slice(near.start * _CELL, min(height, near.stop * _CELL))


def _cells_of(first: int, stop: int, height: int) -> tuple[slice, slice]:
    """The cells that rows ``first:stop`` interpolate between, and the cells those depend on."""
    cells = -(-height // _CELL)
    read = slice(max(0, first // _CELL - 1), min(cells, (stop - 1) // _CELL + 2))
    return read, slice(max(0, read.start - _REACH), min(cells, read.stop + _REACH))


def _moved(fields: Fields, weights: FlatWeights) -> tuple[float, tuple[float, float]]:
    """Where the views move the flat from the blend by position, and the weights there.

    At both ends of every interval, compares the views' flat with the position
    blend (the earlier set at the start, the later at the end). Returns the
    fraction of measured pixels where they differ by more than ``_MOVED`` in log
    somewhere, and the later set's mean weight at the start and the end over the
    pixels and intervals where they do.
    """
    usable: np.ndarray = fields.usable
    moved = np.zeros(usable.shape, bool)
    count, held = 0, np.zeros(2)
    for i in range(len(weights.ends)):
        found = weights.at(slice(None), np.array([i]))
        ends, levels = found[:2], found[2:]
        sets = np.where(usable, fields.flats[i : i + 2], 1.0)
        # Each end's own set to the other set, and the other set's weight there.
        toward = np.stack([sets[1] / sets[0] - 1, sets[0] / sets[1] - 1])
        change = np.log1p(np.abs(ends - _LINEAR) * toward) + levels
        here = usable & (np.abs(change) > _MOVED).any(axis=0)
        moved |= here
        count += np.count_nonzero(here)
        held += np.tensordot(ends, here, 2)
    fraction = np.count_nonzero(moved) / max(np.count_nonzero(usable), 1)
    start, end = map(float, held / count if count else _LINEAR.ravel())
    return fraction, (start, end)


def _counts_window(
    counts: CalibrationFrames, steps: tuple[Step, ...], band: slice, shape: tuple[int, int]
) -> tuple[CalibrationFrames, tuple[Step, ...], slice]:
    """The rows of ``counts`` that ``steps`` turn into ``band``, the steps there, and ``band``."""
    if band == slice(0, shape[0]):
        return counts, steps, slice(None)
    # Both modules calibrate, and calibration fits these weights.
    from ._rows import preview_window
    from .calibration import row_window

    native, local = preview_window(steps, shape, band.start, band.stop, 1)
    return (
        row_window(counts, native),
        tuple(s for s in local if s.domain == "counts"),
        slice(band.start - native.start, band.stop - native.start),
    )


def _sampled_sums(
    counts: CalibrationFrames,
    fields: Fields,
    earlier: int,
    picks: np.ndarray,
    scales: np.ndarray,
    counts_steps: tuple[Step, ...],
    rows: slice,
) -> tuple[np.ndarray, np.ndarray]:
    """Cell sums of views ``picks`` between sets ``earlier`` and the next, and the sets' log ratio.

    ``rows`` of the corrected counts are those of ``fields``. The sums are
    ``(7, views, cells_v, cells_u)`` (:func:`_view_sums`); the ratio is the mean
    over each cell's rows, ``(cells_v, columns)``.
    """
    height, cols = fields.dark.shape
    limits = np.finfo(np.float32)
    flats = np.maximum(fields.flats[earlier : earlier + 2], limits.tiny, dtype=np.float32)
    ratio = np.where(fields.usable, np.log(flats[1] / flats[0]), np.float32(0.0))
    dark, usable = jax.device_put(fields.dark), jax.device_put(fields.usable)
    flat, log_ratio = jax.device_put(fields.flats[earlier]), jax.device_put(ratio)
    # A float32 mean is known no better than its rounding, whatever its frames' scatter.
    earlier_noise, later_noise = (
        jax.device_put(n + limits.eps**2) for n in fields.noise[earlier : earlier + 2]
    )
    # Batches as even as fit, the last filled out with its final view, compile one program.
    most = max(1, _VIEW_BYTES // (4 * height * cols))
    batch = -(-len(picks) // -(-len(picks) // most))
    sums: list[np.ndarray] = []
    with closing(view_batches(counts, len(picks), batch, picks)) as batches:
        for start, stop, raw in batches:
            progress.check_canceled()
            # Views past the batch's own are copies whose sums are dropped.
            fill = batch - (stop - start)
            frames = np.concatenate([raw, np.repeat(raw[-1:], fill, axis=0)]) if fill else raw
            done = _view_sums(
                jnp.asarray(frames), jax.device_put(np.resize(scales[start:stop], batch)), dark,
                flat, log_ratio, earlier_noise, later_noise, usable, counts_steps=counts_steps,
                rows=rows,
            )  # fmt: skip
            sums.append(np.asarray(done)[:, : stop - start])
    # The ratio's mean over each cell's rows, at every column.
    starts = np.arange(0, height, _CELL, dtype=np.intp)
    measured = np.add.reduceat(fields.usable, starts, axis=0, dtype=np.int32)
    total = np.add.reduceat(ratio, starts, axis=0, dtype=np.float64)
    return np.concatenate(sums, axis=1), np.where(measured, total / np.maximum(measured, 1), np.nan)


def _fitted(
    cell_sums: _CellSums, t: NDArray[np.float64], ratio: _Plane[np.float64]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weights and levels of one interval from its views' cell sums, and what they found.

    Two scales are fitted: ``_BROAD`` cells each way, with linear interpolation
    as its prior, and one cell each way, with the broad weights as its prior.
    Returns ``(2, cells_v, cells_u)`` weights,
    ``(2, cells_v, columns)`` levels, and on each cell ``(5, cells_v, cells_u)``
    the views' share of the broad weights, the fine-structure energy that matches
    neither set, the pixels, and the broad weight at each end where the views set it.
    """
    around = _windows(cell_sums[:6], 1)
    normal = _normal(around, t)
    broad, share = _solve(_windows(normal, _BROAD) / 9, _LINEAR)
    # How far a cell's weights really lie from its region's: their scatter there beyond
    # what their own uncertainty explains. Cells that agree are held to the region.
    free, _ = _solve(normal, broad)
    precision = normal[0] + normal[2]
    explained = 1 / (normal[0] + _PRIOR_PRECISION) + 1 / (normal[2] + _PRIOR_PRECISION)
    excess = _windows(precision * (((free - broad) ** 2).sum(0) - explained), _BROAD)
    spread = np.maximum(excess / np.maximum(_windows(precision, _BROAD), 1e-300), 0.0) / 2
    ends, _ = _solve(normal, broad, np.maximum(_PRIOR_PRECISION, 1 / np.maximum(spread, 1e-6)))
    area = share * around[4].mean(0)
    neither = (broad * (1 - broad)).mean(0)  # 0 where each end matches one set
    energy = np.maximum(around[1].mean(0), 0.0)
    found = [area, share * energy * neither, around[4].mean(0), area * broad[0], area * broad[1]]
    # A nearby change in texture informs the regional blend but does not make
    # this cell's own flat ratio a poor reference for the common row gain.
    local_quiet = 1 / (1 + _structure_precision(cell_sums[1], cell_sums[5]))
    levels = _levels(ends, broad, share, ratio, local_quiet)
    levels += _row_transmission(cell_sums, t, ratio, ends, levels, share)
    return ends.astype(np.float32), levels, np.stack(found)


@partial(jax.jit, static_argnames=("counts_steps", "rows"))
def _view_sums(
    raw: jax.Array,
    scale: jax.Array,
    dark: jax.Array,
    earlier: jax.Array,
    ratio: jax.Array,
    noise_earlier: jax.Array,
    noise_later: jax.Array,
    usable: jax.Array,
    *,
    counts_steps: tuple[Step, ...],
    rows: slice,
) -> jax.Array:
    """Cell sums of each view's products with the flat sets' difference.

    ``rows`` of the corrected counts are the rows of the fields.
    Pixels are weighted by the transmission around them (the inverse variance of
    a logged count), in the regression and in the running mean the high-pass
    removes, so opaque regions neither enter the fit nor leak into their neighbors.
    Returns ``(7, views, cells_v, cells_u)``: the product less the earlier set's
    noise, the difference's energy less both sets' noise, that energy, the
    view's own energy, the weights, the variance of the noise energy removed,
    and the weighted log signal relative to the earlier flat.
    """
    x = raw.astype(jnp.float32)
    for step in counts_steps:
        x = step.apply(x)
    x = x[:, rows]
    tiny = jnp.finfo(jnp.float32).tiny
    signal = (x - dark) * scale[:, None, None]
    flat = jnp.where(usable, jnp.maximum(earlier, tiny), 1.0)
    lit = usable & (signal > 0)
    # The mean transmission around a pixel: a weight that follows neither the object's
    # fine structure nor the flat's, whose products with them would bias the fit.
    around = _row_sum(jnp.where(lit, signal, 0.0)) / jnp.maximum(_row_sum(lit * flat), tiny)
    weight = jnp.where(lit, jnp.clip(around, 0.0, 1.0), 0.0)
    y = jnp.log(jnp.where(lit, signal, flat) / flat)
    total = jnp.maximum(_row_sum(weight), tiny)

    def high(values: jax.Array) -> jax.Array:
        return values - _row_sum(weight * values) / total

    view, difference = high(y), high(jnp.broadcast_to(ratio, y.shape))
    gain = 1 - 1 / _WIDTH  # white noise left by removing a running mean
    energy = weight * difference * difference
    noise = gain * weight * (noise_earlier + noise_later)
    return jnp.stack(
        [
            _cells(weight * view * difference - gain * weight * noise_earlier),
            _cells(energy - noise),
            _cells(energy),
            _cells(weight * view * view),
            _cells(weight),
            _cells(2 * noise * noise),  # a squared Gaussian's variance is twice its mean squared
            _cells(weight * y),
        ]
    )


def _row_sum(values: jax.Array) -> jax.Array:
    """Sum over ``_WIDTH`` columns centered on each pixel, zero beyond the detector."""
    half = _WIDTH // 2
    return jax.lax.reduce_window(
        values, 0.0, jax.lax.add, (1, 1, _WIDTH), (1, 1, 1), ((0, 0), (0, 0), (half, half))
    )


def _cells(values: jax.Array) -> jax.Array:
    views, rows, cols = values.shape
    padded = jnp.pad(values, ((0, 0), (0, -rows % _CELL), (0, -cols % _CELL)))
    return padded.reshape(views, -1, _CELL, padded.shape[2] // _CELL, _CELL).sum((2, 4))


def _windows[Shape: tuple[int, ...], T: np.floating](
    sums: np.ndarray[Shape, np.dtype[T]], reach: int
) -> np.ndarray[Shape, np.dtype[np.float64]]:
    """Sums over the cells within ``reach`` of each cell along the last two axes, in float64."""
    total = sums.astype(np.float64)
    for axis in (total.ndim - 2, total.ndim - 1):
        pad = [(0, 0)] * total.ndim
        pad[axis] = (reach + 1, reach)
        along = np.cumsum(np.pad(total, pad), axis=axis)
        size = total.shape[axis]
        upper = np.take(along, np.arange(2 * reach + 1, 2 * reach + 1 + size), axis=axis)
        total = upper - np.take(along, np.arange(size), axis=axis)
    return total.reshape(sums.shape)


def _structure_precision(
    signal: NDArray[np.float32] | NDArray[np.float64],
    doubt: NDArray[np.float32] | NDArray[np.float64],
) -> NDArray[np.float64]:
    """Precision supported by flat structure more than three standard errors above noise."""
    error = np.sqrt(np.maximum(doubt.mean(0, dtype=np.float64), np.finfo(np.float64).tiny))
    return np.maximum(signal.mean(0, dtype=np.float64) / error - 3.0, 0.0) ** 2


def _normal(
    sums: np.ndarray[tuple[int, int, int, int], np.dtype[np.float64]], t: NDArray[np.float64]
) -> _Stack[np.float64]:
    """What the views say of the later set's weight at both ends of an interval.

    ``sums`` are window sums of :func:`_view_sums`. In each cell, for view ``k``
    at ``t[k]`` of the interval,
    ``product[k] = signal[k] * ((1 - t[k]) * start + t[k] * end)`` plus an error
    whose variance is the difference's energy times the view's mean square. That
    variance assumes independent pixels; the scatter of the views about the fit
    inflates it where the object's structure correlates them, and a Huber weight
    bounds single views. ``signal`` is itself an estimate with variance ``doubt``,
    the same in every view: the views fix a weight no better than ``signal``
    stands above three of its standard errors, so a difference that is noise
    says nothing at all.

    Returns the normal equations of ``(start, end)`` without a prior,
    ``(5, cells_v, cells_u)``: the three entries of the symmetric matrix, then
    the right side.
    """
    product, signal, energy, residual, mass, doubt = sums
    tiny = np.finfo(np.float64).tiny
    design = np.maximum(signal, 0.0) * np.stack([1 - t, t])[:, :, None, None]
    variance = np.maximum(energy * residual / np.maximum(mass, tiny), tiny)
    known = _structure_precision(signal, doubt)
    huber = np.ones_like(product)
    inflation = bound = np.ones(product.shape[1:])
    normal = np.zeros((5, sums.shape[2], sums.shape[3]))
    for _ in range(4):
        q = bound * huber / (variance * inflation)
        normal = np.stack(
            [
                (q * design[0] ** 2).sum(0),
                (q * design[0] * design[1]).sum(0),
                (q * design[1] ** 2).sum(0),
                (q * design[0] * product).sum(0),
                (q * design[1] * product).sum(0),
            ]
        )
        (start, end), _ = _solve(normal, _LINEAR, clip=False)
        squared = (product - start * design[0] - end * design[1]) ** 2 / variance
        if len(t) > 3:
            scatter = np.median(squared, axis=0) / _CHI2_MEDIAN * len(t) / (len(t) - 2)
            inflation = np.maximum(1.0, scatter)
        huber = np.minimum(1.0, 1.345 / np.sqrt(np.maximum(squared / inflation, tiny)))
        data = (normal[0] + normal[2]) / np.maximum(bound, tiny)
        bound = known / np.maximum(known + data, tiny)
    return normal


def _solve(
    normal: _Stack[np.float64],
    prior: _Stack[np.float64],
    precision: _Plane[np.float64] | float = _PRIOR_PRECISION,
    *,
    clip: bool = True,
) -> tuple[_Stack[np.float64], _Plane[np.float64]]:
    """Weights at both ends from normal equations and a prior, and the views' share.

    By default the prior's two means are each as uncertain as a weight known only
    to lie in [0, 1]. Returns ``(2, ...)`` weights, clipped to [0, 1] unless told
    otherwise, and the fraction of their precision that came from the views.
    """
    m00, m01, m11, b0, b1 = normal
    a00, a11 = m00 + precision, m11 + precision
    b0, b1 = b0 + precision * prior[0], b1 + precision * prior[1]
    determinant = a00 * a11 - m01**2
    ends = np.stack([(a11 * b0 - m01 * b1) / determinant, (a00 * b1 - m01 * b0) / determinant])
    if clip:
        ends = np.clip(ends, 0.0, 1.0)
    return ends, (m00 + m11) / (m00 + m11 + 2 * precision)


def _levels(
    ends: NDArray[np.float64],
    broad: NDArray[np.float64],
    share: NDArray[np.float64],
    ratio: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    local_quiet: NDArray[np.float64],
) -> NDArray[np.float32]:
    """The log factor on the blended flat that sets its level.

    The weights ``ends`` describe the sets' fine structure and are noisy from cell
    to cell; multiplying a level difference between the sets by them would print
    that noise, and every change of weight, into the flat as steps. For each end
    of the interval and each row of cells, with ``w`` the weights along the row
    and ``r`` the flat ratio after removing the common row gain, the blend
    ``1 + w (r - 1)`` steps by
    ``log(1 + w[u + 1] (r[u + 1] - 1)) - log(1 + w[u] (r[u + 1] - 1))`` from the
    change of weight alone. The level ``d`` minimizes the squares of
    ``d[u + 1] - d[u]`` plus that step, and of the distance of the blend's level
    from that of the ``broad`` weights (fitted over ``_BROAD`` cells each way),
    held as far as those are to be believed: fully where the views match a set (a
    weight of 0 or 1 at both ends) or say nothing, not at all where they match
    neither, so the level reached at an edge carries across such a region.
    ``ends``, ``broad`` and ``share`` are on cells, ``ratio`` on
    ``(cells_v, columns)``; returns ``(2, cells_v, columns)``.
    """
    cols = ratio.shape[1]
    unmatched = 4 * np.max(broad * (1 - broad), axis=0)
    hold = _along_columns((1 - share * unmatched) ** 8, cols) / _WIDTH**2 + 1e-9
    # Estimate the common row gain by absolute deviations. Give columns influence
    # in proportion to the position prior's share of the fit. The best available
    # reference sets its reliability when the entire row has changing texture.
    quiet = _along_columns(np.maximum(1 - share, local_quiet), cols) * np.isfinite(ratio)
    ratio = np.nan_to_num(ratio)
    reliability = np.amax(quiet, axis=1, keepdims=True)
    reference = np.quantile(
        ratio,
        0.5,
        axis=1,
        keepdims=True,
        method="inverted_cdf",
        weights=np.where(reliability > 0, quiet, 1.0),
    )
    drift = np.multiply(reliability, reference)
    change = np.expm1(ratio - drift)[None]
    weights = _along_columns(ends, cols)
    blended = np.log1p(weights * change)
    step = blended[..., 1:] - np.log1p(weights[..., :-1] * change[..., 1:])
    target = np.log1p(_along_columns(broad, cols) * change) - blended
    # Convert the blend of gain-normalized sets back to a factor on the raw
    # count-space blend. At either position endpoint its own set is unchanged.
    gain = _LINEAR * drift + blended - np.log1p(weights * np.expm1(ratio))
    if cols < 2 or not (step.any() or target.any()):
        return np.asarray(gain, dtype=np.float32)
    # Tridiagonal normal equations, -1 off the diagonal, solved along each row at once.
    diagonal = np.broadcast_to(2.0 + hold, target.shape).copy()
    diagonal[..., [0, -1]] -= 1.0
    right = hold * target
    right[..., :-1] += step
    right[..., 1:] -= step
    over = np.empty_like(diagonal)
    over[..., 0] = -1.0 / diagonal[..., 0]
    right[..., 0] /= diagonal[..., 0]
    for u in range(1, cols):
        pivot = diagonal[..., u] + over[..., u - 1]
        over[..., u] = -1.0 / pivot
        right[..., u] = (right[..., u] + right[..., u - 1]) / pivot
    for u in range(cols - 2, -1, -1):
        right[..., u] -= over[..., u] * right[..., u + 1]
    return np.asarray(right + gain, dtype=np.float32)


def _row_transmission(
    sums: _CellSums,
    t: np.ndarray[tuple[int], np.dtype[np.float64]],
    ratio: _Plane[np.float64],
    ends: _Stack[np.float64],
    levels: _Stack[np.float32],
    share: _Plane[np.float64],
) -> NDArray[np.float64]:
    """The minimum common gain supported by excess transmission in a band of rows.

    The unknown sample can attenuate the mean signal even in its brightest
    view. Use it only as a one-sided measurement. Pool along the entire row
    band so the shape of the sample cannot become a spatial flat correction.
    Group neighboring views and subtract three standard errors, including their
    angular scatter, before fitting the two endpoint log gains.
    """
    starts = np.arange(0, ratio.shape[1], _CELL, dtype=np.intp)
    valid = np.isfinite(ratio)
    columns = np.maximum(1, np.add.reduceat(valid, starts, axis=-1, dtype=np.int64))
    mean = np.add.reduceat(np.nan_to_num(ratio), starts, axis=-1) / columns
    level = np.add.reduceat(levels * valid, starts, axis=-1) / columns
    a = t[:, None, None]
    weight = (1 - a) * ends[0] + a * ends[1]
    blend = np.log1p(weight * np.expm1(mean)) + (1 - a) * level[0] + a * level[1]
    mass = np.maximum(sums[4].sum(-1), 1.0)
    excess = (sums[6] - sums[4] * blend).sum(-1) / mass
    noise = np.sqrt(sums[3].sum(-1)) / mass
    groups = np.array_split(np.arange(len(t)), int(np.sqrt(len(t))))
    lower = np.stack(
        [
            excess[g].mean(0) - 3 * np.maximum(noise[g].mean(0), excess[g].std(0)) / np.sqrt(len(g))
            for g in groups
        ]
    )
    # At a given slope the smallest intercept consistent with the data is
    # max(lower - time * slope). The squared length of the endpoint pair is
    # convex in slope. Its derivative has the sign of end - time * (start + end)
    # at the active bound. Include zero bounds at both acquisition endpoints.
    pad = np.zeros_like(lower[:1])
    lower = np.concatenate([pad, lower, pad])
    time = np.array([0.0, *(t[g].mean() for g in groups), 1.0], dtype=np.float64)[:, None]
    hi: NDArray[np.float64] = 2 * lower.max(0)  # the constant maximum is already a feasible pair
    lo: NDArray[np.float64] = -hi
    for _ in range(24):  # float32 precision in the two endpoint gains
        slope: NDArray[np.float64] = (lo + hi) / 2
        intercepts: NDArray[np.float64] = lower - time * slope
        start = intercepts.max(0)
        end = start + slope
        falling = end < time[intercepts.argmax(0), 0] * (start + end)
        lo, hi = np.where(falling, slope, lo), np.where(falling, hi, slope)
    support = (share * sums[4].mean(0)).sum(-1) / mass.mean(0)
    return (np.stack([start, end]) * support)[:, :, None]
