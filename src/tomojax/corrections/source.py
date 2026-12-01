"""A corrected detector stack backed by raw frames and reusable row fits."""

from __future__ import annotations

from functools import cache, cached_property, lru_cache
from threading import RLock
from typing import TYPE_CHECKING

import jax
from jax.lax import convert_element_type
import numpy as np
from numpy.typing import NDArray

from tomojax import progress
from tomojax.core.array_ops import check_binning, mean_detector_pixels
from tomojax.core.projections import ProjectionSource, Read, read_batches

from ._batches import view_batches
from ._engine import (
    first_pass,
    frame_batch_size,
    log_transmission,
    ordered_steps,
    reject_nonfinite,
)
from ._fields import CalibrationFrames, bracketing_sets, linear_limit_edge, report_linear_limit
from ._records import Correction, Json
from ._row_slabs import slab_rows
from ._rows import preview_window
from .calibration import Calibration, row_window

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from ._steps import Fit, Step

type ViewIDs = NDArray[np.int64]


def as_device(array: np.ndarray) -> jax.Array:
    """Place native-endian samples on the selected device, retaining their dtype."""
    return convert_element_type(array, jax.dtypes.canonicalize_dtype(array.dtype))


def native_pixels(counts: CalibrationFrames, ids: ViewIDs, band: slice) -> np.ndarray:
    """Read a sorted storage selection, then restore repeated or out-of-order views."""
    indices, inverse = np.unique(ids, return_inverse=True)
    consecutive = indices[-1] - indices[0] + 1 == len(indices)
    which = slice(int(indices[0]), int(indices[-1]) + 1) if consecutive else indices
    if isinstance(counts, np.ndarray | jax.Array) or hasattr(counts, "window"):
        pixels = np.asarray(row_window(counts, band)[which])
    else:
        pixels = np.asarray(counts[which])[:, band]
    return pixels if np.array_equal(ids, indices) else pixels[inverse]


class _CalibrationRecord(Correction):
    """Expose the fitted calibration's ordinary JSON dictionaries on first access."""

    def __init__(self, calibration: Callable[[], Calibration]) -> None:
        self.calibration = calibration
        object.__setattr__(self, "name", "flat_dark")

    @cached_property
    def settings(self) -> dict[str, Json]:
        return self.calibration().records[0].settings

    @cached_property
    def found(self) -> dict[str, Json]:
        return self.calibration().records[0].found

    def __eq__(self, other: object) -> bool:
        return self.calibration().records[0] == other


class CorrectedSource(ProjectionSource):
    """Correct selected views and rows using bounded native detector batches."""

    def __init__(
        self,
        shape: tuple[int, int, int],
        read: Read,
        batch: int | None,
        steps: Sequence[Step] = (),
    ) -> None:
        reaches = [s.row_reach() for s in steps]
        reach = None if None in reaches else sum(r for r in reaches if r is not None)

        def batches(views: ViewIDs, first: int, stop: int) -> np.ndarray:
            height = shape[1] if reach is None else min(shape[1], max(1, stop - first) + 2 * reach)
            size = batch or frame_batch_size(len(views), height, shape[2], steps)
            return read_batches(read, views, first, stop, shape[2], size)

        super().__init__(shape, batches, batch=batch or frame_batch_size(*shape, steps))


type _DeviceFields = tuple[jax.Array, jax.Array, jax.Array, jax.Array | None, bool]
type _Tables = Callable[[int, int, tuple[int, ...]], _DeviceFields]
type _Apply = Callable[
    [ViewIDs, int, int, slice[int, int, None], Sequence[Step], np.ndarray, _Tables], jax.Array
]


class _RawSource(CorrectedSource):
    """Correct selected detector rows or prefetch whole frames for a sequential sweep."""

    def __init__(
        self,
        counts: CalibrationFrames,
        calibration: Callable[[], Calibration],
        steps: Sequence[Step],
        size: int | None,
        apply: _Apply,
    ) -> None:
        self.counts, self.calibration, self.steps, self.apply = counts, calibration, steps, apply
        n, nv, nu = counts.shape

        def read(ids: ViewIDs, first: int, stop: int) -> np.ndarray:
            band, local = preview_window(steps, (nv, nu), first, stop, 1)
            raw = native_pixels(counts, ids, band)
            return np.asarray(
                apply(ids, first, stop, band, local, raw, calibration().device_fields)
            )

        super().__init__((n, nv, nu), read, size, steps)

    def _batches(self, size: int) -> Iterator[tuple[int, jax.Array]]:
        """Keep calibration on the device until the next flat interval or the end of the sweep."""
        n, nv, nu = self.shape
        tables = lru_cache(maxsize=1)(self.calibration().device_fields)
        band, local = preview_window(self.steps, (nv, nu), 0, nv, 1)
        for start, stop, raw in view_batches(self.counts, n, size):
            yield start, self.apply(np.arange(start, stop), 0, nv, band, local, raw, tables)


class _RowFits:
    """Cache each native row of a step's fit, including across overlapping requests."""

    def __init__(self, source: ProjectionSource, step: Step) -> None:
        self.source = source
        self.step = step
        self.rows: dict[int, Fit] = {}
        self.lock = RLock()

    def read(self, views: ViewIDs, first: int, stop: int) -> np.ndarray:
        # Reuse the pixels of a new fit while its detector band is still in memory.
        result = np.empty((len(views), stop - first, self.source.shape[2]), np.float32)
        depth = slab_rows(*self.source.shape, 1)
        with self.lock:
            rows = np.arange(first, stop)
            cached = [i in self.rows for i in rows]
            for run in np.split(rows, np.flatnonzero(np.diff(cached)) + 1):
                for at in range(0, len(run), depth):
                    band = run[at : at + depth]
                    lo, hi = int(band[0]), int(band[-1]) + 1
                    if lo in self.rows:
                        fit = jax.tree.map(lambda *x: np.stack(x), *(self.rows[i] for i in band))
                        pixels = self.source.read(views, lo, hi)
                    else:
                        data = self.source.rows(lo, hi)
                        fit = jax.device_get(self.step.fit(as_device(data)))
                        for i, row in enumerate(band):
                            self.rows[int(row)] = jax.tree.map(lambda x, i=i: x[i], fit)
                        pixels = data[views]
                    result[:, lo - first : hi - first] = self.step.apply_fit(as_device(pixels), fit)
        return result


class _Findings:
    """Sum per-row counts once across overlapped reads and publish only complete totals."""

    def __init__(self, views: int, height: int, fields: int) -> None:
        self.covered = np.zeros((views, (height + 7) // 8), np.uint8)
        self.remaining = views * height
        self.totals: NDArray[np.int64] = np.zeros(fields, np.int64)
        self.lock = RLock()

    def add(
        self, views: ViewIDs, first: int, stop: int, values: tuple[jax.Array, ...]
    ) -> NDArray[np.int64] | None:
        with self.lock:
            if not self.remaining:
                return None
            ids, at = np.unique(views, return_index=True)
            block = slice(first // 8, (stop + 7) // 8)
            inside = slice(first % 8, first % 8 + stop - first)
            bits = np.unpackbits(self.covered[ids, block], axis=1)
            new: NDArray[np.bool_] = bits[:, inside] == 0
            if new.any():
                self.totals += [
                    np.sum(np.asarray(v)[at], where=new, dtype=np.int64) for v in values
                ]
                self.remaining -= int(new.sum())
                bits[:, inside] = 1
                self.covered[ids, block] = np.packbits(bits, axis=1)
            return self.totals if self.remaining == 0 else None


def pixel_step(source: ProjectionSource, step: Step, batch: int | None) -> CorrectedSource:
    """Apply a detector transform on its native footprint, retaining just the requested rows."""
    shape = source.shape

    def read(views: ViewIDs, first: int, stop: int) -> np.ndarray:
        band, (local,) = preview_window((step,), shape[1:], first, stop, 1)
        data = source.read(views, band.start, band.stop)
        result = np.asarray(local.apply(as_device(data)))[:, first - band.start : stop - band.start]
        reject_nonfinite(
            int(np.count_nonzero(~np.isfinite(result))), int(views[0]), int(views[-1]) + 1
        )
        return result

    return CorrectedSource(shape, read, batch, (step,))


def apply_source(
    source: ProjectionSource, steps: Sequence[Step], batch: int | None
) -> tuple[ProjectionSource, np.ndarray, tuple[Correction, ...]]:
    """Attach the ordered steps, resolving view membership before exposing the new geometry."""
    views = len(source)
    kept = np.arange(views)
    records: list[Correction] = []
    for original in steps:
        step = original if len(kept) == views else original.retained(kept)
        record = step.record()
        if step.selects_views:
            size = batch or frame_batch_size(*source.shape, (step,))
            statistics = [
                np.asarray(step.statistic(as_device(source.views(slice(i, i + size)))))
                for i in range(0, len(source), size)
            ]
            keep, found = step.select(np.concatenate(statistics), kept)
            if not keep.any():
                raise ValueError(f"{type(step).__name__} would reject every view")
            source = source.subset(keep, slice(None), slice(None))
            kept = kept[keep]
            record = Correction(record.name, record.settings, found)
        elif step.whole_rows:
            source = CorrectedSource(source.shape, _RowFits(source, step).read, batch)
        else:
            source = pixel_step(source, step, batch)
        records.append(record)
    return source, kept, tuple(records)


def line_source(
    data: np.ndarray | jax.Array | ProjectionSource,
    steps: Sequence[Step],
    batch: int | None,
) -> tuple[ProjectionSource, np.ndarray, tuple[Correction, ...]]:
    """Attach corrections to stored line integrals or an existing corrected source."""
    from .api import check_scan_steps, validated_views_per_batch

    progress.check_canceled()
    check_scan_steps(steps)
    batch = validated_views_per_batch(batch)
    source = (
        data
        if isinstance(data, ProjectionSource)
        else ProjectionSource(
            (data.shape[0], data.shape[1], data.shape[2]),
            lambda ids, first, stop: np.asarray(data[ids, first:stop], np.float32),
        )
    )
    return apply_source(source, steps, batch)


def binned_source(source: ProjectionSource, factor: int) -> ProjectionSource:
    """Average complete detector blocks after every preceding correction."""
    views, height, width = source.shape
    check_binning(factor, height, width)
    if factor == 1:
        return source

    def read(ids: ViewIDs, first: int, stop: int) -> np.ndarray:
        return mean_detector_pixels(source.read(ids, first * factor, stop * factor), factor)

    return source.transformed((views, height // factor, width // factor), read, native_rows=factor)


def logged_source(
    source: ProjectionSource, log: Correction, epsilon: float, batch: int | None
) -> CorrectedSource:
    """Apply the log after a fitted transmission transform, tallying its measured rows."""
    n, nv, _ = source.shape
    measured = _Findings(n, nv, 1)

    def read(ids: ViewIDs, first: int, stop: int) -> np.ndarray:
        result, nonpositive, bad = log_transmission(
            as_device(source.read(ids, first, stop)), epsilon=epsilon
        )
        reject_nonfinite(int(bad), int(ids.min()), int(ids.max()) + 1)
        total = measured.add(ids, first, stop, (nonpositive,))
        if total is not None:
            log.found["nonpositive_transmission"] = int(total[0])
        return np.asarray(result)

    return CorrectedSource(source.shape, read, batch)


def raw_source(
    counts: CalibrationFrames,
    prepare: Callable[[], Calibration],
    steps: Sequence[Step],
    *,
    epsilon: float,
    binning: int,
    views_per_batch: int | None,
    linear_limit: tuple[float, str] | None,
) -> tuple[ProjectionSource, np.ndarray, tuple[Correction, ...]]:
    """Attach raw calibration and a prefix of frame-local steps as one device operation."""
    ordered = [s for _, s in ordered_steps(steps)]
    n, nv, nu = counts.shape
    split = next(
        (i for i, s in enumerate(ordered) if s.selects_views or s.whole_rows), len(ordered)
    )
    prefix = ordered[:split]
    sequence = ordered[split:]
    take_log = all(s.domain == "line integrals" for s in sequence)
    limit = np.float32(np.inf if linear_limit is None else linear_limit[0])
    lock = RLock()

    @cache
    def fit() -> Calibration:
        prepared = prepare()
        if linear_limit is not None:
            flat = prepared.records[0]
            flat.found["linear_limit_line_integral"] = linear_limit_edge(
                flat, linear_limit, prepared.fields, prepared.view_scales
            )
        return prepared

    def calibration() -> Calibration:
        with lock:
            return fit()

    flat = _CalibrationRecord(calibration)
    log = Correction("log", {"epsilon": epsilon})
    tallies = _Findings(n, nv, 2)

    def apply(
        ids: ViewIDs,
        first: int,
        stop: int,
        band: slice[int, int, None],
        local: Sequence[Step],
        raw: np.ndarray,
        tables: _Tables,
    ) -> jax.Array:
        fields, _, interpolation, _ = calibration()
        lo, hi, blend, scale = interpolation
        sets, a, b = bracketing_sets(lo[ids], hi[ids])
        flats, dark, usable, weights, gaps = tables(band.start, band.stop, tuple(map(int, sets)))
        result, nonpositive, bad, above = first_pass(
            as_device(raw.astype(raw.dtype.newbyteorder("="), copy=False)),
            a,
            b,
            blend[ids],
            scale[ids],
            flats,
            dark,
            usable,
            weights=weights,
            epsilon=epsilon,
            take_log=take_log,
            fill_gaps=gaps,
            limit=limit,
            counts_steps=tuple(s for s in local if s.domain == "counts"),
            transmission_steps=tuple(s for s in local if s.domain == "transmission"),
            line_steps=tuple(s for s in local if s.domain == "line integrals"),
        )
        reject_nonfinite(int(bad), int(ids[0]), int(ids[-1]) + 1)
        output = slice(first - band.start, stop - band.start)
        total = tallies.add(ids, first, stop, (nonpositive[:, output], above[:, output]))
        if total is not None:
            if take_log:
                log.found["nonpositive_transmission"] = int(total[0])
            if linear_limit is not None:
                report_linear_limit(
                    flat,
                    linear_limit,
                    fields,
                    calibration().view_scales,
                    float(total[1]) / (n * nv * nu),
                )
        return result[:, output]

    source = _RawSource(counts, calibration, prefix, views_per_batch, apply)
    before = tuple(s.record() for s in prefix if s.domain == "counts")
    trans = tuple(s.record() for s in prefix if s.domain == "transmission")
    history = (*before, flat, *trans)
    if not take_log:
        at = sum(s.domain == "transmission" for s in sequence)
        transmission, _, applied = apply_source(source, sequence[:at], views_per_batch)
        source = logged_source(transmission, log, epsilon, views_per_batch)
        sequence = sequence[at:]
        history = (*history, *applied)
    done, kept, after = apply_source(source, sequence, views_per_batch)
    line = tuple(s.record() for s in prefix if s.domain == "line integrals")
    return binned_source(done, binning), kept, (*history, log, *line, *after)
