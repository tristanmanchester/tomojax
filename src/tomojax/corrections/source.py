"""A corrected detector stack backed by raw frames and reusable row fits."""

from __future__ import annotations

from contextlib import AbstractContextManager, ExitStack, contextmanager
from contextvars import Context, ContextVar
from functools import cache, cached_property
from threading import RLock
from typing import TYPE_CHECKING

import jax
from jax.lax import convert_element_type
import numpy as np
from numpy.typing import NDArray

from tomojax import progress
from tomojax.core.array_ops import check_binning, mean_detector_pixels
from tomojax.core.projections import ProjectionSource, Read, read_batches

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
from ._rows import RowReader, preview_window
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


class _RowFits:
    """Cache each native row of a step's fit, including across overlapping requests."""

    def __init__(self, source: ProjectionSource, step: Step) -> None:
        self.source = source
        self.step = step
        self.rows: dict[int, Fit] = {}
        self.locks = [RLock() for _ in range(source.shape[1])]
        self.depth = slab_rows(*source.shape, 1)

    def sampled(
        self, rows: np.ndarray, views: np.ndarray
    ) -> AbstractContextManager[Context | None]:
        ids = (
            np.arange(len(self.source))
            if any(
                r not in self.rows
                for r in memoryview(np.ascontiguousarray(rows, np.int64)).tolist()
            )
            else views
        )
        return self.source.sampled(rows, ids)

    def device(self, views: ViewIDs, first: int, stop: int) -> jax.Array:
        with ExitStack() as locked:
            for i in range(first, stop):
                _ = locked.enter_context(self.locks[i])
            cached = [i in self.rows for i in range(first, stop)]
            if any(cached) and not all(cached):
                import jax.numpy as jnp

                cuts = memoryview(np.flatnonzero(np.diff(cached)) + first + 1).tolist()
                runs = zip([first, *cuts], [*cuts, stop], strict=True)
                return jnp.concatenate([self.device(views, lo, hi) for lo, hi in runs], axis=1)
            all_views = np.array_equal(views, np.arange(len(self.source)))
            if all(cached):
                fit: Fit = jax.tree.map(
                    lambda *x: np.stack(x), *(self.rows[i] for i in range(first, stop))
                )
                data = (
                    self.source.device_rows(first, stop)
                    if all_views and self.source.device_rows
                    else as_device(self.source.read(views, first, stop))
                )
            else:
                data = (
                    self.source.device_rows(first, stop)
                    if self.source.device_rows
                    else as_device(self.source.rows(first, stop))
                )
                fit = self.step.fit(data)
                saved: Fit = jax.device_get(fit)
                for i in range(first, stop):
                    self.rows[i] = jax.tree.map(lambda x, i=i: x[i - first], saved)
                if not all_views:
                    data = data[views]
            return self.step.apply_fit(data, fit)

    def read(self, views: ViewIDs, first: int, stop: int) -> np.ndarray:
        if not len(views) or stop == first:
            return np.empty((len(views), stop - first, self.source.shape[2]), np.float32)
        if stop - first <= self.depth:
            return np.asarray(self.device(views, first, stop))
        result = np.empty((len(views), stop - first, self.source.shape[2]), np.float32)
        for lo in range(first, stop, self.depth):
            hi = min(stop, lo + self.depth)
            result[:, lo - first : hi - first] = self.device(views, lo, hi)
        return result

    def device_rows(self, first: int, stop: int) -> jax.Array:
        views = np.arange(len(self.source))
        if stop - first <= self.depth:
            return self.device(views, first, stop)
        return as_device(self.read(views, first, stop))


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
            fitted = _RowFits(source, step)
            result = ProjectionSource(source.shape, fitted.read, batch=batch)
            result.device_rows = fitted.device_rows
            result.prefetch = source.prefetch
            result.sampled = fitted.sampled
            result.row_batch = fitted.depth
            source = result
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
    result, kept, records = apply_source(source, steps, batch)
    if result is not data:
        result.checkpoint_input = ("line integrals", data, steps, kept)
    return result, kept, records


def binned_source(source: ProjectionSource, factor: int) -> ProjectionSource:
    """Average complete detector blocks after every preceding correction."""
    views, height, width = source.shape
    check_binning(factor, height, width)
    if factor == 1:
        return source

    def read(ids: ViewIDs, first: int, stop: int) -> np.ndarray:
        return mean_detector_pixels(source.read(ids, first * factor, stop * factor), factor)

    result = source.transformed(
        (views, height // factor, width // factor), read, native_rows=factor
    )
    result.prefetch = lambda lo, hi: source.prefetch(lo * factor, hi * factor)
    result.sampled = lambda rs, vs: source.sampled(
        (rs[:, None] * factor + np.arange(factor)).ravel(), vs
    )
    if device_rows := source.device_rows:
        result.device_rows = lambda lo, hi: mean_detector_pixels(
            device_rows(lo * factor, hi * factor), factor
        )
    result.checkpoint_input = ("binning", source, factor)
    return result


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


class _RawPixels:
    """Raw detector windows for one read or a series of adjacent device slabs."""

    def __init__(self, counts: CalibrationFrames) -> None:
        self.counts = counts
        self.lock = RLock()
        self.cached: ContextVar[tuple[int, int, RowReader] | None] = ContextVar(
            "raw_row_reader", default=None
        )

        self.sparse: ContextVar[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = ContextVar(
            "sampled_raw_rows", default=None
        )

    @contextmanager
    def sampled(self, rows: np.ndarray, views: np.ndarray) -> Iterator[Context | None]:
        from tomojax._data import Hdf5Frames
        from tomojax.core.host_volume import host_available_memory_bytes

        if not isinstance(self.counts, Hdf5Frames) or not len(views):
            yield
            return
        need = len(views) * len(rows) * self.counts.shape[2] * self.counts.dtype.itemsize
        if need > min(4 << 30, (host_available_memory_bytes() or 0) // 8):
            yield
            return
        rows = np.unique(rows)
        packed = self.counts.sampled_rows(views, rows)
        if packed is None:
            yield
            return
        sample = views, rows, packed
        token = self.sparse.set(sample)
        try:
            binding = Context()
            _ = binding.run(self.sparse.set, sample)
            yield binding
        finally:
            self.sparse.reset(token)

    def sparse_pixels(self, ids: ViewIDs, band: slice[int, int, None]) -> np.ndarray | None:
        sample = self.sparse.get()
        if sample is None:
            return None
        views, rows, packed = sample
        lo, hi = memoryview(np.searchsorted(rows, [band.start, band.stop])).tolist()
        if hi - lo != band.stop - band.start:
            return None
        if np.array_equal(ids, views):
            return packed[:, lo:hi]
        positions = np.searchsorted(views, ids)
        if (positions >= len(views)).any() or not np.array_equal(views[positions], ids):
            return None
        return packed[positions, lo:hi]

    @contextmanager
    def prefetch(self, first: int, stop: int) -> Iterator[Context | None]:
        from tomojax._data import FrameStack

        if not isinstance(self.counts, FrameStack) or stop <= first:
            yield
            return
        reader = RowReader(self.counts.window(slice(first, stop), slice(None)))
        token = self.cached.set((first, stop, reader))
        try:
            binding = Context()
            _ = binding.run(self.cached.set, (first, stop, reader))
            yield binding
        finally:
            self.cached.reset(token)
            reader.close()

    def read(self, ids: ViewIDs, band: slice[int, int, None]) -> jax.Array:
        cache_band = self.cached.get()
        raw = self.sparse_pixels(ids, band)
        if raw is None:
            if (
                cache_band
                and cache_band[0] <= band.start
                and band.stop <= cache_band[1]
                and np.array_equal(ids, np.arange(self.counts.shape[0]))
            ):
                start, _, reader = cache_band
                with self.lock:
                    raw = reader.read(band.start - start, band.stop - start)
            else:
                raw = native_pixels(self.counts, ids, band)
        raw = raw.astype(raw.dtype.newbyteorder("="), copy=False)
        if not raw.flags.c_contiguous:
            from tomojax.core.devices import current_device
            from tomojax.core.host_transfer import upload_host

            return upload_host(raw, current_device())
        return as_device(raw)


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
    split = next(
        (i for i, s in enumerate(ordered) if s.selects_views or s.whole_rows), len(ordered)
    )
    prefix = ordered[:split]
    sequence = ordered[split:]
    take_log = all(s.domain == "line integrals" for s in sequence)
    source, flat, log = calibrated_pixels(
        counts, prepare, prefix, epsilon, linear_limit, views_per_batch, take_log=take_log
    )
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


def calibrated_pixels(
    counts: CalibrationFrames,
    prepare: Callable[[], Calibration],
    prefix: Sequence[Step],
    epsilon: float,
    linear_limit: tuple[float, str] | None,
    views_per_batch: int | None,
    *,
    take_log: bool,
) -> tuple[CorrectedSource, Correction, Correction]:
    """Read the selected native calibration and frame-local corrections on the consuming device."""
    n, nv, nu = counts.shape
    shape = (n, nv, nu)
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

    raw = _RawPixels(counts)

    def device_read(ids: ViewIDs, first: int, stop: int) -> jax.Array:
        fields, _, interpolation, _ = calibration()
        band, local = preview_window(prefix, shape[1:], first, stop, 1)
        pixels = raw.read(ids, band)
        usable = fields.usable[band]
        lo, hi, blend, scale = interpolation
        sets, a, b = bracketing_sets(lo[ids], hi[ids])
        result, nonpositive, bad, above = first_pass(
            pixels,
            a,
            b,
            blend[ids],
            scale[ids],
            fields.flats[sets, band],
            fields.dark[band],
            usable,
            weights=None if fields.weights is None else fields.weights.at(band, sets[:-1]),
            epsilon=epsilon,
            take_log=take_log,
            fill_gaps=not bool(usable.all()),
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

    def read(ids: ViewIDs, first: int, stop: int) -> np.ndarray:
        return np.asarray(device_read(ids, first, stop))

    source = CorrectedSource(shape, read, views_per_batch, prefix)
    if (
        (isinstance(counts, np.ndarray | jax.Array) or hasattr(counts, "window"))
        and all(s.row_reach() == 0 for s in prefix)
        and views_per_batch is None
    ):
        source.device_rows = lambda first, stop: device_read(np.arange(n), first, stop)
        source.prefetch = raw.prefetch
        source.sampled = raw.sampled
    return source, flat, log
