"""A corrected detector stack backed by raw frames and reusable row fits."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from contextvars import Context, ContextVar, copy_context
from functools import cached_property, lru_cache, partial
from itertools import groupby
from threading import Condition, RLock, Thread
from typing import TYPE_CHECKING

import jax
from jax.lax import convert_element_type
import numpy as np
from numpy.typing import NDArray

from tomojax import progress
from tomojax.core import fit_store
from tomojax.core.array_ops import check_binning, mean_detector_pixels
from tomojax.core.devices import announce, current_device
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
from ._rows import RowReader, preview_window
from .calibration import Calibration, row_window

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Sequence

    from tomojax.core.projections import GatherRows

    from ._steps import Fit, Step

type ViewIDs = NDArray[np.int64]


def as_device(array: np.ndarray) -> jax.Array:
    """Place native-endian samples on the selected device, retaining their dtype."""
    pixels = convert_element_type(array, jax.dtypes.canonicalize_dtype(array.dtype))
    announce(array=pixels)
    return pixels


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


def correction_storage(
    shape: tuple[int, int, int], steps: Sequence[Step], batch: int | None
) -> int:
    """Bytes for the largest native correction batch or all-view detector band."""
    views, rows, cols = shape
    size = batch or frame_batch_size(views, rows, cols, steps)
    workspace = max((s.workspace_pixels(rows, cols) for s in steps), default=0)
    working = 4 * min(size, views) * (rows * cols + workspace)
    if any(s.whole_rows for s in steps):
        working = max(working, 4 * views * slab_rows(views, rows, cols, 1) * cols)
    return working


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
    [ViewIDs, int, int, slice[int, int, None], Sequence[Step], jax.Array, Calibration, _Tables],
    jax.Array,
]
type _Rows = tuple[int, int] | None
type _Publish = Callable[[Calibration, int], None]
type _Fit = Callable[[_Rows, _Publish], Calibration]
type _Calibrate = Callable[[_Rows, _Rows], _Measuring]


class _Measuring:
    """A calibration measured on its own thread, its rows corrected as they become final."""

    def __init__(self, measure: Callable[[_Publish], Calibration]) -> None:
        self.ready = Condition()
        self.fitted: Calibration | None = None
        self.stop = -1  # rows before this are final; the whole calibration once ``done``
        self.done = False
        self.error: BaseException | None = None
        context = copy_context()
        Thread(
            target=context.run, args=(self._run, measure), name="tomojax-calibration", daemon=True
        ).start()

    def _publish(self, fitted: Calibration, stop: int) -> None:
        with self.ready:
            self.fitted, self.stop = fitted, stop
            self.ready.notify_all()

    def _run(self, measure: Callable[[_Publish], Calibration]) -> None:
        try:
            fitted = measure(self._publish)
        except BaseException as error:  # handed to every reader of the calibration
            with self.ready:
                self.error = error
                self.ready.notify_all()
            return
        with self.ready:
            self.fitted, self.done = fitted, True
            self.ready.notify_all()

    def through(self, stop: int | None) -> Calibration:
        """The calibration once rows before ``stop`` are final (None: once complete)."""
        with self.ready:
            _ = self.ready.wait_for(
                lambda: self.done
                or self.error is not None
                or (stop is not None and stop <= self.stop)
            )
            if self.error is not None:
                raise self.error
            assert self.fitted is not None
            return self.fitted


class _RawSource(CorrectedSource):
    """Correct selected detector rows or prefetch whole frames for a sequential sweep."""

    def __init__(
        self,
        counts: CalibrationFrames,
        calibration: _Calibrate,
        steps: Sequence[Step],
        size: int | None,
        apply: _Apply,
    ) -> None:
        self.counts, self.calibration, self.steps, self.apply = counts, calibration, steps, apply
        n, nv, nu = counts.shape

        raw = _RawPixels(counts)

        def device_read(ids: ViewIDs, first: int, stop: int) -> jax.Array:
            band, local = preview_window(steps, (nv, nu), first, stop, 1)
            # Rows read ahead are the rows this reconstruction reads: calibrate only those.
            ahead = raw.cached.get()
            inside = ahead is not None and ahead[0] <= band.start and band.stop <= ahead[1]
            measuring = calibration((band.start, band.stop), ahead[:2] if inside else None)
            fitted = measuring.through(band.stop)
            pixels = raw.read(ids, band)
            return apply(ids, first, stop, band, local, pixels, fitted, fitted.device_fields)

        def read(ids: ViewIDs, first: int, stop: int) -> np.ndarray:
            return np.asarray(device_read(ids, first, stop))

        super().__init__((n, nv, nu), read, size, steps)
        if (isinstance(counts, np.ndarray | jax.Array) or hasattr(counts, "window")) and all(
            s.row_reach() == 0 for s in steps
        ):
            if size is None:
                self.device_rows = lambda first, stop: device_read(np.arange(n), first, stop)

            @contextmanager
            def prefetch(first: int, stop: int) -> Generator[Context | None]:
                # Start measuring the calibration of the rows while they are read.
                with raw.prefetch(first, stop) as binding:
                    if (held := raw.cached.get()) is not None:
                        _ = calibration((first, stop), held[:2])
                    yield binding

            self.prefetch = prefetch
            self.sampled = raw.sampled

    def _batches(self, size: int, selected: range) -> Iterator[tuple[int, jax.Array]]:
        """Keep calibration on the device until the next flat interval or the end of the sweep."""
        _, nv, nu = self.shape
        fitted = self.calibration(None, None).through(None)
        tables = lru_cache(maxsize=1)(fitted.device_fields)
        band, local = preview_window(self.steps, (nv, nu), 0, nv, 1)
        for start, stop, raw in view_batches(self.counts, len(selected), size, selected):
            yield (
                start + selected.start,
                self.apply(
                    np.arange(selected.start + start, selected.start + stop),
                    0,
                    nv,
                    band,
                    local,
                    as_device(raw),
                    fitted,
                    tables,
                ),
            )


def _row_fit(value: object) -> Fit:
    from tomojax._typed_arrays import object_list

    if isinstance(value, np.ndarray):
        return value
    parts = object_list(value)
    if not isinstance(value, list):
        raise ValueError("stored row fit needs an array or a tuple of arrays")
    return tuple(_row_fit(part) for part in parts)


class _RowFits(ProjectionSource):
    """Cache each native row of a step's fit, including across overlapping requests."""

    def __init__(
        self,
        source: ProjectionSource,
        step: Step,
        store: fit_store.FitStore | None,
        batch: int | None,
    ) -> None:
        super().__init__(source.shape, self._read, batch=batch)
        self.batch = min(self.batch, source.batch)
        self.store = store
        self.source = source
        self.step = step
        self.fits: dict[int, Fit] = {}
        self.locks = [RLock() for _ in range(source.shape[1])]
        self.depth = slab_rows(*source.shape, 1)

        self.sampled = self._sampled
        self.prefetch = source.prefetch
        self.device_rows = self._all_rows
        self.row_batch = self.depth

    def _batches(self, size: int, selected: range) -> Iterator[tuple[int, np.ndarray | jax.Array]]:
        nv = self.shape[1]
        self.restore(0, nv)
        if len(self.fits) < nv:
            end = min(selected.start + size, selected.stop)
            yield selected.start, self._read(np.arange(selected.start, end), 0, nv)
            selected = range(end, selected.stop)
        if selected:
            fit = jax.tree.map(
                lambda *x: as_device(np.stack(x)), *(self.fits[i] for i in range(nv))
            )
            for first, data in self.source.batches(
                size, views=slice(selected.start, selected.stop)
            ):
                yield first, self.step.apply_fit(jax.device_put(data, current_device()), fit)

    def _sampled(self, rows: np.ndarray, views: np.ndarray, gather: GatherRows) -> None:
        indices: list[int] = memoryview(np.ascontiguousarray(rows.ravel(), np.int64)).tolist()
        required = set(indices)
        if self.store is not None:
            missing = sorted(required.difference(self.fits))
            for _, group in groupby(enumerate(missing), key=lambda pair: pair[1] - pair[0]):
                interval = [row for _, row in group]
                self.restore(interval[0], interval[-1] + 1)
        ids = views if required <= self.fits.keys() else np.arange(len(self.source))
        self.source.sampled(rows, ids, gather)

    def restore(self, first: int, stop: int) -> None:
        if self.store is not None and any(i not in self.fits for i in range(first, stop)):
            # A committed row is immutable. Overlapping readers can restore it independently.
            for i, data in self.store.read(first, stop).items():
                if i not in self.fits:
                    self.fits[i] = _row_fit(fit_store.unpack(data, object))

    def device(self, views: ViewIDs, first: int, stop: int) -> jax.Array:
        with ExitStack() as locked:
            for i in range(first, stop):
                if i not in self.fits:
                    _ = locked.enter_context(self.locks[i])
            self.restore(first, stop)
            cached = [i in self.fits for i in range(first, stop)]
            if any(cached) and not all(cached):
                import jax.numpy as jnp

                cuts = memoryview(np.flatnonzero(np.diff(cached)) + first + 1).tolist()
                runs = zip([first, *cuts], [*cuts, stop], strict=True)
                return jnp.concatenate([self.device(views, lo, hi) for lo, hi in runs], axis=1)
            all_views = np.array_equal(views, np.arange(len(self.source)))
            if all(cached):
                fit: Fit = jax.tree.map(
                    lambda *x: np.stack(x), *(self.fits[i] for i in range(first, stop))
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
                learned = {
                    i: jax.tree.map(lambda x, i=i: x[i - first], saved) for i in range(first, stop)
                }
                if self.store is not None:
                    previous = self.store.save(
                        (i, fit_store.pack(learned[i])) for i in range(first, stop)
                    )
                    if previous:
                        for i, data_bytes in previous.items():
                            learned[i] = _row_fit(fit_store.unpack(data_bytes, object))
                        fit = jax.tree.map(
                            lambda *x: np.stack(x), *(learned[i] for i in range(first, stop))
                        )
                self.fits.update(learned)
                if not all_views:
                    data = data[views]
            return self.step.apply_fit(data, fit)

    def _read(self, views: ViewIDs, first: int, stop: int) -> np.ndarray:
        if not len(views) or stop == first:
            return np.empty((len(views), stop - first, self.source.shape[2]), np.float32)
        depth = self.depth
        if len(views) < len(self.source) and stop - first > depth:
            self.restore(first, stop)
            if all(row in self.fits for row in range(first, stop)):
                # Only the selected views are needed once the row fit is known.
                depth = slab_rows(len(views), stop - first, self.source.shape[2], 1)
        if stop - first <= depth:
            return np.asarray(self.device(views, first, stop))
        result = np.empty((len(views), stop - first, self.source.shape[2]), np.float32)
        for lo in range(first, stop, depth):
            hi = min(stop, lo + depth)
            result[:, lo - first : hi - first] = self.device(views, lo, hi)
        return result

    def _all_rows(self, first: int, stop: int) -> jax.Array:
        views = np.arange(len(self.source))
        if stop - first <= self.depth:
            return self.device(views, first, stop)
        return as_device(self._read(views, first, stop))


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


def _measure_selection(
    source: ProjectionSource, step: Step, kept: np.ndarray, batch: int | None
) -> tuple[np.ndarray, dict[str, Json]]:
    size = batch or frame_batch_size(*source.shape, (step,))
    statistics = [
        np.asarray(step.statistic(as_device(source.views(slice(i, i + size)))))
        for i in range(0, len(source), size)
    ]
    return step.select(np.concatenate(statistics), kept)


def apply_source(
    source: ProjectionSource, steps: Sequence[Step], batch: int | None
) -> tuple[ProjectionSource, np.ndarray, tuple[Correction, ...]]:
    """Attach the ordered steps, resolving view membership before exposing the new geometry."""
    views = len(source)
    kept = np.arange(views)
    records: list[Correction] = []
    store = fit_store.current()
    for original in steps:
        step = original if len(kept) == views else original.retained(kept)
        record = step.record()
        if store is not None:
            store = store.step(step.fit_settings())
        if step.selects_views:
            measure = partial(_measure_selection, source, step, kept, batch)
            keep, found = (
                measure()
                if store is None
                else store.fitted(
                    measure, fit_store.pack, lambda b: fit_store.unpack(b, tuple[np.ndarray, dict])
                )
            )
            if not keep.any():
                raise ValueError(f"{type(step).__name__} would reject every view")
            source = source.subset(keep, slice(None), slice(None))
            kept = kept[keep]
            record = Correction(record.name, record.settings, found)
        elif step.whole_rows:
            source = _RowFits(source, step, store, batch)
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
    result.sampled = lambda rs, vs, gather: source.sampled(
        rs[..., None] * factor + np.arange(factor), vs, gather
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

    def sampled(self, rows: np.ndarray, views: np.ndarray, gather: GatherRows) -> None:
        """Gather logical rows in groups whose raw detector pixels fit in an eighth of free RAM."""
        from tomojax._data import Hdf5Frames
        from tomojax.core.host_volume import host_available_memory_bytes

        if not isinstance(self.counts, Hdf5Frames) or not len(views):
            gather(slice(None), None)
            return
        counts = self.counts
        row_bytes = len(views) * rows[0].size * counts.shape[2] * counts.dtype.itemsize
        group = (host_available_memory_bytes() or 0) // (8 * row_bytes)
        if group < 1:
            gather(slice(None), None)
            return

        def gather_part(part: slice) -> bool:
            native = np.unique(rows[part])
            packed = counts.sampled_rows(views, native)
            if packed is None:
                return False
            sample = views, native, packed
            token = self.sparse.set(sample)
            try:
                binding = Context()
                _ = binding.run(self.sparse.set, sample)
                gather(part, binding)
            finally:
                self.sparse.reset(token)
            return True

        for start in range(0, len(rows), group):
            if not gather_part(slice(start, start + group)):
                gather(slice(start, None), None)
                return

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
    def prefetch(self, first: int, stop: int) -> Generator[Context | None]:
        from tomojax._data import FrameStack
        from tomojax.core.host_volume import host_available_memory_bytes

        if not isinstance(self.counts, FrameStack) or stop <= first:
            yield
            return
        held = self.cached.get()
        if held is not None and held[0] <= first and stop <= held[1]:
            # The rows are already being read ahead.
            binding = Context()
            _ = binding.run(self.cached.set, held)
            yield binding
            return
        room = host_available_memory_bytes()
        views, _, cols = self.counts.shape
        minimum = min(3, stop - first) * views * cols * self.counts.dtype.itemsize
        if room is not None and minimum > room // 8:
            # Even one raw row per block exceeds the read-ahead budget.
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
            if cache_band and cache_band[0] <= band.start and band.stop <= cache_band[1]:
                start, _, reader = cache_band
                views = slice(int(ids[0]), int(ids[-1]) + 1) if np.all(np.diff(ids) == 1) else ids
                with self.lock:
                    raw = reader.read(band.start - start, band.stop - start, views)
            else:
                raw = native_pixels(self.counts, ids, band)
        raw = raw.astype(raw.dtype.newbyteorder("="), copy=False)
        if not raw.flags.c_contiguous:
            from tomojax.core.host_transfer import upload_host

            device = current_device()
            announce((device,))
            return upload_host(raw, device)
        return as_device(raw)


def raw_source(
    counts: CalibrationFrames,
    prepare: _Fit,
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
    store = fit_store.current()
    if store is not None:
        store = store.step(["calibrated", [s.record().to_dict() for s in prefix], take_log])
    with fit_store.using(store):
        if not take_log:
            at = sum(s.domain == "transmission" for s in sequence)
            transmission, _, applied = apply_source(source, sequence[:at], views_per_batch)
            source = logged_source(transmission, log, epsilon, views_per_batch)
            sequence = sequence[at:]
            history = (*history, *applied)
            if store is not None:
                store = store.step(["log", [s.to_dict() for s in applied], epsilon])
        with fit_store.using(store):
            done, kept, after = apply_source(source, sequence, views_per_batch)
    line = tuple(s.record() for s in prefix if s.domain == "line integrals")
    return binned_source(done, binning), kept, (*history, log, *line, *after)


def calibrated_pixels(
    counts: CalibrationFrames,
    prepare: _Fit,
    prefix: Sequence[Step],
    epsilon: float,
    linear_limit: tuple[float, str] | None,
    views_per_batch: int | None,
    *,
    take_log: bool,
) -> tuple[CorrectedSource, Correction, Correction]:
    """Read the selected native calibration and frame-local corrections on the consuming device."""
    n, nv, nu = counts.shape
    limit = np.float32(np.inf if linear_limit is None else linear_limit[0])
    lock = RLock()
    fits: dict[_Rows, _Measuring] = {}

    def measure(window: _Rows, publish: _Publish) -> Calibration:
        fitted = prepare(window, publish)
        if linear_limit is not None:
            record = fitted.records[0]
            record.found["linear_limit_line_integral"] = linear_limit_edge(
                record, linear_limit, fitted.fields, fitted.view_scales
            )
        return fitted

    def calibration(rows: _Rows, window: _Rows) -> _Measuring:
        """The calibration measuring ``rows`` (None: all), else one started for ``window``."""
        with lock:
            found = next(
                (
                    fit
                    for held, fit in fits.items()
                    if held is None
                    or (rows is not None and held[0] <= rows[0] and rows[1] <= held[1])
                ),
                None,
            )
            if found is None:
                window = None if window == (0, nv) else window
                found = fits[window] = _Measuring(partial(measure, window))
        return found

    def used() -> Calibration:
        """The calibration measured last: the one the corrections read."""
        with lock:
            last = next(reversed(fits.values()), None)
        return (calibration(None, None) if last is None else last).through(None)

    flat = _CalibrationRecord(used)
    log = Correction("log", {"epsilon": epsilon})
    tallies = _Findings(n, nv, 2)

    def apply(
        ids: ViewIDs,
        first: int,
        stop: int,
        band: slice[int, int, None],
        local: Sequence[Step],
        pixels: jax.Array,
        fitted: Calibration,
        tables: _Tables,
    ) -> jax.Array:
        fields, _, interpolation, _ = fitted
        lo, hi, blend, scale = interpolation
        sets, a, b = bracketing_sets(lo[ids], hi[ids])
        flats, dark, usable, weights, gaps = tables(band.start, band.stop, tuple(map(int, sets)))
        result, nonpositive, bad, above = first_pass(
            pixels,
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
                    fitted.view_scales,
                    float(total[1]) / (n * nv * nu),
                )
        return result[:, output]

    return _RawSource(counts, calibration, prefix, views_per_batch, apply), flat, log
