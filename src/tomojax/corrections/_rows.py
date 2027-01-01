"""Owned corrected detector-row bands without a materialized projection stack."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from threading import Lock
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from tomojax._parameters import FLAT_WEIGHTS, FlatWeighting
from tomojax._typed_arrays import has_window
from tomojax.core.devices import current_device
from tomojax.core.host_transfer import upload_host
from tomojax.core.host_volume import mapped

from ._engine import (
    Corrected,
    apply_steps,
    correct_view_batches,
    first_pass,
    frame_batch_size,
    log_batches,
    ordered_steps,
    reject_nonfinite,
)
from ._fields import Fields, linear_limit_edge
from ._records import Correction
from ._row_slabs import block_rows
from ._steps import RadialDistortion, Step, apply_radial_window, radial_coordinates
from ._validation import positive_finite
from .calibration import calibration

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from tomojax._data import FramePixels
    from tomojax._typed_arrays import FrameReader


@dataclass(frozen=True)
class _RadialWindow(RadialDistortion):
    first: int

    def apply(self, batch: jax.Array) -> jax.Array:
        return apply_radial_window(self, batch, self.first)


def preview_window(
    steps: Sequence[Step], shape: tuple[int, int], lower: int, upper: int, factor: int
) -> tuple[slice[int, int, None], tuple[Step, ...]]:
    """Propagate complete native output blocks backwards across the ordered corrections.

    Parameters
    ----------
    steps : sequence of Step
        Corrections in their supplied order.
    shape : tuple of int
        Native detector rows and columns.
    lower, upper : int
        Half-open row bounds in the binned output.
    factor : int
        Native block size.

    Returns
    -------
    tuple
        Native input interval and its locally registered correction steps.
    """
    from ._validation import check_rows

    rows, cols = shape
    check_rows((lower, upper), rows, factor)
    first, stop = lower * factor, upper * factor
    needed_first, needed_stop = first, stop
    for _, step in reversed(ordered_steps(steps)):
        reach = step.row_reach()
        if isinstance(step, RadialDistortion):
            y, _ = radial_coordinates(step, first, stop, cols)
            y = jnp.clip(y, 0, rows - 1)
            first = int(jnp.floor(jnp.min(y)))
            stop = min(rows, int(jnp.floor(jnp.max(y))) + 2)
        elif reach is not None:
            first, stop = max(0, first - reach), min(rows, stop + reach)
        else:
            # Selection statistics, propagation and undeclared transforms need their full input.
            first, stop = 0, rows
        needed_first, needed_stop = min(first, needed_first), max(stop, needed_stop)
    first = needed_first // factor * factor
    stop = min(rows, (needed_stop + factor - 1) // factor * factor)
    local = tuple(
        _RadialWindow(center=step.center, coefficients=step.coefficients, first=first)
        if first and isinstance(step, RadialDistortion)
        else step
        for step in steps
    )
    return slice(first, stop), local


@dataclass
class CorrectedRows:
    """Owned device projections and their records, completed only when requested.

    Parameters
    ----------
    projections : jax.Array
        Corrected line integrals of the requested rows, in (view, row, column) order.
    flat : Correction
        Record of the flat and dark normalization.
    steps : tuple of Step
        Corrections applied after normalization, in order.
    epsilon : float
        Floor applied to transmission before the logarithm.
    counts : tuple of jax.Array
        Device counts of nonpositive transmissions and of nonfinite results.
    raw : numpy.ndarray
        Raw detector counts read for these rows.
    """

    projections: jax.Array
    flat: Correction
    steps: tuple[Step, ...]
    epsilon: float
    counts: tuple[jax.Array, jax.Array]
    raw: np.ndarray

    @property
    def records(self) -> tuple[Correction, ...]:
        """Correction records for these measured rows, including any sampling halo.

        Returns
        -------
        tuple of Correction
            Flat normalization, transmission steps, logarithm and line-integral steps.

        Raises
        ------
        ValueError
            If any corrected value is not finite.
        """
        reject_nonfinite(int(self.counts[1]), 0, len(self.projections))
        log = Correction(
            "log", {"epsilon": self.epsilon}, {"nonpositive_transmission": int(self.counts[0])}
        )
        return _applied((self.flat,), self.steps, log)


def raw_cache_bytes(counts: np.ndarray | FrameReader) -> int:
    """Estimate the bytes held in the raw reader's two cached blocks and its prefetch.

    Parameters
    ----------
    counts : numpy.ndarray or FrameStack
        Raw acquisition in (view, row, column) order. A lazy stack supplies its
        shape and dtype without reading detector pixels.

    Returns
    -------
    int
        Bytes of resident counts for an array, or bytes of raw blocks cached
        for a file. In-flight transfers can retain older blocks.
    """
    if isinstance(counts, np.ndarray):
        return counts.nbytes
    views, rows, cols = counts.shape
    itemsize = np.dtype(counts.dtype).itemsize
    return views * min(rows, 3 * block_rows((views, rows, cols), itemsize)) * cols * itemsize


class RowReader:
    """Cache two raw blocks and prefetch the next. Reads within a block return views.

    The first block is read from the start, while the calibration is computed.
    """

    def __init__(self, counts: np.ndarray | FrameReader) -> None:
        self.counts = counts
        views, rows, cols = counts.shape
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tomojax-raw-rows")
        # Different GPUs can finish either side of a block boundary first.
        self.blocks: dict[int, np.ndarray] = {}
        self.next_first, self.future = 0, None
        self.batch: int = rows
        if isinstance(counts, np.ndarray):  # already in memory: one block, never read
            self.blocks[0] = counts
        else:
            self.batch = block_rows((views, rows, cols), np.dtype(counts.dtype).itemsize)
            self.future = self.pool.submit(self._read, 0)

    def _read(self, first: int) -> np.ndarray:
        assert not isinstance(
            self.counts, np.ndarray
        )  # resident counts occupy a single cached block
        stop = min(first + self.batch, self.counts.shape[1])
        assert has_window(self.counts)
        return self.counts.window(slice(first, stop), slice(None))[:]

    def read(self, first: int, stop: int, views: slice | np.ndarray) -> np.ndarray:
        """Rows ``first:stop`` of the selected views, joining blocks only across a boundary."""
        rows = self.counts.shape[1]
        parts: list[np.ndarray] = []
        at = first
        while at < stop:
            block = at // self.batch * self.batch
            if block not in self.blocks:
                if block != self.next_first:
                    if self.future is not None and not self.future.cancel():
                        _ = self.future.result()
                        del _
                    self.future = self.pool.submit(self._read, block)
                assert self.future is not None
                if len(self.blocks) == 2:
                    del self.blocks[next(iter(self.blocks))]
                self.blocks[block] = self.future.result()
                self.next_first = block + self.batch
                self.future = (
                    self.pool.submit(self._read, self.next_first)
                    if self.next_first < rows
                    else None
                )
            end = min(stop, block + self.batch)
            parts.append(self.blocks[block][views, at - block : end - block])
            at = end
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.blocks.clear()
        self.future = None


def slab_steps(steps: Sequence[Step]) -> list[tuple[str, Step]]:
    """Validate that every step can run independently on complete detector rows.

    Raises ``InvalidParameter`` if any step operates in the counts domain,
    has unbounded row reach, or selects views.

    Parameters
    ----------
    steps : sequence of Step
        Proposed raw corrections.

    Returns
    -------
    list of tuple
        Domain and step pairs in pipeline order.
    """
    from tomojax.errors import InvalidParameter

    ordered = ordered_steps(steps)
    for i, step in enumerate(steps):
        if step.domain == "counts" or step.row_reach() is None or step.selects_views:
            raise InvalidParameter(
                f"corrections[{i}]",
                "streamed corrections require row-local transmission or line-integral steps "
                "without view selection",
            )
    return ordered


@contextmanager
def corrected_row_source(
    counts: np.ndarray | FrameReader,
    *,
    flats: FramePixels | None,
    flat_positions: np.ndarray | None,
    darks: FramePixels | None,
    white_level: float | None,
    steps: Sequence[Step],
    epsilon: float = 1e-6,
    view_positions: np.ndarray | None = None,
    exposure_times: np.ndarray | float | None = None,
    flat_exposure_times: np.ndarray | float | None = None,
    host: bool = False,
    dark_source: str | None = None,
    linear_limit: tuple[float, str] | None = None,
    flat_weights: FlatWeighting = FLAT_WEIGHTS,
    applied: list[Correction] | None = None,
) -> Generator[Callable[[int, int], CorrectedRows | Corrected]]:
    """Read corrected detector-row intervals without a materialized projection stack.

    Each request returns owned projections, independent of later reads and
    context closure. Transmission and line-integral steps with finite row reach
    read their native halo. Counts-domain steps, steps with unbounded row reach,
    and view-selecting steps are rejected by :func:`slab_steps` before opening
    the reader. Raw inputs must be NumPy arrays or support lazy detector
    windows. The source and calibration arrays must remain unchanged until this
    context closes.

    Parameters
    ----------
    counts : array-like
        Detector counts with shape ``(views, rows, columns)``. May be a lazy source.
    flats : array-like or None
        Open-beam frames with shape ``(frames, rows, columns)``, or None when
        white_level supplies the open-beam count.
    flat_positions : numpy.ndarray or None
        Number of views recorded before each flat frame. Frames at the same
        position form one set; None puts all frames in one set.
    darks : array-like or None
        Dark frames with shape ``(frames, rows, columns)``; None uses zero dark.
    white_level : float or None
        Positive open-beam count used when flats is None.
    steps : sequence of Step
        Corrections, run by domain and in the supplied order within each domain.
    epsilon : float, optional
        Positive transmission floor before the logarithm. Default is 1e-6.
    view_positions : numpy.ndarray or None, optional
        Position of each view among the flats. Defaults to ``i + 0.5`` for view i.
    exposure_times : numpy.ndarray or float or None, optional
        Sample exposure durations in seconds, one per view or a common duration.
    flat_exposure_times : numpy.ndarray or float or None, optional
        Flat exposure durations in seconds, one per flat or a common duration.
    host : bool, optional
        Return NumPy bands using bounded device view batches, instead of keeping
        the whole corrected band on the device. Default is False.
    dark_source : str or None, optional
        What removed the dark before the counts were recorded (a camera that
        subtracts it, say), kept in the record as ``dark_removed_by`` in place of
        a count of dark frames. Default None.
    linear_limit : tuple of (float, str) or None, optional
        The detector's stated linear range in counts and where it is stated. The
        record keeps the fraction of counts above it and the line integral where
        it ends, and a warning names both when any count lies above. Default None.
    flat_weights : {'views', 'position'}, optional
        How a view between two flat sets blends them, as for
        :func:`tomojax.corrections.correct_frames`.
    applied : list of Correction or None, optional
        Receives the ordered acquisition-wide correction records (flat/dark
        calibration, transmission steps, logarithm, and line-integral steps)
        once calibration finishes.

    Yields
    ------
    callable
        Reader accepting a half-open row interval ``(first, stop)`` and returning
        corrected rows with their correction records. Use within a ``with`` block.

    Raises
    ------
    ValueError
        If steps require full frames or select views, or calibration or positions
        are invalid.
    TypeError
        If counts lack detector-window access or a correction is not a Step.
    """
    ordered = slab_steps(steps)
    if not isinstance(counts, np.ndarray) and not hasattr(counts, "window"):
        raise TypeError("streamed counts must be NumPy arrays or support detector windows")
    epsilon = positive_finite(epsilon, "epsilon")
    views, rows, cols = counts.shape
    reader = None if host else RowReader(counts)
    try:
        prepared = calibration(
            views, (rows, cols), flats=flats, flat_positions=flat_positions, darks=darks,
            white_level=white_level, epsilon=epsilon, view_positions=view_positions,
            exposure_times=exposure_times, flat_exposure_times=flat_exposure_times,
            dark_source=dark_source, counts=counts, flat_weights=flat_weights,
        )  # fmt: skip
        fields, records, interpolation, view_scales = prepared
        limit = np.float32(np.inf if linear_limit is None else linear_limit[0])
        edge = (
            None
            if linear_limit is None
            else linear_limit_edge(records[0], linear_limit, fields, view_scales)
        )
        read_lock = Lock()
        device_interpolation = cache(prepared.device_interpolation)

        line_steps = tuple(s for domain, s in ordered if domain == "line integrals")
        transmission_steps = tuple(s for domain, s in ordered if domain == "transmission")

        if applied is not None:
            applied.extend(_applied(records, steps, Correction("log", {"epsilon": epsilon})))

        def correct(first: int, stop: int) -> CorrectedRows | Corrected:
            band, local = preview_window(steps, (rows, cols), first, stop, 1)
            output = slice(first - band.start, stop - band.start)
            if host:
                corrected = _correct_host_rows(
                    counts,
                    fields,
                    interpolation,
                    records[0],
                    band,
                    local,
                    epsilon,
                    limit,
                    edge,
                )
                return corrected._replace(projections=corrected.projections[:, output])
            assert reader is not None
            with read_lock:
                raw = reader.read(band.start, band.stop, slice(None))
            device = current_device()
            raw = raw.astype(raw.dtype.newbyteorder("="), copy=False)
            selected = fields.window(band)
            projections, nonpositive, nonfinite, above = first_pass(
                upload_host(raw, device),
                *device_interpolation(device),
                selected.flats,
                selected.dark,
                selected.usable,
                weights=None if selected.weights is None else selected.weights.at(slice(None)),
                epsilon=epsilon,
                line_steps=line_steps,
                transmission_steps=transmission_steps,
                fill_gaps=not bool(selected.usable.all()),
                limit=limit,
            )
            nonpositive, above = nonpositive.sum(), above.sum()
            nonpositive.copy_to_host_async()
            nonfinite.copy_to_host_async()
            flat = _band_calibration(records[0], selected.usable, above, raw.size, edge)
            return CorrectedRows(
                projections[:, output],
                flat,
                tuple(steps),
                epsilon,
                (nonpositive, nonfinite),
                raw[:, output],
            )

        yield correct
    finally:
        if reader is not None:
            reader.close()


def _applied(
    records: tuple[Correction, ...],
    steps: Sequence[Step],
    log: Correction,
) -> tuple[Correction, ...]:
    before = (s.record() for s in steps if s.domain == "transmission")
    after = (s.record() for s in steps if s.domain == "line integrals")
    return (*records, *before, log, *after)


def _correct_host_rows(
    counts: np.ndarray | FrameReader,
    fields: Fields,
    interpolation: tuple[np.ndarray, ...],
    flat_record: Correction,
    rows: slice,
    steps: tuple[Step, ...],
    epsilon: float,
    limit: np.float32,
    edge: float | None,
) -> Corrected:
    """Correct a host band with bounded raw reads and device workspaces."""
    if isinstance(counts, np.ndarray):
        raw = counts[:, rows]
    else:
        assert has_window(counts)
        raw = counts.window(rows, slice(None))
    selected = fields.window(rows)
    output = np.empty(raw.shape, np.float32)
    batch = frame_batch_size(raw.shape[0], raw.shape[1], raw.shape[2], ())
    transmission = tuple(s for s in steps if s.domain == "transmission")
    line = tuple(s for s in steps if s.domain == "line integrals")
    tally = correct_view_batches(
        raw, output, selected, interpolation, batch, epsilon=epsilon, take_log=not transmission,
        limit=limit,
    )  # fmt: skip
    above = int(tally[2])
    if transmission:
        output, _, _ = apply_steps(output, transmission, None)
        output, tally = log_batches(output, (), epsilon, None)
    output, kept, rest = apply_steps(output, line, None)
    flat = _band_calibration(flat_record, selected.usable, above, int(np.prod(raw.shape)), edge)
    log = Correction("log", {"epsilon": epsilon}, {"nonpositive_transmission": int(tally[0])})
    corrected = mapped(output)
    return Corrected(corrected, (flat, *(s.record() for s in transmission), log, *rest), kept)


def _band_calibration(
    record: Correction,
    usable: np.ndarray,
    above: int | jax.Array,
    size: int,
    edge: float | None,
) -> Correction:
    """Keep the global illumination settings and report what this detector band measured."""
    found = dict(record.found)
    found["pixels_without_light"] = int(np.count_nonzero(~usable))
    if edge is not None:
        found["counts_above_linear_limit"] = int(above) / size
        found["linear_limit_line_integral"] = edge
    return Correction("flat_dark", record.settings, found)
