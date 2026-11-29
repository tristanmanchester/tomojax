"""Correct counts in view batches and complete sinogram rows in bounded slabs.

Counts steps precede flat/dark calibration, then transmission steps precede
-log, and line-integral steps follow it. Whole-row steps use every view of a
row at once; other steps use batches of views. A pre-log row step stages
transmission, not line integrals, when the pipeline needs both kinds of batch.

A row-efficient source can fuse calibration, row corrections and log without
an intermediate host stack. Detector binning always averages the corrected
line integrals. Both paths materialize the final corrected host stack.
"""

from __future__ import annotations

from contextlib import closing
from functools import cache, partial
import logging
import threading
from typing import TYPE_CHECKING, Any, NamedTuple, NotRequired, TypedDict, Unpack

import jax
import jax.numpy as jnp
import numpy as np

from tomojax import progress
from tomojax._parameters import FLAT_WEIGHTS, FlatWeighting, flat_weighting
from tomojax.core.array_ops import check_binning, mean_detector_pixels
from tomojax.core.compilation_cache import enable_persistent_compilation_cache
from tomojax.core.devices import current_device
from tomojax.core.host_transfer import upload_host
from tomojax.core.host_volume import (
    HostStack,
    discard_failed_outputs,
    fetch,
    host_array,
    mapped,
    store,
)
from tomojax.core.registration import correction_images

from ._batches import (
    HostCopies,
    copy_projections,
    correction_group,
    view_batches,
    view_workspace_bytes,
)
from ._fields import CalibrationFrames, Fields, bracketing_sets, flat_fields
from ._flat_weights import view_weights
from ._records import Correction, Json
from ._row_slabs import correct_host_views, fit_row_slabs, host_rows, run_devices, spread
from ._steps import DOMAINS, Fit, Step, step_name
from ._validation import check_scan_steps, positive_finite, validated_views_per_batch

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from tomojax._data import FrameStack
    from tomojax._typed_arrays import Device
    from tomojax.core.host_volume import HostOutputs

LOG = logging.getLogger(__name__)
# Correction programs are compiled per detector shape and step; later runs reuse them.
enable_persistent_compilation_cache()

# Host memory a batch of views (or slab of rows) may take, as float32.
_BATCH_BYTES = 256 * 2**20


def correct_frames(
    counts: Any,
    *,
    flats: Any,
    flat_positions: np.ndarray | None,
    darks: Any,
    white_level: float | None,
    steps: Sequence[Step],
    epsilon: float,
    view_positions: np.ndarray | None = None,
    exposure_times: np.ndarray | float | None = None,
    flat_exposure_times: np.ndarray | float | None = None,
    views_per_batch: int | None = None,
    binning: int = 1,
    output_rows: tuple[int, int] | None = None,
    dark_source: str | None = None,
    linear_limit: tuple[float, str] | None = None,
    flat_weights: FlatWeighting = FLAT_WEIGHTS,
) -> Corrected:
    """Convert detector counts to line integrals and record each correction.

    ``flats`` are flat frames and ``flat_positions`` the number of views
    recorded before each (frames at one position are one set; None, one set);
    ``white_level`` stands in for flats on scanners that record it instead.
    A view between two flat sets takes a blend of them set by ``flat_weights``;
    the ``flat_dark`` record reports it.
    ``darks`` default to zero. ``view_positions`` places each view among the
    flats (by default view ``i`` at ``i + 1/2``). ``binning`` averages blocks of
    ``binning`` x ``binning`` detector pixels of the corrected line integrals.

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
    epsilon : float
        Positive transmission floor before the logarithm.
    view_positions : numpy.ndarray or None, optional
        Position of each view among the flats. Defaults to ``i + 0.5`` for view i.
    exposure_times : numpy.ndarray or float or None, optional
        Sample exposure durations in seconds, one per view or a common duration.
    flat_exposure_times : numpy.ndarray or float or None, optional
        Flat exposure durations in seconds. Supply both exposure arrays to compare
        dark-subtracted count rates rather than integrated counts.
    views_per_batch : int or None, optional
        Positive view-batch size. None selects a memory-bounded size automatically.
    binning : int, optional
        Positive detector-block side length for mean binning of the corrected line
        integrals. Default is 1; incomplete edge blocks are dropped.
    output_rows : tuple of int or None, optional
        Half-open interval in the binned detector. Calibration uses the original detector;
        the selected corrections determine which native rows must be read.
    dark_source : str or None, optional
        What removed the dark before the counts were recorded (a camera that
        subtracts it, say), kept in the record as ``dark_removed_by`` in place of
        a count of dark frames. Default None.
    linear_limit : tuple of (float, str) or None, optional
        The detector's stated linear range in counts and where it is stated. The
        record keeps the fraction of counts above it and the line integral where
        it ends, and a warning names both when any count lies above. Default None.
    flat_weights : {'views', 'position'}, optional
        How a view between two flat sets blends them. ``"views"`` measures from a
        sample of the views how much of each set every view contains, and
        interpolates in position where the views say nothing; ``"position"``
        interpolates linearly in position alone.

    Returns
    -------
    Corrected
        Float32 host line integrals, correction records and kept input-view indices.

    Raises
    ------
    ValueError
        If calibration, positions, batching, binning or correction domains are invalid.
    TypeError
        If a correction is not a Step.

    Examples
    --------
    >>> import numpy as np
    >>> from tomojax.corrections import correct_frames
    >>> result = correct_frames(
    ...     np.full((2, 3, 4), 50),
    ...     flats=None,
    ...     flat_positions=None,
    ...     darks=None,
    ...     white_level=100,
    ...     steps=(),
    ...     epsilon=1e-6,
    ... )
    >>> result.projections.shape
    (2, 3, 4)
    """
    progress.check_canceled()
    views_per_batch = validated_views_per_batch(views_per_batch)
    epsilon = positive_finite(epsilon, "epsilon")
    views, rows, cols = (int(s) for s in counts.shape)
    check_binning(binning, rows, cols)
    binning = int(binning)
    band, selected = slice(0, rows), slice(None)
    if output_rows is not None:
        from ._rows import preview_window

        lower, upper = output_rows
        band, steps = preview_window(steps, (rows, cols), lower, upper, binning)
        selected = slice(lower - band.start // binning, upper - band.start // binning)
    ordered = ordered_steps(steps)
    counts_steps = tuple(s for d, s in ordered if d == "counts")
    fields, field_record, interpolation, view_scales = calibration(
        views, (rows, cols), flats=flats, flat_positions=flat_positions, darks=darks, counts=counts,
        white_level=white_level, epsilon=epsilon, view_positions=view_positions,
        exposure_times=exposure_times, flat_exposure_times=flat_exposure_times,
        dark_source=dark_source, counts_steps=counts_steps, flat_weights=flat_weights,
    )  # fmt: skip
    acquisition_fields, acquisition_counts = fields, counts
    if band != slice(0, rows):
        counts = (
            counts.window(band, slice(None)) if hasattr(counts, "window") else counts[:, band, :]
        )
        fields = fields.window(band)
        rows = counts.shape[1]
    line = [s for d, s in ordered if d == "line integrals"]
    head, tail = _split_at_break(line)
    transmission_steps = tuple(s for d, s in ordered if d == "transmission")
    transmission_head, transmission_tail = _split_at_break(list(transmission_steps))
    limit = np.float32(np.inf if linear_limit is None else linear_limit[0])
    with discard_failed_outputs() as outputs:
        fused = _fused_steps(counts, ordered, views_per_batch)
        if fused is not None:
            out, tally = _correct_fitted_rows(
                counts,
                fields,
                interpolation,
                fused[1],
                outputs=outputs,
                transmission_steps=fused[0],
                epsilon=float(epsilon),
                factor=binning,
                limit=limit,
            )
            kept, tail_records, head = np.arange(views), (), line
        else:
            staged = bool(tail or transmission_tail)  # Tails need full frames.
            factor = 1 if staged else binning
            steps_in_batch = (*counts_steps, *transmission_steps, *head)
            batch = views_per_batch or frame_batch_size(views, rows, cols, steps_in_batch)
            workspace = None if staged else view_workspace_bytes(counts, batch, steps_in_batch)
            out = outputs.stack((views, rows // factor, cols // factor), workspace=workspace)
            tally = correct_view_batches(
                counts, out, fields, interpolation, batch, counts_steps=counts_steps,
                transmission_steps=tuple(transmission_head),
                line_steps=() if transmission_tail else tuple(head),
                epsilon=float(epsilon), factor=factor, take_log=not transmission_tail, limit=limit,
            )  # fmt: skip
            if transmission_tail:
                out, _, _ = apply_steps(out, transmission_tail, views_per_batch)
                out, log_tally = log_batches(out, tuple(head), epsilon, views_per_batch)
                tally = np.append(log_tally, tally[2])
            out, kept, tail_records = apply_steps(out, tail, views_per_batch)
            if staged and binning > 1:
                out = _binned(out, binning, views_per_batch, outputs.stack)
        if linear_limit is not None:
            report_linear_limit(
                field_record[0],
                linear_limit,
                acquisition_fields,
                view_scales,
                float(tally[2]) / counts_size(counts),
            )
        found: dict[str, Json] = {"nonpositive_transmission": int(tally[0])}
        log = Correction("log", {"epsilon": float(epsilon)}, found)
        records = tuple(
            [s.record() for s in counts_steps] + list(field_record)
            + [s.record() for s in transmission_steps] + [log]
            + [s.record() for s in head] + list(tail_records)
        )  # fmt: skip
        out = mapped(out) if output_rows is None else np.array(mapped(out)[:, selected])
        if progress.previewing():
            with progress.task("correction", "central sinograms", None, ""):
                progress.preview(
                    lambda: correction_images(
                        acquisition_counts,
                        out,
                        kept,
                        binning,
                        "counts",
                        first_output_row=0 if output_rows is None else output_rows[0],
                    ),
                    final=True,
                )
        return Corrected(out, records, kept)


class Calibration(NamedTuple):
    """An acquisition's flat and dark fields, their record and each view's flat weights."""

    fields: Fields
    records: tuple[Correction, ...]
    interpolation: tuple[np.ndarray, ...]
    view_scales: np.ndarray


def calibration(
    views: int,
    shape: tuple[int, int],
    *,
    flats: CalibrationFrames | None,
    flat_positions: np.ndarray | None,
    darks: CalibrationFrames | None,
    white_level: float | None,
    epsilon: float,
    view_positions: np.ndarray | None,
    exposure_times: np.ndarray | float | None,
    flat_exposure_times: np.ndarray | float | None,
    dark_source: str | None,
    counts: CalibrationFrames,
    counts_steps: tuple[Step, ...] = (),
    flat_weights: FlatWeighting = FLAT_WEIGHTS,
) -> Calibration:
    """Flat and dark fields of a whole ``shape`` detector, and each view's weights of them.

    Arguments mean what they do for :func:`correct_frames`. With ``flat_weights``
    ``"views"`` the ``counts`` themselves weight the sets (:mod:`._flat_weights`).
    """
    flat_weights = flat_weighting(flat_weights)
    at = (
        np.arange(views) + 0.5 if view_positions is None else np.asarray(view_positions, np.float64)
    )
    if at.shape != (views,) or not np.isfinite(at).all():
        raise ValueError(f"view_positions needs one finite position for each of the {views} views")
    view_scales, flat_scales = exposure_scales(exposure_times, flat_exposure_times, views, flats)
    fields, records = flat_fields(
        flats, flat_positions, darks, white_level, shape, epsilon, flat_scales=flat_scales,
        dark_source=dark_source,
    )  # fmt: skip
    if flat_scales is not None and exposure_times is not None:
        records[0].settings["sample_exposure_range_s"] = [
            float(np.min(exposure_times)),
            float(np.max(exposure_times)),
        ]
    interpolation = position_weights(at, fields.positions, exposure_scales=view_scales)
    if len(fields.positions) > 1:
        records[0].settings["flat_weights"] = flat_weights
        if flat_weights == "views":
            fields.weights, found = view_weights(counts, fields, interpolation, counts_steps)
            records[0].found.update(found)
    return Calibration(fields, records, interpolation, view_scales)


class Corrected(NamedTuple):
    """Corrected line integrals with records and input-view indices.

    Parameters
    ----------
    projections : numpy.ndarray
        Float32 corrected line integrals of shape ``(views, rows, columns)``.
    records : tuple of Correction
        Records in correction order.
    kept : numpy.ndarray
        Increasing indices of retained views in the original input stack.
    """

    projections: np.ndarray
    records: tuple[Correction, ...]
    kept: np.ndarray  # indices of the input views, increasing


def correct_projections(
    projections: Any, steps: Sequence[Step], *, views_per_batch: int | None = None
) -> Corrected:
    """Correct a line-integral stack and record the steps applied.

    Parameters
    ----------
    projections : array-like
        Line integrals with shape ``(views, rows, columns)``; copied to float32.
    steps : sequence of Step
        Corrections acting on line integrals, in the order to run them.
    views_per_batch : int or None, optional
        Positive view-batch size. None selects a memory-bounded size automatically.

    Returns
    -------
    Corrected
        Corrected host line integrals, correction records and kept input-view indices.

    Raises
    ------
    ValueError
        If a step does not act on line integrals or views_per_batch is invalid.
    TypeError
        If a correction is not a Step.

    Examples
    --------
    >>> import numpy as np
    >>> from tomojax.corrections import BeamHardening, correct_projections
    >>> result = correct_projections(np.ones((2, 3, 4)), [BeamHardening((1, 0.05))])
    >>> result.projections.shape
    (2, 3, 4)
    """
    progress.check_canceled()
    views_per_batch = validated_views_per_batch(views_per_batch)
    ordered = ordered_steps(steps)
    check_scan_steps(steps)
    out, kept, records = apply_steps(
        copy_projections(projections, steps), [s for _, s in ordered], views_per_batch
    )
    out = mapped(out)
    if steps and progress.previewing():
        with progress.task("correction", "central sinograms", None, ""):
            progress.preview(
                lambda: correction_images(projections, out, kept, 1, "line_integrals"), final=True
            )
    return Corrected(out, records, kept)


def frame_batch_size(views: int, rows: int, cols: int, steps: Sequence[Step]) -> int:
    """Views per batch: 256 MiB of float32 views and their steps' workspace.

    A batch is written to the host stack in one piece, and a parallel file
    system writes pieces of tens of megabytes several times faster than single
    frames.
    """
    workspace = max((s.workspace_pixels(rows, cols) for s in steps), default=0)
    pixels = rows * cols + workspace
    return max(1, min(views, _BATCH_BYTES // (4 * pixels)))


def ordered_steps(steps: Sequence[Step]) -> list[tuple[str, Step]]:
    """``steps`` by domain (counts, transmission, line integrals), in order within each."""
    for step in steps:
        if not isinstance(step, Step):
            raise TypeError(
                f"corrections take tomojax.corrections steps, not {type(step).__name__}"
            )
        if step.domain not in DOMAINS:
            raise ValueError(f"{type(step).__name__} has an unknown domain {step.domain!r}")
        if step.selects_views and step.domain != "line integrals":
            raise ValueError("view-selecting corrections act on line integrals only")
        if step.whole_rows and step.domain == "counts":
            raise ValueError("whole-row corrections act on transmission or line integrals")
    return [(d, s) for d in DOMAINS for s in steps if s.domain == d]


def exposure_scales(
    sample: np.ndarray | float | None,
    flat: np.ndarray | float | None,
    views: int,
    flats: CalibrationFrames | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Convert measured durations to count-rate factors; white levels stay in counts."""
    if flats is None or (sample is None and flat is None):
        return np.ones(views, np.float32), None
    if sample is None or flat is None:
        raise ValueError(
            "Exposure correction needs both exposure_times=... and flat_exposure_times=..."
        )
    rates = []
    for name, value, count in (
        ("exposure_times", sample, views),
        ("flat_exposure_times", flat, len(flats)),
    ):
        times = np.broadcast_to(np.asarray(value, np.float64), (count,))
        if not np.all(np.isfinite(times) & (times > 0)):
            raise ValueError(f"{name} must contain positive finite durations in seconds")
        rates.append(1 / times)
    return rates[0].astype(np.float32), rates[1]


def position_weights(
    q: np.ndarray, positions: np.ndarray, *, exposure_scales: np.ndarray | None = None
) -> tuple[np.ndarray, ...]:
    """For each view at ``q``, the flat sets either side of it and the weight of the later one.

    ``positions`` are the views recorded before each set; views before the
    first set or after the last lie at the near end of the nearest interval.
    """
    last = len(positions) - 1
    hi = np.clip(np.searchsorted(positions, q, side="right"), min(1, last), last)
    lo = np.clip(hi - 1, 0, last)
    span = positions[hi] - positions[lo]
    t = np.where(span > 0, (q - positions[lo]) / np.where(span > 0, span, 1), 0.0)
    t = np.where(q >= positions[-1], 1.0, np.clip(t, 0.0, 1.0)) if len(positions) > 1 else t
    scales = np.ones(len(q), np.float32) if exposure_scales is None else exposure_scales
    return lo.astype(np.int32), hi.astype(np.int32), t.astype(np.float32), scales


@partial(
    jax.jit,
    static_argnames=(
        "epsilon",
        "counts_steps",
        "transmission_steps",
        "line_steps",
        "factor",
        "fill_gaps",
        "take_log",
    ),
)
def first_pass(
    raw: jax.Array,
    lo: jax.Array,
    hi: jax.Array,
    t: jax.Array,
    exposure_scale: jax.Array,
    flats: jax.Array,
    dark: jax.Array,
    usable: jax.Array,
    *,
    epsilon: float,
    weights: jax.Array | np.ndarray | None = None,
    counts_steps: tuple[Step, ...] = (),
    transmission_steps: tuple[Step, ...] = (),
    line_steps: tuple[Step, ...] = (),
    factor: int = 1,
    fill_gaps: bool = True,
    take_log: bool = True,
    limit: jax.Array | np.float32 | float = jnp.inf,
    fits: tuple[Fit | None, ...] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Calibrate raw counts and run the steps after it, and the log; the result and its tallies.

    ``fits`` holds, for each transmission then line-integral step, what
    :meth:`Step.fit` found for these rows, or None for a step that needs no fit.
    The tallies count non-positive transmissions, non-finite results and counts
    above ``limit``.
    """
    fits = (None,) * (len(transmission_steps) + len(line_steps)) if fits is None else fits
    transmission_fits, line_fits = fits[: len(transmission_steps)], fits[len(transmission_steps) :]
    x = raw.astype(jnp.float32)
    # Recorded counts above the camera's stated linear range: counted, never changed.
    above = jnp.sum(x > limit)
    for step in counts_steps:
        x = step.apply(x)
    weight = t[:, None, None]
    if weights is None:
        flat = (1 - weight) * flats[lo] + weight * flats[hi]
    else:  # what the views show of the later set, and of the level, at each end of the interval
        ends = weights[None] if weights.ndim == 3 else weights[lo]
        level = jnp.exp(ends[:, 2] + (ends[:, 3] - ends[:, 2]) * weight)
        weight = ends[:, 0] + (ends[:, 1] - ends[:, 0]) * weight
        flat = ((1 - weight) * flats[lo] + weight * flats[hi]) * level
    transmission = (x - dark) * exposure_scale[:, None, None] / jnp.maximum(flat, epsilon)
    # An unresolved calibration is not a measured transmission. Fill interior
    # gaps before any transmission step can spread the ratio of two noise values.
    transmission = jnp.where(usable, transmission, 1.0)
    if fill_gaps:
        transmission = _interpolate_unmeasured(transmission, usable)
    transmission = run_steps(transmission, transmission_steps, transmission_fits)
    if not take_log:
        return transmission, jnp.asarray(0), jnp.asarray(0), above
    return (
        *_log_transmission(
            transmission, epsilon=epsilon, line_steps=line_steps, factor=factor, fits=line_fits
        ),
        above,
    )


def run_steps(batch: jax.Array, steps: Sequence[Step], fits: Sequence[Fit | None]) -> jax.Array:
    """``steps`` in order on ``batch``; a whole-row step with a fit applies that fit."""
    for step, fit in zip(steps, fits, strict=True):
        batch = step.apply(batch) if fit is None else step.apply_fit(batch, fit)
    return batch


@partial(jax.jit, static_argnames=("epsilon", "line_steps", "factor"))
def _log_transmission(
    transmission: jax.Array,
    *,
    epsilon: float,
    line_steps: tuple[Step, ...] = (),
    factor: int = 1,
    fits: tuple[Fit | None, ...] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Floor and log transmission, then run the phase prefix and bin its result.

    Non-finite results are counted, not replaced: an unknown measurement is not
    zero absorption, and the batch loops reject them.
    """
    nonpositive = jnp.sum(transmission <= 0)
    p = -jnp.log(jnp.maximum(transmission, epsilon))
    p = run_steps(p, line_steps, (None,) * len(line_steps) if fits is None else fits)
    bad = jnp.sum(~jnp.isfinite(p))
    return (mean_detector_pixels(p, factor) if factor > 1 else p), nonpositive, bad


def _interpolate_unmeasured(transmission: jax.Array, usable: jax.Array) -> jax.Array:
    """Fill bracketed calibration gaps from the same view's measured neighbors.

    Only columns between two measured pixels are interpolated. A row with no
    measured pixels, and the unilluminated margins of any row, retain the neutral
    transmission supplied by calibration. Measured pixels, including low-gain
    ones, retain their calibrated transmission.
    """
    cols = transmission.shape[-1]
    column = jnp.arange(cols)
    left = jax.lax.associative_scan(jnp.maximum, jnp.where(usable, column, -1), axis=1)
    right = jax.lax.associative_scan(
        jnp.minimum, jnp.where(usable, column, cols), axis=1, reverse=True
    )
    lower = jnp.take_along_axis(transmission, jnp.clip(left, 0, cols - 1)[None], axis=2)
    upper = jnp.take_along_axis(transmission, jnp.clip(right, 0, cols - 1)[None], axis=2)
    weight = (column - left) / jnp.maximum(right - left, 1)
    filled = lower + weight[None] * (upper - lower)
    interior = ~usable & (left >= 0) & (right < cols)
    return jnp.where(interior[None], filled, transmission)


class _ViewPassSettings(TypedDict):
    epsilon: float
    take_log: bool
    counts_steps: NotRequired[tuple[Step, ...]]
    transmission_steps: NotRequired[tuple[Step, ...]]
    line_steps: NotRequired[tuple[Step, ...]]
    factor: NotRequired[int]
    limit: NotRequired[np.float32]


def correct_view_batches(
    counts: CalibrationFrames,
    out: HostStack,
    fields: Fields,
    interpolation: tuple[np.ndarray, ...],
    batch: int,
    *,
    fits: tuple[Fit | None, ...] | None = None,
    progressed: Callable[[int], None] | None = None,
    **settings: Unpack[_ViewPassSettings],
) -> np.ndarray:
    """Run ``first_pass`` over batches of views into ``out`` on the run's devices; the tally.

    ``fits`` are the host fits of the whole-row steps among the transmission and
    line-integral steps (:func:`first_pass`). ``progressed(stop)`` is called once
    views up to ``stop`` have been read; by default the active load task counts
    them. The tally counts non-positive transmissions, non-finite results and
    counts above the linear limit.
    """
    lo, hi, t, exposure_scale = interpolation
    between = fields.weights
    fill_gaps = not bool(fields.usable.all())
    # Each worker's device fields, and the flat sets (with their weights) it holds:
    # consecutive batches mostly lie between the same sets, so they are uploaded once.
    held = threading.local()

    def work(start: int, stop: int, raw: np.ndarray) -> list[int]:
        device = current_device()
        if getattr(held, "device", None) != device:
            held.device, held.sets = device, None
            held.dark, held.usable = (
                jax.device_put(f, device) for f in (fields.dark, fields.usable)
            )
            held.fits = None if fits is None else jax.device_put(fits, device)
        sets, a, b = bracketing_sets(lo[start:stop], hi[start:stop])
        if held.sets is None or not np.array_equal(held.sets, sets):
            held.sets, held.flats = sets, jax.device_put(fields.flats[sets], device)
            # The batch's sets are consecutive: all but the last start an interval.
            held.weights = (
                None if between is None else jax.device_put(between.at(slice(None), sets[:-1]))
            )
        done = first_pass(
            upload_host(raw, device), a, b, t[start:stop], exposure_scale[start:stop],
            held.flats, held.dark, held.usable, weights=held.weights, fill_gaps=fill_gaps,
            fits=held.fits, **settings,
        )  # fmt: skip
        found = [int(b) for b in done[1:]]
        copies.into(out[start:stop], done[0])
        reject_nonfinite(found[1], start, stop)
        return found

    views = counts.shape[0]
    if progressed is None:
        load = progress.for_unit("views")
        progressed = None if load is None else lambda stop: load.advance(stop, {})

    def read() -> Generator[tuple[int, int, np.ndarray]]:
        with closing(view_batches(counts, views, batch)) as batches:
            for start, stop, raw in batches:
                if progressed is not None:
                    progressed(stop)
                yield start, stop, raw

    parts = (
        *settings.get("counts_steps", ()),
        "flat_dark",
        *settings.get("transmission_steps", ()),
        *(("log",) if settings["take_log"] else ()),
        *settings.get("line_steps", ()),
        *(("binned",) if settings.get("factor", 1) > 1 else ()),
    )
    with (
        correction_group(parts, range(0, views, batch), "view batches", run_devices()),
        HostCopies() as copies,
        closing(read()) as batches,
    ):
        return spread(batches, work, found=3, unit="view batches", preparing="correct view batch")


def counts_size(counts: CalibrationFrames) -> int:
    """How many recorded counts a stack holds."""
    return int(np.prod(counts.shape))


def linear_limit_edge(limit: float, fields: Fields, view_scales: np.ndarray) -> float:
    """The median line integral of a count at ``limit``: -log((limit - dark) x scale / flat)."""
    from tomojax.core.host_volume import host_array

    values = host_array((len(fields.flats), int(fields.usable.sum())), dtype=np.float64)
    numerator = (limit - fields.dark[fields.usable]) * float(np.median(view_scales))
    for row, flat in zip(values, fields.flats, strict=True):
        ratio = numerator / flat[fields.usable].astype(np.float64)
        row[:] = -np.log(np.maximum(ratio, np.finfo(np.float64).tiny))
    return float(np.median(values.reshape(-1), overwrite_input=True))


def report_linear_limit(
    record: Correction,
    linear_limit: tuple[float, str],
    fields: Fields,
    view_scales: np.ndarray,
    fraction: float,
) -> None:
    """Record the camera's stated linear range and what lies above it; warn when anything does.

    The line integral where the range ends is the median over measured pixels of
    -log((limit - dark) x exposure scale / flat): smaller line integrals come from counts
    above the range, so they are unreliable, and saturated air reads as absorbing.
    """
    limit, source = linear_limit
    edge = linear_limit_edge(limit, fields, view_scales)
    record.settings["linear_limit"] = float(limit)
    record.settings["linear_limit_source"] = source
    record.found["counts_above_linear_limit"] = fraction
    record.found["linear_limit_line_integral"] = edge
    if fraction > 0:
        LOG.warning(
            "%.1f%% of the recorded counts lie above the detector's stated linear range "
            "(%g counts, %s): line integrals below about %.3f are unreliable, and saturated "
            "air reads as absorbing.",
            100 * fraction, limit, source, edge,
        )  # fmt: skip


def log_batches(
    out: HostStack, steps: tuple[Step, ...], epsilon: float, views_per_batch: int | None
) -> tuple[HostStack, np.ndarray]:
    """Replace a host transmission stack by line integrals, counting log findings."""
    views, rows, cols = out.shape
    batch = views_per_batch or frame_batch_size(views, rows, cols, steps)

    def run(values: np.ndarray) -> tuple[jax.Array, ...]:
        return _log_transmission(
            upload_host(values, current_device()), epsilon=epsilon, line_steps=steps
        )

    tally = correct_host_views(out, out, batch, run, parts=("log", *steps), found=2)
    reject_nonfinite(int(tally[1]), 0, views)
    return out, tally


def reject_nonfinite(count: int, start: int, stop: int) -> None:
    """Raise for NaN or infinite line integrals: they are not measurements of zero absorption."""
    if count:
        raise ValueError(
            f"{count} corrected line integrals in views {start}-{stop - 1} are not finite; "
            "check the raw counts, flats and darks, and any correction step for NaN or Inf"
        )


def _fused_steps(
    counts: CalibrationFrames, ordered: Sequence[tuple[str, Step]], views_per_batch: int | None
) -> tuple[tuple[Step, ...], tuple[Step, ...]] | None:
    """The transmission and line-integral steps, when they can be fitted on rows of ``counts``.

    Every step must need whole rows without selecting views, and the source must
    read a window of rows without decoding whole frames; otherwise None.
    """
    if views_per_batch is not None or not ordered:
        return None
    if any(d == "counts" or not s.whole_rows or s.selects_views for d, s in ordered):
        return None
    if not isinstance(counts, np.ndarray) and not getattr(counts, "_efficient_row_windows", False):
        return None
    line = tuple(s for d, s in ordered if d == "line integrals")
    return tuple(s for d, s in ordered if d == "transmission"), line


def _correct_fitted_rows(
    counts: np.ndarray | FrameStack,
    fields: Fields,
    interpolation: tuple[np.ndarray, ...],
    steps: tuple[Step, ...],
    *,
    outputs: HostOutputs,
    transmission_steps: tuple[Step, ...],
    epsilon: float,
    factor: int,
    limit: np.float32,
) -> tuple[HostStack, np.ndarray]:
    """Fit the whole-row steps on row slabs of the counts, then correct them view by view.

    Every step after calibration needs whole rows. The fit reads blocks of rows
    and writes nothing; the correction reads and writes whole views, which is how
    the stack is stored. Returns the corrected, optionally binned stack and its tally.
    """
    views, rows, cols = counts.shape
    itemsize = np.dtype(counts.dtype).itemsize
    between = fields.weights
    load = progress.for_unit("views")

    @cache
    def constants(device: Device) -> tuple[jax.Array, ...]:
        return tuple(jax.device_put(q, device) for q in interpolation)

    def read(first: int, stop: int) -> np.ndarray:
        frames = (
            counts[:, first:stop]
            if isinstance(counts, np.ndarray)
            else counts.window(slice(first, stop), slice(None))[:]
        )
        return np.asarray(frames).astype(frames.dtype.newbyteorder("="), copy=False)

    def fit(first: int, stop: int, raw: np.ndarray) -> tuple[Fit, ...]:
        device = current_device()
        window = slice(first, stop)
        return _fit_rows(
            upload_host(raw, device), *constants(device),
            jnp.asarray(fields.flats[:, window]), jnp.asarray(fields.dark[window]),
            jnp.asarray(fields.usable[window]),
            weights=None if between is None else between.at(window),
            fill_gaps=not bool(fields.usable[window].all()), epsilon=epsilon,
            transmission_steps=transmission_steps, line_steps=steps,
        )  # fmt: skip

    # The counts are read twice, by rows and then by views; the load counts the reading.
    def fitted_rows(stop: int) -> None:
        if load is not None:
            load.advance(views * stop // (2 * rows), {})

    def corrected_views(stop: int) -> None:
        if load is not None:
            load.advance(views // 2 + stop - stop // 2, {})

    fits = fit_row_slabs(
        (views, rows, cols, itemsize), read, fit,
        parts=[f"fit_{step_name(s)}" for s in (*transmission_steps, *steps)],
        progressed=fitted_rows,
    )  # fmt: skip
    batch = frame_batch_size(views, rows, cols, (*transmission_steps, *steps))
    out = outputs.stack(
        (views, rows // factor, cols // factor),
        workspace=view_workspace_bytes(counts, batch, (*transmission_steps, *steps)),
    )
    tally = correct_view_batches(
        counts, out, fields, interpolation, batch, fits=fits, progressed=corrected_views,
        transmission_steps=transmission_steps, line_steps=steps, epsilon=epsilon, factor=factor,
        take_log=True, limit=limit,
    )  # fmt: skip
    return out, tally


@partial(jax.jit, static_argnames=("epsilon", "transmission_steps", "line_steps", "fill_gaps"))
def _fit_rows(
    raw: jax.Array,
    lo: jax.Array,
    hi: jax.Array,
    t: jax.Array,
    exposure_scale: jax.Array,
    flats: jax.Array,
    dark: jax.Array,
    usable: jax.Array,
    *,
    epsilon: float,
    weights: jax.Array | np.ndarray | None,
    transmission_steps: tuple[Step, ...],
    line_steps: tuple[Step, ...],
    fill_gaps: bool,
) -> tuple[Fit, ...]:
    """Each whole-row step's fit on every view of a slab of rows, each on what it would see."""
    x = first_pass(
        raw, lo, hi, t, exposure_scale, flats, dark, usable, epsilon=epsilon, weights=weights,
        fill_gaps=fill_gaps, take_log=False,
    )[0]  # fmt: skip
    fits: list[Fit] = []
    for step in transmission_steps:
        fits.append(step.fit(x))
        x = step.apply_fit(x, fits[-1])
    x = -jnp.log(jnp.maximum(x, epsilon))
    for step in line_steps:
        fits.append(step.fit(x))
        x = step.apply_fit(x, fits[-1])
    return tuple(fits)


def _binned(
    out: HostStack,
    factor: int,
    views_per_batch: int | None,
    allocate: Callable[[tuple[int, ...]], HostStack],
) -> HostStack:
    """The detector block means of ``out``, a batch of views at a time."""
    views, rows, cols = out.shape
    batch = views_per_batch or max(1, min(views, _BATCH_BYTES // (4 * rows * cols)))
    binned = allocate((views, rows // factor, cols // factor))
    starts = range(0, views, batch)
    with progress.task("correction", "binned", len(starts), "view batches"):
        progress.placed(("cpu:0",))
        for start in starts:
            progress.check_canceled()
            part = out[start : start + batch]
            values = fetch(part, np.empty(part.shape, part.dtype))
            store(binned[start : start + batch], mean_detector_pixels(values, factor))
            progress.step("view batches")
    return binned


def _split_at_break(steps: list[Step]) -> tuple[list[Step], list[Step]]:
    """The steps before the first that needs whole rows or selects views, and the rest."""
    for i, step in enumerate(steps):
        if step.whole_rows or step.selects_views:
            return steps[:i], steps[i:]
    return steps, []


def apply_steps(
    out: HostStack, steps: Sequence[Step], views_per_batch: int | None
) -> tuple[HostStack, np.ndarray, tuple[Correction, ...]]:
    """``steps`` over ``out``: whole-row steps on slabs of rows, the others on views.

    A step that selects views drops the others from ``out``. Returns the
    result, the indices of the views kept, and each step's record.
    """
    kept = np.arange(out.shape[0])
    records: list[Correction] = []
    i = 0
    while i < len(steps):
        step = steps[i]
        views, rows, cols = out.shape
        if step.whole_rows:
            _whole_rows(out, step, views_per_batch)
            records.append(step.record())
            i += 1
        elif step.selects_views:
            batch = views_per_batch or frame_batch_size(views, rows, cols, (step,))
            starts = range(0, views, batch)
            with correction_group((step,), starts, "view batches"):
                stats = []
                for v0 in starts:
                    progress.check_canceled()
                    part = out[v0 : v0 + batch]
                    values = fetch(part, np.empty(part.shape, part.dtype))
                    stats.append(np.asarray(_statistic(step, jnp.asarray(values))))
                    progress.step("view batches")
                keep, found = step.select(np.concatenate(stats), kept)
                if not keep.any():
                    raise ValueError(f"{type(step).__name__} would reject every view")
                if not keep.all():
                    out, kept = _kept_views(out, keep), kept[keep]
                    # Later steps planned from the geometry see only the retained views.
                    retained = np.flatnonzero(keep)
                    steps = (*steps[: i + 1], *(s.retained(retained) for s in steps[i + 1 :]))
                records.append(Correction(step.record().name, step.record().settings, found))
            i += 1
        else:
            j = i
            while j < len(steps) and not (steps[j].whole_rows or steps[j].selects_views):
                j += 1
            run = tuple(steps[i:j])
            batch = views_per_batch or frame_batch_size(views, rows, cols, run)

            def apply(values: np.ndarray, run: tuple[Step, ...] = run) -> tuple[jax.Array]:
                return (_apply(run, upload_host(values, current_device())),)

            _ = correct_host_views(out, out, batch, apply, parts=run)
            records.extend(s.record() for s in run)
            i = j
    return out, kept, tuple(records)


def _kept_views(out: HostStack, keep: np.ndarray) -> HostStack:
    """The views of ``out`` that ``keep`` marks, in a new stack, copied a run at a time."""
    selected = host_array((int(keep.sum()), *out.shape[1:]), mapped=False)
    edges = np.flatnonzero(np.diff(np.r_[False, keep, False].astype(np.int8)))
    at = 0
    for first, stop in zip(edges[::2], edges[1::2], strict=True):
        progress.check_canceled()
        for start in range(first, stop, 16):
            end = min(start + 16, stop)
            part = out[start:end]
            store(selected[at : at + end - start], fetch(part, np.empty(part.shape, part.dtype)))
            at += end - start
    return selected


def _whole_rows(out: HostStack, step: Step, views_per_batch: int | None) -> None:
    """Fit ``step`` on row slabs of ``out``, then correct ``out`` in place view by view."""
    views, rows, cols = out.shape

    def fit(_first: int, _stop: int, slab: np.ndarray) -> Fit:
        return step.fit(upload_host(slab, current_device()))

    fits = fit_row_slabs(
        (views, rows, cols, out.dtype.itemsize), partial(host_rows, out), fit,
        parts=(f"fit_{step_name(step)}",),
    )  # fmt: skip
    on_device = cache(partial(jax.device_put, fits))

    def apply(values: np.ndarray) -> tuple[jax.Array]:
        device = current_device()
        return (step.apply_fit(upload_host(values, device), on_device(device)),)

    batch = views_per_batch or frame_batch_size(views, rows, cols, (step,))
    _ = correct_host_views(out, out, batch, apply, parts=(step,))


@partial(jax.jit, static_argnames=("step",))
def _statistic(step: Step, batch: jax.Array) -> jax.Array:
    return step.statistic(batch)


@partial(jax.jit, static_argnames=("steps",))
def _apply(steps: tuple[Step, ...], batch: jax.Array) -> jax.Array:
    for step in steps:
        batch = step.apply(batch)
    return batch
