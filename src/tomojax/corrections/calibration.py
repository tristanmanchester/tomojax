"""Validate and resolve flat-field illumination on the complete acquisition."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, NamedTuple, Protocol

import jax
from jax import device_put
import numpy as np

from tomojax import progress
from tomojax._data import FrameStack
from tomojax._parameters import FLAT_WEIGHTS, FlatWeighting, flat_weighting

from ._batches import correction_group
from ._fields import CalibrationFrames, Fields, FlatFields, check_stack
from ._flat_weights import ViewWeights, weight_bands, weight_rows
from ._records import Correction
from ._validation import positive_finite

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from tomojax._typed_arrays import Device

    from ._engine import Corrected
    from ._steps import Step


class _CalibrationLayout(Protocol):
    """The detector arrays and acquisition metadata needed to prepare flat fields."""

    @property
    def counts(self) -> CalibrationFrames: ...

    @property
    def flats(self) -> CalibrationFrames | None: ...

    @property
    def darks(self) -> CalibrationFrames | None: ...

    @property
    def flat_positions(self) -> np.ndarray | None: ...

    @property
    def white_level(self) -> float | None: ...

    @property
    def exposure_times(self) -> np.ndarray | float | None: ...

    @property
    def flat_exposure_times(self) -> np.ndarray | float | None: ...

    @property
    def views(self) -> int: ...


def check_calibration_layout(frames: _CalibrationLayout) -> None:
    """Check calibration dimensions and exposure metadata before reading any counts."""
    _, rows, cols = frames.counts.shape
    for name, stack in (("flats", frames.flats), ("darks", frames.darks)):
        if stack is not None:
            check_stack(stack, (rows, cols), name)
    if frames.flat_positions is not None and frames.flats is not None:
        where = np.asarray(frames.flat_positions, np.float64)
        if where.shape != (len(frames.flats),) or not np.isfinite(where).all():
            raise ValueError("flat_positions needs one finite position per flat frame")
    if frames.white_level is not None:
        _ = positive_finite(frames.white_level, "white_level")
    _ = exposure_scales(
        frames.exposure_times, frames.flat_exposure_times, frames.views, frames.flats
    )


def row_window(stack: CalibrationFrames, rows: slice) -> CalibrationFrames:
    """Read a detector interval lazily when the acquisition supports windows."""
    if isinstance(stack, FrameStack):
        return stack.window(rows, slice(None))
    window = getattr(stack, "window", None)
    if window is not None:
        read: Callable[[slice, slice], CalibrationFrames] = window
        return read(rows, slice(None))
    return stack[:, rows] if isinstance(stack, np.ndarray | jax.Array) else stack[:][:, rows]


class Calibration(NamedTuple):
    """An acquisition's flat and dark fields, their record and each view's flat weights."""

    fields: Fields
    records: tuple[Correction, ...]
    interpolation: tuple[np.ndarray, ...]
    view_scales: np.ndarray

    @classmethod
    def from_fit(cls, data: bytes) -> Calibration:
        """Restore the measured fields, findings and interpolation, without reading counts."""
        from tomojax.core.fit_store import unpack

        fields, records, interpolation, scales = unpack(
            data, tuple[Fields, tuple[dict[str, object], ...], tuple[np.ndarray, ...], np.ndarray]
        )
        return cls(
            fields, tuple(Correction.from_dict(record) for record in records), interpolation, scales
        )

    def device_fields(
        self, first: int, stop: int, indices: tuple[int, ...]
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None, bool]:
        """Upload selected calibration rows and flat intervals to the active device."""
        fields = self.fields
        band = slice(first, stop)
        usable = fields.usable[band]
        sets = np.asarray(indices, np.intp)
        weights = None if fields.weights is None else device_put(fields.weights.at(band, sets[:-1]))
        return (
            device_put(fields.flats[sets, band]),
            device_put(fields.dark[band]),
            device_put(usable),
            weights,
            not bool(usable.all()),
        )

    def device_interpolation(self, device: Device) -> tuple[jax.Array, ...]:
        """Upload each view's bracketing sets, blend and exposure factor."""
        return tuple(device_put(v, device) for v in self.interpolation)

    def correct(
        self,
        counts: CalibrationFrames,
        steps: Sequence[Step],
        *,
        epsilon: float,
        binning: int = 1,
        views_per_batch: int | None = None,
        linear_limit: tuple[float, str] | None = None,
    ) -> Corrected:
        """Correct counts using the fields and weights selected for this window."""
        from ._engine import correct_calibrated

        return correct_calibrated(
            counts,
            self,
            steps,
            epsilon=epsilon,
            binning=binning,
            views_per_batch=views_per_batch,
            linear_limit=linear_limit,
        )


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
    rows: tuple[int, int] | None = None,
    publish: Callable[[Calibration, int], None] = lambda _calibration, _stop: None,
) -> Calibration:
    """Flat and dark fields of a whole ``shape`` detector, and each view's weights of them.

    Arguments mean what they do for :func:`correct_frames`. With ``flat_weights``
    ``"views"`` the ``counts`` themselves weight the sets (:mod:`._flat_weights`).
    With ``rows``, only the fields and weights of those detector rows are measured,
    from the rows they depend on; the calibration is then for those rows alone.
    Rows are measured in bands from the first: after each, ``publish(calibration,
    stop)`` says that the rows of ``rows`` before ``stop`` are final, so they can be
    corrected while later rows are measured. The record is complete on return.
    """
    flat_weights = flat_weighting(flat_weights)
    at = (
        np.arange(views) + 0.5 if view_positions is None else np.asarray(view_positions, np.float64)
    )
    if at.shape != (views,) or not np.isfinite(at).all():
        raise ValueError(f"view_positions needs one finite position for each of the {views} views")
    view_scales, flat_scales = exposure_scales(exposure_times, flat_exposure_times, views, flats)
    band = slice(0, shape[0]) if rows is None else weight_rows(rows, shape[0])
    measured = FlatFields(
        flats, flat_positions, darks, white_level, shape, epsilon, flat_scales=flat_scales,
        dark_source=dark_source, rows=band,
    )  # fmt: skip
    fields, record = measured.fields, measured.record
    if flat_scales is not None and exposure_times is not None:
        record.settings["sample_exposure_range_s"] = [
            float(np.min(exposure_times)),
            float(np.max(exposure_times)),
        ]
    interpolation = position_weights(at, fields.positions, exposure_scales=view_scales)
    weights = None
    if len(fields.positions) > 1:
        record.settings["flat_weights"] = flat_weights
        if flat_weights == "views":
            weights = ViewWeights(counts, fields, interpolation, counts_steps, rows)
    fitted = Calibration(fields, (record,), interpolation, view_scales)
    parts = weight_bands(band)
    fitting = range(len(parts)) if weights is not None else None
    with (
        nullcontext()
        if fitting is None
        else correction_group("fit_flat_weights", ("flat weights",), fitting, "row bands")
    ):
        for part in parts:
            measured.measure(
                part,
                None if flats is None else row_window(flats, part),
                None if darks is None else row_window(darks, part),
            )
            ready = part.stop
            if weights is not None:
                ready = weights.fit(part.stop)
                fields.weights = weights.weights if weights.intervals else None
                progress.step("row bands")
            if part.stop < band.stop:
                publish(fitted, ready)
    measured.finish()
    publish(fitted, shape[0] if rows is None else rows[1])
    if weights is not None:
        record.found.update(weights.found())
    return fitted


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
    rates: list[np.ndarray] = []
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
