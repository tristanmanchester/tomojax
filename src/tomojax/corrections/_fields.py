"""Calibration moments and illumination fields in acquisition order."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
import logging
from typing import TYPE_CHECKING

import numpy as np

from tomojax import progress
from tomojax.core.host_volume import host_array, release_planes

from ._batches import HOST_THREADS, bands, view_batches, views_per_read
from ._flat_weights import FlatWeights
from ._records import Correction, Json
from ._validation import positive_finite

if TYPE_CHECKING:
    from collections.abc import Iterator

    import jax

    from tomojax._data import FrameStack


type CalibrationFrames = np.ndarray | jax.Array | FrameStack

LOG = logging.getLogger(__name__)


@dataclass
class Fields:
    """Dark-subtracted illumination sets, their positions and the additive dark field.

    ``flats`` has shape ``(sets, rows, columns)`` in counts, or counts per second
    when exposures are supplied. ``usable`` marks pixels with measured illumination.
    ``noise`` is each set's variance as a fraction of its squared mean (NaN for a
    set of one frame), and ``weights`` what the views show of each set between two
    (None: by position).
    """

    flats: np.ndarray
    positions: np.ndarray
    dark: np.ndarray
    usable: np.ndarray
    noise: np.ndarray
    weights: FlatWeights | None = None

    def window(self, rows: slice) -> Fields:
        """Select detector rows after resolving illumination on the whole acquisition."""
        return Fields(
            self.flats[:, rows],
            self.positions,
            self.dark[rows],
            self.usable[rows],
            self.noise[:, rows],
            None if self.weights is None else self.weights.window(rows),
        )


def flat_fields(
    flats: CalibrationFrames | None,
    positions: np.ndarray | None,
    darks: CalibrationFrames | None,
    white_level: float | None,
    shape: tuple[int, int],
    epsilon: float,
    *,
    flat_scales: np.ndarray | None = None,
    dark_source: str | None = None,
    rows: slice | None = None,
) -> tuple[Fields, tuple[Correction, ...]]:
    """The mean flat of each set, the mean dark, and the record of them.

    With ``rows``, ``flats`` and ``darks`` hold only those rows of the ``shape``
    detector; the fields of other rows are unlit and the record describes ``rows``.

    A pixel is usable where the flat exceeds the dark by at least ``epsilon`` and
    three standard errors of the two calibration means. Elsewhere the ratio is
    noise: ``first_pass`` interpolates interior gaps along each detector row and
    takes pixels outside its measured span as no absorption.
    At least one pixel must have measured illumination: without one, neither
    a transmission ratio nor an interpolation is determined by the calibration.
    An entirely unresolved calibration raises an input error, not an empty scan.
    """
    if darks is None and flats is not None:
        LOG.warning("no dark fields: correcting with a dark field of zero")
    band = slice(0, shape[0]) if rows is None else rows
    local = (band.stop - band.start, shape[1])
    zero = np.zeros(local)
    dark, dark_variance = (zero, zero) if darks is None else _moments(darks, local, "darks")
    dark_frames = 0 if darks is None or dark_source is not None else len(darks)
    settings: dict[str, Json]
    if flats is None:
        if white_level is None:
            raise ValueError(
                "no flat fields: pass flats=... (frames of the beam without the object, or "
                "the counts of an unattenuated pixel)"
            )
        level = positive_finite(white_level, "white_level")
        sets, frames = np.zeros(1), [1]
        moments = ((level, zero, 1.0),)
        settings = {"white_level": level, "darks": dark_frames}
    else:
        check_stack(flats, local, "flats")
        where = np.zeros(len(flats)) if positions is None else np.asarray(positions, np.float64)
        if where.shape != (len(flats),) or not np.isfinite(where).all():
            raise ValueError(
                f"flat_positions needs one finite position for each of the {len(flats)} flats"
            )
        sets = np.unique(where)
        frames = [int(np.count_nonzero(where == position)) for position in sets]

        moments = set_moments(flats, local, where, sets, flat_scales, dark)
        settings = {"flats": len(flats), "darks": dark_frames, "flat_sets": len(sets)}
        if flat_scales is not None:
            settings["flat_exposure_times"] = (1 / flat_scales).tolist()
        if len(sets) > 1:
            settings["flat_positions"] = [float(p) for p in sets]
    if dark_source is not None:
        settings["dark_removed_by"] = dark_source
    light, noise = host_array((len(sets), *shape)), host_array((len(sets), *shape))
    usable = np.zeros(shape, bool)
    usable[band] = True
    for i, (mean, variance, scale) in enumerate(moments):
        signal = mean - dark if flat_scales is None else mean
        floor = np.maximum(epsilon, 3 * np.sqrt(variance + dark_variance * scale**2))
        lit = np.isfinite(signal) & (signal > floor)
        usable[band] &= lit
        light[i, band] = signal
        # One frame measures no noise: NaN, so its difference from another set is not judged.
        relative = np.divide(variance, signal * signal, out=np.zeros(local), where=lit)
        noise[i, band] = relative if frames[i] > 1 else np.nan
        release_planes(light, i, i + 1)
        release_planes(noise, i, i + 1)
    if not np.any(usable):
        raise ValueError(
            "No detector pixels have resolved illumination above the dark field: "
            "supply illuminated flats=... and matching darks=..., "
            "or include an illuminated detector region in the crop"
        )
    found: dict[str, Json] = {"pixels_without_light": int(np.count_nonzero(~usable[band]))}
    whole_dark = np.zeros(shape, np.float32)
    whole_dark[band] = dark
    fields = Fields(light, sets, whole_dark, usable, noise)
    return fields, (Correction("flat_dark", settings, found),)


def check_stack(frames: CalibrationFrames, shape: tuple[int, int], name: str) -> None:
    if len(frames.shape) != 3 or tuple(frames.shape[1:]) != shape or not len(frames):
        raise ValueError(
            f"{name} are {tuple(frames.shape)}; a nonempty stack of frames of {shape} is needed"
        )


def _moments(
    frames: CalibrationFrames,
    shape: tuple[int, int],
    name: str,
    indices: np.ndarray | None = None,
    *,
    scales: np.ndarray | None = None,
    offset: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The mean of frames and the variance of that mean, in float64 over bounded batches.

    Bands of detector rows accumulate on separate threads; each pixel's sums
    take the same operations in the same order as on one thread.
    """
    check_stack(frames, shape, name)
    count = len(frames) if indices is None else len(indices)
    # Reduce a block of views before moving on to the next detector rows. On
    # full frames the two FP64 accumulator planes are larger than the CPU cache.
    tile_values = (1 << 20) // np.dtype(np.float64).itemsize
    batch = min(count, views_per_read(frames), max(1, tile_values // shape[1]))
    tile_rows = max(1, tile_values // (batch * shape[1]))
    total, squares = np.zeros(shape), np.zeros(shape)
    rows_of = bands(shape[0], HOST_THREADS)

    def accumulate(raw: np.ndarray, which: slice | np.ndarray, rows: slice[int, int, None]) -> None:
        for first in range(rows.start, rows.stop, tile_rows):
            tile = slice(first, min(first + tile_rows, rows.stop))
            values = np.asarray(raw[:, tile], np.float64)
            if scales is not None:
                below = 0 if offset is None else offset[tile]
                values = (values - below) * scales[which, None, None]
            total[tile] += values.sum(axis=0)
            squares[tile] += np.einsum("ijk,ijk->jk", values, values)

    with (
        ThreadPoolExecutor(len(rows_of), thread_name_prefix="tomojax-moments") as pool,
        closing(view_batches(frames, count, batch, indices)) as batches,
    ):
        for start, stop, raw in batches:
            progress.check_canceled()
            which = slice(start, stop) if indices is None else indices[start:stop]
            for done in [pool.submit(accumulate, raw, which, rows) for rows in rows_of]:
                done.result()
    mean = total / count
    if count == 1:
        return mean, np.zeros(shape)
    return mean, np.maximum(0.0, squares - total * mean) / (count * (count - 1))


def bracketing_sets(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The flat sets that bracket a batch of views, and each view's two indices among them."""
    sets, inverse = np.unique(np.stack((lo, hi)), return_inverse=True)
    a, b = inverse.reshape(2, -1).astype(np.int32)
    return sets, a, b


def set_moments(
    flats: CalibrationFrames,
    shape: tuple[int, int],
    where: np.ndarray,
    sets: np.ndarray,
    flat_scales: np.ndarray | None,
    dark: np.ndarray,
) -> Iterator[tuple[np.ndarray, np.ndarray, float | np.floating]]:
    for position in sets:
        selected = None if len(sets) == 1 else np.flatnonzero(where == position)
        light, variance = _moments(
            flats,
            shape,
            "flats",
            selected,
            scales=flat_scales,
            offset=dark if flat_scales is not None else None,
        )
        scale = 1.0 if flat_scales is None else np.mean(flat_scales[where == position])
        yield light, variance, scale


def linear_limit_edge(
    record: Correction, linear_limit: tuple[float, str], fields: Fields, view_scales: np.ndarray
) -> float:
    """The median line integral of a count at ``limit``: -log((limit - dark) x scale / flat)."""
    limit, source = linear_limit
    record.settings.update(linear_limit=float(limit), linear_limit_source=source)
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
    edge = linear_limit_edge(record, linear_limit, fields, view_scales)
    record.found["counts_above_linear_limit"] = fraction
    record.found["linear_limit_line_integral"] = edge
    if fraction > 0:
        LOG.warning(
            "%.1f%% of the recorded counts lie above the detector's stated linear range "
            "(%g counts, %s): line integrals below about %.3f are unreliable, and saturated "
            "air reads as absorbing.",
            100 * fraction, limit, source, edge,
        )  # fmt: skip
