"""Read rolled parallel projections in bounded batches on their physical detector rows."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from functools import partial
from threading import RLock
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tomojax import progress
from tomojax._parameters import Exterior
from tomojax._typed_arrays import Device
from tomojax.core.devices import current_device
from tomojax.core.projections import ProjectionSource, read_batches
from tomojax.geometry.coverage import conjugate_weights, outer_edge

from ._continuation import Continuation, parallel_axis_distance, radius_views
from ._detector_rows import DetectorRows, RowSamples

type Taps = tuple[tuple[jax.Array, jax.Array], ...]


class _Panel(NamedTuple):
    columns: Taps
    rows: Taps
    measured: jax.Array
    coefficients: jax.Array | None
    profiles: jax.Array | None


def _taps(samples: RowSamples, coord: np.ndarray, size: int, offset: int) -> Taps:
    return tuple(
        (jnp.asarray(at - offset, jnp.int32), jnp.asarray(w)) for at, w in samples.taps(coord, size)
    )


@partial(jax.jit, static_argnames=("squares",))
def _interpolate(
    frames: jax.Array, rows: Taps, columns: Taps, *, squares: bool = False
) -> jax.Array:
    pixels = jnp.zeros((frames.shape[0], *rows[0][0].shape), jnp.float32)
    for row, wy in rows:
        for column, wx in columns:
            weight = wy * wx
            pixels += jnp.where(weight != 0, frames[:, row, column] * weight, 0)
    if squares:
        return jnp.square(pixels.astype(jnp.float64)).sum(axis=0)
    return pixels


@jax.jit
def _rectify(frames: jax.Array, panel: _Panel) -> jax.Array:
    """Interpolate, weight and continue each measured chord before filtering."""
    pixels = _interpolate(frames, panel.rows, panel.columns)
    measured = pixels * panel.measured
    if panel.coefficients is None or panel.profiles is None:
        return measured
    pad = measured.shape[-1]
    result = jnp.pad(measured, ((0, 0), (0, 0), (pad, pad)))
    for i in range(2):
        height = jnp.sum(pixels * panel.coefficients[i], axis=-1, keepdims=True)
        result += height * panel.profiles[i]
    return result


class HorizontalRows(ProjectionSource):
    """Reuse the scan's fitted chords across requested view batches and devices."""

    def __init__(
        self,
        source: ProjectionSource | np.ndarray | jax.Array,
        layout: DetectorRows,
        exterior: Exterior,
    ) -> None:
        self.source = source
        self.layout = layout
        self.extend = exterior == "cylinder" and not layout.quarter_turn
        panel = layout.filter_detector(exterior)
        super().__init__((len(source), panel.nv, panel.nu), self._read)
        self._lock = RLock()
        self._window: tuple[int, int] | None = None
        self._panel: _Panel | None = None
        self._placed: dict[Device, _Panel] = {}

    def _native(self, ids: slice | np.ndarray, first: int, stop: int) -> jax.Array:
        data = (
            self.source.views(ids, first, stop)
            if isinstance(self.source, ProjectionSource)
            else self.source[ids, first:stop]
        )
        return jax.device_put(data, current_device()).astype(jnp.float32)

    def _plan(self, first: int, stop: int, native: int) -> _Panel:
        layout = self.layout
        det, raw = layout.horizontal, layout.measured
        rows = np.arange(first, stop)
        u, v = layout.coordinates(det, rows)
        samples = RowSamples.on_panel(
            u, v, raw, edge_slopes=self.extend and layout.full_parallel_turn
        )
        lo, hi = layout.limits(det, rows)
        x = np.arange(det.nu)
        measured = ((x >= lo[:, None]) & (x < hi[:, None])).astype(np.float32)
        full_turn = layout.full_parallel_turn and not layout.quarter_turn
        centers = det.center[0] + (lo + (hi - lo - det.nu) / 2) * det.du
        if full_turn:
            for i in np.flatnonzero((hi > lo) & (centers != 0)):
                a, b = lo.item(i), hi.item(i)
                measured[i, a:b] = conjugate_weights(b - a, centers.item(i) / det.du)
        coefficients = profiles = None
        if self.extend:
            coefficients = np.zeros((2, len(rows), det.nu), np.float32)
            profiles = np.zeros((2, len(rows), 3 * det.nu), np.float32)
            widths = hi - lo
            windows = np.minimum(widths, np.maximum(2, widths // 16))
            r = np.repeat(np.arange(len(rows)), windows)
            edges = np.concatenate(([0], np.cumsum(windows)))
            offsets = np.arange(len(r)) - edges[r]
            columns = np.stack((lo[r] + offsets, hi[r] - windows[r] + offsets))
            edge_samples = RowSamples(
                samples.u[r, columns], samples.v[r, columns], samples.edge_slopes
            )
            squares = np.zeros(columns.shape, np.float64)
            ids = radius_views(len(self.source)) if len(r) else np.empty(0, np.int64)
            end = layout.band(det, first, stop)[1]
            batch = max(1, (128 << 20) // (4 * (end - native) * raw.nu))
            edge_rows = _taps(edge_samples, edge_samples.v, raw.nv, native)
            edge_cols = _taps(edge_samples, edge_samples.u, raw.nu, 0)
            for i in range(0, len(ids), batch):
                progress.check_canceled()
                block = self._native(ids[i : i + batch], native, end)
                with jax.enable_x64(True):
                    squares += np.asarray(_interpolate(block, edge_rows, edge_cols, squares=True))
            squares /= max(1, len(ids))
            for i, (a, b) in enumerate(zip(lo.tolist(), hi.tolist(), strict=True)):
                width = b - a
                if width == 0:
                    continue
                center = centers.item(i)
                chord = replace(det, nu=width, center=(center, det.center[1]))
                edge = outer_edge(center, full_turn=layout.full_parallel_turn)
                fits = Continuation(
                    parallel_axis_distance(chord, width, width), width, width, edge=edge
                )
                section = slice(edges[i], edges[i + 1])
                radius = fits.mean_square_radius(
                    np.asarray, squares[0, None, section], squares[1, None, section]
                )
                low, high, before, after = fits.chord_profiles(np.asarray(radius))
                coefficients[0, i, a : a + fits.window] = low
                coefficients[1, i, b - fits.window : b] = high
                profiles[0, i, det.nu + a - width : det.nu + a] = before
                profiles[1, i, det.nu + b : det.nu + b + width] = after

        return _Panel(
            _taps(samples, samples.u, raw.nu, 0),
            _taps(samples, samples.v, raw.nv, native),
            jnp.asarray(measured),
            None if coefficients is None else jnp.asarray(coefficients),
            None if profiles is None else jnp.asarray(profiles),
        )

    def _on_device(self, first: int, stop: int, native: int) -> _Panel:
        """Rectify the requested views from a single contiguous native row window."""
        device = current_device()
        with self._lock:
            if self._window != (first, stop):
                self._panel = self._plan(first, stop, native)
                self._window = (first, stop)
                self._placed.clear()
            assert self._panel is not None
            if device not in self._placed:
                self._placed[device] = jax.device_put(self._panel, device)
            return self._placed[device]

    def batches_for(self, views: range, size: int) -> Iterator[jax.Array]:
        """Read adjacent frames together and emit fixed filter batches on the current device."""
        stop = self.shape[1]
        panel = self._on_device(0, stop, 0)
        rows, cols = self.source.shape[1:]
        count = size * max(1, (256 << 20) // (size * rows * cols * 4))
        for start in range(views.start, views.stop, count):
            frames = self._native(slice(start, min(start + count, views.stop)), 0, rows)
            for i in range(0, len(frames), size):
                yield _rectify(frames[i : i + size], panel)

    def _read(self, ids: np.ndarray, first: int, stop: int) -> np.ndarray:
        if len(ids) == 0 or first == stop:
            return np.empty((len(ids), stop - first, self.shape[2]), np.float32)
        native, end = self.layout.band(self.layout.horizontal, first, stop)
        panel = self._on_device(first, stop, native)

        def read(views: np.ndarray, _lo: int, _hi: int) -> np.ndarray:
            return np.asarray(_rectify(self._native(views, native, end), panel))

        batch = max(
            1,
            (128 << 20)
            // (4 * max((end - native) * self.source.shape[2], (stop - first) * self.shape[2])),
        )
        return read_batches(read, ids, first, stop, self.shape[2], batch)
