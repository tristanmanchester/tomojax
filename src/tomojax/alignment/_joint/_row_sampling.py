"""Form detector blocks while traversing row-fitted corrections in their native order."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from tomojax import progress
from tomojax.core.devices import local_devices, shared_devices
from tomojax.core.projections import ProjectionSource

from ._noise import Windows


class _Level:
    """Complete one binned row at a time, carrying partial blocks across slab boundaries."""

    def __init__(self, shape: tuple[int, int, int], width: int) -> None:
        n, h, w = shape
        self.width = width
        self.means = np.empty((n, h // width, w // width), np.float32)
        self.weights: np.ndarray | None = None
        self.total = np.zeros((n, w // width), np.float64)
        self.count = np.zeros((n, w // width), np.int64)

    def add(self, data: np.ndarray, finite: np.ndarray | None, start: int) -> None:
        """Finish all complete squares in this band, omitting masked pixels."""
        b = self.width
        n, rows, _ = data.shape
        cols = self.means.shape[-1]
        end = min(start + rows, self.means.shape[1] * b)
        at = start
        while at < end:
            stop = min(end, (at // b + 1) * b)
            sl = slice(at - start, stop - start)
            shape = (n, stop - at, cols, b)
            pixels = data[:, sl, : cols * b].reshape(shape)
            self.total += pixels.sum(axis=(1, 3), dtype=np.float64)
            if finite is None:
                self.count += (stop - at) * b
            else:
                self.count += finite[:, sl, : cols * b].reshape(shape).sum(axis=(1, 3))
            if stop % b == 0:
                row = at // b
                self.means[:, row] = self.total / np.maximum(self.count, 1)
                if self.weights is None and np.any(self.count < b * b):
                    self.weights = np.ones_like(self.means)
                if self.weights is not None:
                    self.weights[:, row] = self.count / (b * b)
                self.total.fill(0)
                self.count.fill(0)
            at = stop

    def reduced(self, values: np.ndarray, counts: np.ndarray, first: int, stop: int) -> None:
        """Finish a GPU's partial squares using the unfinished row from the previous band."""
        lo, hi = first // self.width, stop // self.width
        if first % self.width:
            values = values.copy()
            counts = counts.copy()
            values[:, 0] += self.total
            counts[:, 0] += self.count
        if hi > lo:
            mass = counts[:, : hi - lo]
            self.means[:, lo:hi] = values[:, : hi - lo] / np.maximum(mass, 1)
            if self.weights is None and np.any(mass < self.width**2):
                self.weights = np.ones_like(self.means)
            if self.weights is not None:
                self.weights[:, lo:hi] = mass / self.width**2
        if stop % self.width:
            self.total[:] = values[:, -1]
            self.count[:] = counts[:, -1]


def read_rows(
    source: ProjectionSource,
    size: int,
    shape: tuple[int, int, int],
    bins: Sequence[int],
    noise: Windows,
    stride: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray | None]], np.float32]:
    """Visit each corrected row once, including noise-window taps that span two bands."""
    levels = [_Level(shape, b) for b in bins]
    peak = np.float32(0)
    _, nv, nu = shape
    with source.prefetch(0, nv):
        devices = shared_devices() or local_devices()
        if source.device_rows is not None and devices[0].platform == "gpu":
            from ._device_rows import device_rows

            def append(first: int, stop: int, parts: list[tuple[np.ndarray, np.ndarray]]) -> None:
                for level, (values, counts) in zip(levels, parts, strict=True):
                    level.reduced(values, counts, first, stop)

            peak = device_rows(
                source.device_rows, size, nv, nu, bins, noise, stride, devices, append
            )
            return [(level.means, level.weights) for level in levels], peak
        for first in range(0, nv, size):
            progress.check_canceled()
            stop = min(first + size, nv)
            data = np.asarray((source.device_rows or source.rows)(first, stop), np.float32)[
                :, :, :nu
            ]
            for (v, u), values in zip(noise.taps, noise.values, strict=True):
                row = noise.rows + v
                inside = np.flatnonzero((row >= first) & (row < stop))
                values[inside] = data[
                    noise.views[inside], row[inside] - first, noise.columns[inside] + u
                ]
            valid = np.isfinite(data)
            if valid.all():
                finite = None
            else:
                finite = valid
                data = np.where(valid, data, 0)
            peak = max(peak, np.abs(data[::stride]).max(initial=np.float32(0)))
            for level in levels:
                level.add(data, finite, first)
    return [(level.means, level.weights) for level in levels], peak
