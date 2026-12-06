"""Detector sampling and physical horizontal chords for the coarse exterior fit."""

from __future__ import annotations

from dataclasses import dataclass, is_dataclass, replace
import math
from typing import TYPE_CHECKING

import numpy as np

from tomojax import progress
from tomojax.core.geometry.cone import ConeGeometry, ConeSegments, cone_parts
from tomojax.core.host_volume import host_array
from tomojax.geometry import Detector, Geometry
from tomojax.geometry.coverage import full_parallel_turn, outer_edge

from ._continuation import Continuation, cone_axis_distance, parallel_axis_distance, radius_views
from ._detector_rows import DetectorRows, RowSamples
from ._exterior_fit import CompletedRows, fitted_columns

if TYPE_CHECKING:
    from collections.abc import Iterator

    import jax
    from numpy.typing import NDArray

    from tomojax._typed_arrays import Float32Array
    from tomojax.core.cuda_types import CuPyValue
    from tomojax.core.geometry import ConeBeam


def _bin(values: Float32Array, count: int, axis: int) -> Float32Array:
    """Equal-area averages over a detector axis, including fractional end cells."""
    length = int(values.shape[axis])
    if length == count:
        return values
    if length % count == 0:
        source = values.swapaxes(axis, -1)
        shape = (*map(int, source.shape[:-1]), count, length // count)
        return source.reshape(shape).mean(axis=-1, dtype=np.float32).swapaxes(axis, -1)
    # Sum along the axis in place: a strided last axis makes reduceat many times slower.
    axis %= values.ndim
    edges = np.linspace(0, length, count + 1, dtype=np.float64)
    cell = edges.astype(np.intp)
    totals = np.add.reduceat(values, cell[:-1], axis=axis, dtype=np.float64)
    inner = (slice(None),) * axis
    shape = (-1,) + (1,) * (values.ndim - axis - 1)
    partial = (edges[1:-1] - cell[1:-1]).reshape(shape) * np.take(values, cell[1:-1], axis=axis)
    totals[(*inner, slice(None, -1))] += partial
    totals[(*inner, slice(1, None))] -= partial
    return (totals * (count / length)).astype(np.float32)


def detector_means(values: Float32Array, detector: Detector) -> Float32Array:
    """Area-average native detector samples onto a coarser aligned lattice."""
    if values.strides[-1] != values.itemsize:
        values = np.ascontiguousarray(values)
    return _bin(_bin(values, detector.nu, -1), detector.nv, -2)


@dataclass(frozen=True)
class _Panel:
    first: int
    stop: int
    beam: ConeBeam | None
    layout: DetectorRows
    turns: int

    def sample_into(
        self,
        data: np.ndarray | jax.Array | CuPyValue,
        target: Float32Array,
        detector: Detector,
        samples: RowSamples | None,
        inside: NDArray[np.bool_],
        batch: int,
    ) -> None:
        """Rectify bounded view blocks into the measured interval of each row."""
        for begin in range(self.first, self.stop, batch):
            progress.check_canceled()
            part = slice(begin, min(begin + batch, self.stop))
            block = data[part]
            transfer = getattr(block, "get", None)
            host = np.asarray(transfer() if transfer is not None else block)
            native = np.rot90(host, -self.turns, axes=(1, 2))
            measured = (
                detector_means(native, detector) if samples is None else samples.read(native, 0)
            )
            np.copyto(target[part], measured, where=inside)


def _horizontal(geometry: Geometry, detector: Detector) -> Geometry:
    """Keep the per-view poses, source and panel center while removing in-plane roll."""
    if not is_dataclass(geometry) or isinstance(geometry, type):
        raise TypeError(f"cannot rectify detector on {type(geometry).__name__} geometry")
    if isinstance(geometry, ConeSegments):
        return replace(
            geometry, segments=tuple(_horizontal(s, detector) for s in geometry.segments)
        )
    if (base := getattr(geometry, "base", None)) is not None:
        return replace(geometry, base=_horizontal(base, detector))
    own: Detector = getattr(geometry, "detector", detector)
    panel = replace(detector, center=own.center)
    if isinstance(geometry, ConeGeometry):
        return replace(geometry, detector=panel, beam=replace(geometry.beam, detector_roll=0.0))
    return replace(geometry, detector=panel, detector_roll=0.0)


@dataclass(frozen=True)
class ObliqueExterior:
    detector: Detector
    panels: tuple[_Panel, ...]
    full_turn: bool

    @classmethod
    def for_scan(
        cls, geometry: Geometry, detector: Detector, views: int
    ) -> tuple[Geometry, Detector, int, ObliqueExterior | None]:
        parts = cone_parts(geometry, detector)
        roll = float(getattr(geometry, "detector_roll", 0.0))
        if not roll and not any(beam.detector_roll for _, beam, _ in parts or ()):
            return geometry, detector, 0, None
        panels: list[_Panel] = []
        first = 0
        for count, beam, own in parts or ((views, None, detector),):
            angle = roll if beam is None else beam.detector_roll
            # Physically identical rectangular panels can have transposed or reversed
            # storage. Use the same tap order before interpolating their measured rays.
            turns = math.floor((angle + 45) / 90)
            canonical = (
                replace(own, nu=own.nv, nv=own.nu, du=own.dv, dv=own.du) if turns % 2 else own
            )
            layout = DetectorRows(canonical, angle - turns * 90)
            stop = first + (count or views)
            horizontal_beam = None if beam is None else replace(beam, detector_roll=0.0)
            panels.append(_Panel(first, stop, horizontal_beam, layout, turns))
            first = stop
        detectors = [p.layout.horizontal for p in panels]
        du, dv = min(d.du for d in detectors), min(d.dv for d in detectors)
        panel = replace(
            detectors[0],
            nu=max(math.ceil(d.nu * d.du / du - 1e-10) for d in detectors),
            nv=max(math.ceil(d.nv * d.dv / dv - 1e-10) for d in detectors),
            du=du,
            dv=dv,
        )
        horizontal = _horizontal(geometry, panel)
        turns = panels[0].turns % 4
        if all(p.layout.roll == 0 and p.turns % 4 == turns for p in panels):
            return horizontal, panel, turns, None
        return (
            horizontal,
            panel,
            0,
            cls(panel, tuple(panels), full_turn=full_parallel_turn(geometry)),
        )

    def completed(
        self,
        data: np.ndarray | jax.Array | CuPyValue,
        coarse: Detector,
        unseen: NDArray[np.bool_],
    ) -> CompletedRows:
        """Fill the bounded auxiliary detector, continuing only actual measured chords."""
        views, rows, cols = data.shape
        full = host_array((views, coarse.nv, 3 * coarse.nu), copies=4)
        missing = host_array(full.shape, dtype=bool)
        missing[:] = unseen[:, None, :]
        support = np.zeros(full.shape[1:], bool) if self.full_turn else None
        vertical = np.arange(coarse.nv)
        batch = max(1, (16 << 20) // (4 * rows * cols))
        pad = coarse.nu
        groups: dict[tuple[DetectorRows, ConeBeam | None], list[_Panel]] = {}
        for panel in self.panels:
            groups.setdefault((panel.layout, panel.beam), []).append(panel)
        for (layout, beam), panels in groups.items():
            det = replace(coarse, center=layout.measured.center)
            low, high = layout.limits(det, vertical)
            samples = None
            if layout.roll or layout.measured != replace(self.detector, center=det.center):
                u, v = layout.coordinates(det, vertical)
                samples = RowSamples.on_panel(u, v, layout.measured, edge_slopes=self.full_turn)
            columns = np.arange(det.nu)
            inside = (columns >= low[:, None]) & (columns < high[:, None])
            for panel in panels:
                panel.sample_into(data, full[..., pad : pad + det.nu], det, samples, inside, batch)
            indices = np.concatenate([np.arange(p.first, p.stop) for p in panels])
            selected = indices[radius_views(len(indices))]
            for row in range(det.nv):
                lo, hi = low.item(row), high.item(row)
                width = hi - lo
                if not width:
                    continue
                start, stop = pad + lo, pad + hi
                center = (lo + (width - det.nu) / 2) * det.du + det.center[0]
                chord = replace(det, nu=width, center=(float(center), det.center[1]))
                distance = (
                    parallel_axis_distance(chord, width, width)
                    if beam is None
                    else cone_axis_distance(beam, chord, width)
                )
                edge = outer_edge(center, full_turn=self.full_turn)
                fit = Continuation(distance, width, width, edge=edge)
                if support is not None:
                    support[row, fitted_columns(start, stop, full.shape[-1], edge)] = True
                radius = fit.stack_radius(full[selected, row : row + 1, start:stop])[None]
                for panel in panels:
                    part = slice(panel.first, panel.stop)
                    missing[part, row, start:stop] = False
                    measured = full[part, row : row + 1, start:stop]
                    left, right = fit.continued(np.asarray, measured, radius, quadrature=False)
                    full[part, row : row + 1, start - width : start] = left
                    full[part, row : row + 1, stop : stop + width] = right
        if support is not None:
            missing &= support
        return CompletedRows(full, missing, support)

    def measured_rays(
        self,
        blocks: Iterator[tuple[slice[int, int, None], Float32Array | CuPyValue]],
        *,
        positive: bool,
    ) -> Iterator[tuple[slice[int, int, None], Float32Array]]:
        """Sample each horizontal background on the original measured detector pixels."""
        horizontal = self.detector
        panel_index = 0
        samples = None
        for part, block in blocks:
            host = np.asarray(block if isinstance(block, np.ndarray) else block.get())
            begin = part.start
            while begin < part.stop:
                panel = self.panels[panel_index]
                det = panel.layout.measured
                if samples is None:
                    c, s = panel.layout.axes
                    u = (np.arange(det.nu) - (det.nu - 1) / 2) * det.du
                    v = (np.arange(det.nv)[:, None] - (det.nv - 1) / 2) * det.dv
                    x = (c * u - s * v) / horizontal.du + (horizontal.nu - 1) / 2
                    z = (s * u + c * v) / horizontal.dv + (horizontal.nv - 1) / 2
                    samples = RowSamples(x, z)
                stop = min(part.stop, panel.stop)
                native = samples.read(host[begin - part.start : stop - part.start], 0)
                if positive:
                    _ = np.maximum(native, 0, out=native)
                yield slice(begin, stop), np.rot90(native, panel.turns, axes=(1, 2))
                begin = stop
                if begin == panel.stop:
                    panel_index += 1
                    samples = None
