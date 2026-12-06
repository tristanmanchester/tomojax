"""Correct requested detector pixels against the calibration of the opened acquisition."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import TYPE_CHECKING

import numpy as np

import tomojax as tj
from tomojax import interactive
from tomojax._scan.model import (
    bind_step_geometry,
    binned_geometry,
    detector_window,
    frame_output_grid,
    rebuild,
)
from tomojax.cli import operations as op
from tomojax.corrections.api import preview_window
from tomojax.corrections.calibration import Calibration, calibration, row_window
from tomojax.geometry import grid_volume_origin
from tomojax.wire.arrays import Member

if TYPE_CHECKING:
    from tomojax.cli.execution import ExecutionContext
    from tomojax.corrections import Step
    from tomojax.corrections.calibration import CalibrationFrames


class DetectorPreview:
    """The opened acquisition and its flat and dark fields, shared across preview edits."""

    def __init__(
        self,
        item: tj.Frames | tj.Scan,
        command: op.CorrectionPreview | op.Slice,
        steps: tuple[Step, ...],
        context: ExecutionContext,
    ) -> None:
        self.item = item
        self.steps = bind_step_geometry(steps, item.geometry)
        self.factor = command.binning if isinstance(command, op.CorrectionPreview) else 1
        self.batch = command.views_per_batch if isinstance(command, op.CorrectionPreview) else None
        self.epsilon = command.epsilon
        self.geometry = (
            item.geometry
            if isinstance(item, tj.Scan) and self.factor == 1
            else frame_output_grid(
                binned_geometry(item.geometry, self.factor), item.source, binning=self.factor
            )
        )
        self.counts: CalibrationFrames | None = None
        self.prepared: Calibration | None = None
        if isinstance(item, tj.Frames):
            self.counts = item.counts
            counts_steps = tuple(s for s in steps if s.domain == "counts")
            key = (command.epsilon, command.flat_weights, counts_steps)
            cache = (
                context.leases[command.source].calibration
                if isinstance(command.source, Member) and hasattr(item.counts, "window")
                else {}
            )
            if key not in cache:
                cache.clear()
                cache[key] = calibration(
                    item.views,
                    (item.geometry.detector.nv, item.geometry.detector.nu),
                    flats=item.flats,
                    flat_positions=item.flat_positions,
                    darks=item.darks,
                    counts=item.counts,
                    white_level=item.white_level,
                    epsilon=command.epsilon,
                    view_positions=item.view_positions,
                    exposure_times=item.exposure_times,
                    flat_exposure_times=item.flat_exposure_times,
                    dark_source=item.dark_source,
                    counts_steps=counts_steps,
                    flat_weights=command.flat_weights,
                )
            self.prepared = cache[key]

    def band(
        self,
        rows: tuple[int, int],
        steps: tuple[Step, ...],
        view: int | None = None,
        *,
        slice_rows: dict[slice, CalibrationFrames] | None = None,
    ) -> interactive.CorrectionBand:
        item = self.item
        if view is not None:
            steps = tuple(s for s in steps if not (s.whole_rows or s.selects_views))
        if isinstance(item, tj.Scan):
            scan = item if view is None else item.selected([view])
            result = interactive.correction_preview(
                scan, rows, *steps, binning=self.factor, views_per_batch=self.batch
            )
            return result if view is None else replace(result, views=np.array([view]))
        assert self.prepared is not None
        prepared = self.prepared
        counts = self.counts
        assert counts is not None
        if view is not None:
            pick = slice(view, view + 1)
            counts = counts[pick]
            prepared = prepared._replace(
                interpolation=tuple(v[pick] for v in prepared.interpolation),
                view_scales=prepared.view_scales[pick],
            )
        # Correct directly from the requested window when every step acts within it.
        # The same raw pixels supply the left side of the curtain.
        window, local = preview_window(
            steps, (counts.shape[1], counts.shape[2]), *rows, self.factor
        )
        windowed = row_window(counts, window)
        # Keep nonlocal correction steps on the bounded, batched path.
        raw = windowed
        if math.prod(windowed.shape) * windowed.dtype.itemsize <= 256 << 20:
            if slice_rows is not None:
                if window not in slice_rows:
                    slice_rows.clear()
                    slice_rows[window] = windowed[:]
                raw = slice_rows[window]
            else:
                raw = windowed[:]
        prepared = prepared._replace(fields=prepared.fields.window(window))
        done = prepared.correct(
            raw,
            local,
            epsilon=self.epsilon,
            binning=self.factor,
            views_per_batch=self.batch,
            linear_limit=item.linear_limit,
        )
        origin = int(window.start or 0)
        first = rows[0] * self.factor - origin
        stop = rows[1] * self.factor - origin
        before = np.asarray(row_window(raw, slice(first, stop))[:])
        return interactive.CorrectionBand(
            before,
            done.projections[:, first // self.factor : stop // self.factor],
            done.kept if view is None else np.array([view]),
            self.geometry.detector,
        )

    def plane(
        self,
        index: int,
        steps: tuple[Step, ...],
        *,
        slice_rows: dict[slice, CalibrationFrames] | None = None,
    ) -> tj.Scan:
        """One physical z plane and its interpolation neighbours on an axial detector."""
        geometry = self.geometry
        detector, grid = geometry.detector, geometry.grid
        x, y, z = grid_volume_origin(grid)
        z += index * grid.vz
        row = (z - detector.center[1]) / detector.dv + (detector.nv - 1) / 2
        first = max(0, min(math.floor(row) - 1, detector.nv - 1))
        stop = max(first + 1, min(math.ceil(row) + 2, detector.nv))
        band = self.band((first, stop), steps, slice_rows=slice_rows)
        if len(band.views) != len(geometry.angles):
            assert isinstance(geometry, tj.ParallelGeometry)
            geometry = replace(geometry, angles=np.asarray(geometry.angles)[band.views])
        grid = replace(grid, nz=1, vol_center=None, vol_origin=(x, y, z))
        geometry = rebuild(
            geometry, grid=grid, detector=detector_window(slice(first, stop), slice(None), detector)
        )
        return tj.Scan(band.after, geometry, self.item.name, source=self.item.source)
