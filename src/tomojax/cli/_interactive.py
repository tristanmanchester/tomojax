"""Register small products of the Python interactive operations for a session."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

import msgspec
import numpy as np

from tomojax import interactive
from tomojax._loading.registration import unit_of
from tomojax._scan.model import Scan, detector_window
from tomojax._workflow.operations import align_resolved, alignment_task
from tomojax._workflow.planning import plane_dimension, resolve_reconstruction
from tomojax.cli import execution as ex, operations as op, products as p
from tomojax.cli._handles import stage_array
from tomojax.cli._preview_rows import DetectorPreview
from tomojax.cli.wire_options import Grid
from tomojax.core.array_ops import mean_detector_pixels
from tomojax.core.registration import registered_plane, scan_axes, volume_axes
from tomojax.geometry import ParallelGeometry
from tomojax.wire.arrays import Array, Axis, Coordinates

if TYPE_CHECKING:
    from numpy.typing import NDArray

    import tomojax as tj
    from tomojax._parameters import Method
    from tomojax._workflow.planning import ResolvedReconstruction
    from tomojax._workflow.smooth_alignment import CenterSelection, JointSelection
    from tomojax.corrections import Step
    from tomojax.corrections.calibration import CalibrationFrames


def slice_product(
    command: op.Slice,
    plans: tuple[ResolvedReconstruction, ...],
    context: ex.ExecutionContext,
    *,
    registered: int | None = None,
) -> p.PlaneResult | p.Sweep:
    """Stage one spatial registration, optionally with signed detector coordinates.

    ``registered`` is the plane's index in the scan's own grid when the plans
    reconstruct it on a band of detector rows around it.
    """
    plan = plans[0]
    axis, index = command.axis, command.index
    write = partial(stage_array, context)
    sweep = isinstance(command, op.CenterSweep)
    leading = (
        (Axis("center", "detector", "pixel", Coordinates(write(np.asarray(command.centers)))),)
        if isinstance(command, op.CenterSweep)
        else ()
    )
    unit = unit_of(plan.scan)
    sample = registered_plane(
        interactive.resolved_sweep(plans, axis, index)
        if sweep
        else interactive.resolved_slice(plan, axis, index),
        volume_axes(plan.scan.grid, unit),
        plane_dimension(plan.scan.grid, axis, index),
        index,
        unit,
        leading_axes=leading,
    )
    if registered is not None:
        sample = replace(
            sample,
            fixed=tuple(msgspec.structs.replace(f, index=registered) for f in sample.fixed),
        )
    stored = sample.store(write)
    return p.Sweep(stored) if sweep else p.PlaneResult(stored)


def correction_product(
    command: op.CorrectionPreview,
    frames: tj.Frames | tj.Scan,
    steps: tuple[Step, ...],
    context: ex.ExecutionContext,
) -> p.CorrectionResult:
    """Publish a pair of registered detector bands or reconstructed middle slices.

    A scan's input rows are line integrals; raw frames' are counts.
    """
    if command.reconstruct_slice and (
        type(frames.geometry) is not ParallelGeometry or frames.geometry.detector_roll != 0
    ):
        return _full_correction_slice(command, frames, steps, context)
    pixels = DetectorPreview(frames, command, steps, context)
    if command.reconstruct_slice:
        index = pixels.geometry.grid.nz // 2
        slice_rows: dict[slice, CalibrationFrames] = {}

        def middle(
            reader: DetectorPreview, pipeline: tuple[Step, ...], method: Method
        ) -> tuple[Array, Method]:
            scan = reader.plane(index, pipeline, slice_rows=slice_rows)
            plan = resolve_reconstruction(scan, method, grid=scan.grid, plane=("z", 0))
            plane = _plane(plan, "z", 0, context)
            return msgspec.structs.replace(
                plane, fixed=tuple(msgspec.structs.replace(f, index=index) for f in plane.fixed)
            ), plan.method

        after, method = middle(pixels, pixels.steps, "auto")
        if any(s.domain == "counts" for s in steps):
            pixels = DetectorPreview(frames, command, (), context)
        before = middle(pixels, (), method)[0] if steps else after
        return p.CorrectionResult(before, after)
    band = pixels.band(command.rows, pixels.steps, command.view)
    write = partial(stage_array, context)
    angles = np.asarray(frames.geometry.angles)
    unit = unit_of(frames)
    kept = Axis("view", "acquisition", "degree", Coordinates(write(angles[band.views])))
    lower, upper = command.rows
    factor = command.binning
    detector = frames.geometry.detector
    before = detector_window(slice(lower * factor, upper * factor), slice(None), detector)(detector)
    after = detector_window(slice(lower, upper), slice(None), band.detector)(band.detector)
    if command.paired:
        input_rows = band.before
        if command.view is None and not np.array_equal(band.views, np.arange(len(input_rows))):
            input_rows = input_rows[band.views]
        if factor > 1:
            input_rows = mean_detector_pixels(input_rows, factor)
        elif input_rows.dtype.itemsize > 2:
            input_rows = input_rows.astype(np.float32, copy=False)
        before_axes = scan_axes(after, kept, unit)
    else:
        input_rows = band.before
        native = Axis(
            "view",
            "acquisition",
            "degree",
            Coordinates(write(angles if command.view is None else angles[band.views])),
        )
        before_axes = scan_axes(before, native, unit)
    return p.CorrectionResult(
        Array(
            write(input_rows),
            input_rows.shape,
            input_rows.dtype.str,
            before_axes,
            "count" if band.domain == "counts" else "1",
            band.domain,
        ),
        Array(
            write(band.after),
            band.after.shape,
            band.after.dtype.str,
            scan_axes(after, kept, unit),
            "1",
            "line_integrals",
        ),
        Array(
            write(band.views),
            band.views.shape,
            band.views.dtype.str,
            (kept,),
            "index",
            "view_indices",
        ),
    )


def _full_correction_slice(
    command: op.CorrectionPreview,
    frames: tj.Frames | tj.Scan,
    steps: tuple[Step, ...],
    context: ex.ExecutionContext,
) -> p.CorrectionResult:
    """Reconstruct both middle slices when rays couple different detector rows."""

    def prepare(*pipeline: Step) -> Scan:
        if isinstance(frames, Scan):
            scan = (
                frames.corrected(*pipeline, views_per_batch=command.views_per_batch)
                if pipeline
                else frames
            )
            return scan.binned(command.binning)
        return frames.corrected(
            *pipeline,
            epsilon=command.epsilon,
            flat_weights=command.flat_weights,
            binning=command.binning,
            views_per_batch=command.views_per_batch,
        )

    corrected = prepare(*steps)
    grid = corrected.grid
    index = grid.nz // 2
    plan = resolve_reconstruction(corrected, grid=grid, plane=("z", index))
    method = plan.method
    after_plane = _plane(plan, "z", index, context)
    del plan, corrected
    if steps:
        plan = resolve_reconstruction(prepare(), method, grid=grid, plane=("z", index))
        before_plane = _plane(plan, "z", index, context)
    else:
        before_plane = after_plane
    return p.CorrectionResult(before_plane, after_plane)


def _plane(
    plan: ResolvedReconstruction, axis: interactive.Axis, index: int, context: ex.ExecutionContext
) -> Array:
    grid = plan.scan.grid
    unit = unit_of(plan.scan)
    sample = registered_plane(
        np.asarray(interactive.resolved_slice(plan, axis, index)),
        volume_axes(grid, unit),
        plane_dimension(grid, axis, index),
        index,
        unit,
    )
    return sample.store(partial(stage_array, context))


def align_preview_product(
    command: op.AlignPreview,
    scan: tj.Scan,
    plan: CenterSelection | JointSelection,
    context: ex.ExecutionContext,
) -> p.AlignPreviewResult:
    """Fit the binned copy ``scan``, then reconstruct one plane of it with and without the fit."""
    with alignment_task(command.method, command.fit):
        alignment = align_resolved(scan, plan)
    axis = command.axis
    # The fit's working grid follows the binned detector; a grid the file states may not.
    grid = alignment.grid or scan.grid
    size = {"z": grid.nz, "y": grid.ny, "x": grid.nx}[axis]
    index = size // 2 if command.index is None else command.index
    poses: NDArray[np.float64] = np.abs(np.asarray(alignment.poses, dtype=np.float64))
    fitted = {
        "center": float(alignment.scan.detector.center[0]) / scan.detector.du * command.binning,
        "shift": float(np.max(poses[:, 3:], initial=0.0)),
        "rotation": float(np.max(poses[:, :3], initial=0.0)),
    }
    before, after = (
        _plane(resolve_reconstruction(item, grid=grid, plane=(axis, index)), axis, index, context)
        for item in (scan, alignment.scan)
    )
    return p.AlignPreviewResult(before, after, fitted)


def region_product(scan: tj.Scan, context: ex.ExecutionContext) -> ex.NewHandle:
    """Stage registered overlays and retain the estimator result for subsequent operations."""
    overlay = interactive.region_preview(scan)
    estimate = overlay.estimate
    grid = msgspec.convert(estimate.grid, type=Grid, from_attributes=True)
    arrays = {
        axis: plane.store(partial(stage_array, context)) for axis, plane in overlay.images.items()
    }
    bounds = overlay.bounds

    def bind(identifier: str) -> ex.BoundHandle:
        return ex.BoundHandle(p.Region(identifier, grid, bounds, arrays), {"self": estimate})

    return ex.NewHandle(scan.projections.nbytes, bind, lambda: None)
