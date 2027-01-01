"""The scan a reconstruction, alignment or preview reads, raw frames corrected for previews."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import msgspec

import tomojax as tj
from tomojax._workflow.planning import ResolvedReconstruction, resolve_reconstruction
from tomojax._workflow.smooth_alignment import CenterSelection, JointSelection, resolve_alignment
from tomojax.cli import operations as op
from tomojax.cli._arguments import (
    arguments,
    scan_layout,
    scan_source,
    slice_extent,
    source,
)
from tomojax.cli._preview_rows import DetectorPreview
from tomojax.core.array_ops import check_binning
from tomojax.corrections import Step

if TYPE_CHECKING:
    from collections.abc import Mapping

    from tomojax._workflow.evaluation import AlignmentOptions, ReconstructionOptions
    from tomojax.cli import execution as ex


type Fitted = op.Reconstruct | op.Slice | op.Align | op.AlignPreview

# Fields of a fitted operation that are not keyword options of its library call.
NOT_OPTIONS = (
    "source",
    "axis",
    "index",
    "centers",
    "checkpoint",
    "slices",
    "path",
    "force",
    "result",
    "binning",
    "corrections",
    "epsilon",
    "flat_weights",
)


def alignment_plan(scan: tj.Scan, options: AlignmentOptions) -> CenterSelection | JointSelection:
    """Resolve the same alignment against the branch layout or the live scan."""
    return resolve_alignment(scan, **options)


def reconstruction_plan(
    scan: tj.Scan, operation: op.Reconstruct, options: ReconstructionOptions
) -> ResolvedReconstruction:
    """Resolve a file or handle reconstruction on the extent in the command."""
    return resolve_reconstruction(
        scan,
        slices=partial(slice_extent, operation.slices),
        output="return" if operation.path is msgspec.UNSET else "file",
        **options,
    )


def fit_scan(
    operation: Fitted,
    context: ex.ExecutionContext,
    *,
    layout_only: bool,
    options: Mapping[str, object],
) -> tuple[tj.Scan, Fitted, int | None]:
    """The scan ``operation`` reads, the operation to run on it and a preview plane's index.

    Checking settings or planning on raw frames reads the corrected scan's layout. A slice
    or centre-sweep preview of raw frames corrects them first, as Correct would; its plane
    keeps the returned index in the scan's grid. An alignment preview reads its binned
    copy, from raw frames corrected and binned together. Reconstructing or aligning raw
    frames asks for the correction.
    """
    binning = operation.binning if isinstance(operation, op.AlignPreview) else 1
    match source(operation.source, context, kinds=(tj.Scan, tj.Frames), layout_only=layout_only):
        case tj.Scan() as scan:
            check_binning(binning, scan.detector.nv, scan.detector.nu)
            # A layout has no pixels to bin; the binned copy has the same settings.
            return scan if layout_only else scan.binned(binning), operation, None
        case tj.Frames() as frames:
            if layout_only:
                return scan_layout(frames, raw=True), operation, None
            if isinstance(operation, op.AlignPreview):
                scan = frames.corrected(
                    *correction_steps(operation, context),
                    epsilon=operation.epsilon,
                    flat_weights=operation.flat_weights,
                    binning=binning,
                )
                return scan, operation, None
            if not isinstance(operation, op.Slice):
                return scan_source(operation.source, context), operation, None
            return preview_plane(frames, operation, context, options)
    raise TypeError("expected a scan or frames")


def preview_plane(
    frames: tj.Frames,
    operation: op.Slice,
    context: ex.ExecutionContext,
    options: Mapping[str, object],
) -> tuple[tj.Scan, op.Slice, int]:
    """Correct the detector rows used by the requested reconstruction plane."""
    steps = correction_steps(operation, context)
    if (
        operation.axis == "z"
        and type(frames.geometry) is tj.ParallelGeometry
        and frames.geometry.detector_roll == 0
        and options.get("method") in (None, "auto", "fbp", "fourier")
        and options.get("grid") is None
        and options.get("region") is None
        and (
            operation.config is None
            or operation.config.__struct_config__.tag in ("FBPConfig", "FourierConfig")
        )
    ):
        pixels = DetectorPreview(frames, operation, steps, context)
        if 0 <= operation.index < pixels.geometry.grid.nz:
            return (
                pixels.plane(operation.index, pixels.steps),
                msgspec.structs.replace(operation, index=0),
                operation.index,
            )
    geometry = frames.geometry
    rows = geometry.detector.nv
    if (
        operation.axis == "z"
        and type(geometry) is tj.ParallelGeometry
        and options.get("grid") is None
        and options.get("region") is None
        and geometry.grid.nz == rows
        and 0 <= operation.index < rows
    ):
        half = 8 if all(step.whole_rows for step in steps) else 64
        first = max(0, operation.index - half)
        frames = frames.cropped(slice(first, operation.index + half + 1), slice(None))
        plane = msgspec.structs.replace(operation, index=operation.index - first)
    else:
        plane = operation
    return (
        frames.corrected(*steps, epsilon=operation.epsilon, flat_weights=operation.flat_weights),
        plane,
        operation.index,
    )


def correction_steps(
    operation: op.Correct | op.CorrectionPreview | op.Slice | op.AlignPreview,
    context: ex.ExecutionContext,
    *,
    layout_only: bool = False,
) -> tuple[Step, ...]:
    """The preview's corrections as library steps, decoded as Correct decodes them."""
    names = tuple(f.name for f in msgspec.structs.fields(operation) if f.name != "corrections")
    steps = arguments(operation, context, omit=names, layout_only=layout_only)["corrections"]
    assert isinstance(steps, tuple)
    return steps
