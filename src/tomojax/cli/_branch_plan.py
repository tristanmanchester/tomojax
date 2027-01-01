"""Estimate expanded recipe branches from detector and solver layouts."""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from tomojax import Frames, Scan
from tomojax._loading.loader import projection_frames
from tomojax._workflow.evaluation import alignment_options
from tomojax._workflow.resources import estimate, sample
from tomojax._workflow.smooth_alignment import JointSelection
from tomojax.cli import operations as op, products as p
from tomojax.cli._arguments import arguments, open_arguments, scan_layout, source
from tomojax.cli._raw_previews import (
    NOT_OPTIONS,
    alignment_plan,
    correction_steps,
    reconstruction_plan,
)
from tomojax.core.projections import ProjectionSource
from tomojax.errors import InvalidParameter

if TYPE_CHECKING:
    from collections.abc import Callable

    from tomojax.cli.execution import ExecutionContext


def _no_pixels(_views: np.ndarray, _first: int, _stop: int) -> np.ndarray:
    raise RuntimeError("planning a recipe attempted to read detector pixels")


def _corrected_layout(
    step: op.Correct, ctx: ExecutionContext, scan: Scan, frames: Frames | None
) -> tuple[Scan, int, int]:
    from tomojax.cli._inputs import check_scan_calibration
    from tomojax.corrections.api import check_scan_steps, positive_finite, validated_views_per_batch
    from tomojax.corrections.source import correction_storage

    steps = correction_steps(step, ctx, layout_only=True)
    batch = validated_views_per_batch(step.views_per_batch)
    retained = 0
    shape = (len(scan.angles), scan.detector.nv, scan.detector.nu)
    if frames is None:
        check_scan_steps(steps)
        check_scan_calibration(step.epsilon, step.flat_weights)
        if step.binning != 1:
            raise InvalidParameter("binning", "correction binning applies to raw frames")
        if steps and not isinstance(scan.projections, ProjectionSource):
            retained = scan.projections.nbytes
            scan = replace(scan, projections=ProjectionSource(shape, _no_pixels))
    else:
        _ = positive_finite(step.epsilon, "epsilon")
        retained = _calibration_bytes(frames)
    return scan.binned(step.binning), retained, correction_storage(shape, steps, batch)


type Layout = tuple[Scan, Frames | None, int]
type Step = op.Open | op.Correct | op.Align | op.Reconstruct


def _layout(original: op.Source, opened: op.Open | None, ctx: ExecutionContext) -> Layout:
    if isinstance(original, op.PathInput):
        options = {}
        kind = None
        if opened is not None:
            if opened.kind not in ("scan", "frames") or opened.path != original.path:
                raise InvalidParameter(
                    "source", "expected the path of the branch's scan or frames open"
                )
            kind = opened.kind
            options = open_arguments(opened, ctx, purpose="plan")
        frames, raw = projection_frames(
            Path(original.path), require_raw=kind == "frames", **options
        )
        scan = scan_layout(frames, raw=raw)
        if not raw:
            return scan, None, 0
    else:
        if opened is not None:
            raise InvalidParameter("source", "use a path following the branch's open")
        item: Frames | Scan = source(
            original, ctx, kinds=(Frames, Scan), raw=None, layout_only=True
        )
        if isinstance(item, Scan):
            return item, None, 0
        frames = item
        scan = scan_layout(frames, raw=True)
        kind = "frames"
    shape = (len(scan.angles), scan.detector.nv, scan.detector.nu)
    scan = replace(scan, projections=ProjectionSource(shape, _no_pixels))
    if kind == "scan":
        # Opening counts as a scan includes the standard flat/dark correction.
        return scan, None, _calibration_bytes(frames)
    return scan, frames, 0


def _calibration_bytes(frames: Frames) -> int:
    positions = frames.flat_positions
    sets = len(np.unique(positions)) if positions is not None else 1
    detector = frames.geometry.detector
    return detector.nv * detector.nu * (8 * sets + 5)


def _memory(
    steps: tuple[Step, ...],
    ctx: ExecutionContext,
    layout: Callable[[op.Source, op.Open | None], Layout],
) -> p.Memory:
    opened = steps[0] if steps and isinstance(steps[0], op.Open) else None
    if opened is not None:
        steps = steps[1:]
    if not steps or isinstance(steps[0], op.Open):
        raise InvalidParameter(
            "branches", "a branch needs a numerical operation after its optional open"
        )
    original = steps[0].source
    scan, frames, retained = layout(original, opened)
    host = device = 0
    gpu = any(s.scope != "host" for s in sample())
    for step in steps:
        if isinstance(step, op.Open):
            raise InvalidParameter("branches", "only the first operation of a branch can be open")
        if step.source != original:
            raise InvalidParameter("source", "each step in a branch must name the same acquisition")
        if isinstance(step, op.Correct):
            scan, extra, working = _corrected_layout(step, ctx, scan, frames)
            frames = None
            retained += extra
            host = max(host, retained + working)
            device = max(device, working if gpu else 0)
            continue
        options = arguments(step, ctx, omit=NOT_OPTIONS, layout_only=True)
        if alignment_options(options):
            work = alignment_plan(scan, options)
        else:
            assert isinstance(step, op.Reconstruct)
            options["metadata_only"] = True
            work = reconstruction_plan(scan, step, options)
        placement = estimate(scan, work, sample(work))
        host = max(host, retained + placement.host_bytes + (0 if gpu else placement.device_bytes))
        if gpu:
            device = max(device, placement.device_bytes)
        if isinstance(work, JointSelection) and work.grid is not None:
            from tomojax._scan.model import with_grid

            scan = with_grid(scan, work.grid)
    return p.Memory(host, device)


def branch_plan(operation: op.Branches, context: ExecutionContext) -> p.BranchPlan:
    """Return each branch's peak and the job's largest requirement in each memory space."""

    @cache
    def layout(original: op.Source, opened: op.Open | None) -> Layout:
        return _layout(original, opened, context)

    branches = {key: _memory(steps, context, layout) for key, steps in operation.branches.items()}
    return p.BranchPlan(
        max((p.host_bytes for p in branches.values()), default=0),
        max((p.device_bytes for p in branches.values()), default=0),
        branches,
    )
