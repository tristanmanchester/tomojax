"""Estimate expanded recipe branches from detector and solver layouts."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from tomojax import Frames, Scan
from tomojax._workflow.resources import estimate, sample
from tomojax._workflow.smooth_alignment import JointSelection
from tomojax.cli import operations as op, products as p
from tomojax.cli._arguments import arguments, scan_layout, source
from tomojax.cli._raw_previews import (
    NOT_OPTIONS,
    alignment_plan,
    correction_steps,
    reconstruction_plan,
)
from tomojax.core.projections import ProjectionSource
from tomojax.errors import InvalidParameter

if TYPE_CHECKING:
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
        positions = frames.flat_positions
        sets = len(np.unique(positions)) if positions is not None else 1
        retained = scan.detector.nv * scan.detector.nu * (8 * sets + 5)
    return scan.binned(step.binning), retained, correction_storage(shape, steps, batch)


def _memory(
    steps: tuple[op.Correct | op.Align | op.Reconstruct, ...], ctx: ExecutionContext
) -> p.Memory:
    if not steps:
        raise InvalidParameter("branches", "a branch needs a numerical operation")
    original = steps[0].source
    item: Frames | Scan = source(original, ctx, kinds=(Frames, Scan), raw=None, layout_only=True)
    frames = item if isinstance(item, Frames) else None
    scan = scan_layout(item, raw=True) if isinstance(item, Frames) else item
    if frames is not None or isinstance(original, op.PathInput):
        scan = replace(
            scan,
            projections=ProjectionSource(
                (len(scan.angles), scan.detector.nv, scan.detector.nu), _no_pixels
            ),
        )
    host = device = retained = 0
    gpu = any(s.scope != "host" for s in sample())
    for step in steps:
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
        if isinstance(step, op.Align):
            work = alignment_plan(scan, options)
        else:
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
    branches = {key: _memory(steps, context) for key, steps in operation.branches.items()}
    return p.BranchPlan(
        max((p.host_bytes for p in branches.values()), default=0),
        max((p.device_bytes for p in branches.values()), default=0),
        branches,
    )
