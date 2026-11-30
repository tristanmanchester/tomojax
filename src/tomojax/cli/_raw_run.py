"""Validate and run one banded reconstruction against the captured raw acquisition."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

import tomojax as tj
from tomojax._loading.registration import unit_of
from tomojax._scan.model import bind_step_geometry
from tomojax._workflow.operations import alignment_task, estimate_center, slab_settings
from tomojax._workflow.planning import resolve_reconstruction
from tomojax._workflow.smooth_alignment import CenterSelection, resolve_alignment
from tomojax.cli import operations as op, products as p
from tomojax.cli._arguments import arguments, scan_layout, source
from tomojax.cli._options import check_destinations, checkpointed
from tomojax.cli._preview_rows import CenterRows, DetectorPreview
from tomojax.cli._raw_previews import correction_steps
from tomojax.cli._slab_output import write_raw_volume
from tomojax.core.input_files import check_checkpoint, check_output
from tomojax.errors import InvalidParameter
from tomojax.io.api import provenance
from tomojax.io.dataset_paths import check_native_destination
from tomojax.recon.api import validate_slab_grid

if TYPE_CHECKING:
    from collections.abc import Callable

    from tomojax.cli._adapters import Admission


def raw_run(operation: op.ReconstructSlabs, admission: Admission) -> Callable[[], p.Files]:
    """Resolve both recipe steps using acquisition metadata before reading any pixels."""
    context = admission.context
    frames: tj.Frames = source(
        operation.source, context, kinds=(tj.Frames,), raw=True, layout_only=admission.validating
    )
    layout = scan_layout(frames, raw=True)
    selection = None
    if operation.alignment is not None:
        selection = resolve_alignment(
            layout, **arguments(operation.alignment, context, layout_only=admission.validating)
        )
        if not isinstance(selection, CenterSelection):
            raise InvalidParameter(
                "alignment", "A banded reconstruction can fit only the axial center."
            )
    if operation.region is not None:
        raise InvalidParameter("region", "A banded reconstruction needs an explicit output grid.")
    options = arguments(
        operation,
        context,
        omit=(
            "source",
            "path",
            "force",
            "checkpoint",
            "corrections",
            "epsilon",
            "flat_weights",
            "alignment",
        ),
        layout_only=admission.validating,
    )
    work = resolve_reconstruction(layout, **options, metadata_only=True)
    steps = bind_step_geometry(correction_steps(operation, context), frames.geometry)
    grid, config, _ = slab_settings(
        frames,
        work.method,
        grid=work.scan.grid,
        config=work.config,
        corrections=steps,
        warm_start=operation.warm_start,
        epsilon=operation.epsilon,
        flat_weights=operation.flat_weights,
    )
    admission.check_support(operation.config, grid, unit_of(frames))
    validate_slab_grid(config, frames.geometry, grid, frames.geometry.detector)
    path = Path(operation.path)
    check_output(path)
    check_native_destination(path)
    check_checkpoint(operation.checkpoint)
    check_destinations((path,), force=operation.force)

    def fill() -> p.Files:
        item, target, resolved = frames, grid, work
        if selection is not None and operation.alignment is not None:
            with alignment_task(operation.alignment.method, "center"):
                pixels = DetectorPreview(item, operation, steps, context)
                samples = CenterRows(pixels)
                if selection.focus is not None and not selection.turn_pairs:
                    # The half-turn fit always uses both scores. Gather their rows
                    # together so a file-backed acquisition is traversed only once.
                    rows = np.union1d(
                        selection.focus.rows(samples.shape[1]), selection.registration_rows
                    )
                    samples.read_rows(memoryview(rows).tolist())
                centered, record = estimate_center(layout, selection, samples)
            admission.details["detector_center_calibration"] = record
            item = replace(item, geometry=centered.geometry, source=centered.source)
            resolved = resolve_reconstruction(centered, **options, metadata_only=True)
            target = resolved.scan.grid
        admission.details.update(resolved.info, method=config.method)
        slabs = tj.reconstruct_slabs(
            item,
            config.method,
            grid=target,
            config=config,
            corrections=steps,
            warm_start=operation.warm_start,
            epsilon=operation.epsilon,
            flat_weights=operation.flat_weights,
            checkpoint=operation.checkpoint,
            info=admission.details,
        )
        write_raw_volume(
            context.staging.output(path, force=operation.force),
            item,
            target,
            config.method,
            slabs,
            info=admission.details,
            processing_record=provenance({"resolved_config": admission.details}),
        )
        return p.Files((str(path),))

    return partial(checkpointed, operation.checkpoint, fill, request=admission.request())
