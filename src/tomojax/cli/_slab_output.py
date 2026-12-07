"""Write a reconstruction directly into its registered NeXus volume."""

from __future__ import annotations

from contextlib import AbstractContextManager, ExitStack
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from tomojax._scan.model import record_of
from tomojax._scan.records import saved_info
from tomojax.core.checkpoint import work_file
from tomojax.core.files import output_dataset
from tomojax.core.host_volume import WorkArray
from tomojax.io.api import slab_volume

if TYPE_CHECKING:
    from pathlib import Path

    from tomojax._workflow.planning import ResolvedReconstruction


def write_volume(
    path: Path,
    work: ResolvedReconstruction,
    *,
    checkpoint: str | None,
    info: dict[str, object],
    processing_record: AbstractContextManager[object],
) -> None:
    """Fill private contiguous NeXus storage and publish after all bands and metadata land."""
    from tomojax._workflow.operations import reconstruct_resolved

    scan, grid = work.scan, work.output_grid
    # The corrections are recorded once the reconstruction has measured the rows it reads;
    # recording them first would measure the calibration of the whole detector.
    record = record_of(replace(scan, corrections=()), grid=grid, include_projections=False)
    record.geometry_metadata.pop("volume_role", None)
    record.geometry_metadata["reconstruction_method"] = work.method
    metadata = record.to_nxtomo_metadata()
    with (
        ExitStack() as record_scope,
        slab_volume(
            path,
            metadata,
            grid.shape,
            checkpoint_file=work_file("volume.nxs", require_on_resume=True),
        ) as dataset,
    ):
        if work.method in {"fbp", "fourier"}:
            target = output_dataset(dataset)
            try:
                result = reconstruct_resolved(work, out=target, checkpoint=checkpoint)
                if isinstance(target, np.memmap):
                    target.flush()
            finally:
                if isinstance(target, WorkArray):
                    target.file.close()
        else:
            result = reconstruct_resolved(work, checkpoint=checkpoint)
            depth = max(1, (64 << 20) // (4 * grid.nx * grid.ny))
            for first in range(0, grid.nz, depth):
                band = slice(first, first + depth)
                dataset[band] = np.asarray(result.volume[band])
        reconstruction = saved_info(dict(result.info))
        reconstruction["method"] = result.method
        reconstruction["source"] = scan.source.source_path if scan.source else None
        info.update(reconstruction)
        assert metadata.geometry_meta is not None
        metadata.geometry_meta["reconstruction_info"] = reconstruction
        metadata.geometry_meta["corrections"] = [c.to_dict() for c in scan.corrections]
        _ = record_scope.enter_context(processing_record)
