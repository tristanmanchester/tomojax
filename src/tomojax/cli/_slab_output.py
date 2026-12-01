"""Write a reconstruction directly into its registered NeXus volume."""

from __future__ import annotations

from contextlib import AbstractContextManager, ExitStack
from typing import TYPE_CHECKING

import numpy as np

from tomojax._scan.model import record_of
from tomojax._scan.records import saved_info
from tomojax.core.checkpoint import work_file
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
    record = record_of(scan, grid=grid, include_projections=False)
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
            offset = dataset.id.get_offset()
            assert offset is not None  # slab_volume allocates the contiguous dataset up front.
            target = np.memmap(
                dataset.file.filename,
                mode="r+",
                offset=offset,
                shape=grid.shape,
                dtype=np.float32,
            )
            result = reconstruct_resolved(work, out=target, checkpoint=checkpoint)
            target.flush()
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
