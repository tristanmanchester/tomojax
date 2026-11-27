"""Owned NeXus output for the raw-frame CLI and worker slab pipelines."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING

import numpy as np

from tomojax import progress
from tomojax._scan.records import saved_info

if TYPE_CHECKING:
    from collections.abc import Iterator
    from contextlib import AbstractContextManager
    from pathlib import Path

    import tomojax as tj


def write_raw_volume(
    path: Path,
    frames: tj.Frames,
    grid: tj.Grid,
    method: str,
    slabs: AbstractContextManager[Iterator[tuple[slice, tj.Reconstruction]]],
    *,
    info: dict[str, object],
    processing_record: AbstractContextManager[object],
) -> None:
    """Stream a raw reconstruction and its diagnostics into a private NeXus destination."""
    from tomojax._scan.model import geometry_record
    from tomojax.core.checkpoint import work_file
    from tomojax.io.api import slab_volume

    record = geometry_record(frames.geometry, name=frames.name, grid=grid, source=frames.source)
    record.geometry_metadata.pop("volume_role", None)
    record.geometry_metadata["reconstruction_method"] = method
    if frames.view_positions is not None:
        record.geometry_metadata["view_positions"] = frames.view_positions.tolist()
    metadata = record.to_nxtomo_metadata()
    info["source"] = frames.source.source_path if frames.source else None
    with ExitStack() as record_scope, slab_volume(path, metadata, grid.shape) as volume:
        # Resumed slabs begin after the checkpoint prefix. Keep their predecessors
        # until the outer command has published the complete volume.
        kept = work_file("volume.npy")
        with slabs as finished:
            target = (
                volume
                if kept is None
                else np.lib.format.open_memmap(
                    kept, mode="r+" if kept.exists() else "w+", dtype=np.float32, shape=volume.shape
                )
            )
            for interval, slab in finished:
                target[interval] = slab.volume
                if isinstance(target, np.memmap):
                    target.flush()
                del slab
                progress.check_canceled()  # a pause holds here; a cancel waits for the save
        if isinstance(target, np.memmap):
            for start in range(0, len(target), 16):
                volume[start : start + 16] = target[start : start + 16]
            del target
        assert metadata.geometry_meta is not None
        resolved = saved_info(info)
        metadata.geometry_meta["reconstruction_info"] = resolved
        info.update(resolved)
        # The file writes its processing record on close, after all devices report.
        _ = record_scope.enter_context(processing_record)
