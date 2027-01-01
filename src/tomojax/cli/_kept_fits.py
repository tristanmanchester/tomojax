"""Numerical fit identity from the admitted acquisition and its executed prefix."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
import hashlib
import math
from pathlib import Path
from typing import TYPE_CHECKING

import msgspec
import numpy as np

from tomojax import Frames, RegionEstimate
from tomojax._scan.model import Alignment, Scan, geometry_record, record_of
from tomojax._typed_arrays import object_list, object_mapping
from tomojax._version import __version__
from tomojax.cli import execution as ex, operations as op
from tomojax.core.fit_store import FitStore, pack, unpack
from tomojax.core.input_files import current_inputs
from tomojax.errors import InvalidParameter
from tomojax.geometry import Grid
from tomojax.io import build_geometry_from_dataset_metadata
from tomojax.wire.arrays import Member, Npy, Record

if TYPE_CHECKING:
    from collections.abc import Callable


def _reference(ref: Member | Npy, ctx: ex.ExecutionContext) -> object:
    value = ctx.leases[ref].value
    if isinstance(value, Scan | Frames):
        return geometry_record(value.geometry).geometry_inputs()
    if isinstance(value, RegionEstimate):
        return value.grid
    if isinstance(value, ex.RegisteredArray):
        data, shape, dtype = value.data, value.metadata.shape, np.dtype(value.metadata.dtype)
    elif isinstance(value, Npy):
        array = np.lib.format.open_memmap(value.path, mode="r")
        data, shape, dtype = array, array.shape, array.dtype
    else:
        raise InvalidParameter("input", "expected an array, geometry or region for a fit setting")
    digest = hashlib.sha256()
    batch = max(1, (8 << 20) // max(1, dtype.itemsize * math.prod(shape[1:])))
    for start in range(0, shape[0] if shape else 1, batch):
        key = (slice(start, start + batch),) if shape else ()
        block = data[key[0]] if key else np.asarray(data)
        digest.update(np.ascontiguousarray(block).view(np.uint8))
    return {"shape": shape, "dtype": dtype.str, "sha256": digest.hexdigest()}


def _settings(value: object, ctx: ex.ExecutionContext) -> object:
    fields = object_mapping(value)
    if fields:
        if fields.get("type") == "member":
            return _reference(msgspec.convert(fields, type=Member), ctx)
        if fields.get("type") == "npy" and fields.get("artifact"):
            return _reference(msgspec.convert(fields, type=Npy), ctx)
        return {key: _settings(child, ctx) for key, child in fields.items()}
    if children := object_list(value):
        return [_settings(child, ctx) for child in children]
    return value


def fit_prefix(
    operation: Record, ctx: ex.ExecutionContext, *, running: bool
) -> tuple[FitStore | None, FitStore | None]:
    """Identify the input and result from pinned numerical arguments before work starts."""
    if isinstance(operation, op.Open) and isinstance(operation.fit_directory, str):
        path = Path(operation.fit_directory).absolute()
        if any(p.exists() and not p.is_dir() for p in (path, *path.parents)):
            raise InvalidParameter("fit_directory", f"expected a directory at {path}")
        if not running:
            return None, None
        parent = FitStore(path, f"tomojax-fit/1/{__version__}")
    elif running and isinstance(
        operation, op.Correct | op.Align | op.Select | op.Bin | op.Crop | op.Poses
    ):
        source = operation.source
        if not isinstance(source, Member) or (parent := ctx.leases[source].fits) is None:
            return None, None
        parent = parent.step(source.member)
    else:
        return None, None
    settings = msgspec.json.decode(msgspec.json.encode(operation), type=dict[str, object])
    for field in ("source", "fit_directory", "checkpoint", "views_per_batch"):
        _ = settings.pop(field, None)
    produced = parent.acquisition(current_inputs()).step(_settings(settings, ctx))
    return (produced if isinstance(operation, op.Open) else parent), produced


class StoredAlignment(msgspec.Struct):
    geometry: dict[str, object]
    calibration: dict[str, object]
    info: dict[str, object]
    image: np.ndarray | None
    grid: Grid | None

    @staticmethod
    def encode(fit: Alignment) -> bytes:
        geometry = geometry_record(fit.scan.geometry).geometry_inputs()
        metadata = fit.scan.source.geometry_metadata if fit.scan.source else {}
        calibration = {
            key: metadata[key]
            for key in ("detector_center_status", "detector_center_calibration")
            if key in metadata
        }
        return pack(
            StoredAlignment(
                geometry,
                calibration,
                dict(fit.info),
                None if fit.image is None else np.asarray(fit.image),
                fit.grid,
            )
        )

    @classmethod
    def restore(cls, scan: Scan, data: bytes) -> Alignment:
        saved = unpack(data, cls)
        _, _, geometry = build_geometry_from_dataset_metadata(saved.geometry, apply_poses=True)
        source = scan.source
        if source is not None and saved.calibration:
            source = replace(
                source, geometry_metadata={**source.geometry_metadata, **saved.calibration}
            )
        fitted = replace(scan, geometry=geometry, source=source)
        info = dict(saved.info)
        info["fit_reused"] = True
        if saved.image is not None:
            record = record_of(fitted)
            record.geometry_metadata["alignment_info"] = info
            fitted = replace(fitted, source=record)
        return Alignment(fitted, info, saved.image, saved.grid)


def alignment_work(
    store: FitStore | None, scan: Scan, compute: Callable[[], Alignment]
) -> Callable[[], Alignment]:
    """Bind the kept fit to the current scan's projections and acquisition revision."""
    if store is None:
        return compute
    return partial(
        store.acquisition((*scan.input_files, *current_inputs())).fitted,
        compute,
        StoredAlignment.encode,
        partial(StoredAlignment.restore, scan),
    )
