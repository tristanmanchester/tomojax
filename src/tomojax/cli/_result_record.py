"""Describe a worker product and carry its recipe into durable files."""

from __future__ import annotations

from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import time_ns
from typing import TYPE_CHECKING

import h5py
import jax
import msgspec
import numpy as np

import tomojax as tj
from tomojax._loading.registration import unit_of
from tomojax._scan.model import describe
from tomojax._typed_arrays import (
    max_float,
    min_float,
    numpy_float64_array,
    object_list,
    object_mapping,
)
from tomojax._version import __version__
from tomojax.cli import execution as ex, products as p
from tomojax.cli._results import scan_product_info
from tomojax.core.json_values import normalize_json
from tomojax.wire.arrays import Hdf5
from tomojax.wire.results import ResultContext, ResultRecord

if TYPE_CHECKING:
    from collections.abc import Mapping

    from tomojax import progress
    from tomojax.cli._handles import Root
    from tomojax.cli.execution import BranchFacts


def placed_devices(info: Mapping[str, object]) -> tuple[str, ...]:
    """Devices the operation reported actually using."""
    placement = object_mapping(info.get("placement"))
    return tuple(str(device) for device in object_list(placement.get("devices")))


def record(
    labels: ResultContext, facts: BranchFacts, info: Mapping[str, object], runtime: progress.Runtime
) -> ResultRecord:
    """Combine the frozen branch with its actual alignment and placement."""
    now = time_ns() // 1_000_000
    started = facts.started
    return ResultRecord(
        run_id=labels.run_id,
        steps=labels.steps,
        key=labels.key,
        source=labels.source,
        extent=labels.extent,
        resources=labels.resources,
        found={line: normalize_json(value) for line, value in facts.found.items()},
        versions={
            "tomojax": __version__,
            "python": platform.python_version(),
            "jax": jax.__version__,
            "jaxlib": version("jaxlib"),
        },
        devices=tuple(dict.fromkeys((*facts.devices, *runtime.devices, *placed_devices(info)))),
        started=started,
        took=max(0, now - started),
    )


def native_record(path: Path, made: ResultRecord) -> None:
    """Finish the portable NeXus record while this output is still private."""
    with h5py.File(path, "r+") as file:
        field = file["entry/record"]
        assert isinstance(field, h5py.Dataset)
        raw: object = field[()]
        assert isinstance(raw, bytes | str)
        portable = msgspec.json.decode(raw, type=dict[str, object])
        portable["made"] = msgspec.to_builtins(made)
        field[()] = json.dumps(portable, ensure_ascii=False, allow_nan=False)


def result_info(item: Root | p.DataProduct | ex.NewHandle) -> Mapping[str, object]:
    """Geometric registration and solver diagnostics for the public product."""
    if not isinstance(item, tj.Scan | tj.Frames | tj.Simulation | tj.Alignment | tj.Reconstruction):
        return {}
    info = {} if isinstance(item, tj.Frames) else scan_product_info(item)
    if isinstance(item, tj.Alignment):
        poses = np.asarray(item.poses)
        info["pose_rms"] = normalize_json(np.sqrt(np.mean(np.square(poses), axis=0)))
    geometry = geometry_summary(item)
    info["geometry"] = geometry
    if calibration := geometry.get("calibration"):
        info["calibration"] = calibration
    return info


def geometry_summary(item: Root, *, measured_angles: bool = True) -> dict[str, object]:
    scan = item if isinstance(item, tj.Scan | tj.Frames) else item.scan
    geometry = (
        item.scan.geometry if isinstance(item, tj.Alignment | tj.Simulation) else item.geometry
    )
    angles = numpy_float64_array(geometry.angles)
    summary: dict[str, object] = {
        "kind": describe(geometry)[0],
        "center_uv": list(geometry.detector.center),
        "center_unit": unit_of(item if isinstance(item, tj.Reconstruction) else scan),
        "views": len(angles),
    }
    if measured_angles:
        summary["angle_range_degree"] = [min_float(angles), max_float(angles)]
    metadata = (
        object_mapping(scan.source.geometry_metadata) if scan is not None and scan.source else {}
    )
    # What the reader found: a center or geometry the file does not record, a cut stack.
    acquisition = object_mapping(metadata.get("acquisition"))
    found = {
        "detector_center_status": metadata.get("detector_center_status"),
        "geometry_status": acquisition.get("geometry_status"),
        "frame_records": acquisition.get("frame_records"),
    }
    summary.update({key: value for key, value in found.items() if value is not None})
    info = (
        item.info
        if isinstance(item, tj.Alignment | tj.Reconstruction)
        else metadata.get("alignment_info", {})
    )
    calibration = object_mapping(object_mapping(info).get("calibration"))
    if calibration:
        summary["calibration"] = {
            key: {
                **object_mapping(entry),
                "unit": summary["center_unit"] if key == "center" else "degree",
                "change_unit": "pixel" if key == "center" else "degree",
            }
            for key, entry in calibration.items()
        }
    return summary


def saved_storage(path: str) -> Hdf5 | None:
    """Use a saved dataset directly only when it has canonical in-memory axis order."""
    if not h5py.is_hdf5(path):
        return None
    with h5py.File(path, "r") as file:
        if "tomojax_format" in file.attrs:
            from tomojax.io.api import registered_members

            for key, array in registered_members(file, Path(path)).items():
                if key in ("volume", "image"):
                    assert isinstance(array.storage, Hdf5)
                    return array.storage
        return None
