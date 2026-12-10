"""Content-discovered external NXtomo and Data Exchange raw acquisitions.

Keep partial calibration as metadata, not a numerically plausible Detector.
In particular, pixel pitch does not establish the rotation-axis position.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np

from tomojax._data import (
    Hdf5Frames,
    child_dataset,
    hdf5_text,
    locate_frames,
    native_file,
    projection_layout,
)
from tomojax.errors import InvalidParameter

from ._acquisition import RawAcquisition
from ._datasets import ProjectionDataset

if TYPE_CHECKING:
    from tomojax._data import LocatedFrames

LENGTH_IN_MM = {
    "m": 1000.0,
    "meter": 1000.0,
    "mm": 1.0,
    "millimeter": 1.0,
    "cm": 10.0,
    "um": 0.001,
    "µm": 0.001,
    "μm": 0.001,
    "micron": 0.001,
    "microns": 0.001,
    "micrometer": 0.001,
    "micrometers": 0.001,
    "nm": 1e-6,
    "nanometer": 1e-6,
}


def _length(file: h5py.File, path: str) -> float | None:
    data = child_dataset(file, path)
    if data is None:
        return None
    unit = hdf5_text(data.attrs.get("units", data.attrs.get("unit", ""))).strip().lower()
    # Without a recorded length unit, a physical pitch is not established.
    if unit not in LENGTH_IN_MM:
        return None
    value = float(np.asarray(data[()]).item()) * LENGTH_IN_MM[unit]
    return value if np.isfinite(value) else None


def _entries(file: h5py.File) -> list[str]:
    """Acquisition containers under local or externally linked NXtomo entries."""
    definitions: list[str] = []
    containers: list[str] = []
    seen: set[tuple[object, bool]] = set()

    def visit(name: str, entry: h5py.Group, *, inherited: bool) -> None:
        definition = child_dataset(entry, "definition")
        label: object = (
            definition[()] if definition is not None else entry.attrs.get("definition", "")
        )
        declared = hdf5_text(label) == "NXtomo"
        scope = inherited or declared
        identity = (entry.id, scope)
        if identity in seen:
            return
        seen.add(identity)
        if declared:
            definitions.append(name)
        if scope and "instrument/detector" in entry:
            containers.append(name)
        # HDF5's visit methods do not descend external groups. Resolve them
        # explicitly; object identity prevents soft/external link cycles.
        for child_name, child in entry.items():
            if isinstance(child, h5py.Group):
                visit(name + "/" + child_name, child, inherited=scope)

    visit("", file, inherited=False)
    return containers or definitions


def _contains(file: h5py.File, entry: str, data_path: str) -> bool:
    """Compare ancestor objects, not path spellings that may be link aliases."""
    root = file[entry]
    parent = ("/" + data_path.strip("/")).rsplit("/", 1)[0]
    while parent:
        if file.get(parent) == root:
            return True
        parent = parent.rsplit("/", 1)[0]
    return False


type _Layout = tuple[str, str, str, str, str]


def _layout(file: h5py.File, data_path: str | None) -> _Layout | None:
    """Return the format, owning entry and selected stack/key/angle paths."""
    if "exchange/data" in file:
        where = data_path or "/exchange/data"
        return "data_exchange", "/exchange", where, "", ""
    entries = _entries(file)
    if not entries:
        return None
    if data_path is not None and len(entries) > 1:
        entries = [entry for entry in entries if _contains(file, entry, data_path)]
    if len(entries) != 1:
        raise InvalidParameter(
            "data_path", "Several NXtomo entries: pass data_path=... for the detector stack"
        )
    entry = entries[0]
    geometry = file.get(entry + "/geometry")
    if isinstance(geometry, h5py.Group) and "type" in geometry.attrs:
        # The saved projection reader owns this layout. A calibration donor only
        # needs its detector frames, which follow the ordinary stack discovery.
        return "stored_geometry", entry, data_path or "", "", ""
    where = data_path or next(
        (
            entry + suffix
            for suffix in ("/instrument/detector/data", "/data/data")
            if entry + suffix in file
        ),
        entry + "/instrument/detector/data",
    )
    key = entry + "/instrument/detector/image_key"
    angles = next(
        (
            entry + "/" + p
            for p in (
                "sample/rotation_angle",
                "sample/transformations/rotation_angle",
                "data/rotation_angle",
            )
            if entry + "/" + p in file
        ),
        "",
    )
    return "nxtomo", entry, where, key if key in file else "", angles


def _locate(
    path: Path,
    layout: _Layout | None,
    image_key_path: str | None = None,
    angles_path: str | None = None,
) -> LocatedFrames:
    where, key, angles = layout[2:] if layout else (None, None, None)
    return locate_frames(
        str(path),
        data_path=where or None,
        image_key_path=image_key_path or key or None,
        angles_path=angles_path or angles or None,
    )


def _calibration(located: LocatedFrames, label: int) -> Hdf5Frames | None:
    key = located.image_key
    if key is not None and np.any(key == label):
        return located.stack.frames_at(key == label)
    return located.flats if label == 1 else located.darks


def hdf5_calibration(path: Path, image_key: int | None) -> Hdf5Frames:
    """Select a donor scan's marked or separate fields, or read a dedicated detector stack."""
    if image_key is None:
        return locate_frames(str(path)).stack
    if image_key not in (1, 2):
        raise ValueError("calibration image_key must be 1 (flat) or 2 (dark)")
    field, dataset = ("flat", "data_white") if image_key == 1 else ("dark", "data_dark")
    with h5py.File(path, "r") as file:
        layout = _layout(file, None)
        if layout is None and ("exchange/data_white" in file or "exchange/data_dark" in file):
            if f"exchange/{dataset}" not in file:
                raise ValueError(f"{path} has no {field} frames (missing /exchange/{dataset})")
            return Hdf5Frames.open(str(path), f"/exchange/{dataset}")
        is_scan = layout is not None or native_file(file)
    located = _locate(path, layout)
    if (frames := _calibration(located, image_key)) is not None:
        return frames
    if (
        is_scan
        or located.image_key is not None
        or located.angles_path is not None
        or located.raw
        or located.stack.dataset.endswith("/projections")
    ):
        raise ValueError(f"{path} has no {field} frames (image_key {image_key} or {dataset})")
    return located.stack


def _metadata(file: h5py.File, layout: str, entry: str, where: str) -> dict[str, object]:
    acquisition: dict[str, object] = {"layout": layout, "data_path": where, "length_unit": "mm"}
    if layout == "data_exchange":
        prefix = "/measurement/instrument/detector/"
        names = ("actual_pixel_size_x", "actual_pixel_size_y")
        for field, path in (
            ("beamline", "/measurement/instrument/source/beamline"),
            ("source", "/measurement/instrument/source/name"),
        ):
            item = child_dataset(file, path)
            if item is not None:
                acquisition[field] = hdf5_text(item[()])
    else:
        prefix = entry + "/instrument/detector/"
        names = ("x_pixel_size", "y_pixel_size")
    acquisition["detector_pixel_size"] = [_length(file, prefix + name) for name in names]
    acquisition["pixel_size_paths"] = [prefix + name for name in names if prefix + name in file]
    return acquisition


def _gda_angles(
    path: Path, file: h5py.File, located: LocatedFrames
) -> tuple[LocatedFrames, dict[str, object]]:
    """An NXtomo entry without angles, completed from the same file's GDA rotation command.

    GDA writes some files twice over: its own layout, and an NXtomo entry for the same
    frames that may lack the angles. Only when the file's GDA layout is recognized, both
    describe the same frames dataset (the resolved target, not the shape) and the GDA
    command has one angle per frame of the key do its angles complete the entry.
    Otherwise the entry stays as it is.
    """
    try:
        gda = locate_frames(str(path))
    except (KeyError, ValueError):
        return located, {}
    recorded = gda.acquisition or {}
    if (
        recorded.get("layout") != "diamond_gda"
        or gda.angles is None
        or located.image_key is None
        or len(gda.angles) != len(located.image_key)
        or file[gda.stack.dataset].id != file[located.stack.dataset].id
    ):
        return located, {}
    completed: dict[str, object] = {}
    for key in ("angle_units_recorded", "angle_units"):
        if key in recorded:
            completed[key] = recorded[key]
    return replace(located, angles=gda.angles, angles_path=gda.angles_path), completed


def read_hdf5_acquisition(
    path: Path,
    *,
    data_path: str | None = None,
    image_key_path: str | None = None,
    angles_path: str | None = None,
) -> RawAcquisition | None:
    """Recognize NXtomo/Data Exchange by their contents, never the file suffix."""
    if not path.is_file() or not h5py.is_hdf5(path):
        return None
    with h5py.File(path, "r") as file:
        if native_file(file):
            return None
        layout = _layout(file, data_path)
        if layout is None or layout[0] == "stored_geometry":
            return None
        name, entry, where, _, angles = layout
        located = _locate(path, layout, image_key_path, angles_path)
        # Recognition describes the layout, not completeness of its calibration.
        # Missing flats/darks still allow explicit caller replacements, even when
        # the acquisition has been renamed to a non-HDF5 suffix.
        if name == "nxtomo" and located.image_key is None:
            # NXtomo may interleave flats/darks with projections; unlike Data
            # Exchange's data array, its stack is not implicitly sample-only.
            raise InvalidParameter(
                "image_key_path",
                "NXtomo has no frame labels: pass image_key_path=... "
                "to identify its sample/flat/dark frames",
            )
        acquisition = _metadata(file, name, entry, where)
        if projection_layout(file, entry, where) is None:
            acquisition["geometry_status"] = "not_recorded"
            acquisition["geometry_note"] = "Source does not record the rotation axis."
        # How discovery completed the record: unit sources, per-frame record counts.
        acquisition.update(
            {key: value for key, value in (located.acquisition or {}).items() if key != "layout"}
        )
        if name == "nxtomo" and not angles and angles_path is None:
            acquisition["nxtomo_angles"] = "not_recorded"
            if located.angles is None:
                located, completed = _gda_angles(path, file, located)
                acquisition.update(completed)
        acquisition["angles_path"] = located.angles_path
        acquisition["image_key_path"] = located.image_key_path
        if located.image_key is not None:
            labels, counts = np.unique(located.image_key, return_counts=True)
            acquisition["image_key_counts"] = {
                str(label): int(count) for label, count in zip(labels, counts, strict=True)
            }
        sample_path = (
            "/measurement/sample/name" if name == "data_exchange" else entry + "/sample/name"
        )
        sample_label = child_dataset(file, sample_path)
        sample_name = hdf5_text(sample_label[()]) if sample_label is not None else None
    stack = located.stack
    key_values = located.image_key
    key_values = np.zeros(len(stack), np.int32) if key_values is None else key_values
    sample = key_values == 0
    if not sample.any():
        raise ValueError(f"{path} holds no sample frames (image_key 0)")
    counts = stack.frames_at(sample)
    record = ProjectionDataset(
        np.broadcast_to(np.float32(0), counts.shape),
        np.empty(0, np.float32) if located.angles is None else located.angles[sample],
        detector=None,
        geometry_metadata={
            "acquisition": acquisition,
            "detector_center_status": "not_recorded",
            **({"return_images_excluded": located.return_images} if located.return_images else {}),
        },
        sample_name=sample_name,
        source_path=str(path),
        source_format=name,
    )
    return RawAcquisition(
        record,
        counts,
        flats=_calibration(located, 1),
        darks=_calibration(located, 2),
        flat_positions=np.cumsum(sample)[key_values == 1] if np.any(key_values == 1) else None,
    )
