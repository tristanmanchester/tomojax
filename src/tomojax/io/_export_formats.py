"""Interchange format table and the TIFF and flat binary writers."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from functools import partial
import json
import math
import os
from pathlib import Path
import tempfile
from typing import IO, Literal, TypedDict
import xml.etree.ElementTree as ET

import msgspec
import numpy as np
import tifffile

from tomojax._typed_arrays import object_mapping
from tomojax.core.host_volume import read_at, write_at
from tomojax.core.input_files import publishing
from tomojax.errors import InvalidParameter
from tomojax.io._export_data import Blocks, Selection
from tomojax.io._export_nexus import nexus_record, nexus_settings, write_nexus
from tomojax.io._export_zarr import write_zarr, zarr_record, zarr_settings
from tomojax.wire.arrays import Uniform

type Document = dict[str, object]
type Writer = Callable[[Path, Blocks, Document], None]
_COMMON = ("dtype", "range", "crop", "binning", "axis")
_CM = {"m": 0.01, "cm": 1.0, "mm": 10.0, "um": 10000.0, "µm": 10000.0, "nm": 1.0e7}


def binary(stream: IO[bytes], blocks: Blocks) -> None:
    """Place each slab at its final byte offsets, including transposed slabs."""
    offset = stream.tell()
    shape = blocks.selection.shape
    dtype = np.dtype(blocks.values.dtype)
    for region, block in blocks:
        file = Path(stream.name) if blocks.journal else None
        with publishing(file) if file is not None else nullcontext():
            if region[0].start is not None:
                write_at(
                    stream.fileno(),
                    np.ascontiguousarray(block),
                    offset + region[0].start * math.prod(shape[1:]) * dtype.itemsize,
                )
            else:
                # Moving a spatial axis first puts the source slab on output axis 1.
                for plane, rows in enumerate(block):
                    index = (plane * shape[1] + region[1].start) * shape[2]
                    write_at(
                        stream.fileno(), np.ascontiguousarray(rows), offset + index * dtype.itemsize
                    )
        if blocks.journal is not None and file is not None:
            blocks.journal.dirty.add(file)


def pages(path: Path, blocks: Blocks) -> Iterator[np.ndarray]:
    if blocks.selection.order[0] == 0:
        for _, data in blocks:
            yield from data
        return
    journal = blocks.journal
    scratch_path = path.parent.parent / "transpose.raw"
    with ExitStack() as opened:
        if journal:
            with publishing(scratch_path):
                mode = "r+b" if scratch_path.exists() else "w+b"
                scratch = opened.enter_context(scratch_path.open(mode, buffering=0))
        else:
            scratch = opened.enter_context(tempfile.TemporaryFile(dir=path.parent))
        binary(scratch, blocks)
        shape = blocks.selection.shape
        plane = np.empty(shape[1:], np.dtype(blocks.values.dtype).newbyteorder("<"))
        for index in range(journal.state.pages if journal else 0, shape[0]):
            read_at(scratch.fileno(), plane, index * plane.nbytes)
            yield plane


def uniform_axes(blocks: Blocks) -> tuple[tuple[float, ...], tuple[float, ...]]:
    coords = [axis.coordinates for axis in blocks.selection.axes]
    return (
        tuple(c.origin if isinstance(c, Uniform) else 0.0 for c in coords),
        tuple(c.spacing if isinstance(c, Uniform) else 1.0 for c in coords),
    )


def slice_path(path: Path, i: int) -> Path:
    return path / f"{path.name}_{i:05d}.tif"


def _slice_directory(
    path: Path,
    blocks: Blocks,
    stack: Iterator[np.ndarray],
    record: Document,
    compression: str | None,
    resolution: tuple[float, float],
    *,
    physical: bool,
) -> None:
    journal = blocks.journal
    with publishing(path) if journal else nullcontext():
        path.mkdir(exist_ok=journal is not None)
    transposed = blocks.selection.order[0] != 0
    first = journal.state.pages if journal and transposed else blocks.first
    for i, plane in enumerate(stack, first):
        page = slice_path(path, i)
        with publishing(page) if journal else nullcontext():
            tifffile.imwrite(
                page,
                plane,
                photometric="minisblack",
                metadata=None,
                compression=compression,
                resolution=resolution,
                resolutionunit="CENTIMETER" if physical else "NONE",
                maxworkers=1,
            )
        if journal:
            journal.dirty.add(page)
            if transposed:
                journal.page(i + 1)
    record_path = path / f"{path.name}.json"
    with publishing(record_path) if journal else nullcontext():
        _ = record_path.write_text(
            json.dumps(blocks.finish_record(record), allow_nan=False), encoding="utf-8"
        )


def tiff(
    path: Path, blocks: Blocks, record: Document, *, dialect: Literal["imagej", "ome", "slices"]
) -> None:
    shape = blocks.selection.shape
    axes = blocks.selection.axes
    origin, spacing = uniform_axes(blocks)
    unit = axes[-1].unit
    physical = (
        unit in _CM
        and unit == axes[-2].unit
        and all(isinstance(a.coordinates, Uniform) for a in axes[-2:])
    )
    plan = record["export"]
    assert isinstance(plan, dict)
    compression = "lzw" if plan["compress"] else None
    resolution = (_CM[unit] / spacing[2], _CM[unit] / spacing[1]) if physical else (1.0, 1.0)
    stack = pages(path, blocks)
    if dialect == "slices":
        _slice_directory(path, blocks, stack, record, compression, resolution, physical=physical)
        return
    text = json.dumps(record, ensure_ascii=True, allow_nan=False)
    metadata: dict[str, object] = {"axes": "ZYX"}
    if dialect == "imagej":
        metadata.update(Info=text, unit="um" if physical else "pixel")
        if physical:
            # Bio-Formats interprets ImageJ spacings in micrometers even for unit=mm.
            um = 10000 / _CM[unit]
            resolution = (1 / (spacing[2] * um), 1 / (spacing[1] * um))
            if axes[0].unit == unit:
                metadata["spacing"] = spacing[0] * um
            if blocks.selection.order == (0, 1, 2):
                for key, start, step in zip("zyx", origin, spacing, strict=True):
                    metadata[key + "origin"] = -start / step
        if blocks.values.range is not None:
            metadata.update(
                cf=0, c0=blocks.values.offset, c1=blocks.values.scale, vunit=blocks.values.unit
            )
    else:
        metadata["Description"] = text
        if physical:
            for name, axis, pitch in zip("ZYX", axes, spacing, strict=True):
                if axis.unit == unit:
                    metadata["PhysicalSize" + name] = pitch
                    metadata["PhysicalSize" + name + "Unit"] = "µm" if unit == "um" else unit
    tifffile.imwrite(
        path,
        stack,
        shape=shape,
        dtype=blocks.values.dtype,
        kind=dialect,
        bigtiff=plan["bigtiff"],
        byteorder="<",
        photometric="minisblack",
        metadata=metadata,
        compression=compression,
        resolution=resolution,
        maxworkers=1,
        resolutionunit="CENTIMETER" if physical and dialect == "ome" else "NONE",
    )
    if blocks.made is not None:
        _finish_tiff(path, blocks.finish_record(record), dialect)


def sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".json")


def raw(path: Path, blocks: Blocks, record: Document, *, dialect: str) -> None:
    selection = blocks.selection
    origin, spacing = uniform_axes(blocks)
    dims = selection.shape[::-1]
    dtype = blocks.values.dtype
    payload = path.with_suffix(".raw") if dialect == "metaimage" else path
    with publishing(payload) if blocks.journal else nullcontext():
        stream = payload.open("r+b" if blocks.journal and payload.exists() else "wb", buffering=0)
    with stream:
        if dialect == "amira":
            unit = selection.axes[0].unit
            known = unit in _CM
            box = []
            for n, c, s in zip(dims, reversed(origin), reversed(spacing), strict=True):
                box.extend((c, c + (n - 1) * s) if known else (0, n - 1))
            label = {"uint8": "byte", "uint16": "ushort", "float32": "float"}[dtype]
            units = f'    Units {{ Coordinates "{unit.replace("µ", "u")}" }}\n' if known else ""
            header = (
                "# AmiraMesh BINARY-LITTLE-ENDIAN 2.1\n\n"
                f"define Lattice {' '.join(map(str, dims))}\n\nParameters {{\n"
                f"    BoundingBox {' '.join(map(str, box))},\n"
                f'    CoordType "uniform"\n{units}}}\n\nLattice {{ {label} Data }} @1\n\n'
                "# Data section follows\n@1\n"
            )
            stream.write(header.encode("ascii"))
        binary(stream, blocks)
    if dialect == "metaimage":
        # MetaIO serializes one world direction per file axis (columns of ITK's matrix).
        directions = np.eye(3, dtype=int)[[2 - i for i in reversed(selection.order)]]
        world = np.asarray(origin)[np.argsort(selection.order)][::-1]
        label = {"uint8": "MET_UCHAR", "uint16": "MET_USHORT", "float32": "MET_FLOAT"}[dtype]
        with publishing(path) if blocks.journal else nullcontext():
            path.write_text(
                "ObjectType = Image\nNDims = 3\nBinaryData = True\nBinaryDataByteOrderMSB = False\n"
                f"TransformMatrix = {' '.join(map(str, directions.ravel()))}\n"
                f"Offset = {' '.join(map(str, world))}\n"
                f"ElementSpacing = {' '.join(map(str, reversed(spacing)))}\n"
                f"DimSize = {' '.join(map(str, dims))}\nElementType = {label}\n"
                f"ElementDataFile = {payload.name}\n",
                encoding="utf-8",
            )
    record_path = sidecar(path)
    with publishing(record_path) if blocks.journal else nullcontext():
        _ = record_path.write_text(
            json.dumps(blocks.finish_record(record), allow_nan=False), encoding="utf-8"
        )


def tiff_record(path: Path) -> Document | None:
    with tifffile.TiffFile(path) as f:
        ij = f.imagej_metadata or {}
        text = ij.get("Info")
        if not text and f.ome_metadata:
            text = ET.fromstring(f.ome_metadata).findtext("{*}Image/{*}Description")
    if not isinstance(text, str) or not text.lstrip().startswith("{"):
        return None
    return _export_record(text)


def _export_record(text: str) -> Document | None:
    record = object_mapping(msgspec.json.decode(text, type=object))
    return record if record.get("kind") == "export" else None


def _finish_tiff(path: Path, record: Document, dialect: str) -> None:
    """Replace the metadata tags after the last plane without rewriting image strips."""
    text = json.dumps(record, ensure_ascii=True, allow_nan=False)
    with tifffile.TiffFile(path, mode="r+") as file:
        page = file.pages[0]
        assert isinstance(page, tifffile.TiffPage)
        tags = page.tags
        if dialect == "imagej":
            for code, _, _, data, _ in tifffile.imagej_metadata_tag({"Info": text}, file.byteorder):
                _ = tags[code].overwrite(data)
        else:
            xml = file.ome_metadata
            assert xml is not None
            root = ET.fromstring(xml)
            description = root.find("{*}Image/{*}Description")
            assert description is not None
            description.text = text
            _ = tags["ImageDescription"].overwrite(ET.tostring(root, encoding="utf-8"))


class FormatDescription(TypedDict):
    name: str
    suffixes: list[str]
    layout: str
    options: list[str]
    carries: str
    spatial_only: bool
    resumable: bool


@dataclass(frozen=True)
class Format:
    name: str
    suffixes: tuple[str, ...]
    layout: Literal["file", "directory", "group"]
    options: tuple[str, ...]
    carries: str
    writer: Writer
    record_reader: Callable[[Path], Document | None] | None = None
    payload_suffix: str | None = None
    spatial_only: bool = False
    ordered_pages: bool = False
    settings: Callable[[Selection, str | None], Document] | None = None
    compressed_by_default: bool = False
    resumable: bool = False

    def paths(self, path: Path) -> tuple[Path, ...]:
        if self.layout != "group":
            return (path,)
        payload = (path.with_suffix(self.payload_suffix),) if self.payload_suffix else ()
        return (*payload, path, sidecar(path))

    def file_summary(self, path: Path, planes: int) -> Document:
        paths = self.paths(path)
        slices = self.layout == "directory" and self.ordered_pages
        return {
            "count": planes + 1 if slices else len(paths),
            "first": str(slice_path(path, 0) if slices else paths[0]),
            "last": str(slice_path(path, planes - 1) if slices else paths[-1]),
            "record": str(self.record_path(path)),
        }

    def record_path(self, path: Path) -> Path:
        if self.record_reader:
            return path
        return path / f"{path.name}.json" if self.layout == "directory" else sidecar(path)

    def read_record(self, path: Path, *, original: Path | None = None) -> Document | None:
        if self.record_reader:
            return self.record_reader(path)
        marker = path / (self.record_path(original).name) if original else self.record_path(path)
        if not marker.is_file():
            return None
        return _export_record(marker.read_text(encoding="utf-8"))

    def describe(self) -> FormatDescription:
        return {
            "name": self.name,
            "suffixes": list(self.suffixes),
            "layout": self.layout,
            "options": list(self.options),
            "carries": self.carries,
            "spatial_only": self.spatial_only,
            "resumable": self.resumable,
        }


FORMATS = (
    Format(
        "ImageJ TIFF",
        (".tif", ".tiff"),
        "file",
        (*_COMMON, "compress"),
        "ImageJ reads voxel size, origin and calibrated intensities in classic TIFF. "
        "Bio-Formats reads voxel size in both classic TIFF and BigTIFF.",
        partial(tiff, dialect="imagej"),
        tiff_record,
        ordered_pages=True,
    ),
    Format(
        "OME-TIFF",
        (".ome.tif", ".ome.tiff"),
        "file",
        (*_COMMON, "compress"),
        "Bio-Formats reads all three voxel dimensions. "
        "ImageJ and ITK read the in-plane pixel size.",
        partial(tiff, dialect="ome"),
        tiff_record,
        ordered_pages=True,
    ),
    Format(
        "TIFF slices",
        (),
        "directory",
        (*_COMMON, "compress"),
        "ImageJ, Bio-Formats and ITK read the in-plane pixel size.",
        partial(tiff, dialect="slices"),
        resumable=True,
        ordered_pages=True,
    ),
    Format(
        "Raw",
        (".raw",),
        "group",
        _COMMON,
        "The JSON file beside the pixels gives the axis order, units and intensity scale.",
        partial(raw, dialect="raw"),
        resumable=True,
    ),
    Format(
        "MetaImage",
        (".mhd",),
        "group",
        _COMMON,
        "ITK and VTK read the voxel spacing and origin. The header gives lengths without a unit.",
        partial(raw, dialect="metaimage"),
        resumable=True,
        payload_suffix=".raw",
    ),
    Format(
        "AmiraMesh",
        (".am",),
        "group",
        _COMMON[:-1],
        "Bio-Formats reads voxel size and assumes micrometers when the unit is unknown. "
        "The bounding box gives the position of the volume.",
        partial(raw, dialect="amira"),
        spatial_only=True,
    ),
    Format(
        "NeXus NXdata",
        (".h5", ".hdf5", ".nxs"),
        "file",
        (*_COMMON, "compress"),
        "silx reads the physical coordinates and stored voxel values. "
        "For integer images, use the recorded offset and scale to recover intensities.",
        write_nexus,
        nexus_record,
        settings=nexus_settings,
    ),
    Format(
        "OME-Zarr 0.5",
        (".zarr", ".ome.zarr"),
        "directory",
        (*_COMMON, "compress"),
        "ome-zarr-py reads the axis order, voxel size and origin at each resolution. "
        "The export record gives the intensity scale.",
        write_zarr,
        zarr_record,
        spatial_only=True,
        settings=zarr_settings,
        compressed_by_default=True,
    ),
)


def format_for(path: Path) -> Format:
    matches = [
        (len(suffix), fmt)
        for fmt in FORMATS
        for suffix in fmt.suffixes
        if path.name.lower().endswith(suffix)
    ]
    return (
        max(matches, key=lambda pair: pair[0])[1]
        if matches
        else next(f for f in FORMATS if not f.suffixes)
    )


def destination(
    path: str | os.PathLike[str], selection: Selection
) -> tuple[Path, Format, Document]:
    """Resolve a container and the format's internal path once before staging."""
    container, separator, dataset = os.fspath(path).partition("::")
    path = Path(container)
    if not path.name or path.name == "..":
        raise InvalidParameter("path", "expected an output file or directory name")
    fmt = format_for(path)
    # A slice directory is named without a file ending, or with a trailing separator.
    if not fmt.suffixes and path.suffix and not container.endswith(("/", os.sep)):
        endings = ", ".join(suffix for f in FORMATS for suffix in f.suffixes)
        raise InvalidParameter(
            "path",
            f"no export format ends in {path.suffix}: use {endings}, "
            f"or {path.name}/ for a directory of TIFF slices",
        )
    if separator and fmt.settings is None:
        raise InvalidParameter("path", "only HDF5 accepts ::/group/signal")
    settings = fmt.settings(selection, dataset if separator else None) if fmt.settings else {}
    return path, fmt, settings


def format_descriptions() -> list[FormatDescription]:
    """Describe the destinations available to clients.

    Returns
    -------
    list of dict
        Suffixes, layout, applicable options and metadata for each format.
    """
    return [fmt.describe() for fmt in FORMATS]
