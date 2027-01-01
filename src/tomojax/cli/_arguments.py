"""Translate admitted references and typed wire fields to public Python parameters."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict, overload

import h5py
import jax
import msgspec
import numpy as np

import tomojax as tj
from tomojax._loading.loader import projection_frames
from tomojax._scan.model import frame_output_grid
from tomojax.cli import execution as ex, operations as op
from tomojax.cli._parameter_types import option_types
from tomojax.core.devices import as_devices
from tomojax.core.files import validate_virtual_pixels
from tomojax.errors import HardwareUnavailable, InvalidParameter, within
from tomojax.wire.arrays import Hdf5, Member, Npy, Record

if TYPE_CHECKING:
    from collections.abc import Mapping

    from tomojax._loading.frame_sources import InputOptions
    from tomojax._parameters import GeometryName, Phantom
    from tomojax._typed_arrays import Device
    from tomojax._workflow.evaluation import AlignmentOptions, ReconstructionOptions
    from tomojax.datasets import SimulationArtifacts

    class _OpenOptions(TypedDict, total=False):
        flats: np.ndarray | float | str | None
        darks: np.ndarray | float | str | None
        detector: tj.Detector | None
        pixel_size: float | tuple[float, float] | None
        grid: tj.Grid | None
        geometry: tj.DeclaredGeometry | None
        exposure_times: np.ndarray | float | None
        flat_exposure_times: np.ndarray | float | None
        data_path: str | None
        image_key_path: str | None
        angles_path: str | None
        apply_poses: bool


class _ProjectOptions(TypedDict):
    grid: tj.Grid | None
    devices: tuple[Device, ...] | None


class _SimulationOptions(TypedDict):
    phantom: Phantom
    size: int
    n_views: int | None
    geometry: GeometryName
    rotation: float | None
    tilt: float | None
    source_to_axis: float | None
    source_to_detector: float | None
    poisson_scale: float
    translation_sigma: float
    artifacts: SimulationArtifacts | None
    grid: tj.Grid | None
    detector: tj.Detector | None
    seed: int


@cache
def _constructors() -> dict[str, type]:
    return {cls.__name__: cls for cls in option_types()}


@overload
def arguments(
    record: op.AlignSettings,
    context: ex.ExecutionContext,
    *,
    omit: tuple[str, ...] = (),
    layout_only: bool = False,
) -> AlignmentOptions: ...


@overload
def arguments(
    record: op.ReconstructSettings,
    context: ex.ExecutionContext,
    *,
    omit: tuple[str, ...] = (),
    layout_only: bool = False,
) -> ReconstructionOptions: ...


@overload
def arguments(
    record: op.Simulate,
    context: ex.ExecutionContext,
    *,
    omit: tuple[str, ...] = (),
    layout_only: bool = False,
) -> _SimulationOptions: ...


@overload
def arguments(
    record: op.Project | op.Backproject,
    context: ex.ExecutionContext,
    *,
    omit: tuple[str, ...] = (),
    layout_only: bool = False,
) -> _ProjectOptions: ...


@overload
def arguments(
    record: op.AlignSettings | op.ReconstructSettings,
    context: ex.ExecutionContext,
    *,
    omit: tuple[str, ...] = (),
    layout_only: bool = False,
) -> AlignmentOptions | ReconstructionOptions: ...


@overload
def arguments(
    record: op.Open,
    context: ex.ExecutionContext,
    *,
    omit: tuple[str, ...] = (),
    layout_only: bool = False,
) -> _OpenOptions: ...


@overload
def arguments(
    record: Record,
    context: ex.ExecutionContext,
    *,
    omit: tuple[str, ...] = (),
    layout_only: bool = False,
) -> Mapping[str, object]: ...


def arguments(
    record: Record,
    context: ex.ExecutionContext,
    *,
    omit: tuple[str, ...] = (),
    layout_only: bool = False,
) -> Mapping[str, object]:
    """Construct option objects at their enclosing field and resolve bulk inputs."""
    return {
        field.name: _decode_argument(
            field.name,
            getattr(record, field.name),
            context,
            layout_only=layout_only,
        )
        for field in msgspec.structs.fields(record)
        if field.name not in omit and getattr(record, field.name) is not msgspec.UNSET
    }


def open_arguments(
    operation: op.Open,
    context: ex.ExecutionContext,
    *,
    purpose: Literal["load", "validate", "plan"],
) -> InputOptions:
    """Resolve the same acquisition declaration for loading, validation and planning."""
    options = arguments(
        operation,
        context,
        omit=("path", "kind", "fit_directory", "angles"),
        layout_only=purpose != "load",
    )
    # An alignment plan uses the measured orbit. Open validation checks only the table shape.
    angles = _decode_argument(
        "angles", operation.angles, context, layout_only=purpose == "validate"
    )
    angles = input_array("angles", angles)
    result: InputOptions = {
        "angles": angles,
        "declared": options["geometry"],
        "grid": options["grid"],
        "detector": options["detector"],
        "pixel_size": options["pixel_size"],
        "flats": options["flats"],
        "darks": options["darks"],
        "exposure_times": options["exposure_times"],
        "flat_exposure_times": options["flat_exposure_times"],
        "data_path": options["data_path"],
        "image_key_path": options["image_key_path"],
        "angles_path": options["angles_path"],
    }
    if "apply_poses" in options:
        result["apply_poses"] = options["apply_poses"]
    return result


def input_array(name: str, value: object) -> np.ndarray | None:
    """Materialize a small coordinate table, never an entire image stack."""
    if value is None:
        return None
    if not isinstance(value, np.ndarray | jax.Array):
        raise InvalidParameter(name, f"expected an array of {name}")
    if value.ndim > 2:
        raise InvalidParameter(name, f"expected a coordinate table, got shape {value.shape}")
    return np.asarray(value)


def _decode_argument(
    name: str, value: object, context: ex.ExecutionContext, *, layout_only: bool
) -> object:
    if value is None:
        return None
    if isinstance(value, Member | Npy | Hdf5 | op.PathInput):
        return read_reference(name, value, context, shape_only=layout_only)
    if isinstance(value, Record):
        with within(name):
            return _constructors()[type(value).__name__](
                **arguments(value, context, layout_only=layout_only)
            )
    if name == "devices":
        if not isinstance(value, tuple):
            raise InvalidParameter(name, "expected a tuple of device IDs")
        return _resolve_devices(value)
    if isinstance(value, tuple):
        return tuple(
            _decode_argument(f"{name}[{i}]", item, context, layout_only=layout_only)
            for i, item in enumerate(value)
        )
    return value


def slice_extent(value: object, depth: int) -> slice | None:
    """Translate a wire extent before running the shared library bounds check."""
    from tomojax.wire.results import Every, Middle, SliceRange

    match value:
        case Middle(count=n):
            first = (depth - n) // 2
            return slice(first, first + n)
        case Every(stride=step):
            return slice(0, depth, step)
        case SliceRange(start=start, stop=stop):
            return slice(start, stop)
        case _:
            return None


def _resolve_devices(ids: tuple[str, ...]) -> tuple[Device, ...] | None:
    inventory = {f"{d.platform}:{d.id}": d for d in jax.devices()}
    for device in ids:
        platform, _, index = device.partition(":")
        if not index.isdecimal() or platform not in {"cpu", "gpu", "tpu"}:
            raise InvalidParameter("devices", "expected platform:index device IDs")
    if any(device not in inventory for device in ids):
        raise HardwareUnavailable(
            "devices", f"expected distinct device ids from {tuple(inventory)}"
        )
    return as_devices(tuple(inventory[device] for device in ids))


def handle_member(
    name: str, value: Member, context: ex.ExecutionContext, *, shape_only: bool
) -> object:
    """Resolve a handle member in the domain expected by the operation field."""
    member = context.leases[value].value
    if name == "geometry" and isinstance(member, tj.Frames | tj.Scan):
        return member.geometry
    if name == "region" and isinstance(member, tj.RegionEstimate):
        return member
    if name not in ("region", "geometry") and isinstance(member, ex.RegisteredArray):
        if name in ("angles", "poses") and not isinstance(member.data, np.ndarray | jax.Array):
            raise InvalidParameter(name, f"expected an array of {name}")
        return array_layout(member.data) if shape_only else member.data
    raise InvalidParameter(name, f"{value.handle}.{value.member} has the wrong kind for {name}")


def read_reference(
    name: str,
    value: Member | Hdf5 | Npy | op.PathInput,
    context: ex.ExecutionContext,
    *,
    shape_only: bool,
) -> object:
    """Resolve stored pixels, a scan geometry, or a region estimate at execution."""
    if isinstance(value, Member):
        return handle_member(name, value, context, shape_only=shape_only)
    if isinstance(value, Npy):
        if value.artifact is not None:
            pinned = context.leases[value].value
            if not isinstance(pinned, Npy):
                raise InvalidParameter(name, "expected an admitted NumPy file")
            value = pinned
        data = np.load(value.path, mmap_mode="r", allow_pickle=False)
        return array_layout(data) if shape_only else data
    if isinstance(value, Hdf5):
        with h5py.File(value.path, "r") as file:
            data = explicit_dataset(file, value, name)
            return hdf5_values(data, name, shape_only=shape_only)
    raise InvalidParameter(name, op.ACQUISITION_ARRAY_ERROR)


def explicit_dataset(file: h5py.File, ref: Hdf5, field: str) -> h5py.Dataset:
    """Resolve a dataset and verify its virtual mappings before exposing its pixels."""
    data = file.get(ref.dataset)
    if not isinstance(data, h5py.Dataset):
        raise InvalidParameter(field, f"no dataset {ref.dataset} in {ref.path}")
    validate_virtual_pixels(data)
    return data


def array_layout(data: ex.Readable) -> np.ndarray:
    """Represent dimensions and dtype without accessing samples, including positive exposures."""
    return np.broadcast_to(np.ones((), data.dtype), data.shape)


def scan_layout(frames: tj.Frames, *, raw: bool) -> tj.Scan:
    """Represent the acquisition geometry without materializing line integrals."""
    return tj.Scan(
        np.broadcast_to(
            np.zeros((), np.float32 if raw else frames.counts.dtype), frames.counts.shape
        ),
        frame_output_grid(frames.geometry, frames.source) if raw else frames.geometry,
        name=frames.name,
        corrections=frames.corrections,
        source=frames.source,
        view_positions=frames.view_positions,
    )


def scan_source(
    ref: op.Source,
    context: ex.ExecutionContext,
    *,
    field: str = "source",
    layout_only: bool = False,
) -> tj.Scan:
    """Resolve an input that must be a scan."""
    match source(ref, context, kinds=(tj.Scan,), field=field, layout_only=layout_only):
        case tj.Scan() as scan:
            return scan
        case other:
            raise TypeError(f"expected a scan, got {type(other).__name__}")


def source[T](
    ref: op.Source,
    context: ex.ExecutionContext,
    *,
    kinds: tuple[type[T], ...],
    field: str = "source",
    raw: bool | None = False,
    layout_only: bool = False,
) -> T:
    """Resolve a pinned input or file. With raw=None keep the file's native domain."""
    if isinstance(ref, op.PathInput):
        if layout_only:
            frames, is_raw = projection_frames(Path(ref.path), require_raw=raw is True)
            item = frames if raw or (raw is None and is_raw) else scan_layout(frames, raw=is_raw)
        elif raw is None:
            from tomojax._loading.loader import load_native

            item = load_native(ref.path)
        else:
            item = tj.load_frames(ref.path) if raw else tj.load(ref.path)
    else:
        item = context.leases[ref].value
    if not isinstance(item, kinds):
        if isinstance(item, tj.Frames) and tj.Scan in kinds:
            raise InvalidParameter(
                field,
                "This needs a corrected scan, and its input holds raw detector frames. Correct "
                "the frames first, or open the file as a scan to apply its flat and dark fields.",
            )
        wanted = " or ".join(k.__name__ for k in kinds)
        raise InvalidParameter(
            field, f"This needs a {wanted}, and its input is a {type(item).__name__}."
        )
    return item


_SUPPORT_BYTES = 32 << 20


def hdf5_values(data: h5py.Dataset, name: str, *, shape_only: bool) -> np.ndarray:
    """Keep volume-sized support masks in seekable host storage."""
    if shape_only:
        return array_layout(data)
    if name == "support" and data.nbytes > _SUPPORT_BYTES:
        from tempfile import gettempdir

        from tomojax import progress
        from tomojax.core.host_volume import host_volume, release

        mask = host_volume(data.shape, Path(gettempdir()), dtype=data.dtype)
        plane = mask[0:1].nbytes
        batch = max(1, _SUPPORT_BYTES // plane)
        for start in range(0, len(mask), batch):
            progress.check_canceled()
            stop = min(len(mask), start + batch)
            selection = slice(start, stop)
            data.read_direct(mask, selection, selection)
            release(mask, start * plane, stop * plane)
        return mask
    return np.asarray(data[...])
