"""Registered worker reads and exact slab-wise statistics for local arrays."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from functools import partial
from itertools import product
import math
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING

import h5py
import msgspec
import numpy as np

from tomojax.cli import execution as ex, operations as op, products as p
from tomojax.cli._arguments import explicit_dataset
from tomojax.cli._frame_reads import frame_pixels, windowed
from tomojax.cli._handles import owned, stage_array
from tomojax.cli._planes import READ_BYTES, plane_windows, window
from tomojax.core.array_grid import Grid, published, require_same_grid
from tomojax.core.host_volume import host_array, release
from tomojax.errors import InvalidParameter
from tomojax.io.api import registered_members
from tomojax.wire.arrays import Array, Axis, Coordinates, Hdf5, Member, Storage, Uniform

if TYPE_CHECKING:
    import jax

    from tomojax.cli._frame_reads import WindowedFrames
    from tomojax.core.projections import ProjectionSource


@contextmanager
def source_array(
    source: Storage | op.PathInput, context: ex.ExecutionContext, *, field: str = "source"
) -> Generator[tuple[ex.Readable, Array]]:
    """Keep HDF5 open only while its selected datasets are in use."""
    if isinstance(source, Member):
        registered = context.leases[source].value
        if not isinstance(registered, ex.RegisteredArray):
            raise InvalidParameter(field, "choose a registered array member")
        yield registered.data, registered.metadata
        return
    path = Path(source.path)
    if isinstance(source, op.PathInput):
        with saved_volume(path, field) as volume:
            yield volume
        return
    if isinstance(source, Hdf5):
        with h5py.File(path, "r") as file:
            data = explicit_dataset(file, source, field)
            if "tomojax_format" in file.attrs:
                for array in registered_members(file, path).values():
                    if (
                        isinstance(array.storage, Hdf5)
                        and file[array.storage.dataset].id == data.id
                    ):
                        yield data, array
                        return
            yield data, indexed(source, data)
        return
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    lease = context.leases.get(source)
    yield data, (None if lease is None else lease.metadata) or indexed(source, data)


def coordinate_vector(ref: Storage, *, context: ex.ExecutionContext) -> np.ndarray:
    """Read an axis vector without touching its source pixels."""
    with source_array(ref, context) as (values, _):
        return np.asarray(values[:])


def check_input_grid(
    meta: Array,
    grid: Grid,
    context: ex.ExecutionContext,
    *,
    field: str,
    read_grid: Callable[[Storage], np.ndarray] = published,
) -> None:
    """Bare numerical samples take their grid from the operator; registered inputs must agree."""
    if meta.domain == "samples" and all(a.frame == "array" for a in meta.axes):
        return
    require_same_grid(
        grid,
        meta,
        field=field,
        read_left=read_grid,
        read_right=partial(coordinate_vector, context=context),
    )


@contextmanager
def saved_volume(path: Path, field: str) -> Generator[tuple[ex.Readable, Array]]:
    """Open only the volume and its registration in logical voxel order."""
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as file:
            if "tomojax_format" in file.attrs:
                for name, array in registered_members(file, path).items():
                    if name in ("volume", "image", "phantom"):
                        assert isinstance(array.storage, Hdf5)
                        yield file[array.storage.dataset], array
                        return
    raise InvalidParameter(field, op.ACQUISITION_ARRAY_ERROR)


def operator_input(
    ref: Storage | op.PathInput,
    grid: Grid,
    context: ex.ExecutionContext,
    *,
    field: str,
    shape_only: bool,
    read_grid: Callable[[Storage], np.ndarray] = published,
) -> np.ndarray | jax.Array | ProjectionSource:
    """Resolve and check the registration before reading input samples."""
    import jax

    from tomojax.core.projections import ProjectionSource

    if isinstance(ref, op.PathInput) and field != "volume":
        raise InvalidParameter(field, op.ACQUISITION_ARRAY_ERROR)
    with source_array(ref, context, field=field) as (data, meta):
        check_input_grid(meta, grid, context, field=field, read_grid=read_grid)
        if shape_only:
            return np.broadcast_to(np.zeros((), meta.dtype), meta.shape)
        if not isinstance(ref, op.PathInput):
            return (
                data
                if isinstance(data, np.ndarray | jax.Array | ProjectionSource)
                else np.asarray(data)
            )
        # The projector consumes the full array. Stage it in bounded reads,
        # using the library's file-backed allocation for volumes larger than RAM.
        volume = host_array(meta.shape, dtype=meta.dtype)
        ranges = tuple(range(n) for n in meta.shape)
        for tile in ordered_tiles(ranges, READ_BYTES // volume.itemsize):
            context.control.boundary()
            key = tuple(slice(r.start, r.stop) for r in tile)
            volume[key] = pixels(data, tile)
            release(volume)
        return volume


def indexed(storage: Storage, data: np.ndarray | h5py.Dataset) -> Array:
    axes = tuple(Axis(f"axis{i}", "array", "index", Uniform(0, 1)) for i in range(data.ndim))
    return Array(storage, data.shape, data.dtype.str, axes, "unspecified", "samples")


def pixels(data: ex.Readable | WindowedFrames, ranges: tuple[range, ...]) -> np.ndarray:
    import jax

    from tomojax.core.projections import ProjectionSource

    if isinstance(data, ProjectionSource):
        views, rows, cols = ranges
        out = np.empty(tuple(map(len, ranges)), data.dtype)
        column = slice(cols.start, cols.stop, cols.step)
        for start in range(0, len(views), data.batch):
            at = slice(start, start + data.batch)
            group = views[at]
            batch = slice(group.start, group.stop, group.step)
            if rows.step == 1:
                out[at] = data.views(batch, rows.start, rows.stop)[:, :, column]
            else:
                for index, row in enumerate(rows):
                    out[at, index] = data.views(batch, row, row + 1)[:, 0, column]
        return out
    if windowed(data):
        return frame_pixels(data, ranges, READ_BYTES)
    keys = tuple(slice(r.start, r[-1] + 1, r.step) for r in ranges)
    if isinstance(data, np.ndarray | h5py.Dataset | jax.Array | ex.Feature):
        return np.asarray(data[keys])
    return np.asarray(data[keys[0]])[(slice(None), *keys[1:])]


def browse(
    request: op.Read | op.Statistics, context: ex.ExecutionContext
) -> p.Layout | p.ArrayResult | p.DisplayPlanes | p.StatisticsResult:
    with source_array(request.source, context) as (data, meta):
        if np.dtype(meta.dtype).kind not in "biuf":
            raise InvalidParameter("source", f"expected real numeric data, got {meta.dtype}")
        ranges = window(meta.shape, request)
        if isinstance(request, op.Statistics):
            return statistics(request, context, data, meta, ranges)
        if request.metadata_only:
            layout = msgspec.to_builtins(
                owned(meta, partial(coordinate_vector, context=context), context)
            )
            del layout["storage"]
            return p.Layout(layout)
        if request.mode is None:
            return p.ArrayResult(read_window(context, data, meta, ranges))
        if request.mode in ("projection", "sinogram") and meta.domain == "attenuation":
            raise InvalidParameter(
                "source",
                "Source is a volume. Select .projections on its scan or use a detector dataset.",
            )
        planes = []
        windows = list(
            plane_windows(
                [a.name for a in meta.axes],
                meta.shape,
                request.mode,
                request.axis,
                request.index,
                tuple((r.start, r.stop) for r in ranges),
                tuple(r.step for r in ranges),
            )
        )
        tiles = [
            tuple(range(lo, hi, s) for (lo, hi), s in zip(roi, stride, strict=True))
            for _, _, roi, stride, _ in windows
        ]
        for (dim, at, _, _, sampling), tile in zip(windows, tiles, strict=True):
            span = tuple((r.start, r.stop, r.step) for r in tile)
            planes.append(
                p.DisplayPlane(read_window(context, data, meta, tile), dim, at, sampling, span)
            )
        return p.DisplayPlanes(tuple(planes))


def read_window(
    context: ex.ExecutionContext,
    data: ex.Readable | h5py.Dataset | jax.Array | np.ndarray | WindowedFrames,
    meta: Array,
    ranges: tuple[range, ...],
) -> Array:
    shape = tuple(map(len, ranges))
    if math.prod(shape) * np.dtype(meta.dtype).itemsize > READ_BYTES:
        raise InvalidParameter("roi", "read exceeds 16 MiB; use a stride or a smaller ROI")
    axes = []
    for axis, r in zip(meta.axes, ranges, strict=True):
        coord = axis.coordinates
        if isinstance(coord, Uniform):
            selected = Uniform(coord.origin + r.start * coord.spacing, r.step * coord.spacing)
        else:
            with source_array(coord.values, context) as (v, _):
                values = pixels(v, (r,))
            selected = Coordinates(stage_array(context, values))
        axes.append(msgspec.structs.replace(axis, coordinates=selected))
    columns = meta.columns
    domain = meta.domain
    if columns and len(ranges[-1]) != len(columns):
        columns, domain = (), "pose_components"
    return Array(
        stage_array(context, pixels(data, ranges)),
        shape,
        meta.dtype,
        tuple(axes),
        meta.unit,
        domain,
        meta.fixed,
        columns,
    )


def ordered_tiles(ranges: tuple[range, ...], capacity: int) -> Iterator[tuple[range, ...]]:
    """Partition a window into C-order spans of at most capacity elements."""
    block = [1] * len(ranges)
    for i in reversed(range(len(ranges))):
        block[i] = max(1, min(capacity, len(ranges[i])))
        capacity //= block[i]
    starts = (range(0, len(r), step) for r, step in zip(ranges, block, strict=True))
    for origin in product(*starts):
        yield tuple(r[start : start + n] for r, start, n in zip(ranges, origin, block, strict=True))


def exact_percentiles(
    samples: np.ndarray,
    percentiles: tuple[float, ...],
    low: float,
    high: float,
    control: ex.Control,
) -> np.ndarray:
    """Find bracketing order statistics by counting in independently sorted runs."""
    step = READ_BYTES // samples.itemsize
    if samples.size <= step:
        control.boundary()
        return np.percentile(samples, percentiles, overwrite_input=True)
    starts = range(0, samples.size, step)
    for start in starts:
        control.boundary()
        samples[start : start + step].sort()

    positions = (np.asarray(percentiles) / 100) * (samples.size - 1)
    ranks = np.unique(np.concatenate((np.floor(positions), np.ceil(positions)))).astype(np.int64)
    lower = np.full(ranks.shape, low)
    upper = np.full(ranks.shape, high)
    while np.any(lower < upper):
        # Keep each pivot below its upper endpoint even if the midpoint rounds up.
        pivots = np.minimum(lower * 0.5 + upper * 0.5, np.nextafter(upper, lower))
        counts = np.zeros_like(ranks)
        below = np.full_like(lower, -np.inf)
        above = np.full_like(upper, np.inf)
        for start in starts:
            control.boundary()
            run = samples[start : start + step]
            split = np.searchsorted(run, pivots, side="right")
            counts += split
            below = np.maximum(below, np.where(split > 0, run[split - 1], -np.inf))
            above = np.minimum(
                above, np.where(split < run.size, run[split.clip(max=run.size - 1)], np.inf)
            )
        # Snap to actual samples on either side. The retained interval always
        # contains the requested rank and loses at least one distinct value.
        move_lower = counts <= ranks
        lower = np.where(move_lower, above, lower)
        upper = np.where(move_lower, upper, below)
    return np.interp(positions, ranks, lower)


def statistics(
    request: op.Statistics,
    context: ex.ExecutionContext,
    data: ex.Readable | h5py.Dataset | jax.Array | np.ndarray | WindowedFrames,
    meta: Array,
    ranges: tuple[range, ...],
) -> p.StatisticsResult:
    """Spool finite samples for exact quantiles while bounding source reads and resident buffers."""
    if not 1 <= request.bins <= 4096:
        raise InvalidParameter("bins", "choose 1 to 4096 histogram bins")
    if any(not 0 <= q <= 100 for q in request.percentiles):
        raise InvalidParameter("percentiles", "percentiles must be between 0 and 100")
    count = 0
    mean = m2 = 0.0
    low, high = math.inf, -math.inf
    with tempfile.TemporaryFile() as stream:
        for tile in ordered_tiles(ranges, READ_BYTES // 8):
            context.control.boundary()
            chunk = pixels(data, tile)
            finite = chunk[np.isfinite(chunk)].astype(np.float64)
            n = len(finite)
            if n:
                low = min(low, float(finite.min()))
                high = max(high, float(finite.max()))
                finite.tofile(stream)
                delta = float(finite.mean()) - mean
                mean += delta * n / (count + n)
                m2 += float(finite.var()) * n + delta**2 * count * n / (count + n)
                count += n
        edges, histogram = (), ()
        values: dict[str, float | None] = dict.fromkeys(map(str, request.percentiles))
        if count:
            samples = np.memmap(stream, np.float64, "r+", shape=(count,))
            if values:
                qvalues = exact_percentiles(
                    samples, request.percentiles, low, high, context.control
                )
                values.update(zip(map(str, request.percentiles), map(float, qvalues), strict=True))
            edges = tuple(map(float, np.histogram_bin_edges([low, high], bins=request.bins)))
            bins = np.zeros(request.bins, np.int64)
            for i in range(0, count, READ_BYTES // 8):
                context.control.boundary()
                bins += np.histogram(samples[i : i + READ_BYTES // 8], bins=edges)[0]
            histogram = tuple(map(int, bins))
    return p.StatisticsResult(
        count,
        math.prod(map(len, ranges)) - count,
        mean if count else None,
        math.sqrt(m2 / count) if count else None,
        values,
        edges,
        histogram,
        meta.unit,
    )
