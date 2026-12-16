"""A level's storage: its stacks, each on the device or in a host buffer, and its volumes.

A level holds up to six arrays with one image per view: the data ``y`` and its
``precision`` (when not uniform), the linearization's ``residual``, IRLS weights
``sw`` and pose columns ``j`` (FP16), and ``r``, the weighted projection that
the Schur matvec and then the step's line search use in turn (they never
coexist, so one buffer serves both). Together they are what a large scan cannot
fit on the device; everything else in a level is volume-sized.

The level's volume-sized arrays (the volume, its gradient and diagonal, the step
and the rest, and the motion prior's factor) are its *volumes*: allocated on the
device first, once, and rewritten in place by donating calls for the level's
life, so nothing volume-sized is allocated again during a step. What the device
reports in use above them then (the allocator's rounding of their chunks) is
measured, and counted with them.

Then the stacks are placed in the order of who most deserves the device (read in
every matvec first). An array needs one block. While the pool retains its regions,
free space in separate regions cannot serve a single allocation. Placement uses
the allocator's current figures (``fits``), its largest free
block or what it may still grow by under its limit. A stack goes to the device only
if one block for it can be had, and is then really allocated, the allocator judging
a yes; it stays only if a block for the level's largest transient can still be had.
Otherwise it goes to the host with every stack after it. An allocation that still
raises (the allocator retries for 10 s first) is recorded by name. Releasing every
buffer at the level's end keeps the next level's setup to its own arrays.

Compiled functions take :class:`Stack` handles and read and write a batch at a
time. A handle's placement is static, so a function compiles once per placement:
the resident path is a slice of a device array and costs nothing extra; only a
stack held on the host pays the transfer (``read_block`` / ``write_block``).
Written stacks are donated, so a level rewrites its buffers in place instead of
allocating fresh stacks at every linearization and matvec.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
import math
from typing import TYPE_CHECKING, Literal, TypedDict, overload

import jax
import jax.numpy as jnp
import numpy as np

from tomojax import progress
from tomojax.backends.host_stream import host_source, read_block, write_block
from tomojax.core.devices import block_fits, pool_stats
from tomojax.core.host_volume import close_work_file, host_array
from tomojax.errors import device_out_of_memory

from . import _common

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from jax.stages import Wrapped
    from numpy.typing import DTypeLike

    from ._operators import Operators
    from ._pose import FactorShape, MotionPrior, PoseFactor

Place = Literal["device", "host"]
type StackSpec = tuple[tuple[int, ...], DTypeLike]
type VolumeName = Literal["x", "other", "gx0", "dd", "invdiag", "step", "gx", "d", "images", "free"]
type _StackName = Literal["sw", "r", "j", "y", "precision", "residual"]


class _StorageRecord(TypedDict):
    placement: dict[str, Place]
    raised: list[str]
    stack_bytes: dict[str, int]
    room_bytes: int | None
    reserve_bytes: int
    reserve_parts: dict[str, int]
    volume_bytes: dict[str, int]
    setup_waste_bytes: int
    in_use_bytes: int | None
    free_bytes: int


class StorageRecord(_StorageRecord, total=False):
    transients: dict[str, int]


# Who most deserves the device: read in every matvec (sw, r, j), then the data
# (each linearization and line-search trial), then the residual (the trials at
# unchanged poses only).
ORDER = ("sw", "r", "j", "y", "precision", "residual")


@jax.tree_util.register_pytree_node_class
class Stack[Data: jax.Array | jax.ShapeDtypeStruct]:
    """One stack-sized array, views first: a device array, or the key of a registered host buffer.

    The placement, shape, dtype and batch size are static.
    """

    def __init__(
        self,
        data: Data,
        *,
        host: bool,
        shape: tuple[int, ...],
        dtype: DTypeLike,
        batch: int,
    ) -> None:
        self.data, self.host, self.shape, self.batch = data, host, tuple(shape), int(batch)
        self.dtype = np.dtype(dtype)

    def tree_flatten(
        self,
    ) -> tuple[tuple[Data], tuple[bool, tuple[int, ...], np.dtype, int]]:
        return (self.data,), (self.host, self.shape, self.dtype, self.batch)

    @classmethod
    def tree_unflatten(
        cls,
        aux: tuple[bool, tuple[int, ...], np.dtype, int],
        children: tuple[Data],
    ) -> Stack[Data]:
        host, shape, dtype, batch = aux
        return cls(children[0], host=host, shape=shape, dtype=dtype, batch=batch)

    @staticmethod
    def shaped(spec: StackSpec, batch: int) -> Stack[jax.ShapeDtypeStruct]:
        """A resident stack as a shape, for a compile before the stack exists."""
        shape, dtype = spec
        return Stack(
            jax.ShapeDtypeStruct(shape, dtype), host=False, shape=shape, dtype=dtype, batch=batch
        )

    def read(
        self: Stack[jax.Array], i: int | jax.Array, first: jax.Array | None = None
    ) -> jax.Array:
        """Batch ``i`` (``batch`` views) on the device.

        Behind an optimization barrier whatever the placement: a slice of a device
        array would otherwise fuse into its consumers and a host read could not, and
        the FP64 reductions downstream (scores, moments) could accumulate different
        inputs. The barrier gives both programs the same values at the read boundary.
        """
        start = i * self.batch
        if self.host:
            if first is not None:
                # The immutable host stack spans all shares. A mesh-padding batch has
                # zero valid rays and may read the last real batch.
                start = jnp.minimum(start + first, self.shape[0] - self.batch)
            block = read_block(
                self.data,
                start,
                (self.batch, *self.shape[1:]),
                self.dtype,
                immutable=first is not None,
            )
        else:
            block = jax.lax.dynamic_slice_in_dim(self.data, start, self.batch, 0)
        return jax.lax.optimization_barrier(block)

    def write(self: Stack[jax.Array], i: jax.Array, value: jax.Array) -> Stack[jax.Array]:
        """The stack with batch ``i`` replaced by ``value``."""
        value = value.astype(self.dtype)
        if self.host:
            write_block(self.data, i * self.batch, value)
            return self
        data = jax.lax.dynamic_update_slice_in_dim(self.data, value, i * self.batch, 0)
        return Stack(data, host=False, shape=self.shape, dtype=self.dtype, batch=self.batch)


type ArrayStack = Stack[jax.Array]
type _Replacement = (
    tuple[_StackName, ArrayStack]
    | tuple[VolumeName, jax.Array]
    | tuple[Literal["factor"], PoseFactor]
)


def _device_stats() -> dict[str, int] | None:
    """The device allocator's statistics; None off the GPU."""
    return pool_stats()


def _in_use() -> int | None:
    """Bytes the device's allocator has handed out; None off the GPU."""
    stats = _device_stats()
    return None if stats is None else int(stats["bytes_in_use"])


def fits(size: int) -> bool:
    """Whether one block of ``size`` bytes can be had on the device (always, off the GPU)."""
    return block_fits(size, _device_stats())


def into_buffer[**P, R](function: Callable[P, R], index: int = 0) -> Callable[P, R]:
    """Compile an update that writes its result into the donated buffer at `index`."""
    return jax.jit(function, donate_argnums=(index,), keep_unused=True)


class LevelStacks:
    """A level's storage: its volumes, then its stacks, planned and allocated, released at its end.

    ``volumes`` names the level's volume-sized arrays (each a ``jax.ShapeDtypeStruct`` or a
    pytree of them), allocated first and always on the device. ``data`` holds the
    level's padded host stacks (``y``, and ``precision`` when not uniform); ``specs`` the
    stacks the level uses; ``room`` the device's total room before the volumes (recorded)
    and ``reserve`` the bytes that must stay free beside the level's storage, by part: its
    ``transient`` is the block a device stack must leave room for. The volumes and what the
    device holds above them once allocated are the plan's ``state``. A stack goes to the
    device only if one block for it can be had (``fits``) and stays only if one for the
    transient still can; otherwise it goes to the host with every stack after it.
    ``placement`` forces named stacks to "device" or "host" (the tests' and, until the
    public setting, the only override); a forced stack is still really allocated.
    """

    def __init__(
        self,
        specs: Mapping[str, StackSpec],
        batch: int,
        *,
        data: Mapping[str, np.ndarray],
        room: int | None,
        reserve: int | Mapping[str, int],
        volumes: Mapping[str, jax.ShapeDtypeStruct | FactorShape] | None = None,
        placement: Mapping[str, Place] | None = None,
    ) -> None:
        self.names = [name for name in ORDER if name in specs]
        self.batch = batch
        self.specs = {
            name: (tuple(specs[name][0]), np.dtype(specs[name][1])) for name in self.names
        }
        self.sizes = {n: math.prod(s) * d.itemsize for n, (s, d) in self.specs.items()}
        self.reserve_parts = dict(reserve) if isinstance(reserve, Mapping) else {"total": reserve}
        self.free = sum(self.reserve_parts.values())
        self.transient = self.reserve_parts.get("transient", self.free)
        self.forced = dict(placement or {})
        unknown = set(self.forced) - set(ORDER)
        if unknown or any(place not in ("device", "host") for place in self.forced.values()):
            raise ValueError(
                f"placement takes {ORDER} mapped to 'device' or 'host', not {placement}"
            )
        self.volumes: dict[str, jax.Array | PoseFactor] = {}
        self.volume_bytes: dict[str, int] = {}
        self.stacks: dict[str, ArrayStack] = {}
        self.placed: dict[str, Place] = {}
        self.raised: list[str] = []
        self._keys = ExitStack()
        self.room, self.setup_waste = room, 0
        try:
            if volumes:
                self._own(volumes)
            self.reserve = sum(self.reserve_parts.values())
            self._allocate(data)
            self.in_use = _in_use()
        except BaseException:
            self.close()
            raise

    def _own(self, volumes: Mapping[str, jax.ShapeDtypeStruct | FactorShape]) -> None:
        """Allocate the volumes, and count them with what the device holds above them."""
        before = _in_use()
        for name, spec in volumes.items():
            self.volumes[name] = jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), spec)
            leaves = jax.tree.leaves(spec)
            self.volume_bytes[name] = sum(math.prod(a.shape) * a.dtype.itemsize for a in leaves)
        jax.block_until_ready(self.volumes)
        after = _in_use()
        held = sum(self.volume_bytes.values())
        # The allocator hands out a free chunk whole when it is under twice the request:
        # the volumes' chunks can hold more than the volumes. Measured here, once.
        self.setup_waste = 0 if before is None or after is None else after - before - held
        self.reserve_parts = {"state": held + self.setup_waste, **self.reserve_parts}

    def _allocate(self, data: Mapping[str, np.ndarray]) -> None:
        failed = False
        for name in self.names:
            shape, dtype = self.specs[name]
            if self.forced.get(name) != "host" and not failed:
                array = self._fitting(name, shape, dtype, data.get(name))
                if array is None:
                    failed = True  # this stack and every one after it go to the host
                else:
                    self.stacks[name] = Stack(
                        array, host=False, shape=shape, dtype=dtype, batch=self.batch
                    )
                    self.placed[name] = "device"
                    continue
            # Observations and precision are immutable for the level. A host
            # handle can borrow their padded array through the last batch read.
            array = data.get(name)
            if array is None:
                beside = sum(
                    self.sizes[n] for n in self.names if n not in self.placed and n not in data
                )
                array = host_array(shape, dtype=dtype, copies=beside / max(1, self.sizes[name]))
                self._keys.callback(close_work_file, array)
            key = self._keys.enter_context(host_source(array))
            self.stacks[name] = Stack(key, host=True, shape=shape, dtype=dtype, batch=self.batch)
            self.placed[name] = "host"

    def _fitting(
        self, name: str, shape: tuple[int, ...], dtype: np.dtype, value: np.ndarray | None
    ) -> jax.Array | None:
        """The stack on the device, or None if no block fits it, it raised, or it took the last.

        The last block is the one the level's largest transient needs. A forced stack is
        only allocated.
        """
        forced = name in self.forced
        if not (forced or fits(self.sizes[name])):
            return None
        try:
            array = self._device(shape, dtype, value)
        except jax.errors.JaxRuntimeError as err:
            if not device_out_of_memory(err):
                raise
            progress.retried("host stack")
            self.raised.append(name)
            return None
        if forced or fits(self.transient):
            return array
        array.delete()
        return None

    @staticmethod
    def _device(shape: tuple[int, ...], dtype: np.dtype, value: np.ndarray | None) -> jax.Array:
        """Allocate one stack on the device and wait for it: the allocator is the judge."""
        array = jnp.zeros(shape, dtype) if value is None else jax.device_put(value)
        return array.block_until_ready()

    @overload
    def __getitem__(self, name: _StackName) -> ArrayStack: ...
    @overload
    def __getitem__(self, name: VolumeName) -> jax.Array: ...
    @overload
    def __getitem__(self, name: Literal["factor"]) -> PoseFactor: ...
    @overload
    def __getitem__(self, name: str) -> ArrayStack | jax.Array | PoseFactor: ...
    def __getitem__(self, name: str) -> ArrayStack | jax.Array | PoseFactor:
        return self.stacks[name] if name in self.stacks else self.volumes[name]

    def get(self, name: str) -> ArrayStack | None:
        return self.stacks.get(name)

    def update(self, arrays: Iterable[_Replacement]) -> None:
        """Hold the stacks or volumes a donating call returned in place of the ones it consumed."""
        for name, array in arrays:
            if isinstance(array, Stack):
                self.stacks[name] = array
            else:
                self.volumes[name] = array

    @overload
    def take(self, name: VolumeName) -> jax.Array: ...
    @overload
    def take(self, name: Literal["factor"]) -> PoseFactor: ...
    def take(self, name: str) -> jax.Array | PoseFactor:
        """Hand a volume to the caller: it is no longer the level's, and outlives it."""
        return self.volumes.pop(name)

    def record(self) -> _StorageRecord:
        """What ``info`` reports: each stack's placement and size, and the plan it came from."""
        return {
            "placement": dict(self.placed),
            "raised": list(self.raised),
            "stack_bytes": dict(self.sizes),
            "room_bytes": self.room,
            "reserve_bytes": self.reserve,
            "reserve_parts": dict(self.reserve_parts),
            "volume_bytes": dict(self.volume_bytes),
            "setup_waste_bytes": self.setup_waste,
            "in_use_bytes": self.in_use,
            "free_bytes": self.free,
        }

    def close(self) -> None:
        """Release every buffer now, so the next level starts with nothing of this one in use."""
        arrays = [stack.data for stack in self.stacks.values() if not stack.host]
        for array in [*arrays, *jax.tree.leaves(self.volumes)]:
            if not array.is_deleted():
                array.delete()
        self.stacks.clear()
        self.volumes.clear()
        self._keys.close()


# The most the allocator wastes on a chunk: it hands a free chunk out whole when it is under
# twice the request and the rest is under 128 MiB.
CHUNK = 128 * 2**20


def transient_reserve(transients: Mapping[str, int]) -> dict[str, int]:
    """What a stage keeps free beside its storage: its largest transient and the chunk it takes."""
    transient = max(transients.values())
    return {"transient": transient, "chunk": min(transient, CHUNK)}


def temporaries(compiled: Wrapped, *args: object) -> int:
    """The temporary bytes of ``compiled`` (a jitted function) at ``args``, from its compile.

    The compile is the one its calls with arguments of the same shapes then reuse.
    """
    with progress.preparing("compile_alignment_workspace"):
        analysis = compiled.lower(*args).compile().memory_analysis()
    if analysis is None:
        raise RuntimeError(f"no memory analysis on {jax.default_backend()}: cannot plan a level")
    return int(analysis.temp_size_in_bytes)


def pose_workspace(prior: MotionPrior) -> dict[str, int]:
    """Compile the reductions shared by the joint fit and refinement.

    Even a scalar reduction can need several GPU buffers during autotuning.
    Compile it here, before the stacks occupy those blocks.
    """
    state = jax.ShapeDtypeStruct((prior.size,), np.float64)
    rows = jax.ShapeDtypeStruct((prior.n, prior.k), np.float64)
    gram = jax.ShapeDtypeStruct((prior.n, prior.k, prior.k), np.float64)
    return {
        **prior.penalty_workspace(),
        "pose_dot": temporaries(_common.pose_dot, state, state),
        "pose_rms": temporaries(_common.pose_rms, rows),
        "pose_curvature": temporaries(_common.pose_curvature, rows, gram),
        "fisher": temporaries(_common.median_fisher, gram),
    }


def level_workspace(
    ops: Operators,
    specs: Mapping[str, StackSpec],
    delta: float,
    held: Wrapped,
    advance: Wrapped | None,
    resize: Wrapped,
    x0: jax.Array | np.ndarray | None,
) -> dict[str, int]:
    """Compile the image and pose updates before placing the detector stacks.

    On a cold GPU, tuning these contractions allocates working memory beyond that of
    the finished programs. Only their execution workspace must coexist with the stacks.
    """

    def stack(name: str) -> Stack[jax.ShapeDtypeStruct]:
        return Stack.shaped(specs[name], ops.batch)

    q = jax.eval_shape(ops.pad_poses, jax.ShapeDtypeStruct((ops.parameters.size,), np.float64))
    volume = jax.ShapeDtypeStruct(ops.shape, np.float32)
    precision = stack("precision") if "precision" in specs else None
    out = (volume, volume, stack("sw"), stack("j"), stack("residual"))
    gram = jax.ShapeDtypeStruct((2, 2), np.float64)
    poses = jax.ShapeDtypeStruct((2, ops.parameters.size), np.float64)
    images = jax.ShapeDtypeStruct((2, *ops.shape), np.float32)
    moments = jax.ShapeDtypeStruct((2,), np.float64)
    work = {
        "sensitivity": temporaries(ops.sensitivity, q, jax.ShapeDtypeStruct(ops.shape, np.bool_)),
        "common_images": temporaries(ops.common_images, q, precision, images),
        "pose_adjoint": temporaries(_common.pose_adjoint, poses, moments),
        "pose_moments": temporaries(
            _common.moments_of_poses,
            poses,
            jax.ShapeDtypeStruct((ops.parameters.size,), np.float64),
        ),
        "shared_value": temporaries(_common.shared_value, gram, moments),
        "objective": temporaries(ops.objective, q, volume, stack("y"), precision, delta),
        "held": temporaries(
            held,
            stack("residual"),
            stack("r"),
            stack("sw"),
            precision,
            jax.ShapeDtypeStruct((), np.float32),
            moments,
            gram,
        ),
        "linearize": temporaries(ops.linearize, q, volume, stack("y"), precision, delta, out),
        "shared_inverse": temporaries(_common.inverse, gram),
        "woodbury": temporaries(_common.woodbury_inverse, gram, poses, poses),
    }
    if x0 is not None:
        work["start"] = temporaries(resize, volume, x0)
    elif advance is not None:
        work["start"] = temporaries(_common.image_curvature, gram, images)
        work["fista"] = temporaries(
            advance,
            (volume, volume, jax.ShapeDtypeStruct((), np.float64)),
            1,
            jax.eval_shape(ops.prepare, q),
            stack("y"),
            precision,
            jax.ShapeDtypeStruct((), np.float32),
            images,
            gram,
            moments,
        )
    return work


def device_room() -> int | None:
    """The device's total room under its limit (an upper bound); None off the GPU."""
    from tomojax.backends import device_free_memory_bytes

    return device_free_memory_bytes() if jax.default_backend() == "gpu" else None


def level_stacks(
    ops: Operators,
    y: np.ndarray | jax.Array,
    precision: np.ndarray | jax.Array | None,
    *,
    reserve: Mapping[str, int],
    volumes: Mapping[str, jax.ShapeDtypeStruct | FactorShape] | None = None,
    names: Iterable[str] | None = None,
    placement: Mapping[str, Place] | None = None,
) -> LevelStacks:
    """Allocate a level's ``volumes``, then place and allocate its stacks for its data.

    ``names`` are the stacks (all of them by default); ``reserve`` is kept free beside both.
    """
    specs = ops.stack_specs(precision)
    if names is not None:
        specs = {name: specs[name] for name in names if name in specs}
    data = {"y": ops.pad_images(y)}
    if precision is not None:
        data["precision"] = ops.pad_images(precision)
    return LevelStacks(
        specs,
        ops.batch,
        data={name: value for name, value in data.items() if name in specs},
        room=device_room(),
        reserve=reserve,
        volumes=volumes,
        placement=placement,
    )


def unplaced(err: Exception, stacks: LevelStacks) -> Exception:
    """A plain error for a level that ran out of device memory after its stacks were placed."""
    if not device_out_of_memory(err):
        return err
    gib = 2**30
    held = ", ".join(f"{n} on the {p}" for n, p in stacks.placed.items())
    room = "unknown" if stacks.room is None else f"{stacks.room / gib:.2f} GiB"
    return MemoryError(
        f"tj.align ran out of device memory during a level, after placing its stacks ({held}; "
        f"room at setup {room}, {stacks.reserve / gib:.2f} GiB reserved for the level's other "
        "arrays). Free device memory held elsewhere in this process, or align a smaller "
        "detector region or fewer views."
    )
