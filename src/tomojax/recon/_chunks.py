"""Drive one donated JAX loop from the operation's calling thread."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from contextvars import ContextVar
from functools import partial
from time import monotonic
from typing import TYPE_CHECKING, Concatenate, Protocol

import jax
import jax.numpy as jnp
import numpy as np

from tomojax import progress
from tomojax.core import checkpoint
from tomojax.errors import device_out_of_memory

type Metrics = Mapping[str, float | int | str | None]


if TYPE_CHECKING:

    class IterationProgress(Protocol):
        def advance(self, done: int, metrics: Metrics) -> None: ...


class Drive(Protocol):
    """Run a solver's state transitions, optionally packing arrays for checkpoints."""

    def __call__[S](
        self,
        state: S,
        end: int,
        advance: Callable[[S, int], S],
        completed: Callable[[S], tuple[int, bool, Metrics]],
        sample: Callable[[S], dict[str, progress.Sample]],
        /,
        *,
        checkpoint_array: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> S: ...


# None outside an axial partition, false in its final slab, true while later slabs remain.
partial_sweep = ContextVar[bool | None]("tomojax_partial_sweep", default=None)


def restored[S](state: S, arrays: Sequence[np.ndarray]) -> S:
    """``state`` with the saved values of its leaves, on the same devices and of the same types."""
    leaves, tree = jax.tree.flatten(state)
    if len(leaves) != len(arrays):
        raise ValueError("the checkpoint's solver state does not match this solve")
    values = []
    for leaf, value in zip(leaves, arrays, strict=True):
        dtype = leaf.dtype if hasattr(leaf, "dtype") else np.result_type(leaf)
        if np.shape(leaf) != value.shape or dtype != value.dtype:
            raise ValueError("the checkpoint's solver state does not match this solve")
        if isinstance(leaf, jax.Array):
            values.append(jax.device_put(np.asarray(value), leaf.sharding))
        elif isinstance(leaf, np.ndarray):
            values.append(np.array(value))
        else:
            values.append(type(leaf)(value.item()))
    return jax.tree.unflatten(tree, values)


def run_chunks[S](
    state: S,
    end: int,
    advance: Callable[[S, int], S],
    completed: Callable[[S], tuple[int, bool, Metrics]],
    sample: Callable[[S], dict[str, progress.Sample]],
    *,
    task: IterationProgress | None,
    saves: checkpoint.Loop | None = None,
    checkpoint_array: Callable[[np.ndarray], np.ndarray] | None = None,
) -> S:
    """Advance ``state`` to ``end`` in chunks reported to ``task`` and saved by ``saves``.

    Without either, the whole loop is one call of ``advance``. A chunk lasts
    about a quarter of a second once compiled; its boundaries are where the
    state is reported and saved. When supplied, ``checkpoint_array`` exchanges
    a host array's solver and file axes. Applying it twice restores the original axes.
    """
    if task is None and saves is None:
        return advance(state, end)
    if saves is not None and saves.saved is not None:
        arrays = saves.saved.arrays
        state = restored(
            state, arrays if checkpoint_array is None else tuple(map(checkpoint_array, arrays))
        )
    _ = jax.block_until_ready(state)
    done, stopped, metrics = completed(state)
    if done and task is not None:
        task.advance(done, metrics)
        if partial_sweep.get() is None:
            progress.preview(lambda state=state: sample(state), final=stopped or done == end)
    length = 1
    compiled = False
    while done < end and not stopped:
        progress.check_canceled()
        start = monotonic()
        with progress.preparing("first_update", int(compiled)):
            state = advance(state, min(end, done + length))
            _ = jax.block_until_ready(state)
        elapsed = monotonic() - start
        previous = done
        done, stopped, metrics = completed(state)
        if task is not None and not partial_sweep.get():
            task.advance(done, metrics)
            if partial_sweep.get() is None:
                progress.preview(lambda state=state: sample(state), final=stopped or done == end)
        if saves is not None and saves.due():
            leaves = jax.tree.leaves(state)
            saves.save(
                leaves
                if checkpoint_array is None
                else (checkpoint_array(np.asarray(x)) for x in leaves)
            )
        if compiled:
            length = max(1, round(0.25 * (done - previous) / max(elapsed, 1e-9)))
        compiled = True
    return state


def claim_working_memory(compiled: jax.stages.Compiled) -> bool:
    """Grow each GPU's pool by one region holding all of ``compiled``'s new buffers.

    XLA grows a GPU pool region by region, each at least double the last, and
    no buffer spans two regions. A program allocating a volume and then a larger
    workspace gets a region sized for the volume, then fails to fit the
    workspace in what remains below the pool's ceiling, though most of that
    space is free. One block of the program's total takes one region instead.

    Returns whether every GPU has that block: False when its pool cannot grow
    by it, as a program needing it all would then run out of memory.
    """
    stats = compiled.memory_analysis()
    if stats is None:
        return True
    need = stats.temp_size_in_bytes + stats.output_size_in_bytes - stats.alias_size_in_bytes
    devices = {d for s in jax.tree.leaves(compiled.output_shardings) for d in s.device_set}
    for device in devices:
        free = (device.memory_stats() or {}).get("largest_free_block_bytes")
        if device.platform == "gpu" and free is not None and need > free:
            try:
                jnp.empty(need, jnp.uint8, device=device).delete()
            except jax.errors.JaxRuntimeError as error:
                if not device_out_of_memory(error):
                    raise
                return False
    return True


class Chunked[**P, R]:
    """Fuse all phases when unwatched. Watched or checkpointed solves materialize chunk state."""

    def __init__(
        self, program: Callable[Concatenate[Drive, P], R], *, static_argnames: tuple[str, ...]
    ) -> None:
        self.program = program
        self.unwatched = jax.jit(
            partial(program, partial(run_chunks, task=None)), static_argnames=static_argnames
        )

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        task = progress.for_unit("iterations")
        if task is None and not checkpoint.active():
            claim_working_memory(self.unwatched.lower(*args, **kwargs).compile())
            return self.unwatched(*args, **kwargs)
        progress.check_canceled()
        with ExitStack() as setup, checkpoint.loop() as saves:
            _ = setup.enter_context(progress.preparing("initialize_solver"))

            def drive[S](
                state: S,
                end: int,
                advance: Callable[[S, int], S],
                completed: Callable[[S], tuple[int, bool, Metrics]],
                sample: Callable[[S], dict[str, progress.Sample]],
                *,
                checkpoint_array: Callable[[np.ndarray], np.ndarray] | None = None,
            ) -> S:
                setup.close()
                return run_chunks(
                    state,
                    end,
                    advance,
                    completed,
                    sample,
                    task=task,
                    saves=saves,
                    checkpoint_array=checkpoint_array,
                )

            return self.program(drive, *args, **kwargs)


def fixed_updates[S](
    state: S,
    end: int,
    advance: Callable[[S, int, int], S],
    drive: Drive,
    sample: Callable[[S], dict[str, progress.Sample]],
    metrics: Callable[[S, int], Metrics] | None = None,
) -> S:
    """Report completed full sweeps with their absolute position in the original schedule."""

    def update(carry: tuple[int, S], stop: int) -> tuple[int, S]:
        first, state = carry
        return stop, advance(state, first, stop)

    def completed(carry: tuple[int, S]) -> tuple[int, bool, Metrics]:
        done, state = carry
        return int(done), False, {} if metrics is None else metrics(state, int(done))

    return drive((0, state), end, update, completed, lambda carry: sample(carry[1]))[1]
