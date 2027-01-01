"""CGLS with host volumes for scans larger than device memory.

The solve is conjugate gradients on the normal equations, as for streamed
projections: one sweep applies ``A^T A`` to the direction and also returns
``||A d||^2``, so no projection-sized vector is ever stored. The iterate,
normal residual, direction and ``A^T A`` direction are host volumes read and
written one slab at a time; measurements are read only to form the initial
and recomputed normal residuals. Stopping and verification follow the
resident solvers; a verification takes two sweeps, the recomputed residual
and its FP32 cancellation estimate, so each holds one channel of rows.
Sources and sinks work in place on uploaded slabs, so besides the ring of
rows only a few slab-sized arrays occupy the device at a time.

Per-view contrast uses a forward-only sweep before each centered gradient or
normal application. Its means cover the full detector, not individual row tiles;
no projection-sized vector is retained. Absolute mode needs no additional sweep.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from tomojax import progress
from tomojax.core import checkpoint
from tomojax.core.cone import ConeModel
from tomojax.core.host_volume import fill, host_volume, scratch_directory
from tomojax.wire.metrics import Metric

from ._cgls_stopping import HeldOut, held_gain, precision_stalled, stopping_record
from ._cone_slabs import (
    Batch,
    ConeProblem,
    HostVolume,
    RowReader,
    cone_problem,
    host_projections,
    host_volumes,
)
from ._host_arrays import validate_host_arrays
from ._quadratic import gradient_normal
from ._view_statistics import ViewStatistics

if TYPE_CHECKING:
    from collections.abc import Callable

    import jax
    from numpy.typing import NDArray

    from tomojax.core.cuda_types import CuPyValue, SlabArray
    from tomojax.geometry import Detector, Geometry, Grid

    from .cgls import CGLSConfig
    from .types import Backend, CGLSReport

_EPS = float(np.finfo(np.float32).eps)
_TINY = np.finfo(np.float32).tiny


def host_sweep_required(
    cfg: CGLSConfig,
    grid: Grid,
    backend: Backend,
    *,
    shared: bool,
    cone: bool,
    parallel: bool,
    required: bool,
    available: Callable[[], int | None] | None = None,
) -> bool:
    """Choose volume sweeps for a supported single-device projector."""
    supported = not shared and (
        cone or (parallel and backend == "cuda" and cfg.interpolation == "linear")
    )
    if required and not supported:
        raise ValueError("cgls: out and row readers need a supported Joseph geometry on one device")
    return supported and host_volumes(grid, cfg, backend, required=required, available=available)


def solve_on_host(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    projections: np.ndarray | jax.Array | RowReader,
    initial: jax.Array | np.ndarray | None,
    cfg: CGLSConfig,
    *,
    model: ConeModel | str,
    backend: Backend,
    poses: jax.Array,
    shared: bool,
    out: np.ndarray | None,
    det_grid: tuple[jax.Array, jax.Array] | None = None,
    held: HeldOut | None = None,
) -> tuple[np.ndarray, CGLSReport] | None:
    """Solve with host volumes when the device can't hold the solver or ``out`` is given.

    Returns None for unsupported projector models or views ``shared`` among
    several devices. CUDA linear Joseph supports parallel and tilted scans.
    """
    cone = isinstance(model, ConeModel)
    if not host_sweep_required(
        cfg,
        grid,
        backend,
        shared=shared,
        cone=cone,
        parallel=model == "joseph" and det_grid is None,
        required=out is not None or isinstance(projections, RowReader),
    ):
        return None
    start = None if initial is None else np.asanyarray(initial)
    return solve(
        geometry, grid, detector, projections, start, cfg,
        model=model, backend=backend, poses=poses, out=out, held=held,
    )  # fmt: skip


def solve(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    projections: np.ndarray | jax.Array | RowReader,
    initial: np.ndarray | None,
    cfg: CGLSConfig,
    *,
    model: ConeModel | str,
    backend: Backend,
    poses: jax.Array,
    out: np.ndarray | None = None,
    held: HeldOut | None = None,
) -> tuple[np.ndarray, CGLSReport]:
    """Run validated CGLS settings with host volumes, in ``out`` or a C-ordered volume.

    With ``held``, fit its ``fitted`` views and stop on its ``held`` views.
    """
    projections = host_projections(projections, "cgls")
    if isinstance(model, ConeModel):
        problem = cone_problem(
            geometry, grid, detector, projections, model=model, backend=backend, poses=poses,
            batch=cfg.views_per_batch, channels=1,
        )  # fmt: skip
    else:
        from ._parallel_slabs import parallel_problem

        problem = parallel_problem(
            geometry, grid, detector, projections, poses=poses, batch=cfg.views_per_batch
        )
    solver = _HostCGLS(problem, cfg, initial, out, held)
    with problem.using(out, solver.X, solver.G, solver.D, solver.W):
        info = solver.run(backend)
    volume = problem.result(solver.x)
    return volume, info


class _NoHeldRows:
    """A solve without held-out views: every step is taken."""

    views = np.empty(0, np.intp)
    margin: float | None = None

    def take(
        self, batch: Batch, first: int, stop: int, rows: np.ndarray | CuPyValue, *, residual: bool
    ) -> None:
        """Nothing to keep."""

    def start(self) -> None:
        """Nothing to clear."""

    def accepts(self, _alpha: np.float32) -> bool:
        """Every step."""
        return True

    def saved(self) -> tuple[np.ndarray, ...]:
        """Nothing to save."""
        return ()

    def restore(self, arrays: tuple[np.ndarray, ...]) -> None:
        """Nothing to restore."""


class _HeldRows(_NoHeldRows):
    """The held-out views' residual and projected direction, kept in host memory.

    Sweeps project the held-out views with the fitted ones. :meth:`take` keeps
    their rows and zeroes them, so the transpose and the fitted views' sums see
    none of them. Per-view contrast compares each held-out view less its mean
    over the whole detector, so the residual's sum over each view is kept too:
    rows that no slab reaches hold only data. ``margin`` is the gain of the
    last step priced.
    """

    def __init__(self, problem: ConeProblem, views: np.ndarray, *, contrast: bool) -> None:
        _, nv, nu = problem.data.shape
        self.problem, self.views, self.pixels = problem, views, nv * nu
        self.residual = np.zeros((len(views), nv, nu), np.float32)
        self.projected = np.zeros_like(self.residual)
        self.outside: np.ndarray | None = None
        if contrast:
            self.outside = np.empty(problem.data.shape[0])
            problem.engine.download(ViewStatistics(problem, views).outside_sum, self.outside)
            self.outside = self.outside[views]
        self.sums = np.zeros(len(views))  # each held view's residual summed over the detector
        self.terms = np.zeros(2)  # <e, q> and ||q||^2 over the covered rows
        self.view_sums = np.zeros(len(views))  # each held view's q summed
        self.margin = np.inf

    def positions(self, batch: Batch) -> tuple[np.ndarray, np.ndarray]:
        """The batch rows holding held-out views, and those views' positions in :attr:`views`."""
        rows = np.flatnonzero(np.isin(batch.views, self.views))
        return rows, np.searchsorted(self.views, batch.views[rows])

    def take(
        self, batch: Batch, first: int, stop: int, rows: np.ndarray | CuPyValue, *, residual: bool
    ) -> None:
        """Keep the held-out views' rows (residuals or projections) and zero them in ``rows``."""
        chosen, at = self.positions(batch)
        if not len(chosen):
            return
        engine, xp = self.problem.engine, self.problem.engine.xp
        index = xp.asarray(chosen)
        values = rows[index]
        rows[index] = 0
        host = np.empty((len(chosen), stop - first, rows.shape[-1]), np.float32)
        engine.download(values, host)
        if residual:
            self.residual[at, first:stop] = host
            self.sums[at] += host.sum(axis=(1, 2), dtype=np.float64)
            return
        self.projected[at, first:stop] = host
        current = self.residual[at, first:stop]
        self.terms[0] += float(np.vdot(current, host))
        self.terms[1] += float(np.vdot(host, host))
        self.view_sums[at] += host.sum(axis=(1, 2), dtype=np.float64)

    def start(self) -> None:
        """Clear the residual sums before a sweep measures the held residual."""
        self.sums[:] = 0 if self.outside is None else self.outside

    def accepts(self, _alpha: np.float32) -> bool:
        """Take a step of ``alpha`` if it lowers the held residual; return whether it does.

        The direction's held rows come from the :meth:`take` of the sweep
        before, whose sums this clears.
        """
        alpha = float(_alpha)
        inner, norm2 = self.terms
        if self.outside is not None:
            inner -= float(np.dot(self.sums, self.view_sums)) / self.pixels
            norm2 -= float(np.dot(self.view_sums, self.view_sums)) / self.pixels
        self.margin = float(held_gain(alpha, inner, norm2))
        if self.margin > 0:
            self.projected *= np.float32(alpha)
            self.residual -= self.projected
            self.sums -= alpha * self.view_sums
        self.terms[:], self.view_sums[:] = 0, 0
        return self.margin > 0

    def saved(self) -> tuple[np.ndarray, ...]:
        """What a checkpoint keeps: the held residual and its per-view sums."""
        return self.residual, self.sums

    def restore(self, arrays: tuple[np.ndarray, ...]) -> None:
        """Restore what :meth:`saved` kept."""
        self.residual[...], self.sums[...] = arrays


class _Scalars(NamedTuple):
    """What a checkpoint keeps of the loop besides its volumes."""

    gamma: float
    first: float
    beta: float | None
    count: int
    recomputations: int
    failed: bool
    roundoff: bool
    verified: bool


@dataclass(slots=True)
class _Flags:
    failed: bool
    roundoff: bool
    verified: bool


class _HostCGLS:
    """One solve's host volumes and sweeps; :meth:`run` mirrors the resident loop."""

    def __init__(
        self,
        problem: ConeProblem,
        cfg: CGLSConfig,
        initial: np.ndarray | None,
        out: np.ndarray | None,
        held: HeldOut | None = None,
    ) -> None:
        self.problem, self.cfg = problem, cfg
        self.plan, self.sweep, self.xp = problem.plan, problem.sweep, problem.engine.xp
        grid = self.plan.grid
        shape = (grid.nz, grid.ny, grid.nx)
        data = np.empty(0, np.float32) if isinstance(problem.data, RowReader) else problem.data
        self.zero = initial is None
        self.x = validate_host_arrays(data, out, shape, "cgls", copies=4)
        if out is not None or initial is not None:
            fill(self.x, initial)
        work = [host_volume(shape, scratch_directory(self.x)) for _ in range(3)]
        self.X, self.G, self.D, self.W = (problem.volume(a) for a in (self.x, *work))
        self.views: NDArray[np.intp] = (
            np.arange(int(problem.data.shape[0])) if held is None else held.fitted
        )
        self.held = (
            _NoHeldRows()
            if held is None
            else _HeldRows(problem, held.held, contrast=cfg.data_term == "per_view_contrast")
        )
        # Sweeps that project the direction or the iterate also project the held-out views.
        self.swept = np.concatenate((self.views, self.held.views))
        self.damp2 = np.float32(cfg.damping) ** 2
        self.smooth2 = np.float32(cfg.gradient_damping) ** 2
        self.penalized = bool(self.damp2 or self.smooth2)
        self.total, self.moves = problem.engine.norm2, problem.engine.moves
        self.keep = problem.keep
        self.statistics = (
            ViewStatistics(problem, self.views) if cfg.data_term == "per_view_contrast" else None
        )

    def _block(
        self, k: int, center: SlabArray, halo: Callable[[int], SlabArray], *, below: bool
    ) -> SlabArray:
        """Slab ``k`` with the next plane above (and, with ``below``, the one below)."""
        (z0, z1), nz = self.plan.planes(k), self.plan.grid.nz
        parts = [halo(z0 - 1)] if below and z0 > 0 else []
        parts += [center[: z1 - z0, :, :]] + ([halo(z1)] if z1 < nz else [])
        return self.xp.concatenate(parts, axis=0)

    def smoothing(
        self, k: int, center: SlabArray, halo: Callable[[int], SlabArray], *, absolute: bool = False
    ) -> SlabArray:
        """``gradient_damping^2 D^T D`` (or its absolute weights) on slab ``k``'s planes."""
        block = self._block(k, center, halo, below=True)
        if absolute:
            block = self.xp.abs(block)
        spacing = (self.plan.grid.vx, self.plan.grid.vy, self.plan.grid.vz)
        applied = gradient_normal(block, spacing, absolute_weights=absolute, xp=self.xp)
        z0, z1 = self.plan.planes(k)
        low = int(z0 > 0)
        return self.smooth2 * applied[low : low + z1 - z0, :, :]

    def edges(self, k: int, center: SlabArray, halo: Callable[[int], SlabArray]) -> float:
        """``||D d||²`` over the edges from slab ``k``'s planes, the z edge above included."""
        grid, (z0, z1) = self.plan.grid, self.plan.planes(k)
        planes = center[: z1 - z0, :, :]
        total = sum(
            self.total(self.xp.diff(planes, axis=axis) / step)
            for axis, step in ((2, grid.vx), (1, grid.vy))
            if planes.shape[axis] > 1
        )
        block = self._block(k, center, halo, below=False)
        if block.shape[0] > 1:
            total += self.total(self.xp.diff(block, axis=0) / grid.vz)
        return total

    def residual_rows(
        self,
    ) -> Callable[[Batch, int, int, tuple[CuPyValue | np.ndarray, ...]], None]:
        """Complete detector rows as measured minus predicted, centered if requested."""
        mean = None
        if self.statistics is not None:
            predicted = (
                0.0
                if self.zero
                else self.statistics.project(lambda k: (self.X.get(*self.plan.planes(k)),))
            )
            mean = self.statistics.mean - predicted

        def finish(batch: Batch, first: int, stop: int, rows: tuple[SlabArray, ...]) -> None:
            rows[0][...] = self.problem.measured(batch, first, stop) - rows[0]
            self.held.take(batch, first, stop, rows[0], residual=True)
            if mean is not None:
                rows[0][...] -= mean[batch.index, None, None]

        return finish

    def gradient(self) -> tuple[float, float]:
        """Replace G by ``A^T (y - A x) - damping^2 x``; return its norm² and the change².

        The held-out views' residuals are measured in the same sweep.
        """
        plan, stats = self.plan, {"gamma": 0.0, "gap": 0.0}
        self.held.start()

        def source(k: int) -> tuple[SlabArray, ...]:
            if self.zero:
                return ()
            return (self.X.get(*plan.planes(k), retain=not self.keep and self.penalized),)

        def sink(
            k: int, accumulated: tuple[SlabArray, ...], sources: tuple[SlabArray, ...]
        ) -> None:
            z0, z1 = plan.planes(k)
            value = accumulated[0][: z1 - z0, :, :]
            if not self.zero and self.penalized:
                sources = sources or (self.X.get(z0, z1),)
            if self.smooth2 and sources:
                value -= self.smoothing(k, sources[0], self.iterate_plane)
            if self.damp2 and sources:
                current = sources[0][: z1 - z0, :, :]
                current *= self.damp2
                value -= current
            stats["gamma"] += self.total(value)
            previous = self.G.view(z0, z1)
            previous -= value
            stats["gap"] += self.total(previous)
            self.G.put(z0, z1, value)

        self.sweep.run(
            self.swept, source=source, finish=self.residual_rows(), sink=sink,
            prefetch=None if self.zero else self._prefetch(self.X), keep=self.keep,
        )  # fmt: skip
        self.zero = False
        return stats["gamma"], stats["gap"]

    def bounded(self) -> bool:
        """Whether every voxel of G lies within the FP32 cancellation estimate of x."""
        plan, xp, within = self.plan, self.xp, [True]

        def finish(batch: Batch, first: int, stop: int, rows: tuple[SlabArray, ...]) -> None:
            rows[0][...] = xp.abs(self.problem.measured(batch, first, stop)) + xp.abs(rows[0])
            if mean is not None:
                rows[0][...] += mean[batch.index, None, None]

        def sink(
            k: int, accumulated: tuple[SlabArray, ...], sources: tuple[SlabArray, ...]
        ) -> None:
            z0, z1 = plan.planes(k)
            cancellation = accumulated[0][: z1 - z0, :, :]
            if self.penalized:
                sources = sources or (self.X.get(z0, z1),)
            if self.smooth2:
                cancellation += self.smoothing(k, sources[0], self.iterate_plane, absolute=True)
            if self.damp2:
                current = xp.abs(sources[0][: z1 - z0, :, :])
                current *= self.damp2
                cancellation += current
            cancellation *= np.float32(8 * _EPS)
            within[0] &= not bool(xp.any(xp.abs(self.G.view(z0, z1)) > cancellation))

        def source(k: int) -> tuple[SlabArray, ...]:
            return (self.X.get(*plan.planes(k), retain=not self.keep and self.penalized),)

        mean = None
        if self.statistics is not None:
            # |C| <= I + P: centering this positive bound would invalidate it.
            mean = self.statistics.absolute_mean + self.statistics.project(
                lambda k: (self.X.get(*plan.planes(k)),), absolute=True
            )

        self.sweep.run(
            self.views, source=source, finish=finish, sink=sink,
            prefetch=self._prefetch(self.X), keep=self.keep,
        )  # fmt: skip
        return within[0]

    def normal(self, beta: float | None, *, final: bool) -> tuple[float, float]:
        """Set D to ``G + beta D`` (``G`` for None), W to the normal operator on D.

        Returns ``||A D||²`` and ``||D||²``; :attr:`edge_energy` becomes ``||∇D||²``.
        A ``final`` pass, whose update ends the solve, skips the transpose and W.
        """
        plan, stats = self.plan, {"energy": 0.0, "direction": 0.0}
        updated: set[int] = set()
        self.edge_energy = 0.0

        def halo(z: int) -> SlabArray:
            # A plane of the new direction, whether or not its slab is updated yet.
            plane = self.D.view(z, z + 1)
            if z // plan.depth in updated:
                return plane
            if beta is None:
                return self.G.view(z, z + 1)
            plane *= np.float32(beta)
            plane += self.G.view(z, z + 1)
            return plane

        def source(k: int) -> tuple[SlabArray, ...]:
            updated.add(k)
            z0, z1 = plan.planes(k)
            direction = self.G.view(z0, z1)
            if beta is not None:
                previous = self.D.view(z0, z1)
                previous *= np.float32(beta)
                previous += direction
                direction = previous
            self.D.put(z0, z1, direction)
            stats["direction"] += self.total(direction)
            return (self.D.kernel(direction),)

        def finish(batch: Batch, first: int, stop: int, rows: tuple[SlabArray, ...]) -> None:
            self.held.take(batch, first, stop, rows[0], residual=False)
            if mean is not None:
                rows[0][...] -= mean[batch.index, None, None]
            stats["energy"] += self.total(rows[0])

        def sink(
            k: int, accumulated: tuple[SlabArray, ...], sources: tuple[SlabArray, ...]
        ) -> None:
            if final:
                if self.smooth2:
                    direction = (sources or (self.D.get(*plan.planes(k)),))[0]
                    self.edge_energy += self.edges(k, direction, halo)
                return
            value = accumulated[0]
            if self.penalized:
                direction = (sources or (self.D.get(*plan.planes(k)),))[0]
                if self.smooth2:
                    z0, z1 = plan.planes(k)
                    value[: z1 - z0, :, :] += self.smoothing(k, direction, halo)
                    self.edge_energy += self.edges(k, direction, halo)
                if self.damp2:
                    direction *= self.damp2
                    value += direction
            self.W.put(*plan.planes(k), value)

        mean, read = None, source
        ahead = self._prefetch(self.G) if beta is None else self._prefetch(self.G, self.D)
        if self.statistics is not None:
            # Update D exactly once, then reread it for the centered normal pass.
            mean = self.statistics.project(source, prefetch=ahead)
            stats["energy"] = self.statistics.outside_pixels * self.total(mean)
            ahead = self._prefetch(self.D)

            def read(k: int) -> tuple[np.ndarray | CuPyValue]:
                return (self.D.get(*plan.planes(k)),)

        self.sweep.run(
            self.swept, source=read, finish=finish, sink=sink,
            transposed=0 if final else None, prefetch=ahead, keep=self.keep,
        )  # fmt: skip
        return stats["energy"], stats["direction"]

    def iterate_plane(self, z: int) -> SlabArray:
        """Plane ``z`` of the iterate on the device."""
        return self.X.view(z, z + 1)

    def _prefetch(self, *volumes: HostVolume) -> Callable[[int], None]:
        """A callback starting to read slab ``k`` of each volume."""

        def start(k: int) -> None:
            for volume in volumes:
                volume.prefetch(*self.plan.planes(k))

        return start

    def update(
        self, alpha: np.float32, old_gamma: float, *, final: bool
    ) -> tuple[float, bool, float]:
        """``x += alpha d``, ``g -= alpha w``; return ``||g||²``, voxel roundoff and ``||x||²``.

        A ``final`` update leaves g, and returns ``old_gamma`` for its norm.
        """
        gamma, roundoff, size = old_gamma if final else 0.0, True, 0.0
        volumes = (self.D, self.X) if final else (self.D, self.X, self.W, self.G)
        ahead = self._prefetch(*volumes)
        for k in range(self.plan.count):
            z0, z1 = self.plan.planes(k)
            if k + 1 < self.plan.count:
                ahead(k + 1)
            step = self.D.view(z0, z1)
            step *= alpha
            current = self.X.view(z0, z1)
            current += step
            roundoff &= not self.moves(step, current)
            del step
            size += self.total(current)
            self.X.put(z0, z1, current)
            del current
            if not final:
                applied = self.W.view(z0, z1)
                applied *= alpha
                residual = self.G.view(z0, z1)
                residual -= applied
                del applied
                gamma += self.total(residual)
                self.G.put(z0, z1, residual)
                # Do not retain completed slabs across the next upload.
                del residual
        return gamma, roundoff, size

    def start(self, saves: checkpoint.Loop) -> _Scalars:
        """The loop's state: at the start, or as ``saves`` last kept it."""
        if saves.saved is None:
            gamma, _ = self.gradient()
            return _Scalars(gamma, gamma, None, 0, 0, not np.isfinite(gamma), False, True)
        arrays = saves.saved.arrays
        for volume, values in zip((self.X, self.G, self.D), arrays[:3], strict=True):
            volume.restore(values)
        self.held.restore(arrays[3:])
        self.zero = False
        return saves.saved.scalars(_Scalars)

    def save(self, saves: checkpoint.Loop, scalars: _Scalars) -> None:
        """Keep the loop's volumes and held-out residual with ``scalars``."""
        volumes = (self.X.contents(), self.G.contents(), self.D.contents())
        saves.save((*volumes, *self.held.saved()), scalars)

    def run(self, backend: Backend) -> CGLSReport:
        """Iterate as the resident streamed solver does; return its record."""
        with checkpoint.loop() as saves:
            cfg = self.cfg
            start = self.start(saves)
            gamma, first, beta = start.gamma, start.first, start.beta
            count, recomputations = start.count, start.recomputations
            state = _Flags(start.failed, start.roundoff, start.verified)
            initial_norm = float(np.sqrt(first))
            assert cfg.tolerance is not None
            assert cfg.iterations is not None
            threshold = cfg.absolute_tolerance + cfg.tolerance * initial_norm
            while (
                count < cfg.iterations
                and gamma > threshold**2
                and not (state.failed or state.roundoff)
            ):
                progress.check_canceled()
                # The update that spends the budget ends the solve: skip its normal residual.
                final = count + 1 >= cfg.iterations
                energy, direction_norm2 = self.normal(beta, final=final)
                denominator = (
                    energy
                    + float(self.damp2) * direction_norm2
                    + float(self.smooth2) * self.edge_energy
                )
                if not np.isfinite(denominator) or denominator <= 0:
                    state.failed = True
                    break
                alpha = np.float32(gamma / denominator)
                if not self.held.accepts(alpha):  # the held-out views would fit worse: stop
                    break
                gamma_new, state.roundoff, size = self.update(alpha, gamma, final=final)
                verify = not final and (
                    state.roundoff
                    or float(alpha) ** 2 * direction_norm2 <= _EPS**2 * size
                    or gamma_new <= threshold**2
                    or (((count + 1) % 16 == 0 or beta is None) and gamma_new <= _EPS * first)
                )
                restart = False
                if verify:
                    restart, gamma_new = self.verify(gamma, gamma_new, threshold, state)
                    recomputations += 1
                count += 1
                if (task := progress.for_unit("iterations")) is not None:
                    residual = gamma_new if np.isfinite(gamma_new) else gamma
                    norm = {Metric.normal_residual_norm.name: float(np.sqrt(residual))}
                    self.problem.completed(task.advance, count, {} if final else norm)
                progress.preview(lambda: self.X.preview(self.plan.grid))
                if not np.isfinite(gamma_new):
                    state.failed = True
                    break
                beta = None if restart else gamma_new / gamma
                gamma = gamma_new
                # The last update keeps the previous norm and its verification.
                state.verified = state.verified if final else verify
                if not final and saves.due():
                    flags = (state.failed, bool(state.roundoff), bool(state.verified))
                    self.save(saves, _Scalars(gamma, first, beta, count, recomputations, *flags))
            if count:
                progress.preview(lambda: self.X.preview(self.plan.grid), final=True)
            return self.record(
                gamma, threshold, initial_norm, count, recomputations, state, backend
            )

    def verify(
        self, gamma: float, gamma_new: float, threshold: float, state: _Flags
    ) -> tuple[bool, float]:
        """Recompute the normal residual; return whether to restart and its norm²."""
        exact, gap = self.gradient()
        limited = self.bounded()
        candidate = gamma_new <= threshold**2
        restart = candidate or state.roundoff or limited or gap > 0.01 * gamma_new
        stalled = precision_stalled(exact, gamma, state.verified, limited)
        state.roundoff = state.roundoff or bool(stalled)
        return restart, exact

    def record(
        self,
        gamma: float,
        threshold: float,
        initial_norm: float,
        count: int,
        recomputations: int,
        state: _Flags,
        backend: Backend,
    ) -> CGLSReport:
        """The resident solvers' record, plus the slab depth and device traffic."""
        assert self.cfg.iterations is not None
        return {
            **stopping_record(
                count=count,
                budget=self.cfg.iterations,
                gamma=gamma,
                first_norm=initial_norm,
                tolerance=threshold,
                failed=state.failed,
                roundoff=state.roundoff,
                verified=state.verified,
                recomputations=recomputations,
                margin=self.held.margin,
            ),
            "interpolation": "linear",
            "views_per_batch": self.sweep.batch,
            "formulation": "host_normal_equations",
            "data_term": self.cfg.data_term,
            "background_unresolved": self.cfg.data_term == "per_view_contrast",
            "damping": float(self.cfg.damping),
            "gradient_damping": float(self.cfg.gradient_damping),
            "host_slabs": True,
            "slices_per_batch": self.plan.depth,
            "bytes_to_device": self.problem.engine.traffic["to_device"],
            "bytes_to_host": self.problem.engine.traffic["to_host"],
            "projector_backend": backend,
        }
