"""Schedule independent passes of the joint objective without regrouping FP32 sums."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import jax

from tomojax.core.devices import announce, block_fits, place_arrays
from tomojax.errors import device_out_of_memory

from ._schur import batch_split

if TYPE_CHECKING:
    from tomojax._typed_arrays import Device

    from ._operators import Operators
    from ._stacks import ArrayStack


class DetectorPasses:
    """Immutable measurements for a pass that can overlap another pass on the primary GPU."""

    def __init__(self, ops: Operators, y: ArrayStack, precision: ArrayStack | None) -> None:
        self.y, self.precision = y, precision
        self.device: Device | None = None
        split = batch_split(ops)
        # Logical CPU devices share the same host cores. Moving a pass there
        # would also compile it with different input placement and FP fusion.
        if split is None or split.first.platform != "gpu":
            return
        device: Device = split.mesh.devices.flat[1]
        stats = device.memory_stats()
        size = y.data.nbytes + (precision.data.nbytes if precision is not None else 0)
        if stats and not block_fits(size + 32 * 2**20, stats):
            return
        try:
            self.y, self.precision = place_arrays((y, precision), device)
            _ = self.y.data.block_until_ready()
            if self.precision is not None:
                _ = self.precision.data.block_until_ready()
        except (RuntimeError, MemoryError) as err:
            if not device_out_of_memory(err):
                raise
            self.y, self.precision = y, precision
        else:
            self.device = device

    def evaluate[T](
        self,
        function: Callable[..., T],
        q: jax.Array,
        x: jax.Array,
        *settings: float,
    ) -> T:
        """Evaluate a whole scan in acquisition order, returning the result to the owning device."""
        if self.device is None:
            return function(q, x, self.y, self.precision, *settings)
        poses, volume = place_arrays((q, x), self.device)
        result = function(poses, volume, self.y, self.precision, *settings)
        announce((self.device,))
        return place_arrays(result, next(iter(x.devices())))

    def common_images(self, ops: Operators, q: jax.Array, out: jax.Array) -> jax.Array:
        """Accumulate the two shared image rows while the primary device linearizes the poses."""
        assert self.device is not None
        poses = place_arrays(q, self.device)
        images: jax.Array = ops.common_images(poses, self.precision, None)
        announce((self.device,))
        return place_arrays(images, next(iter(out.devices())))


def line_search[Image, Pose](
    trial: Callable[[float, float], tuple[float | jax.Array, Image, Pose]],
    f: float,
    gx_dx: float,
    gp_dc: float,
) -> tuple[float, float, tuple[float, Image, Pose]] | None:
    """Dispatch independent pose fractions before comparing their true objectives.

    Compare the full, held and half pose steps and a parabolic interpolant for
    each image step. Backtrack until the best trial satisfies Armijo.
    """
    for ls in range(10):
        a = 0.5**ls
        tries = {b: trial(a, b) for b in (1.0, 0.0, 0.5)}
        values = {b: float(t[0]) for b, t in tries.items()}
        f1, f0, fh = values[1.0], values[0.0], values[0.5]
        curvature, slope = 2 * (f1 + f0 - 2 * fh), 4 * fh - f1 - 3 * f0
        if curvature > 0:
            vertex = min(1.0, max(0.0, -slope / (2 * curvature)))
            if min(abs(vertex - t) for t in tries) > 0.01:
                tries[vertex] = trial(a, vertex)
                values[vertex] = float(tries[vertex][0])
        beta = min(values, key=lambda t: (values[t], t))
        derivative = gx_dx + beta * gp_dc
        if derivative < 0 and values[beta] <= f + 1e-4 * a * derivative:
            _, image, pose = tries[beta]
            return a, beta, (values[beta], image, pose)
    return None
