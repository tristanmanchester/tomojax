"""Active pose coordinates and the shared calibration border.

The optimizer stores local coordinates once per view and global coordinates
once per scan. Projector batches receive rows with the global coordinates
broadcast; scores apply the transpose of that broadcast. Held parameters do
not have columns or entries in the linear system.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, get_args

import jax
import jax.numpy as jnp
import numpy as np

from tomojax._parameters import Fit
from tomojax.core.poses import posed
from tomojax.errors import InvalidParameter

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from tomojax.core.geometry.base import Detector

type CalibrationCorrections = dict[str, float | tuple[float, float]]

_NAMES: tuple[Fit, ...] = get_args(Fit.__value__)


def parse_fit(fit: str | tuple[str, ...]) -> tuple[Fit, ...]:
    """Validate the public parameter selection and put it in a stable order."""
    names = (fit,) if isinstance(fit, str) else fit
    if not isinstance(names, tuple) or not names or any(not isinstance(n, str) for n in names):
        raise InvalidParameter("fit", "fit must be a name or a nonempty tuple of parameter names")
    if len(set(names)) != len(names) or any(n not in _NAMES for n in names):
        raise InvalidParameter(
            "fit", "fit names are center, tilt, roll, translations and rotations; no duplicates"
        )
    return tuple(n for n in _NAMES if n in names)


class Parameters:
    """One compact state and its per-view projector coordinates.

    Local columns retain the full pose table's order: alpha, beta, phi, x, z,
    and y for a cone. Rotations are the axis's two wobble components, alpha and
    beta: each view's angle about the rotation axis (phi) is taken as recorded,
    since stage encoders give it and errors in it are rare. Global columns are
    center u/v, tilt and roll, restricted
    to ``fit``. Center coordinates are native pixels. Global angles use
    ``lever`` pixels per radian, independently of the working resolution.
    """

    def __init__(
        self, views: int, fit: str | tuple[str, ...], *, cone: bool = False, lever: float = 1.0
    ) -> None:
        self.n, self.fit, self.cone, self.lever = views, parse_fit(fit), bool(cone), float(lever)
        self.full_dofs = 6 if cone else 5
        self.local = ((0, 1) if "rotations" in self.fit else ()) + (
            tuple(range(3, self.full_dofs)) if "translations" in self.fit else ()
        )
        self.translation_columns = tuple(i for i, dof in enumerate(self.local) if dof >= 3)
        self.globals = (
            (("center_u", "center_v") if cone else ("center_u",)) if "center" in self.fit else ()
        ) + tuple(name for name in ("tilt", "roll") if name in self.fit)
        self.nlocal, self.nglobal = len(self.local), len(self.globals)
        self.k = self.nlocal + self.nglobal
        self.local_size = self.n * self.nlocal
        self.size = self.local_size + self.nglobal

    def starting_state(self, center: float) -> np.ndarray | None:
        """Start the shared center coordinate at its measured correction, in native pixels."""
        if "center_u" not in self.globals:
            return None
        state = np.zeros(self.size, np.float64)
        state[self.local_size] = center
        return state

    def expand(self, state: jax.Array | np.ndarray) -> jax.Array:
        """Broadcast the shared border into ``(views, columns)`` projector rows."""
        state = jnp.asarray(state).reshape(self.size)
        local = state[: self.local_size].reshape(self.n, self.nlocal)
        shared = jnp.broadcast_to(state[self.local_size :], (self.n, self.nglobal))
        return jnp.concatenate([local, shared], axis=1)

    def reduce_score(self, rows: jax.Array | np.ndarray) -> jax.Array:
        """The exact transpose of :meth:`expand`, including a sum over shared columns."""
        rows = jnp.asarray(rows).reshape(self.n, self.k)
        return jnp.concatenate(
            [rows[:, : self.nlocal].reshape(-1), jnp.sum(rows[:, self.nlocal :], axis=0)]
        )

    def physical(
        self, state: np.ndarray, scales: NDArray[np.floating]
    ) -> tuple[np.ndarray, CalibrationCorrections]:
        """Return local poses in radians/lengths and global pixel/degree corrections."""
        state = np.asarray(state, np.float64).reshape(self.size)
        table = np.zeros((self.n, 6), np.float64)
        scale = np.broadcast_to(np.asarray(scales), (self.n, self.full_dofs))
        if self.nlocal:
            table[:, self.local] = (
                state[: self.local_size].reshape(self.n, self.nlocal) * scale[:, self.local]
            )
        shared = dict(zip(self.globals, state[self.local_size :], strict=True))
        corrections = {}
        if "center_u" in shared:
            corrections["center"] = (
                (float(shared["center_u"]), float(shared["center_v"]))
                if self.cone
                else float(shared["center_u"])
            )
        for name in ("tilt", "roll"):
            if name in shared:
                corrections[name] = float(np.rad2deg(shared[name] / self.lever))
        return table, corrections

    def geometry(
        self,
        nominal: jax.Array,
        rows: jax.Array,
        scales: jax.Array,
        *,
        detector: Detector,
        native: tuple[float, float],
        frames: jax.Array | None = None,
        detector_roll: float = 0.0,
        detector_pivot: tuple[float, float] | None = None,
    ) -> tuple[jax.Array, jax.Array | None]:
        """Map parameter rows to physical poses and detector frames.

        Positive tilt leans the rotation axis towards the beam: a lab-frame
        ``Rx(-tilt)`` applied to the nominal orientation. Positive roll rotates
        detector u towards v. Detector center increments are lab x/z lengths,
        matching ``Detector.center``; they never move a cone's source.

        Parallel rays use the inverse detector-frame transform on the poses,
        which is exactly the same ray map as a rolled detector lattice. The
        pivot is the original detector center, including when high-side pixels
        were cropped before binning. Cone frames retain their source and move
        their actual detector center and pixel directions.
        """
        full = jnp.zeros((len(rows), self.full_dofs), rows.dtype)
        if self.nlocal:
            full = full.at[:, jnp.asarray(self.local)].set(rows[:, : self.nlocal])
        shared = {name: rows[:, self.nlocal + i] for i, name in enumerate(self.globals)}
        zero = jnp.zeros(len(rows), rows.dtype)
        if "tilt" in shared:
            angle = shared["tilt"] / self.lever
            c, s, one = jnp.cos(angle), jnp.sin(angle), jnp.ones_like(angle)
            rx = jnp.stack([one, zero, zero, zero, c, s, zero, -s, c], axis=-1).reshape(-1, 3, 3)
            nominal = nominal.at[:, :3, :3].set(
                jnp.matmul(rx, nominal[:, :3, :3], precision=jax.lax.Precision.HIGHEST)
            )
        poses = posed(nominal, full, scales)
        center_u = shared.get("center_u", zero) * native[0]
        center_v = shared.get("center_v", zero) * native[1]
        angle = shared.get("roll", zero) / self.lever
        pivot = detector.center if detector_pivot is None else detector_pivot
        if not any(name in shared for name in ("center_u", "center_v", "roll")) and (
            frames is not None or detector_roll == 0
        ):
            return poses, frames
        if frames is not None:
            frame = jnp.broadcast_to(frames, (len(rows), 4, 3))
            u, v = frame[:, 1], frame[:, 2]
            c, s = jnp.cos(angle)[:, None], jnp.sin(angle)[:, None]
            new_u, new_v = c * u + s * v, -s * u + c * v
            offset_u, offset_v = detector.center[0] - pivot[0], detector.center[1] - pivot[1]
            center = frame[:, 0] + (new_u - u) * offset_u + (new_v - v) * offset_v
            center += jnp.stack([center_u, zero, center_v], axis=-1)
            return poses, frame.at[:, 0].set(center).at[:, 1].set(new_u).at[:, 2].set(new_v)
        angle += jnp.deg2rad(jnp.asarray(detector_roll, rows.dtype))
        c, s, one = jnp.cos(angle), jnp.sin(angle), jnp.ones_like(angle)
        inverse_roll = jnp.stack([c, zero, s, zero, one, zero, -s, zero, c], axis=-1).reshape(
            -1, 3, 3
        )
        center = jnp.stack([pivot[0] + center_u, zero, pivot[1] + center_v], axis=-1)
        translation = jnp.einsum(
            "nij,nj->ni",
            inverse_roll,
            poses[:, :3, 3] - center,
            precision=jax.lax.Precision.HIGHEST,
        ) + jnp.asarray([pivot[0], 0.0, pivot[1]], rows.dtype)
        poses = poses.at[:, :3, :3].set(
            jnp.matmul(inverse_roll, poses[:, :3, :3], precision=jax.lax.Precision.HIGHEST)
        )
        return poses.at[:, :3, 3].set(translation), None
