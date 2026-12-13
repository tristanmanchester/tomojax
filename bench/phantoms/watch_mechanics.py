"""Planar kinematics for Calibre 11.5. Millimetres, seconds and radians.

The going train is constrained by a pin-wheel escapement. Positive rotation
about z is clockwise as seen from the dial. The barrel arbor is held by the
click during a run. The barrel drum turns independently around that arbor.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import asin, atan2, cos, pi, radians, sin, sqrt, tan, tau

import numpy as np


def direction(a: float) -> np.ndarray:
    """Unit vector in the movement plane."""
    return np.array([cos(a), sin(a)])


CENTER = np.zeros(2)
BARREL = np.array([0.0, 5.76])
THIRD = 4.05 * direction(radians(-45))
FOURTH = THIRD + 3.40 * direction(radians(-75))
ESCAPE = FOURTH + 2.975 * direction(radians(-165))
PALLET = ESCAPE - [2.55, 0]
BALANCE = PALLET - [3.30, 0]
CROWN = BARREL + 5.73 * direction(radians(195))
WINDER = np.array([CROWN[0] - sqrt((5.73 * 80 / 96) ** 2 - CROWN[1] ** 2), 0.0])
MOON = np.array([0.0, 5.84])
TIME = (10, 9, 43)
START = TIME[0] * 3600 + TIME[1] * 60 + TIME[2]

PRESSURE = radians(27)
TRIM = 0.025  # tangential reduction of each tooth thickness in modules


def teeth(count: int, module: float) -> np.ndarray:
    """Full-depth involutes. The 10-leaf pinions set the minimum pressure angle."""
    pitch = count / 2
    base = pitch * cos(PRESSURE)
    root, tip = pitch - 1.25, pitch + 1
    # Roll out a taut line from the base circle. Below it the flank is radial.
    roll = np.linspace(sqrt(max(0, (root / base) ** 2 - 1)), sqrt((tip / base) ** 2 - 1), 24)
    r = base * np.hypot(1, roll)
    half = (pi / 2 - TRIM) / count + tan(PRESSURE) - PRESSURE - (roll - np.arctan(roll))
    if root < base:
        r = np.r_[root, r]
        half = np.r_[half[0], half]
    flank = r * np.exp(-1j * half)
    crest = tip * np.exp(1j * np.linspace(-half[-1], half[-1], 5)[1:-1])
    gap = root * np.exp(1j * np.linspace(half[0], tau / count - half[0], 6)[1:-1])
    tooth = np.r_[flank, crest, flank[::-1].conj(), gap]
    outline = module * np.outer(np.exp(1j * np.arange(count) * tau / count), tooth).ravel()
    return np.column_stack((outline.real, outline.imag))


@dataclass(frozen=True)
class Gear:
    """Spur profile on a named arbor, with its axial limits and assembly phase."""

    shaft: str
    count: int
    module: float
    z: tuple[float, float]
    phase: float

    def outline(self) -> np.ndarray:
        """Tooth vertices in the unrotated wheel frame."""
        return teeth(self.count, self.module)


# Each shaft carries all its listed wheels and pinions. Idlers retain their
# phase at the second mesh, including the two branches of the hour wheel.
AXES = {
    "barrel": BARREL,
    "center": CENTER,
    "third": THIRD,
    "fourth": FOURTH,
    "escape": ESCAPE,
    "pallet": PALLET,
    "balance": BALANCE,
    "winding": CROWN,
    "winder": WINDER,
    "ratchet": BARREL,
    "motion": np.array([-3.0, 0.0]),
    "hour": CENTER,
    "transfer": FOURTH / 2,
    "sweep": CENTER,
    "date": CENTER,
    "moon": MOON,
}
GEARS: dict[str, Gear] = {}
MESHES: list[tuple[str, str]] = []
# Turns per hour. Winding is a separate input, locked during timekeeping.
RATES = {"barrel": -1 / 7}
# Per radian of stem rotation. The 1:1 bevel pair reverses direction.
WINDING = {"winder": -1.0}


def pair(a: str, b: str, first: str, second: str, n: int, m: int, z: tuple[float, float]) -> None:
    """Place a follower on the driven flank and propagate the signed speed ratio."""
    delta = AXES[second] - AXES[first]
    angle = atan2(delta[1], delta[0])
    module = float(2 * np.linalg.norm(delta) / (n + m))
    if a not in GEARS:
        GEARS[a] = Gear(first, n, module, z, angle)
    driver = GEARS[a]
    # At zero load the opposite tooth is centred in a gap. Take up both
    # flanks' backlash in the direction in which the driver pushes.
    rates = WINDING if first in WINDING else RATES
    sense = 1 if rates[first] > 0 else -1
    phase = angle + pi + (pi - n * (driver.phase - angle) + sense * 2 * TRIM) / m
    GEARS[b] = Gear(second, m, module, z, phase)
    MESHES.append((a, b))
    rates[second] = -rates[first] * n / m


pair("barrel drum", "center pinion", "barrel", "center", 84, 12, (3.05, 3.50))
pair("center wheel", "third pinion", "center", "third", 80, 10, (3.75, 3.95))
pair("third wheel", "fourth pinion", "third", "fourth", 75, 10, (3.05, 3.25))
pair("fourth wheel", "escape pinion", "fourth", "escape", 75, 10, (2.80, 3.00))
pair("winding pinion", "crown wheel", "winder", "winding", 44, 36, (5.30, 5.56))
pair("crown wheel", "ratchet wheel", "winding", "ratchet", 36, 60, (5.30, 5.56))
pair("cannon pinion", "motion wheel", "center", "motion", 12, 36, (-0.35, -0.21))
pair("motion pinion", "hour wheel", "motion", "hour", 12, 48, (-0.56, -0.42))
pair("seconds wheel", "seconds idler", "fourth", "transfer", 36, 36, (-0.98, -0.84))
pair("seconds idler", "sweep wheel", "transfer", "sweep", 36, 36, (-0.98, -0.84))


@dataclass(frozen=True)
class Indexer:
    """Radial slots on the inside of the date ring and outside of the moon disc."""

    name: str
    count: int
    distance: float
    inside: bool

    @property
    def throw(self) -> float:
        """Crank radius for tangency at the two ends of engagement."""
        return self.distance * sin(pi / self.count)

    @property
    def direction(self) -> float:
        """Sign of the driven disc relative to the crank."""
        return 1 if self.inside else -1

    @property
    def axis(self) -> float:
        """Azimuth from the disc centre to the crank axis."""
        offset = AXES[self.name + " drive"] - AXES[self.name]
        return atan2(offset[1], offset[0])

    def pin_angle(self, time: float | np.ndarray) -> float | np.ndarray:
        """Azimuth of the crank pin about its own shaft."""
        return self.axis + (0 if self.inside else pi) + tau * (START + time) / 86400

    def advance(self, time: float | np.ndarray) -> float | np.ndarray:
        """Absolute disc angle from the pin's azimuth, held between engagements."""
        turns = (START + time) / 86400
        day = np.floor(turns + 0.5)
        half = pi / self.count
        sweep = pi / 2 + self.direction * half
        phi = np.clip(tau * (turns - day), -sweep, sweep)
        trace = self.distance + self.direction * self.throw * np.exp(1j * phi)
        return self.direction * (2 * day - 1) * half + np.angle(trace)


DATE = Indexer("date", 31, 11.25, True)
LUNAR = Indexer("moon", 59, 5.18, False)
# One common module of 0.15 mm. Locate the lunar pin by intersecting
# circles about the hour and moon axes.
_y = (7.80**2 + MOON[1] ** 2 - LUNAR.distance**2) / (2 * MOON[1])
for index, idler, pos in (
    (DATE, 45, DATE.distance * direction(radians(-9))),
    (LUNAR, 22, np.array([-sqrt(7.80**2 - _y**2), _y])),
):
    name = index.name
    AXES[name + " drive"] = pos
    AXES[name + " idler"] = pos * (20 + idler) / (60 + 2 * idler)
    pair("calendar pinion", name + " idler", "hour", name + " idler", 20, idler, (-0.77, -0.63))
    pair(
        name + " idler",
        name + " driver",
        name + " idler",
        name + " drive",
        idler,
        40,
        (-0.77, -0.63),
    )


BEAT = pi / 20
BANK = 0.062
PIN_RADIUS = 0.044
PIN_CIRCLE = 2.16
PIN_PHASE = pi - 3.5 * BEAT
LIFT = 0.5
JEWEL = 0.085
HORN = 0.023
REACH = 2.767
AMPLITUDE = radians(235)


def pallet(sign: int) -> np.ndarray:
    """Locking and impulse faces in the lever frame, relative to its arbor.

    In one beat the lever goes from one banking pin to the other. The
    locking faces have draw. The impulse face is tangent to the pin about
    two thirds of a step later, leaving room for drop onto the other stone.
    """

    def pin(stroke: float, advance: float) -> complex:
        theta = pi - (sign * 3.5 + advance) * BEAT
        return (2.55 + PIN_CIRCLE * np.exp(1j * theta)) * np.exp(
            -1j * sign * BANK * (2 * stroke - 1)
        )

    p, q = pin(0, 0), pin(0.83, 0.66)
    normal = sign * p / abs(p) * np.exp(-0.12j)
    lock = p + PIN_RADIUS * normal
    corner = lock - 0.027j * normal
    tangent = (q - corner) / abs(q - corner)
    tip = q + PIN_RADIUS * 1j * tangent * np.exp(1j * asin(PIN_RADIUS / abs(q - corner)))
    back = (
        [tip - 0.21 + 0.20j, 0.14 + 1.49j, 0.14 + 1.24j]
        if sign > 0
        else [tip - 0.19 - 0.10j, 0.15 - 0.99j, 0.15 - 1.28j]
    )
    return np.array([lock + 0.04j * normal, corner, tip, *back])


def contact(sign: int, stroke: np.ndarray) -> np.ndarray:
    """First clockwise hit on a rounded offset of the pallet, in half pitches.

    Intersect the pin-centre orbit with each face offset by one pin radius
    and each corner circle. Infinity means the pin has cleared the pallet.
    """
    angle = sign * BANK * (2 * stroke - 1)
    stone = pallet(sign)
    edge = np.roll(stone, -1) - stone
    unit = (edge / abs(edge))[:, None]
    start = stone[:, None] - 2.55 * np.exp(-1j * angle)
    height = (start * unit.conj()).imag - PIN_RADIUS
    along = np.sqrt(np.maximum(0, PIN_CIRCLE**2 - height**2))

    def face(x: np.ndarray) -> np.ndarray:
        length = x - (start * unit.conj()).real
        hit = (length >= 0) & (length <= abs(edge)[:, None]) & (abs(height) <= PIN_CIRCLE)
        return np.where(hit, (x + 1j * height) * unit, np.nan)

    cosine = (PIN_CIRCLE**2 + abs(start) ** 2 - PIN_RADIUS**2) / (2 * PIN_CIRCLE * abs(start))
    arc = np.arccos(np.where(abs(cosine) <= 1, cosine, np.nan))
    corners = np.angle(start)
    azimuth = np.vstack(
        (np.angle(face(along)), np.angle(face(-along)), corners + arc, corners - arc)
    )
    hit = (pi - sign * 3.5 * BEAT - azimuth - angle) / BEAT
    return np.min(np.where(np.isnan(hit), np.inf, (hit + 1) % 40 - 1), axis=0)


def roller(stroke: np.ndarray) -> np.ndarray:
    """Transfer the impulse jewel between the two round-ended fork horns."""
    angle = BANK * (2 * stroke - 1)
    radius = JEWEL + HORN

    def touch(side: int) -> np.ndarray:
        tip = 3.30 + (-REACH + 1j * side * radius) * np.exp(1j * angle)
        cosine = (abs(tip) ** 2 + LIFT**2 - radius**2) / (2 * LIFT * abs(tip))
        return np.angle(tip) - side * np.arccos(np.clip(cosine, -1, 1))

    # The roller unlocks one side, then the opposite horn gives impulse.
    transfer = np.clip((stroke - 0.2) / 0.12, 0, 1)
    return (1 - transfer) * touch(-1) + transfer * touch(1)


# Reflected to the escape arbor, in kg m². Computed from the pin wheel,
# its arbor, the train and the sweep hand using sum(I_i * (w_i/w_e)^2).
TRAIN_INERTIA = 1.231e-11
BARREL_TORQUE = 1.5e-3  # assumed N m at this state of wind
EFFICIENCY = 0.8


def simulate_beat(
    sign: int, *, amplitude: float = AMPLITUDE, torque: float = BARREL_TORQUE, samples: int = 4801
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the train with unilateral pallet contacts through one lift.

    The balance prescribes the lever motion. Each time step advances freely
    under the reflected barrel torque until a pallet constrains the pin.
    A perfectly inelastic impact matches its speed to the moving boundary.
    Return seconds, stroke fraction, travel in radians and contact impulse
    in N m s. Both banks include dwell to catch a late landing.
    """
    t = np.linspace(-0.012, 0.012, samples)
    grid = np.linspace(0, 1, 4097)
    stroke = np.interp(amplitude * np.sin(5 * pi * t), -roller(grid), grid)
    limit = BEAT * np.minimum(contact(sign, stroke), 1 + contact(-sign, 1 - stroke))
    dt = t[1] - t[0]
    acceleration = torque * EFFICIENCY * RATES["barrel"] / RATES["escape"] / TRAIN_INERTIA
    travel = np.zeros_like(t)
    impulse = np.zeros_like(t)
    velocity = 0.0
    for i in range(1, len(t)):
        free = travel[i - 1] + velocity * dt + 0.5 * acceleration * dt**2
        velocity += acceleration * dt
        travel[i] = min(free, limit[i])
        if free > limit[i]:
            constrained = (limit[i] - travel[i - 1]) / dt
            impulse[i] = TRAIN_INERTIA * (velocity - constrained)
            velocity = constrained
    return t, stroke, travel, impulse


# At the static scan pose the lever is midway through its forward stroke.
REST = float(contact(1, np.array([0.5]))[0])
PIN_PHASE -= BEAT * REST
SPACER = 1.22
FINGER = 0.055

MITRE = 20


def bevel() -> np.ndarray:
    """Straight mitre gear, one cross section on the unit sphere.

    Unwind a great-circle arc of length t from the base cone. Its endpoint
    has colatitude acos(cos(base) cos(t)). Equal cone distances on both
    gears give a common apex for the entire tooth width.
    """
    pitch = pi / 4
    scale = 2 * sin(pitch) / MITRE
    base = asin(sin(pitch) * cos(PRESSURE))

    def roll(angle: float) -> float:
        return np.arccos(cos(angle) / cos(base))

    def unwind(t: np.ndarray | float) -> np.ndarray:
        return t / sin(base) - np.arctan(np.tan(t) / sin(base))

    t = np.linspace(0, roll(pitch + scale), 32)
    polar = np.r_[pitch - 1.25 * scale, np.arccos(cos(base) * np.cos(t))]
    half = (pi / 2 - TRIM) / MITRE + unwind(roll(pitch)) - np.r_[0, unwind(t)]
    angle = np.r_[
        -half,
        np.linspace(-half[-1], half[-1], 4)[1:-1],
        half[::-1],
        np.linspace(half[0], tau / MITRE - half[0], 6)[1:-1],
    ]
    theta = np.r_[polar, np.full(2, polar[-1]), polar[::-1], np.full(4, polar[0])]
    phi = (angle + np.arange(MITRE)[:, None] * tau / MITRE).ravel()
    theta = np.tile(theta, MITRE)
    return np.column_stack(
        (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
    )


HAIR_WIDTH = 0.028326


def _coil(radius: np.ndarray, theta: np.ndarray, inner: float, outer: float) -> np.ndarray:
    """Preserve the planar strip length while rotating its two anchored ends."""
    u = np.linspace(0, 1, len(radius))

    def length(x: np.ndarray) -> float:
        return np.sum(abs(np.diff(x)))

    length0 = length(radius * np.exp(1j * theta))
    ray = np.exp(1j * (theta + inner * (1 - u) + outer * u))
    # A sine perturbation vanishes at the anchors. Its mean is 2/pi.
    basis = np.sin(pi * u)
    for _ in range(5):
        radius += (
            (length0 - length(radius * ray))
            * pi
            / (2 * (theta[-1] - theta[0] + outer - inner))
            * basis
        )
    z = radius * ray
    return np.column_stack((z.real, z.imag))


def hairspring(angle: float) -> np.ndarray:
    """The collet follows the balance while the outer stud stays fixed."""
    u = np.linspace(0, 1, 2001)
    return BALANCE + _coil(0.555 + 2.98 * u, tau * 12.5 * u + 0.6, angle, 0)


def mainspring(angle: float) -> np.ndarray:
    """Partly wound spring, packed near the arbor and the rotating barrel wall."""
    turns = np.linspace(0, 16, 16 * 200)
    pitch = 0.112 + 0.273 * np.exp(-(((turns - 6.5) / 2.6) ** 2))
    r = np.r_[0, np.cumsum((pitch[1:] + pitch[:-1]) / 2 * np.diff(turns))]
    return BARREL + _coil(1.34 + r * 3.17 / r[-1], tau * turns + 1.0, 0, angle)


def run(time: np.ndarray) -> dict[str, np.ndarray]:
    """Solve shaft angles at arbitrary times for a prescribed 2.5 Hz balance.

    The lever stays banked outside the lift angle. Inside it, invert the
    roller contact to get the fork angle, then solve the escape pin contact
    and propagate the unwrapped escape displacement back through the train.
    """
    beat = np.floor(5 * time + 0.5)
    sign = 1 - 2 * (beat % 2)
    balance = -AMPLITUDE * np.sin(5 * pi * time)
    local = time - beat / 5
    t, lift, entry, _ = simulate_beat(1)
    _, _, exit_travel, _ = simulate_beat(-1)
    stroke = np.interp(local, t, lift)
    advance = np.where(sign > 0, np.interp(local, t, entry), np.interp(local, t, exit_travel))
    escape = -BEAT * (beat - REST) - advance
    turns = escape / RATES["escape"]
    positions = {shaft: speed * turns for shaft, speed in RATES.items()}
    for index in (DATE, LUNAR):
        positions[index.name] = index.advance(turns * 3600 / tau)
    positions["balance"] = balance
    positions["pallet"] = sign * BANK * (2 * stroke - 1)
    return positions
