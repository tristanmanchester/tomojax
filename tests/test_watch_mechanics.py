"""Contact and timing checks on the profiles used by the Blender watch."""

import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "phantoms"))
import watch_mechanics as w


def _clearance(outline, points):
    # Intersect rays through the mating vertices with the actual flank
    # segments, not a pitch circle or an ideal involute.
    angle = np.unwrap(np.angle(outline))
    azimuth = (np.angle(points) - angle[0]) % math.tau + angle[0]
    idx = np.searchsorted(angle, azimuth) - 1
    a = outline[idx]
    edge = outline[(idx + 1) % len(outline)] - a
    return ((a - points) * edge.conj()).imag / abs(edge)


@pytest.mark.parametrize(("a", "b"), w.MESHES)
def test_spur_contact_through_one_pitch(a, b):
    g, h = w.GEARS[a], w.GEARS[b]
    assert g.module == pytest.approx(h.module)
    assert g.z == h.z
    rates = w.RATES | w.WINDING
    assert rates[g.shaft] * g.count == pytest.approx(-rates[h.shaft] * h.count)
    phase = np.linspace(0, math.tau, 121, endpoint=False)
    offset = complex(*(w.AXES[h.shaft] - w.AXES[g.shaft]))
    # No vertex of either wheel may enter its neighbour. At least one
    # driving flank must stay within the polygonal approximation error.
    gaps = []
    for driver, follower, d, t in ((g, h, offset, phase), (h, g, -offset, -phase)):
        source = driver.outline() @ np.array([1, 1j])
        target = follower.outline() @ np.array([1, 1j])
        x = source[None, :] * np.exp(1j * (driver.phase + t[:, None] / driver.count)) - d
        row, col = np.nonzero(abs(x) <= abs(target).max() + 0.004)
        mate = x[row, col] * np.exp(-1j * (follower.phase - t[row] / follower.count))
        gap = np.full(len(t), np.inf)
        np.minimum.at(gap, row, _clearance(target, mate))
        gaps.append(gap)
    nearest = np.minimum(*gaps)
    assert nearest.min() >= -1e-10
    assert nearest.max() < 0.0002


def test_mitre_contact():
    # Project both spherical tooth traces onto the plane z=1 of the upright
    # gear. The rays forming the bevel teeth are straight through the apex.
    x, y, z = w.bevel().T
    target = (x + 1j * y) / z
    for phase in np.linspace(0, math.tau / w.MITRE, 121):
        other = (x + 1j * y) * np.exp(1j * phase)
        near = other.real > 0.58
        points = (-z[near] + 1j * other.imag[near]) / other.real[near]
        azimuth = math.pi + (math.pi + 2 * w.TRIM) / w.MITRE - phase
        gap = _clearance(target, points * np.exp(-1j * azimuth))
        assert -1e-10 <= gap.min() < 0.0002


def _gap(vertices, points):
    """Minimum distances from pin centres to every edge of a pallet."""
    edge = np.roll(vertices, -1) - vertices
    delta = points[..., None] - vertices
    along = np.clip((delta / edge).real, 0, 1)
    return abs(delta - along * edge).min(axis=-1)


@pytest.mark.parametrize("sign", [-1, 1])
def test_unlock_impulse_drop_lock(sign):
    t, stroke, travel, impulse = w.simulate_beat(sign)
    assert travel.min() < 0  # recoil under draw
    assert travel[-1] == pytest.approx(w.BEAT)
    assert (impulse >= 0).all()
    assert impulse[(stroke > 0.35) & (stroke < 0.8)].sum() > 0
    assert np.any((impulse == 0) & (stroke > 0.85))
    # Reconstruct the two-dimensional paths independently of the contact solver.
    lever = sign * w.BANK * (2 * stroke - 1)
    phi = math.pi - 3.5 * sign * w.BEAT - travel
    pins = 2.55 + w.PIN_CIRCLE * np.exp(1j * (phi[:, None] + 2 * w.BEAT * np.arange(20)))
    pins *= np.exp(-1j * lever[:, None])
    for side in (-1, 1):
        gap = _gap(w.pallet(side), pins).min(axis=1) - w.PIN_RADIUS
        assert gap.min() >= -1e-9
        assert gap[0 if side == sign else -1] == pytest.approx(0, abs=1e-9)
        jewel = (
            -3.30 + w.LIFT * np.exp(-1j * sign * w.AMPLITUDE * np.sin(5 * math.pi * t))
        ) * np.exp(-1j * lever)
        tip = -w.REACH + 1j * side * (w.JEWEL + w.HORN)
        assert abs(jewel - tip).min() == pytest.approx(w.JEWEL + w.HORN, abs=1e-8)
    fine = w.simulate_beat(sign, samples=9601)[2]
    assert np.max(abs(fine[::2] - travel)) < 0.0005


def test_hands_and_indexing():
    # Compare locked positions. The two impulse paths are asymmetric.
    t = np.array([0, 0.2, 0.4, 1, 60, 3600, 43200, 86400])
    angles = w.run(t - 0.1)
    for shaft, period in (("center", 3600), ("sweep", 60), ("hour", 43200), ("barrel", -25200)):
        np.testing.assert_allclose(
            angles[shaft] - angles[shaft][0], math.tau * t / period, atol=1e-9
        )
    for index in (w.DATE, w.LUNAR):
        assert angles[index.name][-1] == pytest.approx(index.direction * math.tau / index.count)
        seconds = np.arange(0, 86401, 10)
        advance = index.advance(seconds)
        assert np.min(np.diff(advance) * index.direction) > -1e-12
        pin = complex(*(w.AXES[index.name + " drive"] - w.AXES[index.name]))
        pin = pin + index.throw * np.exp(1j * index.pin_angle(seconds))
        # In the disc frame the pin must follow one straight slot.
        radial = pin * np.exp(
            -1j * (advance + index.axis - index.direction * math.pi / index.count)
        )
        engaged = (abs(pin) >= 11.21) if index.inside else (abs(pin) <= 5.15)
        assert engaged.any()
        assert abs(radial.imag[engaged]).max() < 1e-10


@pytest.mark.parametrize(
    ("shape", "angle", "pivot", "fixed"),
    [
        (w.hairspring, w.AMPLITUDE, w.BALANCE, -1),
        (w.mainspring, 0.0005, w.BARREL, 0),
    ],
)
def test_spring_constraints(shape, angle, pivot, fixed):
    relaxed = shape(0)

    def length(line):
        return np.linalg.norm(np.diff(line, axis=0), axis=1).sum()

    for a in np.linspace(-angle, angle, 25):
        spring = shape(a)
        assert length(spring) == pytest.approx(length(relaxed), abs=1e-8)
        np.testing.assert_allclose(spring[fixed], relaxed[fixed])
        assert np.all(np.diff(np.linalg.norm(spring - pivot, axis=1)) > 0)


def test_drive_torque_controls_drop():
    assert w.WINDING["ratchet"] == pytest.approx(-44 / 60)
    for sign in (-1, 1):
        times = []
        for torque in (0.00075, 0.0015, 0.0025):
            t, _, travel, _ = w.simulate_beat(sign, torque=torque)
            assert travel[-1] == pytest.approx(w.BEAT)
            times.append(t[np.flatnonzero(travel > 0.99 * w.BEAT)[0]])
        assert times[0] > times[1] > times[2]
        assert w.simulate_beat(sign, torque=0)[2][-1] <= 0
