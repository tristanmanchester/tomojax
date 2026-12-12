"""Calibre 11.5, an open-heart wristwatch built around the TomoJAX movement.

    blender -b --factory-startup -P bench/phantoms/watch_case_blender.py -- OUT_DIR

The scan covers the watch head, including the 59-tooth moon disc and 31-day
calendar. As on the bare movement, coordinates are in mm. The face points
towards -z, 12 o'clock towards +y and 3 o'clock towards -x. The date corrector
and moon disc are posed displays, with no automatic advance mechanism.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import bmesh
import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import watch_blender as w

for name in ("steel316", "sapphire", "lume", "rubber", "dial"):
    w.PARTS.setdefault(name, [])

INNER = 14.75  # case bore around the movement's 14.5 mm casing ring
OUTER = 18.2
DIAL = (-0.55, -0.15)
CRYSTAL_R = 14.85
TIME = (10, 9, 43)
DAY = 11
MOON = np.array([0.0, 5.84])
DATE = np.array([-12.0, 0.0])


def lettering(
    name: str,
    text: str,
    xy: np.ndarray,
    size: float,
    z: float,
    *,
    angle: float = 0,
    back: bool = False,
    material: str = "gold",
    tracking: float = 1.15,
) -> None:
    """Raised metal type from Blender's built-in font, including the counters."""
    font = bpy.data.curves.new(name, "FONT")
    font.body = text
    font.size, font.space_character, font.resolution_u = size, tracking, 5
    font.align_x, font.align_y = "CENTER", "CENTER"
    font.extrude = 0.012
    obj = bpy.data.objects.new(name, font)
    bpy.context.scene.collection.objects.link(obj)
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(obj)
    bpy.data.curves.remove(font)
    # The triangulated caps and sidewalls of a converted font have separate vertices.
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)
    sign = 1 if back else -1
    for v in bm.verts:
        x, y, h = v.co
        v.co = (
            *(xy + sign * x * w.d(angle) + y * w.d(angle + math.pi / 2)),
            z + sign * (0.012 + h),
        )
    bm.to_mesh(mesh)
    bm.free()
    part = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(part)
    w.part(name, material, part)


def emblem(center: np.ndarray, radius: float, z: float) -> None:
    """The three slices of the TomoJAX mark, in relief."""
    for k, (low, high) in enumerate(((-1, -0.41), (-0.255, 0.255), (0.41, 1))):
        a, b = math.asin(low), math.asin(high)
        right = w.arc(np.zeros(2), radius, a, b, 40)
        shape = np.vstack((right, right[::-1] * [-1, 1]))
        shape[:, 0] += radius * (0.12 if k != 1 else -0.10)
        w.part(f"signature {k}", "gold", w.prism(shape, z - 0.055, z).moved(center, angle=-0.56))


def hand_direction(fraction: float) -> np.ndarray:
    """Unit direction of a hand a ``fraction`` of the way round the dial."""
    a = math.tau * fraction
    return np.array([-math.sin(a), math.cos(a)])


LUG_X = 11.45  # lug centers either side of a 20 mm strap
YZ_TO_XYZ = np.array(
    [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
)  # a (y, z) outline extruded along x


def side_profile(outline: list[tuple[float, float]], side: int) -> w.Solid:
    """A prism whose (y, z) ``outline`` (y mirrored by ``side``) runs right across the case in x."""
    yz = np.array([(side * y, z) for y, z in outline])
    return w.prism(yz, -30.0, 30.0).turned(YZ_TO_XYZ, np.zeros(3))


def lug(side: int, x: float) -> object:
    """A lug at 12 (``side`` 1) or 6 o'clock, sloping to its tip and curving towards the wrist."""
    root, tip = np.array([x, side * 13.0]), np.array([x, side * 21.1])
    flank = w.bar(root, tip, 3.15, 2.5)
    start = math.atan2(*(flank[1] - tip)[::-1])
    outline = np.concatenate([flank[:2], w.arc(tip, 1.25, start, start + math.pi)[1:-1], flank[2:]])
    obj = w.as_object("lug", w.prism(outline, 0.6, 4.93))
    dial_side = side_profile([(15.6, 0.6), (22.6, 2.1), (22.6, -2.0), (15.6, -2.0)], side)
    wrist = [
        (17.2, 4.93),
        (18.8, 4.86),
        (20.4, 4.65),
        (21.6, 4.25),
        (22.6, 3.8),
        (22.6, 8.0),
        (17.2, 8.0),
    ]
    hole = w.lathe([(0, -1.6), (0.5, -1.6), (0.5, 1.6), (0, 1.6)]).turned(
        w.along(np.array([1.0, 0, 0])), np.array([x, side * 20.0, 3.1])
    )
    w.cut(obj, dial_side, side_profile(wrist, side))
    return w.cut(w.chamfer(obj, 0.23), hole)


def case_middle() -> None:
    """The case middle with its four lugs and their spring-bar holes."""
    profile = [
        (INNER, -0.9),
        (17.55, -0.9),
        (17.95, -0.55),
        (OUTER, 0.4),
        (OUTER, 5.1),
        (17.95, 6.05),
        (17.55, 6.4),
        (INNER, 6.4),
    ]
    middle = w.as_object("case middle", w.lathe(profile))
    w.fuse("case middle", [middle, *(lug(side, x) for side in (1, -1) for x in (LUG_X, -LUG_X))])
    w.part("case middle", "steel316", middle)


def bezel_and_crystal() -> None:
    """Stepped steel bezel with a reeded edge, a gold fillet and a sapphire dome."""
    bezel = [
        (15.15, -0.9),
        (17.53, -0.9),
        (17.69, -1.04),
        (17.69, -1.25),
        (17.24, -1.35),
        (17.24, -1.98),
        (17.44, -2.02),
        (17.44, -2.17),
        (17.31, -2.28),
        (16.15, -2.66),
        (15.22, -2.66),
        (15.05, -2.56),
        (14.47, -2.56),
        (14.35, -2.45),
        (15.15, -2.42),
    ]
    w.part("bezel", "steel316", w.lathe(bezel))
    grip = w.as_object("reeded bezel", w.prism(flutes(144, 17.68, 0.27), -1.965, -1.37))
    w.part("reeded bezel", "steel316", w.cut(grip, w.cylinder(17.255, -2.1, -1.1)))
    w.part(
        "bezel thread",
        "gold",
        w.lathe([(14.52, -2.56), (14.63, -2.68), (14.89, -2.68), (15.03, -2.56)]),
    )
    w.part(
        "inner flange",
        "steel316",
        w.lathe([(14.02, -0.55), (14.4, -1.45), (14.735, -1.45), (14.735, -0.55)]),
    )
    gasket = [(CRYSTAL_R, -2.38), (15.15, -2.38), (15.15, -1.45), (CRYSTAL_R, -1.45)]
    w.part("crystal gasket", "rubber", w.lathe(gasket))
    dome = [(r, -2.36 - 0.22 * (1 - (r / CRYSTAL_R) ** 2)) for r in np.linspace(CRYSTAL_R, 0, 24)]
    crystal = [(0.0, -1.45), (CRYSTAL_R, -1.45), *dome]
    w.part("crystal", "sapphire", w.lathe(crystal))


def caseback() -> None:
    """The caseback ring, its gasket and the sapphire display window."""
    w.part("caseback gasket", "rubber", w.tube(15.3, 16.6, 6.4, 6.55))
    ring = [
        (12.6, 6.55),
        (17.55, 6.55),
        (17.55, 7.05),
        (16.9, 7.55),
        (11.9, 7.55),
        (11.9, 7.4),
        (12.6, 7.4),
    ]  # a lip over the window edge
    back = w.as_object("caseback", w.lathe(ring))
    notches = [
        w.prism(
            w.rounded_bar(16.9 * hand_direction(k / 6), 18.2 * hand_direction(k / 6), 0.45),
            7.2,
            7.8,
        )
        for k in range(6)
    ]
    w.part("caseback", "steel316", w.cut(back, *notches))
    w.part("display window", "sapphire", w.cylinder(12.6, 6.75, 7.4))

    for i, label in enumerate(
        ("TOMOJAX", "29 JEWELS", "11.5", "HAND WOUND", "18000 VPH", "SAPPHIRE")
    ):
        a = (i + 0.5) * math.tau / 6
        lettering(
            "case inscription", label, 14.43 * w.d(a), 1.27, 7.55, angle=a - math.pi / 2, back=True
        )
        q = 14.4 * w.d(a + math.pi / 6)
        w.part("case rivet", "gold", w.cylinder(0.18, 7.55, 7.61, q))
    for r in (12.47, 16.20):
        w.part("case wire", "gold", w.tube(r, r + 0.075, 7.55, 7.59))


def flutes(count: int, radius: float, depth: float) -> np.ndarray:
    """Rounded ribs with a narrow polished land between them."""
    a = np.linspace(0, math.tau, count * 10, endpoint=False)
    return w.polar(radius - depth * (0.5 + 0.5 * np.cos(count * a)) ** 2, a)


def crown() -> None:
    """Scalloped winding crown with a cabochon and gold collar."""
    axis = w.along(np.array([-1.0, 0.0, 0.0]))
    base = np.array([-OUTER + 0.08, 0.0, 2.8])
    neck = w.lathe(
        [
            (0, -3.6),
            (0.45, -3.6),
            (0.45, 0),
            (1.2, 0),
            (1.2, 0.64),
            (2.45, 0.64),
            (2.65, 0.88),
            (0, 0.88),
        ]
    )
    cap = w.lathe([(0, 3.55), (2.72, 3.55), (2.62, 3.79), (2.18, 4.01), (0, 4.01)])
    body = w.prism(flutes(32, 2.93, 0.31), 0.88, 3.55)
    for piece in (neck, body, cap):
        w.part("winding crown", "steel316", piece.turned(axis, base))
    rim = w.lathe([(1.32, 4.01), (1.32, 4.16), (1.46, 4.28), (1.73, 4.28), (1.94, 4.01)])
    stone = w.lathe([(0, 4.01), (1.32, 4.01), (1.32, 4.16), (1.14, 4.32), (0.78, 4.45), (0, 4.51)])
    w.part("crown collar", "gold", rim.turned(axis, base))
    w.part("cabochon", "ruby", stone.turned(axis, base))


def moonphase() -> None:
    """Two embossed moons and a field of stars on a toothed disc."""
    wheel = w.prism(w.ratchet_teeth(59, 5.22, 5.02), -0.092, -0.016)
    w.part("night sky", "steel", wheel.moved(MOON))
    for sign in (-1, 1):
        q = MOON + np.array([0.0, sign * 2.63])
        moon = w.as_object(
            "moon",
            w.lathe(
                [(0, -0.139), (1.69, -0.139), (1.79, -0.116), (1.79, -0.092), (0, -0.092)]
            ).moved(q),
        )
        craters = [
            (-0.55, 0.64, 0.34),
            (-0.98, 0.11, 0.21),
            (-0.32, 0.08, 0.15),
            (0.47, 0.78, 0.28),
            (0.9, 0.47, 0.13),
            (0.23, -0.52, 0.41),
            (0.83, -0.85, 0.18),
            (-0.54, -1.02, 0.16),
        ]
        pits = [
            w.lathe(
                [(0, -0.15), (r, -0.15), (r, -0.139), (0.72 * r, -0.121), (0, -0.121)], n=40
            ).moved(q + np.array([x, y]))
            for x, y, r in craters
        ]
        w.part("moon", "gold", w.cut(moon, *pits))
        # Place the larger stars clear of the two scallops at the horizon.
        stars = (
            (4.44, 26, 0.08),
            (4.39, 36, 0.16),
            (4.10, 39, 0.07),
            (3.77, 47, 0.12),
            (4.38, 50, 0.23),
            (4.05, 57, 0.09),
            (4.46, 63, 0.11),
        )
        for side in (-1, 1):
            for radius, degrees, size in stars:
                p = MOON + radius * w.d(math.radians(degrees) * sign) * [side, 1]
                star = w.polar(size * np.tile([1, 0.25], 4), np.arange(8) * math.pi / 4)
                w.part("star", "gold", w.prism(star, -0.119, -0.092).moved(p))


def apertures(disc: w.Obj) -> None:
    """Cut the scalloped sky, the open heart and the calendar, then fit gold rims."""
    sky = w.Field((-5, 5.7), (5, 10.8), 0.016)
    hills = np.minimum(
        sky.disc(MOON - np.array([2.35, 0]), 2.35), sky.disc(MOON + np.array([2.35, 0]), 2.35)
    )
    phase = np.maximum.reduce((sky.disc(MOON, 4.7), MOON[1] - sky.Y, -hills))
    heart = w.Field((-11.1, -11.1), (11.1, 0), 0.02)
    edge = heart.Y + 0.85 + 0.012 * heart.X**2
    opening = w.smooth_cut(heart.disc(w.CENTER, 10.66), -edge, 2.8)
    opening = w.smooth_cut(opening, heart.disc(w.CENTER, 1.52), 1.6)
    date = w.Field((-13.3, -1), (-10.7, 1))
    window = -w.smooth_union(0.91 - abs(date.X - DATE[0]), 0.865 - abs(date.Y), 0.24)
    for name, field, shape in (
        ("sky", sky, phase),
        ("heart", heart, opening),
        ("calendar", date, window),
    ):
        outer, inner = (max(field.loops(shape - offset), key=len) for offset in (0.16, 0))
        w.cut(disc, w.prism(inner, -0.6, -0.1))
        frame = w.as_object(name, w.prism(outer, -0.63, -0.55))
        w.cut(frame, w.prism(inner, -0.69, -0.51))
        w.part(f"{name} frame", "gold", frame)


def chapter() -> None:
    """The minute track, luminous batons and a double baton at twelve."""
    for r in (13.14, 13.95):
        w.part("chapter line", "gold", w.tube(r, r + 0.052, -0.589, -0.55))
    for k in range(300):
        u = hand_direction(k / 300)
        major, minute = k % 25 == 0, k % 5 == 0
        start = 13.25 if major else 13.39 if minute else 13.67
        width = 0.20 if major else 0.098 if minute else 0.046
        tick = w.prism(w.bar(start * u, 13.85 * u, width), -0.602, -0.55)
        w.part("division", "gold" if major else "lume", tick)
    for hour in range(12):
        if hour == 3:
            continue
        u = hand_direction(hour / 12)
        n = np.array([-u[1], u[0]])
        offsets = (-0.43, 0.43) if hour == 0 else (0.0,)
        for shift in offsets:
            p, q = 10.97 * u + shift * n, 12.98 * u + shift * n
            baton = w.as_object("index", w.prism(w.bar(p, q, 0.50, 0.72), -0.746, -0.55))
            w.part("index", "gold", w.chamfer(baton, 0.08))
            stripe = w.bar(p + 0.25 * u, q - 0.19 * u, 0.21, 0.33)
            w.part("index lume", "lume", w.prism(stripe, -0.775, -0.746))


def dial() -> None:
    """Openworked dial with applied letters, emblem and chapter ring."""
    disc = w.as_object("dial", w.prism(w.circle(14.35), *DIAL))
    apertures(disc)
    w.part("dial", "dial", w.cut(disc, w.cylinder(0.62, -0.6, -0.1)))
    chapter()
    emblem(np.array([0.0, 5.0]), 0.45, DIAL[0])
    lettering("signature", "TOMOJAX", np.array([0.0, 3.71]), 1.16, DIAL[0], tracking=1.28)
    lettering(
        "calibre",
        "CAL.  11.5",
        np.array([0.0, 2.59]),
        0.76,
        DIAL[0],
        tracking=1.17,
        material="lume",
    )


def date_wheel() -> None:
    """A numbered 31-day ring centered on the window at 3 o'clock."""
    ring = w.as_object("date ring", w.prism(w.circle(13.4), -0.101, -0.03))
    w.part(
        "date ring", "steel", w.cut(ring, w.prism(w.ratchet_teeth(31, 11.38, 11.15), -0.2, 0.05))
    )
    for i in range(31):
        a = math.tau * i / 31
        lettering(
            "date",
            str((DAY + i - 1) % 31 + 1),
            -12 * w.d(a),
            1.36,
            -0.101,
            angle=a,
            material="lume",
            tracking=0.96,
        )


def dauphine(direction: np.ndarray, length: float, width: float, tail: float) -> np.ndarray:
    """A dauphine hand's kite outline along ``direction``, widest a third of the way out."""
    n = np.array([-direction[1], direction[0]])
    return np.array(
        [
            -tail * direction,
            width * n + 0.32 * length * direction,
            length * direction,
            -width * n + 0.32 * length * direction,
        ]
    )


def hands() -> None:
    """Hour, minute and seconds hands on their nested pipes."""
    hour, minute, second = TIME
    pipes = [  # z range and radii of the nested pipes: hour wheel, cannon pinion, seconds staff
        ("hour pipe", (-0.95, -0.15), 0.55, 0.32),
        ("cannon pipe", (-1.12, -0.15), 0.30, 0.17),
        ("seconds staff", (-1.27, -0.15), 0.15, 0.0),
    ]
    for name, (z0, z1), r1, r0 in pipes:
        solid = w.tube(r0, r1, z0, z1) if r0 else w.cylinder(r1, z0, z1)
        w.part(name, "steel", solid)
    for name, fraction, length, width, z, bore in (
        ("hour hand", (hour + minute / 60) / 12, 8.6, 0.85, (-0.95, -0.86), 0.56),
        ("minute hand", (minute + second / 60) / 60, 12.9, 0.7, (-1.12, -1.03), 0.31),
    ):
        u = hand_direction(fraction)
        body = w.as_object(name, w.prism(dauphine(u, length, width, 1.2), *z))
        hub = w.cylinder(0.9 if name == "hour hand" else 0.75, *z)
        body = w.fuse(name, [body, hub])
        n = np.array([-u[1], u[0]])
        kite = np.array(
            [
                0.23 * length * u,
                0.42 * length * u - 0.51 * width * n,
                0.88 * length * u,
                0.42 * length * u + 0.51 * width * n,
            ]
        )
        inlay = w.prism(kite, *z)
        w.part(name, "gold", w.cut(body, inlay, w.cylinder(bore, z[0] - 0.01, z[1] + 0.01)))
        w.part(f"{name} lume", "lume", inlay)
    u = hand_direction(second / 60)
    tip = w.prism(w.bar(-1.90 * u, 13.8 * u, 0.12, 0.062), -1.27, -1.21)
    weight = w.tube(0.38, 0.57, -1.27, -1.21, -2.37 * u)
    hub = w.cylinder(0.5, -1.27, -1.21)
    needle = w.fuse("sweep", [tip, weight, hub])
    w.part("sweep", "gold", w.cut(needle, w.cylinder(0.16, -1.28, -1.20)))
    w.part(
        "pivot cap",
        "ruby",
        w.lathe([(0, -1.389), (0.22, -1.389), (0.3, -1.34), (0.3, -1.27), (0, -1.27)]),
    )


def calendar_train() -> None:
    """A two-wheel date corrector. Its finger sits in a gap in the 31-tooth ring."""
    angle = (-4 + 0.88) * math.tau / 31
    driver = 9.18 * w.d(angle)
    idler = driver + 4.2 * w.d(math.radians(130))
    finger = 11.18 * w.d(angle)
    for name, q, teeth, phase, r in (
        ("date driver", driver, 54, w.mesh_angle(driver, idler), 2.27),
        ("date idler", idler, 30, w.gap_angle(idler, driver, 30), 1.11),
    ):
        wheel = w.gear(
            name,
            "brass",
            q,
            (1.64, 1.90),
            w.watch_teeth(teeth, 0.1),
            angle=phase,
            bore=0.19,
            holes=w.crossings(5, 0.51, r, 0.27, 0.145, phase=angle - phase),
        )
        w.part(f"{name} arbor", "steel", w.cylinder(0.18, 1.43, 2.37, q))
        w.part(f"{name} boss", "gold", w.tube(0.19, 0.40, 1.53, 1.64, q))
        w.part(f"{name} pivot", "ruby", w.cylinder(0.17, 1.405, 1.43, q))
        if name == "date driver":
            w.cut(wheel, w.cylinder(0.085, 1.60, 1.94, finger))
            w.part("date finger", "steel", w.cylinder(0.085, -0.136, 1.90, finger))
    # A cantilever on the train post carries both arbors under the date ring.
    post = w.TRAIN_POSTS[1]
    carrier = w.fuse(
        "corrector cock",
        [w.prism(w.rounded_bar(post, q, 0.83), 2.09, 2.35) for q in (driver, idler)],
    )
    w.cut(carrier, *(w.cylinder(0.19, 2.05, 2.4, q) for q in (driver, idler)))
    w.part("corrector cock", "titanium", carrier)


def settings() -> None:
    """Stepped gold chatons on the visible pivot seats on both sides."""
    for q, r in (
        (w.THIRD, 0.71),
        (w.FOURTH, 0.7),
        (w.ESCAPE, 0.58),
        (w.PALLET, 0.56),
        (w.BALANCE, 0.82),
    ):
        seat = w.lathe(
            [(0.29, 0), (0.29, -0.06), (0.37, -0.117), (r - 0.09, -0.117), (r, -0.055), (r, 0)]
        )
        w.part("chaton", "gold", seat.moved(q))
        cap = w.lathe([(0, -0.138), (0.19, -0.138), (0.283, -0.072), (0.283, 0), (0, 0)])
        w.part("cap stone", "ruby", cap.moved(q))
    for q in (w.CENTER, w.THIRD, w.FOURTH, w.ESCAPE):
        seat = w.lathe(
            [(0.31, 0), (0.31, 0.04), (0.38, 0.10), (0.56, 0.10), (0.65, 0.04), (0.65, 0)]
        )
        w.part("bridge setting", "gold", seat.moved(q, z=w.BRIDGES[1]))
        cap = w.lathe([(0, 0), (0.30, 0), (0.30, 0.05), (0.19, 0.132), (0, 0.132)])
        w.part("bridge stone", "ruby", cap.moved(q, z=w.BRIDGES[1]))


def group(name: str, parts: list[w.Obj] | None = None) -> None:
    """File the newly made parts under one assembly in the editable model."""
    root = bpy.context.scene.collection
    collection = bpy.data.collections.new(name)
    root.children.link(collection)
    for obj in list(root.objects) if parts is None else parts:
        collection.objects.link(obj)
        root.objects.unlink(obj)


def build() -> dict:
    """Model the movement and its case and return the description."""
    description = w.build()
    calendar_train()
    lid = bpy.data.objects["barrel lid"]
    cutouts = w.crossings(6, 1.52, 4.21, 0.38, 0.28, curve=0.15)
    w.cut(lid, *(w.prism(outline, 3.15, 3.45).moved(w.BARREL) for outline in cutouts))
    settings()
    parts = bpy.context.scene.collection.objects
    group(
        "Plate",
        [
            obj
            for obj in parts
            if obj.name.startswith(("main plate", "banking", "chaton", "cap stone"))
            or "lower jewel" in obj.name
        ],
    )
    group(
        "Bridges",
        [
            obj
            for obj in parts
            if any(
                word in obj.name
                for word in (
                    "bridge",
                    "cock",
                    "upper jewel",
                    "ratchet",
                    "click",
                    "crown wheel",
                    "regulator",
                    "stud carrier",
                    "balance cap",
                )
            )
        ],
    )
    group("Movement")
    case_middle()
    crown()
    group("Case")
    bezel_and_crystal()
    group("Bezel")
    caseback()
    group("Caseback")
    dial()
    group("Dial")
    date_wheel()
    moonphase()
    group("Calendar")
    hands()
    group("Hands")
    description.update(
        case={"diameter_mm": 2 * OUTER, "dial_z_mm": list(DIAL), "time": list(TIME), "day": DAY},
    )
    return description


def main() -> None:
    """Build the watch into the directory after ``--``."""
    out = Path(sys.argv[sys.argv.index("--") + 1])
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    description = build()
    out.mkdir(parents=True, exist_ok=True)
    for material, parts in w.PARTS.items():
        for obj in parts:
            obj["material"] = material
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 0.001
    bpy.ops.wm.save_as_mainfile(filepath=str((out / "watch.blend").resolve()), compress=True)
    w.export(out, description)


if __name__ == "__main__":
    main()
