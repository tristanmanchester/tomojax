"""Generate the BGA-100 assembly, in millimetres. See README.md for the layer stack."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import CubicSpline
import shapely as sh
import trimesh as tm

if TYPE_CHECKING:
    from collections.abc import Iterator

XY = tuple[float, float]
PITCH = 0.4
PAD_PITCH = 0.087
ROWS = "ABCDEFGHJK"
# Local pocket centres (relative to the ball centre) and semi-axes, micrometres.
POCKETS = {
    "B3": [(-32, 29, 66, 25, 25, 24)],
    "C8": [(22, -15, 55, 42, 42, 40)],
    "D5": [(-32, -25, 38, 29, 28, 29), (32, 38, 73, 21, 21, 20)],
    "F2": [(-25, 55, 61, 27, 27, 26)],
    "H6": [(14, -18, 33, 59, 59, 58), (-57, 55, 66, 20, 20, 20)],
    "J9": [(39, 3, 53, 40, 40, 39)],
    "K4": [(-29, -17, 58, 34, 34, 33), (58, -6, 74, 18, 18, 18)],
}


def slab(polygon: sh.Geometry, z0: float, z1: float) -> tm.Trimesh:
    """Extrude a copper artwork or dielectric layer without internal faces."""
    pieces = sh.get_parts(sh.set_precision(polygon, 0.000001))
    meshes = [
        tm.creation.extrude_polygon(p, z1 - z0, engine="earcut") for p in pieces if p.area > 1e-10
    ]
    return tm.util.concatenate(meshes).apply_translation([0, 0, z0])


def disk(xy: XY | np.ndarray, r: float) -> sh.Polygon:
    """Return a circular artwork feature."""
    return sh.Point(xy).buffer(r, quad_segs=12)


def track(path: list, width: float) -> sh.Polygon:
    """Sweep a round-ended trace along its centreline."""
    return sh.LineString(path).buffer(width / 2, quad_segs=5)


def rotate(xy: XY, side: int) -> XY:
    """Rotate a top-edge coordinate to the chosen side."""
    x, y = xy
    return ((x, y), (-y, x), (-x, -y), (y, -x))[side]


def address(x: float, y: float) -> str:
    """Name a ball seen from the die side, with A1 at upper left."""
    return ROWS[round(4.5 - y / PITCH)] + str(round(4.5 + x / PITCH) + 1)


def fanout() -> Iterator[tuple[int, list[XY]]]:
    """Route a quadrant as a fan of 25 fingers. Each inner row passes through the gaps above."""
    lanes = [
        [
            -1.38,
            -1.2,
            -1.0,
            -0.8,
            -0.60,
            -0.4,
            -0.266,
            -0.134,
            0,
            0.2,
            0.4,
            0.6,
            0.8,
            1.0,
            1.2,
            1.38,
        ],
        [-0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8],
        [-0.4, -0.2, 0, 0.4],
        [0],
    ]
    paths = [[(x, 1.6)] for x in lanes[0]]
    active = paths
    for level, xs in enumerate(lanes[1:]):
        active = [p for p in active if abs(p[-1][0] / PITCH - round(p[-1][0] / PITCH)) > 0.01]
        for path, x in zip(active, xs, strict=True):
            if level == 0 and abs(path[0][0]) > 1.3:
                path.append((np.sign(path[0][0]) * 1.32, 1.466))
            path.append((x, 1.2 - PITCH * level))
    fingers = [i * 0.129 for i in range(-12, 13)]
    outer = [0, 3, 6, 9, 12, 15, 18, 21, 24]
    for i, x in enumerate(fingers):
        path = [(x, 1.759), (x, 1.837)]
        if i in outer:
            path.append(((outer.index(i) - 4) * PITCH, 2.0))
        else:
            path.reverse()
            path.extend(paths.pop(0))
        yield i, path


def loft(rings: np.ndarray) -> tm.Trimesh:
    """Cap a sequence of consistently oriented cross sections."""
    count, n, _ = rings.shape
    a = np.arange((count - 1) * n)
    b = a // n * n + (a + 1) % n
    u = np.arange(1, n - 1)
    tip = (count - 1) * n
    faces = np.vstack(
        [
            np.c_[a, b, b + n],
            np.c_[a, b + n, a + n],
            np.c_[u * 0, u + 1, u],
            np.c_[u * 0, u, u + 1] + tip,
        ]
    )
    mesh = tm.Trimesh(rings.reshape(-1, 3), faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def tube(path: np.ndarray, radius: float) -> tm.Trimesh:
    """Sweep circular sections normal to a smooth, slightly swept wire loop."""
    c = CubicSpline(
        np.linspace(0, 1, len(path)),
        path,
        bc_type=(
            (1, (0.0, 0.0, 0.275)),
            (1, (*((np.array(path[-1][:2]) - path[-2][:2]) * 7), -0.02)),
        ),
    )
    t = np.linspace(0, 1, 39)
    tangent = c(t, 1)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    u = np.cross(tangent, [1, 0, 0] if abs(path[-1][1]) > abs(path[-1][0]) else [0, 1, 0])
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(tangent, u)
    a = np.linspace(0, 2 * np.pi, 14, endpoint=False)[None, :, None]
    return loft(c(t)[:, None, :] + radius * (u[:, None, :] * np.cos(a) + v[:, None, :] * np.sin(a)))


def ball(rng: np.random.Generator, x: float, y: float) -> tm.Trimesh:
    """A nearly spherical free-reflow cap pinned at the mask opening."""
    h = rng.normal(0.231, 0.003)
    radius = (h * h + 0.112**2) / (2 * h)
    theta = np.linspace(0, 2 * np.pi, 48, endpoint=False)[None, :]
    polar = np.linspace(0.012, np.arccos(1 - h / radius), 34)[:, None]
    t = radius * (1 - np.cos(polar)) / h
    rad = radius * np.sin(polar) * (1 + 0.008 * (1 - t) * np.sin(2 * theta + rng.uniform(0, 6.28)))
    dx, dy = rng.normal(0, 0.0015, 2)
    return loft(
        np.stack(
            [
                x + dx * (1 - t) + rad * np.cos(theta),
                y + dy * (1 - t) + rad * np.sin(theta),
                -0.304 - h * (1 - t) + np.zeros_like(rad),
            ],
            axis=2,
        )
    )


def bubble(rng: np.random.Generator, spec: tuple[int, ...], x: float, y: float) -> tm.Trimesh:
    """Model a smooth gas pocket biased toward the pad."""
    mesh = tm.creation.icosphere(subdivisions=3)
    a, b, c = mesh.vertices.T.copy()
    noise = (
        np.sin(5 * a + 3 * b) * np.cos(4 * c + 2 * b) * 0.072
        + 0.035 * np.sin(8 * c - 4 * a + 5 * b)
        + 0.018 * np.sin(9 * a + 12 * b - 7 * c)
    )
    mesh.vertices *= (1 + 0.055 * noise[:, None]) * np.array(spec[3:]) * 0.001
    mesh.apply_transform(tm.transformations.rotation_matrix(rng.uniform(-1, 1), [0.25, 0.1, 1]))
    return mesh.apply_translation([x, y, -0.418] + np.array(spec[:3]) * 0.001)


def reinforcement(rng: np.random.Generator) -> tm.Trimesh:
    """Weave two sets of flattened glass bundles in the laminate core."""
    # Flattened glass fibre bundles interlaced in the middle of the core.
    pitch = 0.17
    t = np.linspace(-2.482, 2.482, 176)[:, None]
    a = np.linspace(0, 2 * np.pi, 12, endpoint=False)[None, :]
    bundles = []
    for j in range(-14, 15):
        for direction in (-1, 1):
            x = t + np.zeros_like(a)
            y = j * pitch + 0.064 * np.cos(a) + 0.002 * np.sin(5 * x + rng.uniform(0, 6))
            z = (
                -0.144
                + 0.021 * direction * (-1) ** j * np.cos(np.pi * x / pitch)
                + 0.011 * np.sin(a)
            )
            bundles.append(loft(np.stack([x, y, z] if direction == 1 else [y, x, z], axis=2)))
    ply = tm.util.concatenate(bundles)
    return tm.util.concatenate(
        [ply.copy().apply_translation([0, 0, z]) for z in (-0.095, 0, 0.095)]
    )


def _bond(rng: np.random.Generator, i: int, x1: float, side: int) -> tuple[XY, tm.Trimesh]:
    # Silicon bond pad to plated finger. A heel, apex, shoulder and stitch.
    x0 = (i - 12) * PAD_PITCH
    pad_xy = rotate((x0, 1.205), side)
    apex = 0.352 + 0.014 * x0**2 + rng.normal(0, 0.0036)
    sweep = (0.012, -0.009, -0.012, 0.009)[side] + x0 * 0.003 + rng.normal(0, 0.002)
    heel = rng.uniform(-0.003, 0.003)
    controls = [
        (x0, 1.205, 0.242),
        (x0 + heel, 1.211, 0.286),
        (x0 + sweep, 1.258, apex - 0.012),
        (0.77 * x0 + 0.23 * x1 + sweep, 1.332, apex),
        (0.55 * x0 + 0.45 * x1 + sweep, 1.457, apex - 0.058),
        (0.28 * x0 + 0.72 * x1 + sweep, 1.611, 0.176),
        (x1, 1.758, 0.065),
        (x1, 1.793, 0.037),
    ]
    wire = tube(
        np.array([[*rotate((a, b), side), z] for a, b, z in controls]),
        rng.uniform(0.0103, 0.0111),
    )
    # Flattened nail head with a short tapered neck, and a compressed stitch.
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)[None, :]
    z = np.array([0.222, 0.225, 0.233, 0.239, 0.245, 0.249])[:, None]
    radius = np.array([0.022, 0.025, 0.025, 0.022, 0.014, 0.010])[:, None]
    stud = loft(np.stack([radius * np.cos(a), radius * np.sin(a), z + 0 * a], axis=2))
    stud.apply_translation([*pad_xy, 0])
    x = 0.024 * np.cos(a)
    y = 0.032 * np.sin(a) + 0.009 * (x / 0.024) ** 2
    z = np.array([0.026, 0.029, 0.035, 0.039])[:, None]
    scale = np.array([0.90, 1, 0.86, 0.51])[:, None]
    foot = loft(np.stack([scale * x, scale * y, z + 0 * a], axis=2))
    foot.apply_transform(tm.transformations.rotation_matrix(side * np.pi / 2, [0, 0, 1]))
    foot.apply_translation([*rotate((x1, 1.8), side), 0])
    return pad_xy, tm.boolean.union([wire, stud, foot], engine="manifold")


def _planes(nets: list[dict]) -> Iterator[tm.Trimesh]:
    # A punched reference plane and a split supply plane with via clearances.
    for j, z in enumerate([-0.201, -0.097]):
        holes = []
        for net in nets:
            # Solid tie at the outer edge of the plated barrel, antipad elsewhere.
            connected = net["plane"] == ("supply" if j else "ground")
            holes.append(disk(net["via"], 0.047 if connected else 0.108))
        plane = sh.box(-2.374, -2.374, 2.374, 2.374).buffer(0.022) - sh.union_all(holes)
        if j:
            plane -= track(
                [
                    (-0.18, -2.5),
                    (-0.18, -1.35),
                    (0.19, -0.98),
                    (0.19, 0.62),
                    (-0.18, 0.99),
                    (-0.18, 2.5),
                ],
                0.073,
            )
        for side in range(4):
            for i in range(9):
                if j and i == 4 and side in (0, 2):
                    continue
                a = -1.85 + i * 0.46
                plane -= track([rotate((a, 2.25), side), rotate((a + 0.18, 2.25), side)], 0.071)
        sections = sh.get_parts(plane)
        assert len(sections) == j + 1
        for section in sections:
            assert any(
                n["plane"] == ("supply" if j else "ground")
                and section.distance(sh.Point(n["via"])) < 0.048
                for n in nets
            )
        yield slab(plane, z, z + 0.012)


def _metal(pads: sh.Geometry) -> tm.Trimesh:
    # Top-level routing density only. The finer features in the die photograph
    # are shaded optically and don't contribute a second metal thickness.
    rng = np.random.default_rng(108)
    seal = sh.box(-1.273, -1.273, 1.273, 1.273) - sh.box(-1.263, -1.263, 1.263, 1.263)
    blocks = [seal]
    banks = []
    # Two tall SRAM banks, eight smaller caches along the top and a register file.
    for y in (-1.085, -0.56, -0.035, 0.49):
        banks.extend([(-1.105, y, 0.257, 0.50), (-0.826, y, 0.257, 0.50)])
    banks.extend(
        (-0.516 + 0.284 * i, 0.6 + j * 0.243, 0.267, 0.22) for i in range(4) for j in range(2)
    )
    banks.extend((0.678, -1.075 + j * 0.226, 0.422, 0.206) for j in range(5))
    for x, y, w, h in banks:
        count = round(w / 0.045)
        for k in range(count):
            a = x + w * k / count
            blocks.append(sh.box(a, y, a + w / count - 0.006, y + h))
    # Irregular logic regions with channels for global buses.
    for x, bottom, w, height_left in [(-0.505, -1.08, 1.115, 1.62), (0.675, 0.13, 0.42, 0.94)]:
        y, h = bottom, height_left
        while h > 0.025:
            height = min(h, rng.uniform(0.055, 0.215))
            left = x
            while x + w - left > 0.021:
                end = min(left + rng.uniform(0.061, 0.236), x + w)
                blocks.append(sh.box(left, y, end, y + height))
                left = end + rng.uniform(0.006, 0.016)
            y += height + 0.012
            h -= height + 0.012
    for side in range(4):
        for i in range(-12, 13):
            x = i * PAD_PITCH
            blocks.append(
                track(
                    [
                        rotate((x, 1.16), side),
                        rotate((x, 1.144), side),
                        rotate((0.963 * x, 1.115), side),
                    ],
                    0.014,
                )
            )
    return slab(sh.union_all(blocks) - pads, 0.217, 0.220)


def _package(rng: np.random.Generator, nets: list[dict]) -> dict[str, list[tm.Trimesh]]:
    parts = {}

    def add(name: str, mesh: tm.Trimesh) -> None:
        parts[name] = [mesh]

    contacts = [sh.box(x - 0.033, 1.163, x + 0.033, 1.247) for x in np.arange(-12, 13) * PAD_PITCH]
    die = sh.box(-1.298, -1.298, 1.298, 1.298)
    # Singulated nonconductive die-attach film.
    epoxy = sh.box(-1.289, -1.289, 1.289, 1.289).buffer(0.007)
    add("attach", slab(epoxy, 0.026, 0.051))
    add("silicon", slab(die, 0.051, 0.217))
    from shapely.affinity import rotate as turn

    pads = sh.union_all([turn(sh.union_all(contacts), s * 90, origin=(0, 0)) for s in range(4)])
    assert len(sh.get_parts(pads)) == len(nets)
    add("aluminium", slab(pads, 0.217, 0.222))
    # Saw-singulated mould compound with a recessed pin-one index.
    edge = sh.box(-2.475, -2.475, 2.475, 2.475).buffer(0.025)
    mold = slab(edge, 0.026, 0.526)
    mark = (
        tm.creation.icosphere(subdivisions=4)
        .apply_scale([0.245, 0.245, 0.099])
        .apply_translation([-1.94, 1.94, 0.595])
    )
    add("mold", tm.boolean.difference([mold, mark], engine="manifold"))
    # Cut the glass cloth around the plated through holes. Leave the cores resin filled.
    fabric = reinforcement(rng)
    drills = slab(sh.union_all([disk(n["via"], 0.052) for n in nets]), -0.279, -0.001)
    add("cloth", tm.boolean.difference([fabric, drills], engine="manifold"))
    add("rdl", _metal(pads))
    # Polyimide mounting strip on the back of the cap, outside the solder array.
    add("carrier", slab(sh.box(-2.765, -2.11, 2.765, 2.11), 0.526, 0.578))
    return parts


def _export(
    out: Path, parts: dict[str, list[tm.Trimesh]], balls: dict, voids: list, nets: list
) -> None:
    details = {}
    for name, pieces in parts.items():
        mesh = tm.util.concatenate(pieces)
        assert mesh.is_volume, name
        path = out / f"{name}.stl"
        mesh.export(path)
        disk_mesh = tm.load_mesh(path)
        assert disk_mesh.is_volume, name
        if name in {"aluminium", "bond", "routing", "fanout", "barrel", "solder"}:
            assert disk_mesh.body_count == len(nets), name
        details[name] = {"triangles": len(mesh.faces), "volume_mm3": float(mesh.volume)}
        print(name, details[name])
    with (out / "joints.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(balls["A1"]))
        writer.writeheader()
        writer.writerows(
            balls[key] for key in sorted(balls, key=lambda key: (key[0], int(key[1:])))
        )
    (out / "design.json").write_text(
        json.dumps({"meshes": details, "voids": voids, "nets": nets}, indent=2)
    )


def _joint(name: str, xy: XY, body: tm.Trimesh, pockets: list[tm.Trimesh]) -> dict:
    x, y = xy
    for pocket in pockets:
        assert tm.boolean.difference([pocket, body], engine="manifold").is_empty
    if len(pockets) > 1:
        assert tm.boolean.intersection(pockets, engine="manifold").is_empty
    gas = sum(p.volume for p in pockets)
    return {
        "joint": name,
        "x_mm": x,
        "y_mm": y,
        "external_mm3": body.volume,
        "gas_mm3": gas,
        "voids": len(pockets),
        "void_pct": 100 * gas / body.volume,
    }


def assembly(out: Path) -> None:
    """Route all four quadrants, check the solids and export the assembly."""
    out.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(7462)
    parts = {}

    def add(name: str, *meshes: tm.Trimesh) -> None:
        parts.setdefault(name, []).extend(meshes)

    outline = sh.box(-2.475, -2.475, 2.475, 2.475).buffer(0.025)
    add("laminate", slab(outline, -0.28, 0))
    barrels, lands, top, bottom, fillets = [], [], [], [], []
    balls = {}
    voids = []
    nets = []
    for side in range(4):
        for i, path in fanout():
            via = path[-1]
            xy = rotate((via[0] - PITCH / 2, via[1] - PITCH / 2), side)
            x, y = xy
            name = address(x, y)
            # Plating and drill registration scatter. The drilled hole is resin filled.
            drill = np.array(rotate(via, side)) + rng.normal(0, 0.003, 2)
            loc = [rotate(p, side) for p in path[:-1]] + [tuple(drill)]
            barrels.append(disk(drill, 0.047) - disk(drill + rng.normal(0, 0.001, 2), 0.031))
            land = track(loc[:2], 0.063)
            lands.append(land)
            top.append(
                sh.union_all([land, track(loc, rng.uniform(0.032, 0.035)), disk(drill, 0.065)])
            )
            pad = disk(xy, 0.132)
            bottom.append(sh.union_all([pad, track([xy, drill], 0.052), disk(drill, 0.072)]))
            pad_xy, wire = _bond(rng, i, path[0][0], side)
            add("bond", wire)
            body = ball(rng, x, y)
            pockets = [bubble(rng, s, x, y) for s in POCKETS.get(name, [])]
            balls[name] = _joint(name, xy, body, pockets)
            add("solder", body)
            for k, p in enumerate(pockets):
                voids.append(
                    {
                        "joint": name,
                        "id": k + 1,
                        "xyz_mm": p.center_mass.tolist(),
                        "volume_mm3": p.volume,
                        "equivalent_diameter_um": 1000 * (6 * p.volume / np.pi) ** (1 / 3),
                    }
                )
                add("gas", p)
            plane = "ground" if i in (4, 10, 19) else "supply" if i in (7, 17) else None
            nets.append(
                {
                    "joint": name,
                    "side": side,
                    "finger": i,
                    "plane": plane,
                    "via": drill.tolist(),
                    "pad": pad_xy,
                }
            )
            fillets.append(disk(xy, 0.112))
    assert len(balls) == 100
    assert set(POCKETS).issubset(balls)
    for layer in (top, bottom):
        assert len(sh.get_parts(sh.union_all(layer))) == 100, "shorted contacts"
        gaps = sh.distance(np.array(layer)[:, None], np.array(layer))[np.triu_indices(100, 1)]
        print("Minimum spacing (um)", 1000 * gaps.min())
        assert gaps.min() >= 0.03
    add("barrel", slab(sh.union_all(barrels), -0.28, 0))
    add("routing", slab(sh.union_all(top), 0, 0.017))
    add("fanout", slab(sh.union_all(bottom), -0.298, -0.28))
    add(
        "finish",
        slab(sh.union_all(lands), 0.017, 0.026),
        slab(sh.union_all(fillets), -0.304, -0.298),
    )
    add(
        "resist",
        slab(outline - sh.union_all(bottom), -0.304, -0.28),
        slab(outline - sh.union_all(top), 0, 0.026),
    )
    add(
        "tent",
        slab(sh.union_all(bottom) - sh.union_all(fillets), -0.304, -0.298),
        slab(sh.union_all(top) - sh.union_all(lands), 0.017, 0.026),
    )
    add("plane", *_planes(nets))
    parts.update(_package(rng, nets))
    _export(out, parts, balls, voids, nets)


if __name__ == "__main__":
    assembly(Path(sys.argv[1]))
