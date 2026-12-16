"""Build an editable Blender product scene from the metrology meshes."""

from __future__ import annotations

from pathlib import Path
import random
import sys
from typing import Any

import bpy
from mathutils import Vector

XYZ = tuple[float, float, float]

args = sys.argv[sys.argv.index("--") + 1 :]
out = Path(args[0]).resolve()
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 0.001
scene.unit_settings.length_unit = "MILLIMETERS"
scene.render.engine = "CYCLES"
scene.cycles.samples = 48
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 6
scene.render.resolution_x = 2400
scene.render.resolution_y = 1800
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.world = bpy.data.worlds.new("Soft blue cyclorama")
scene.world.use_nodes = True
sky = scene.world.node_tree.nodes["Background"]
sky.inputs[0].default_value = (0.145, 0.19, 0.28, 1)
sky.inputs[1].default_value = 0.34
prefs = bpy.context.preferences.addons["cycles"].preferences
try:
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = dev.type == "OPTIX"
    if any(d.use for d in prefs.devices):
        scene.cycles.device = "GPU"
except TypeError:
    pass


def material(
    name: str, rgb: XYZ, metal: float, rough: float, texture: float = 0, depth: float = 0.001
) -> Any:
    """Build a metallic or dielectric shader with optional fine surface relief."""
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    shader = nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*rgb, 1)
    shader.inputs["Metallic"].default_value = metal
    shader.inputs["Roughness"].default_value = rough
    if texture:
        coord = nodes.new("ShaderNodeTexCoord")
        coord.location = (-950, 100)
        noise = nodes.new("ShaderNodeTexNoise")
        noise.location = (-730, 100)
        link(coord.outputs["Object"], noise.inputs["Vector"])
        noise.inputs["Scale"].default_value = texture
        noise.inputs["Detail"].default_value = 3
        bump = nodes.new("ShaderNodeBump")
        bump.location = (-240, -200)
        bump.inputs["Strength"].default_value = 0.32
        bump.inputs["Distance"].default_value = depth
        link(noise.outputs["Fac"], bump.inputs["Height"])
        link(bump.outputs["Normal"], shader.inputs["Normal"])
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.location = (-480, 150)
        for e, f in zip(ramp.color_ramp.elements, (0.48, 1.52), strict=True):
            e.color = (*[v * f for v in rgb], 1)
        link(noise.outputs["Fac"], ramp.inputs["Fac"])
        link(ramp.outputs["Color"], shader.inputs["Base Color"])
    return mat


resin = material("EMC • graphite", (0.012, 0.014, 0.016), 0.0, 0.7, 116, 0.0038)
board = material(
    "Photoimageable mask • deep malachite", (0.009, 0.084, 0.064), 0.17, 0.34, 90, 0.0009
)
tracks = material("Copper under resist", (0.021, 0.155, 0.11), 0.35, 0.27, 112, 0.0007)
gold = material("Annealed Au", (0.94, 0.528, 0.116), 0.97, 0.205, 190, 0.00008)
plating = material("ENIG", (0.89, 0.51, 0.121), 0.92, 0.30, 180, 0.0004)
copper = material("Electroplated Cu", (0.82, 0.31, 0.14), 0.88, 0.32)
silicon = material("Silicon nitride", (0.031, 0.043, 0.095), 0.61, 0.21)
tin = material("SAC305 • reflow", (0.51, 0.53, 0.55), 0.91, 0.276, 82, 0.0016)
al = material("Al bond pads", (0.54, 0.55, 0.57), 0.88, 0.26)
ink = material("Laser etch", (0.18, 0.17, 0.15), 0.12, 0.64, 190, 0.001)
glue = material("Die attach film", (0.077, 0.071, 0.061), 0.35, 0.53, 86, 0.003)
glass = material("E-glass", (0.45, 0.388, 0.253), 0.12, 0.45)
ground = material("Slate", (0.012, 0.017, 0.024), 0.08, 0.56, 19, 0.0009)
rng = random.Random(241)


def group(name: str) -> Any:
    """Create a top-level collection."""
    col = bpy.data.collections.new(name)
    scene.collection.children.link(col)
    return col


cap = group("01   Encapsulation · toggle for decap")
die = group("02   Die + interconnect")
core = group("03   Laminate + artwork")
array = group("04   Ball grid")
cavity = group("05   Void volumes · inspection only")
studio = group("06   Studio")
cavity.hide_render = True
cavity.hide_viewport = True


def assign(obj: Any, collection: Any, mat: Any = None) -> Any:
    """Move a new object to its layer and apply its finish."""
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    collection.objects.link(obj)
    if mat:
        obj.data.materials.append(mat)
    return obj


def bevel(obj: Any, width: float) -> None:
    """Break sharp edges for glancing highlights."""
    mod = obj.modifiers.new("Edge break", "BEVEL")
    mod.width = width
    mod.segments = 3
    mod.harden_normals = True
    obj.modifiers.new("Face normals", "WEIGHTED_NORMAL")


def load(key: str, collection: Any, mat: Any, label: str) -> Any:
    """Import one scan mesh without rescaling."""
    bpy.ops.wm.stl_import(filepath=str(out / "truth" / f"{key}.stl"), use_mesh_validate=True)
    obj = bpy.context.object
    obj.name = label
    assign(obj, collection, mat)
    return obj


lid = load("mold", cap, resin, "Moulded cap • A1 witness")
bevel(lid, 0.007)
load("attach", die, glue, "Die attach")
bevel(load("silicon", die, silicon, "Die"), 0.004)
load("aluminium", die, al, "Al pads")
bond = load("bond", die, gold, "25 loops per side")
bond.data.shade_smooth()
load("barrel", core, copper, "Plated vias")
load("plane", core, copper, "Power and ground")
load("cloth", core, glass, "Woven reinforcement")
edge_resin = material("Sawn laminate", (0.122, 0.097, 0.055), 0.05, 0.71, 148, 0.004)
bevel(load("laminate", core, edge_resin, "Core"), 0.004)
# The mask above buried copper has a slightly different optical finish.
load("resist", core, board, "Photoimageable resist")
load("tent", core, tracks, "Solder mask over copper")
load("routing", core, copper, "L1 • masked routes")
load("fanout", core, copper, "L4 • dogbones")
lands = load("finish", core, plating, "Plated lands")
lands.data.materials.append(tin)
for face in lands.data.polygons:
    if face.center.z < 0:
        face.material_index = 1
mount = group("07   Scan fixture")
load("carrier", mount, material("Polyimide", (0.39, 0.12, 0.018), 0, 0.28), "Mounting strip")
mount.hide_render = mount.hide_viewport = True
solder = load("solder", array, tin, "SAC305 • 100 balls")
gas = load(
    "gas", cavity, material("Void overlay", (0.94, 0.16, 0.012), 0.12, 0.38), "Enclosed pores"
)
# A reversed shell makes the cavities part of the solder volume for sectioning.
shell = gas.copy()
shell.data = gas.data.copy()
array.objects.link(shell)
shell.data.materials.clear()
shell.data.materials.append(tin)
shell.data.flip_normals()
bpy.ops.object.select_all(action="DESELECT")
solder.select_set(True)
shell.select_set(True)
bpy.context.view_layer.objects.active = solder
bpy.ops.object.join()
solder.data.shade_smooth()
# Passivation colours and microscopic visual detail on the redistribution metal.
rdl = load("rdl", die, material("Passivation 0", (0.097, 0.154, 0.181), 0.69, 0.2), "Top metal")
palette = [
    (0.14, 0.223, 0.201),
    (0.078, 0.149, 0.206),
    (0.122, 0.101, 0.154),
    (0.251, 0.184, 0.123),
    (0.062, 0.103, 0.155),
    (0.11, 0.22, 0.26),
    (0.065, 0.082, 0.14),
    (0.205, 0.213, 0.233),
]
for i, rgb in enumerate(palette):
    rdl.data.materials.append(material(f"Passivation {i + 1}", rgb, 0.7, 0.21))


def artwork(
    name: str,
    z: float,
    rectangles: list[tuple[float, float, float, float, int]],
    mats: list[Any],
    col: Any,
) -> Any:
    """Batch coplanar surface markings into one editable mesh."""
    verts, faces, indices = [], [], []
    for x, y, w, h, index in rectangles:
        start = len(verts)
        verts.extend([(x, y, z), (x + w, y, z), (x + w, y + h, z), (x, y + h, z)])
        faces.append((start, start + 1, start + 2, start + 3))
        indices.append(index)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    for m in mats:
        mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index", indices)
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    return obj


# The rectangular RDL islands are triangulated by the STL export. Use their
# physical bounds to register finer optical artwork to the same floorplan.
etch = []
islands = set()
for face in rdl.data.polygons:
    if face.normal.z < 0.99:
        continue
    pts = [rdl.data.vertices[v].co for v in face.vertices]
    x, y = min(v.x for v in pts), min(v.y for v in pts)
    w, h = max(v.x for v in pts) - x, max(v.y for v in pts) - y
    if w < 0.018 or h < 0.023 or w > 0.3 or h > 0.55:
        continue
    memory = w < 0.051 and h > 0.19
    face.material_index = 2 if memory else 1 + (int(abs(57 * x + 137 * y)) % 6)
    if (x, y, w, h) in islands:
        continue
    islands.add((x, y, w, h))
    if memory:
        pitch = 0.0065
        etch.extend(
            (x + 0.001, y + pitch * line, w - 0.002, 0.0025, 6 if line % 8 else 4)
            for line in range(int(h / pitch))
        )
        etch.append((x + w - 0.005, y, 0.003, h, 1))
    else:
        for line in range(int(h / 0.004)):
            left = x + 0.001
            while left < x + w - 0.007:
                length = min(rng.uniform(0.005, 0.068), x + w - left - 0.001)
                etch.append(
                    (left, y + line * 0.004, length, 0.0024, rng.choice((0, 1, 2, 4, 5, 6, 7, 8)))
                )
                left += length + rng.uniform(0.001, 0.009)
artwork("Passivation • memory and logic", 0.2204, etch, list(rdl.data.materials), die)
bus = []
for k in range(49):
    x = k * 0.045 - 1.08
    bus.append((x, -1.102, 0.0015, 2.204, 3 if k % 4 else 8))
for j in range(12):
    y = 1.10 + j * 0.003
    bus.extend(
        [
            (-y, -1.10, 0.0014, 2.20, 7),
            (y, -1.1, 0.0014, 2.20, 7),
            (-1.10, -y, 2.2, 0.0014, 7),
            (-1.10, y, 2.2, 0.0014, 7),
        ]
    )
for y in (-1.10, -0.573, -0.047, 0.478, 1.016, 0.566):
    bus.extend([(-1.106, y + k * 0.003, 2.212, 0.0017, 3 + k) for k in range(4)])
artwork("Passivation • buses", 0.2208, bus, list(rdl.data.materials), die)


def text(label: str, size: float, x: float, y: float) -> None:
    """Place a laser marking on the cap."""
    curve = bpy.data.curves.new(label, "FONT")
    curve.body = label
    font = Path("/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Regular.ttf")
    if font.is_file():
        curve.font = bpy.data.fonts.load(str(font), check_existing=True)
    curve.align_x = "CENTER"
    curve.align_y = "CENTER"
    curve.size = size
    curve.space_character = 1.19
    obj = bpy.data.objects.new(label, curve)
    obj.location = (x, y, 0.52604)
    assign(obj, cap, ink)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.convert(target="MESH")


text("TXJ100", 0.59, 0, 0.63)
text("L7   2648", 0.286, 0, 0.04)
text("BGA    042", 0.242, 0, -0.34)
# ECC200 Data Matrix carrying TXJ100-2648-42.
code = "AAAA ACB3 B23C 9D17 8284 ECE3 B0D2 F145 9526 9169 D32A E5F1 D3B8 8B2D D1BA FFFF"
pixels = [
    ((j - 8) * 0.04, -0.76 - i * 0.04, 0.039, 0.039, 0)
    for i, row in enumerate(code.split())
    for j, bit in enumerate(f"{int(row, 16):016b}")
    if bit == "1"
]
artwork("Lot code", 0.52605, pixels, [ink], cap)
# A narrow A1 silk index on the substrate underside.
artwork(
    "A1",
    -0.30404,
    [(-2.405, 2.38 - i * 0.009, 0.285 - i * 0.009, 0.009, 0) for i in range(30)],
    [ink],
    core,
)

bpy.ops.mesh.primitive_plane_add(
    size=1600, location=(0, 0, min(v.co.z for v in solder.data.vertices))
)
ground_obj = assign(bpy.context.object, studio, ground)
ground_obj.name = "Surface"


def aim(obj: Any, target: XYZ) -> None:
    """Point the local negative Z axis at the target."""
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def softbox(name: str, loc: XYZ, dimensions: tuple[float, float], power: float, rgb: XYZ) -> None:
    """Add a rectangular reflection source."""
    light = bpy.data.lights.new(name, "AREA")
    light.energy = power
    light.color = rgb
    light.shape = "RECTANGLE"
    light.size, light.size_y = dimensions
    obj = bpy.data.objects.new(name, light)
    obj.location = loc
    studio.objects.link(obj)
    aim(obj, (0, 0, 0))


softbox("Key", (-4, -2, 7), (6, 3), 550, (1, 0.91, 0.78))
softbox("Strip", (4, 1, 3), (1.2, 6), 300, (0.7, 0.85, 1))
softbox("Edge", (-1, 5, 2.5), (7, 0.48), 490, (0.73, 0.91, 1))
softbox("Bounce", (-4, -2, -4), (5, 1.2), 320, (0.82, 0.88, 1))
softbox("Under rim", (2, 4, -3), (3, 0.52), 265, (1, 0.93, 0.8))


def camera(name: str, loc: XYZ, target: XYZ, lens: float) -> Any:
    """Add a named product camera with a lens in millimetres."""
    data = bpy.data.cameras.new(name)
    data.lens = lens
    data.clip_start = 0.01
    obj = bpy.data.objects.new(name, data)
    studio.objects.link(obj)
    obj.location = loc
    aim(obj, target)
    return obj


# Animate a single property without scaling the chip or baking any layer transforms.
scene["Separation"] = 0.0
scene.id_properties_ui("Separation").update(
    min=0.0, max=1.0, description="Spread the assembly for the layer camera"
)


def follow_spread(driver: Any, expression: str) -> None:
    """Bind the physical layer lifts and fill lights to the scene control."""
    var = driver.variables.new()
    var.name = "spread"
    var.type = "SINGLE_PROP"
    var.targets[0].id_type = "SCENE"
    var.targets[0].id = scene
    var.targets[0].data_path = '["Separation"]'
    driver.expression = expression


softbox("Upper softbox", (-1, 4, 11), (7, 5), 0, (0.86, 0.94, 1))
softbox("Front card", (3, -6, 3), (3, 7), 0, (1, 0.9, 0.8))
for fixture, power in (("Upper softbox", 625), ("Front card", 485)):
    follow_spread(bpy.data.lights[fixture].driver_add("energy").driver, f"spread * {power}")
follow_spread(bpy.data.lights["Edge"].driver_add("energy").driver, "490 - 320 * spread")

for group_obj, distance in ((core, 1.75), (die, 3.68), (cap, 5.95)):
    parent = bpy.data.objects.new(group_obj.name[5:] + " • lift", None)
    for child in list(group_obj.objects):
        child.parent = parent
    group_obj.objects.link(parent)
    driver = parent.driver_add("location", 2).driver
    follow_spread(driver, f"{distance} * spread")

cams = {
    "stack": camera("Layers", (8.9, -16.3, 9.4), (0, 0, 2.95), 49),
    "open": camera("Decap", (5.6, -9.6, 11.3), (0, 0, 0.04), 65),
    "sealed": camera("Sealed", (5.6, -9.6, 10.6), (0, 0, 0), 65),
    "balls": camera("Underside", (-5.3, -9.8, -11.6), (0, 0, -0.02), 58),
    "macro": camera("Wire bonds", (1.3, -3.3, 1.55), (0.39, -1.38, 0.246), 58),
}


# Slight falloff at macro scale. The wire heels remain on the focal plane.
macro = cams["macro"]
macro.data.dof.use_dof = True
macro.data.dof.focus_distance = (macro.location - Vector((0.39, -1.38, 0.246))).length
macro.data.dof.aperture_fstop = 0.58


def configure(view: str) -> None:
    """Select a camera and the corresponding visible layers."""
    scene.camera = cams[view]
    scene["Separation"] = float(view == "stack")
    scene.update_tag()
    scene.frame_set(1)
    cap.hide_render = cap.hide_viewport = view in {"open", "macro"}
    ground_obj.hide_render = ground_obj.hide_viewport = view == "balls"
    scene.render.filepath = str(out / f"{view}.png")


configure("open")
for area in bpy.context.screen.areas:
    if area.type == "VIEW_3D":
        area.spaces.active.region_3d.view_perspective = "CAMERA"
        area.spaces.active.overlay.show_overlays = False
bpy.ops.object.select_all(action="DESELECT")
scene.render.filepath = "//open.png"
bpy.data.orphans_purge(do_recursive=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out / "TXJ100.blend"), compress=True)
for view in args[1:]:
    configure(view)
    bpy.ops.render.render(write_still=True)
