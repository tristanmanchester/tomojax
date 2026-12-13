"""Photograph a watch built by watch_case_blender.py with Cycles.

    blender -b --factory-startup -P bench/phantoms/watch_render_blender.py -- DIR OUT VIEW [N]

DIR contains the assembly or just the per-material STLs. OUT is a PNG or
an editable .blend scene. VIEW is dial, top, back, macro, movement, running, exploded
or section. N is the Cycles sample count. Animations need watch.blend.
All studio dimensions use the model's millimeters.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import bpy
from mathutils import Matrix, Quaternion, Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

LOOK = {  # base color (linear RGB), metallic, roughness
    "polished": ((0.75, 0.80, 0.85), 1, 0.10),
    "steel316": ((0.63, 0.69, 0.76), 1, 0.20),
    "steel": ((0.07, 0.145, 0.32), 1, 0.23),
    "brass": ((0.86, 0.51, 0.17), 1, 0.25),
    "gold": ((1.0, 0.54, 0.20), 1, 0.175),
    "titanium": ((0.14, 0.17, 0.24), 1, 0.29),
    "silicon": ((0.17, 0.23, 0.47), 0.74, 0.19),
    "ruby": ((0.63, 0.003, 0.036), 0.18, 0.135),
    "sapphire": ((1.0, 1.0, 1.0), 0, 0.006),
    "glucydur": ((0.98, 0.49, 0.21), 1, 0.22),
    "nivarox": ((0.70, 0.78, 0.85), 1, 0.22),
    "nivaflex": ((0.44, 0.45, 0.46), 1, 0.30),
    "lume": ((0.89, 0.94, 0.87), 0.06, 0.37),
    "rubber": ((0.01, 0.015, 0.025), 0, 0.64),
    "dial": ((0.005, 0.049, 0.088), 0.83, 0.32),
    "ground": ((0.009, 0.014, 0.025), 0, 0.58),
    "case inscription": ((0.022, 0.032, 0.066), 0.73, 0.26),
    "sweep": ((0.94, 0.075, 0.009), 0.3, 0.22),
    "night sky": ((0.009, 0.019, 0.095), 0.61, 0.27),
    "moon": ((1.0, 0.68, 0.29), 0.91, 0.27),
}
VIEWS: dict[str, tuple] = {  # camera, target, focal length, roll, focus plane
    "dial": ((-36, -44, -105), (-1, 0, 1.65), 72, 39, -0.6),
    "top": ((0, 0, -115), (-1, 0, 0), 76, 0, 0),
    "back": ((20, -31, 104), (-1, 0, 3.8), 66, -24, 5.25),
    "macro": ((11, 12, -54), (-0.8, -4.6, 0), 94, 24, 1.65),
    "movement": ((-28, -48, 85), (0, 0, 2.4), 93, 16, 3.8),
    "section": ((-30, -95, -30), (0, 0, 2.5), 80, 0, 0),
}


def guilloche(tree: Any, position: Any) -> Any:
    """Engine turning in polar coordinates, with each successive cut offset in phase."""

    def calc(op: str, x: Any, y: Any = 0.0) -> Any:
        node = tree.nodes.new("ShaderNodeMath")
        node.operation = op
        tree.links.new(x, node.inputs[0])
        if isinstance(y, float | int):
            node.inputs[1].default_value = y
        else:
            tree.links.new(y, node.inputs[1])
        return node.outputs[0]

    split = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(position, split.inputs[0])
    x, y, _ = split.outputs
    r = calc("SQRT", calc("ADD", calc("MULTIPLY", x, x), calc("MULTIPLY", y, y)))
    a = calc("ARCTAN2", y, x)
    wave = calc("ADD", calc("MULTIPLY", a, 26), calc("MULTIPLY", r, 2.9))
    return calc(
        "SINE", calc("ADD", calc("MULTIPLY", r, 40), calc("MULTIPLY", calc("SINE", wave), 2.6))
    )


def finish_normal(tree: Any, name: str) -> Any:
    """Combine the edge bevel with the surface grain or dial engraving."""
    bevel = tree.nodes.new("ShaderNodeBevel")
    bevel.samples = 3
    bevel.inputs["Radius"].default_value = 0.032 if name == "steel316" else 0.014
    normal = bevel.outputs[0]
    if name in ("dial", "steel316", "titanium", "moon", "ground", "night sky"):
        coords = tree.nodes.new("ShaderNodeTexCoord").outputs["Object"]
        if name == "dial":
            height = guilloche(tree, coords)
        else:
            noise = tree.nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 12 if name == "ground" else 38
            noise.inputs["Detail"].default_value = 3
            if name in ("steel316", "titanium"):
                scale = tree.nodes.new("ShaderNodeVectorMath")
                scale.operation = "MULTIPLY"
                scale.inputs[1].default_value = (1, 0.045, 1)
                tree.links.new(coords, scale.inputs[0])
                coords = scale.outputs[0]
            tree.links.new(coords, noise.inputs[0])
            height = noise.outputs[0]
        bump = tree.nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = {"dial": 0.006, "moon": 0.021, "ground": 0.022}.get(
            name, 0.002
        )
        tree.links.new(height, bump.inputs["Height"])
        tree.links.new(normal, bump.inputs["Normal"])
        normal = bump.outputs[0]
    return normal


def material(name: str) -> Any:
    """Brushed alloys, engraved enamel and anti-reflection coated windows."""
    color, metallic, roughness = LOOK[name]
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    tree = mat.node_tree
    bsdf = tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if name == "sapphire":
        # Approximate the anti-reflective coating with a lower effective IOR.
        bsdf.inputs["Transmission Weight"].default_value = 1
        bsdf.inputs["IOR"].default_value = 1.095
        return mat
    if name == "ruby":
        bsdf.inputs["IOR"].default_value = 1.77
        bsdf.inputs["Coat Weight"].default_value = 0.55
        bsdf.inputs["Transmission Weight"].default_value = 0.23
    if name == "ground":
        bsdf.inputs["Specular IOR Level"].default_value = 0.06
    if name == "lume":
        bsdf.inputs["Emission Color"].default_value = (0.53, 0.95, 0.8, 1)
        bsdf.inputs["Emission Strength"].default_value = 0.16
    normal = finish_normal(tree, name)
    tree.links.new(normal, bsdf.inputs["Normal"])
    # Lay out the upstream nodes by distance from the shader for editing.
    column = [bsdf]
    x = bsdf.location.x
    while column:
        x -= 245
        column = list(
            dict.fromkeys(link.from_node for link in tree.links if link.to_node in column)
        )
        for i, node in enumerate(column):
            node.location = (x, 280 - 420 * i)
    return mat


def aim(eye: Vector, target: Vector, up: Vector) -> Matrix:
    """Camera rotation from ``eye`` towards ``target``, with ``up`` at the top of the frame."""
    back = (eye - target).normalized()
    right = up.cross(back).normalized()
    return Matrix((right, back.cross(right), back)).transposed()


def light(name: str, at: tuple, energy: float, size: tuple, color: tuple) -> None:
    """A photographic softbox aimed at the watch."""
    data = bpy.data.lights.new(name, "AREA")
    data.shape = "RECTANGLE"
    data.energy, data.color = 0.26 * energy, color
    data.size, data.size_y = size
    obj = bpy.data.objects.new(name, data)
    obj.location = at
    obj.rotation_euler = (Vector((0, 0, 1)) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(obj)


def stage(scene: Any, view: str, samples: int) -> None:
    """Broad reflections for the dial, narrow strips to outline the polished edges."""
    sign = 1 if view in ("back", "movement") else -1
    warm, ice = (1, 0.886, 0.735), (0.64, 0.80, 1)
    light("key", (0, 40, sign * 67), 1.09e5, (45, 28), warm)
    light("strip", (-53, 7, sign * 29), 6.4e4, (10, 64), ice)
    light("edge", (47, -12, sign * 12), 5e4, (7, 49), (0.86, 0.95, 1))
    light("rim", (-6, 45, sign * 9), 4e4, (50, 7), ice)
    light("bounce", (-7, -57, sign * 38), 4.2e4, (54, 12), warm)
    light("skylight", (3, -2, sign * 70), 4.7e4, (17, 36), (0.89, 0.94, 1))
    light("rail", (-47, -33, 0), 2.45e4, (7, 34), ice)
    world = bpy.data.worlds.new("studio")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.15, 0.18, 0.23, 1)
    scene.world = world
    floor = -3.91 if sign == 1 else 7.62
    if view == "movement":
        floor = -0.01
    if view == "section":
        light("cut", (9, -45, 6), 7.1e4, (42, 15), warm)
    if view == "exploded":
        floor = 64
        light("movement fill", (-4, -56, 8), 7.4e4, (43, 14), ice)
        light("lower rim", (13, 35, 26), 7.1e4, (50, 7), warm)
        light("calendar strip", (-45, 9, -45), 8.5e4, (12, 65), ice)
        light("cross light", (3, -54, -21), 9e4, (48, 8), warm)
    bpy.ops.mesh.primitive_plane_add(size=4000, location=(0, 0, floor))
    plane = bpy.context.object
    plane.name = "slate"
    plane.data.materials.append(material("ground"))
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 10
    scene.cycles.sample_clamp_indirect = 4
    scene.render.resolution_x, scene.render.resolution_y = 1800, 1400
    if view == "dial":
        scene.render.resolution_x, scene.render.resolution_y = 2700, 2100
    if view == "exploded":
        scene.render.resolution_x, scene.render.resolution_y = 1320, 2040
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
        except TypeError:
            continue
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            return


def bracelet() -> None:
    """Seven staggered rows of crowned links, separate from the CT specimen."""
    import watch_blender as w

    # (left edge, right edge, stagger in pitches, metal) on the positive half.
    lanes = [(3.10, 4.22, 0.5, "gold"), (4.31, 5.75, 0, "polished"), (5.85, 9.78, 0.5, "steel316")]
    pitch = 4.46
    collection = bpy.data.collections.new("Bracelet")
    bpy.context.scene.collection.children.link(collection)
    turn = np.array([[0, 0, 1.0], [1.0, 0, 0], [0, 1.0, 0]])
    for side in (-1, 1):
        # The fitted end links follow the circular wall up to the spring bars.
        xs = np.linspace(-9.85, 9.85, 80)
        inner = np.c_[xs, side * np.sqrt(18.25**2 - xs**2)]
        outline = np.vstack((inner, [xs[-1], side * 18.57], [xs[0], side * 18.57]))
        end_link = w.as_object("end link", w.prism(outline, 1.56, 4.49))
        end_link["material"] = "steel316"
        bpy.context.scene.collection.objects.unlink(end_link)
        collection.objects.link(end_link)
        bar = w.cylinder(0.43, -12.58, 12.58).turned(turn, np.array([0, 20 * side, 3.1]))
        spring = w.as_object("spring bar", bar)
        spring["material"] = "steel316"
        bpy.context.scene.collection.objects.unlink(spring)
        collection.objects.link(spring)
        for i in range(9):
            for low, high, stagger, metal in [(0, 3.01, 0, "steel316"), *lanes]:
                start = max(18.62, 18.62 + (i - stagger) * pitch)
                end = 18.46 + (i + 1 - stagger) * pitch
                ys = np.linspace(start, end, 10)
                # A shallow camber across each link catches a strip of light.
                z = 3.10 + min(2.45, i * 0.55)
                rise = 0.36 * ((2 * ys - start - end) / (end - start)) ** 2
                top = z - 1.58 + rise - (0.18 if metal == "gold" else 0)
                profile = np.vstack(
                    (np.c_[side * ys, top], np.c_[side * ys[::-1], z + 1.54 - rise])
                )
                for sign in (1, -1) if low else (1,):
                    x0, x1 = (sign * low, sign * high) if low else (-high, high)
                    link = w.prism(profile, min(x0, x1), max(x0, x1)).turned(turn, np.zeros(3))
                    obj = w.as_object("bracelet link", link)
                    obj["material"] = metal
                    bevel = obj.modifiers.new("rolled edge", "BEVEL")
                    bevel.width = 0.16 if low else 0.23
                    bevel.segments = 4
                    bevel.limit_method = "ANGLE"
                    bevel.angle_limit = 0.40
                    bevel.harden_normals = True
                    bpy.context.scene.collection.objects.unlink(obj)
                    collection.objects.link(obj)


def load(meshes: Path, view: str) -> None:
    """Load editable parts if present, or the same geometry fused by material."""
    assembly = meshes / "watch.blend"
    if view in ("exploded", "running") and not assembly.exists():
        raise ValueError("Animation requires the individual parts in watch.blend")
    if assembly.exists():
        bpy.ops.wm.open_mainfile(filepath=str(assembly.resolve()))
    else:
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj)
        for stl in sorted(meshes.glob("*.stl")):
            bpy.ops.wm.stl_import(filepath=str(stl))
            bpy.context.object["material"] = stl.stem
    if not bpy.context.scene.objects:
        raise ValueError(f"No watch meshes found in {meshes}")
    if assembly.exists() and view == "movement":
        for name in ("Motion work", "Calendar", "Hands", "Case", "Bezel", "Dial", "Caseback"):
            bpy.data.collections[name].hide_render = True
    if assembly.exists() and view in ("dial", "back", "top", "macro"):
        bracelet()
    finishes = {}
    for obj in bpy.context.scene.objects:
        name = obj.name.split(".")[0]
        finish = name if name in LOOK else obj["material"]
        if finish not in finishes:
            finishes[finish] = material(finish)
        obj.data.materials.clear()
        obj.data.materials.append(finishes[finish])
        if finish == "sapphire":
            obj.visible_shadow = False
            # Solid view has no refraction. Keep the mechanism visible there too.
            obj.display_type = "WIRE"
        obj.data.polygons.foreach_set("use_smooth", np.ones(len(obj.data.polygons), dtype=bool))
        obj.data.set_sharp_from_angle(angle=math.radians(29))


def explode(scene: Any, cam: Any) -> None:
    """Pull back from the dial, separate the watch head along its axis, then reassemble."""
    spacing = {
        "Bezel": -48,
        "Hands": -36,
        "Dial": -26,
        "Calendar": -16,
        "Plate": -4,
        "Motion work": -11,
        "Movement": 7,
        "Bridges": 14,
        "Case": 23,
        "Caseback": 35,
    }
    frames = ((1, 0), (60, 1), (96, 1), (155, 0))
    for name, distance in spacing.items():
        collection = bpy.data.collections[name]
        mount = bpy.data.objects.new(name, None)
        mount.empty_display_size = 1
        for obj in collection.objects:
            obj.parent = mount
        collection.objects.link(mount)
        for frame, phase in frames:
            mount.location.z = phase * distance
            mount.keyframe_insert(data_path="location", index=2, frame=frame)
    cam.rotation_mode = "QUATERNION"
    cam.data.clip_end = 4000
    # Sample the orbit so the camera stays aimed at the stack between the end poses.
    for frame in (*range(1, 60, 5), 60):
        t = (frame - 1) / 59
        phase = t * t * (3 - 2 * t)
        azimuth = math.radians(-135 + 28 * phase)
        elevation = math.radians(65 - 44 * phase)
        target = Vector((-1 + phase, 0, 2 - 6 * phase))
        xy = math.cos(elevation)
        direction = Vector((xy * math.cos(azimuth), xy * math.sin(azimuth), -math.sin(elevation)))
        cam.location = target + direction * 480
        rotation = aim(cam.location, target, Vector((0, 0, -1))).to_quaternion()
        cam.rotation_quaternion = rotation @ Quaternion((0, 0, 1), math.radians(-19 + 28 * phase))
        cam.data.lens = 222 - 71 * phase - 14 * math.sin(phase * math.pi)
        for at in (frame, 156 - frame):
            cam.keyframe_insert(data_path="location", frame=at)
            cam.keyframe_insert(data_path="rotation_quaternion", frame=at)
            cam.data.keyframe_insert(data_path="lens", frame=at)
    scene.frame_end = 155
    scene.frame_set(78)


def camera(scene: Any, view: str) -> None:
    """Place a stills camera or set the animation keys for the exploded view."""
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    if view == "exploded":
        explode(scene, cam)
        return
    camera_at, target, lens, roll, focus = VIEWS[view]
    a = math.radians(roll)
    up = (math.sin(a), math.cos(a), 0) if view != "section" else (0, 0, -1)
    cam.data.lens = lens
    cam.location = camera_at
    cam.rotation_euler = aim(Vector(camera_at), Vector(target), Vector(up)).to_euler()
    cam.data.dof.use_dof = view in ("dial", "back", "macro")
    cam.data.dof.focus_distance = (Vector(camera_at) - Vector((*target[:2], focus))).length
    cam.data.dof.aperture_fstop = 0.2 if view == "macro" else 0.13
    cam.data.dof.aperture_blades = 9


def running(scene: Any) -> None:
    """Bake two seconds at tenfold slow motion. One parent per rigid shaft."""
    import watch_blender as w
    import watch_mechanics as mech

    shaft_for = {name: spec.shaft for name, spec in mech.GEARS.items()}
    for shaft, names in {
        "barrel": ("barrel lid",),
        "center": (
            "center extension",
            "minute staff",
            "minute hand",
            "minute hand lume",
            "pivot cap",
        ),
        "fourth": ("fourth extension",),
        "escape": ("escape wheel", *(f"escape pin {i}" for i in range(20))),
        "balance": (
            "balance wheel",
            "balance staff",
            "impulse pin",
            "roller",
            "collet",
            *(f"timing screw {i}" for i in range(12)),
        ),
        "pallet": ("pallet stone 0", "pallet stone 1", "pallet lever", "guard pin"),
        "sweep": ("sweep pipe", "sweep"),
        "hour": ("hour pipe", "hour hand", "hour hand lume"),
        "date": ("date ring", "date slots", "date"),
        "moon": ("night sky", "moon slots", "moon", "star"),
        "moon drive": ("moon crank", "moon finger"),
        "date drive": ("date crank", "date finger"),
    }.items():
        shaft_for.update(dict.fromkeys(names, shaft))
    scene.render.fps = 60
    scene.frame_start, scene.frame_end = 1, 1200
    # Subframe keys resolve the brief unlocks and drops between video frames.
    beats = np.arange(61, 1201, 120)
    frames = np.unique(
        np.r_[np.arange(1, 1202), (beats[:, None] + np.arange(-120, 121) / 32).ravel()]
    )
    position = mech.run((frames - 61) / 600)

    def curve(owner: Any, path: str, values: np.ndarray, index: int = -1) -> None:
        owner.keyframe_insert(data_path=path, index=index, frame=1)
        track = owner.animation_data.action.fcurves[0]
        track.keyframe_points.add(len(frames) - 1)
        track.keyframe_points.foreach_set(
            "co", np.column_stack((frames, values)).astype("f").ravel()
        )
        for point in track.keyframe_points:
            point.interpolation = "LINEAR"
        track.update()

    pivots = {}
    for obj in list(scene.objects):
        name = obj.name.split(".")[0]
        shaft = shaft_for.get(name)
        if name.endswith(" arbor") and name[:-6] in position:
            shaft = name[:-6]
        if shaft not in position:
            continue
        if shaft not in pivots:
            pivot = bpy.data.objects.new("Axis / " + shaft, None)
            scene.collection.objects.link(pivot)
            pivot.empty_display_size = 0.15
            pivot.location = (*mech.AXES[shaft], 0)
            curve(pivot, "rotation_euler", position[shaft], 2)
            pivots[shaft] = pivot
        obj.parent = pivots[shaft]
        obj.location = -obj.parent.location
    # Absolute shape keys follow the same angular history as the arbors.
    for name, shaft, angles, spring, width, lo, hi in (
        (
            "hairspring",
            "balance",
            np.arange(-33, 34) * mech.AMPLITUDE / 32,
            mech.hairspring,
            mech.HAIR_WIDTH,
            2.90,
            3.03,
        ),
        ("mainspring", "barrel", np.arange(-6, 3) * 0.0001, mech.mainspring, 0.10, 1.22, 3.10),
    ):
        obj = bpy.data.objects[name]
        for angle in angles:
            key = obj.shape_key_add(name=f"{math.degrees(angle):+.4f}°", from_mix=False)
            key.interpolation = "KEY_CATMULL_ROM"
            coords = w.strip(spring(angle), width, lo, hi).v
            key.data.foreach_set("co", coords.astype("f").ravel())
        keys = obj.data.shape_keys
        keys.use_relative = False
        curve(
            keys,
            "eval_time",
            np.interp(position[shaft], angles, [k.frame for k in keys.key_blocks]),
        )
    for k, t in enumerate(beats):
        scene.timeline_markers.new("Entry" if k % 2 == 0 else "Exit", frame=int(t))
    scene.frame_set(1)


def main() -> None:
    """Render the view and file named after ``--``."""
    args = sys.argv[sys.argv.index("--") + 1 :]
    meshes, out, view = Path(args[0]), Path(args[1]), args[2]
    samples = int(args[3]) if len(args) > 3 else 128
    animate = view == "running"
    load(meshes, view)
    if animate:
        view = "movement"
    scene = bpy.context.scene
    if view == "section":
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, -30, 2.5))
        section = bpy.context.object
        section.scale = (80, 60, 40)
        section.hide_render = True
        section.hide_set(True)
        for obj in scene.objects:
            if obj != section:
                cut = obj.modifiers.new("section", "BOOLEAN")
                cut.operation, cut.solver, cut.object = "DIFFERENCE", "MANIFOLD", section
    if animate:
        for name in ("Calendar", "Hands", "Dial", "Bezel", "Case", "Caseback", "Bridges"):
            bpy.data.collections[name].hide_render = True
            bpy.data.collections[name].hide_viewport = True
        running(scene)
        VIEWS[view] = ((-10, -24, 67), (-0.2, -1.2, 2.4), 93, 9, 2.7)
    camera(scene, view)
    stage(scene, view, samples)
    if out.suffix == ".blend":
        for area in bpy.context.screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.region_3d.view_perspective = "CAMERA"
                space.overlay.show_overlays = False
                space.shading.color_type = "MATERIAL"
        bpy.ops.wm.save_as_mainfile(filepath=str(out.resolve()), compress=True)
    else:
        scene.render.filepath = str(out.resolve())
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
