"""Generate the interactive gallery volumes and its static Markdown figure.

Run with the microstructures.py environment plus moderngl on a Linux EGL host.
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

from microstructures import MU, N, compare, simulate, specimens
import moderngl
import morphogen as mg
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "site" / "public" / "microstructures"


def volumes() -> None:
    """Store the FISTA-TV volume followed by its reference as unsigned bytes."""
    models = {name.lower(): model for name, model, _ in specimens()}
    models["tree"] = mg.models.BranchingNetwork(
        n_attractors=4800, step=0.018, roots=1, root_position="face", tip_radius=0.004
    )
    for name, model in models.items():
        print(name)
        scan, truth = simulate(model, periodic=False, seed=2) if name == "tree" else simulate(model)
        fit = compare(scan, truth)["FISTA-TV"]
        codes = np.rint(np.stack((fit, truth)) * (128 / MU))
        if not (codes.min() >= 0 and codes.max() <= 255):
            raise ValueError(f"{name} exceeds the display range")
        data = codes.astype(np.uint8).tobytes()
        (ASSETS / f"{name}.bin").write_bytes(gzip.compress(data, compresslevel=6, mtime=0))


def poster() -> None:
    """Use the browser shader at high resolution for the noninteractive version."""
    gl = moderngl.create_standalone_context(backend="egl")
    program = gl.program(
        vertex_shader="""#version 330
        void main() {
            vec2 p = vec2(gl_VertexID == 1 ? 3. : -1., gl_VertexID == 2 ? 3. : -1.);
            gl_Position = vec4(p, 0., 1.);
        }""",
        fragment_shader="#version 330\n" + (ASSETS / "volume.glsl").read_text(),
    )
    triangle = gl.vertex_array(program, [])
    side = 864
    target = gl.simple_framebuffer((side * 2, side * 2))
    target.use()
    program["size"].value = target.size
    colors = {"gyroid": (0.056, 0.54, 0.53), "foam": (0.99, 0.48, 0.12), "fibers": (0.35, 0.27, 1)}
    views = (
        ("gyroid", -37, 24, 0, 150.5, 1.1),
        ("tree", 8, 8, 2, N, 1.28),
        ("foam", -54, 25, 0, N, 1.04),
        ("fibers", -59, 28, 0, N, 1.06),
    )
    image = Image.new("RGB", (2 * side, 2 * side))
    for i, (name, yaw, pitch, mode, layer, zoom) in enumerate(views):
        data = gzip.decompress((ASSETS / f"{name}.bin").read_bytes())
        texture = gl.texture3d((N, N, N), 1, data[: N**3])
        texture.repeat_x = texture.repeat_y = texture.repeat_z = False
        texture.build_mipmaps()
        texture.use()
        program["angle"].value = tuple(np.deg2rad([yaw, pitch]))
        program["mode"].value = mode
        program["pigment"].value = colors.get(name, (1, 0.32, 0.1))
        program["layer"].value = layer
        program["zoom"].value = zoom
        program["gain"].value = 0.024
        triangle.render(vertices=3)
        frame = Image.frombytes("RGB", target.size, target.read()).transpose(
            Image.Transpose.FLIP_TOP_BOTTOM
        )
        texture.release()
        image.paste(
            frame.resize((side, side), Image.Resampling.LANCZOS), (i % 2 * side, i // 2 * side)
        )
    image.save(ROOT / "images/gallery/microstructure-atlas.webp", quality=94)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poster-only", action="store_true", help="Reuse the packed volumes.")
    if not parser.parse_args().poster_only:
        volumes()
    poster()
