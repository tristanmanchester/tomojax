"""Simulate monochromatic laminography with mesh chords and near-field intensity transport."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tomojax import Detector, Grid

import numpy as np

PITCH = 0.00625
NU, NV = 1200, 864
TILT = 35.0
ENERGY = 54.0
SUP = 3
N_CAL = 16
COR = 3.65


def material(density: float, **fractions: float) -> np.ndarray:
    """Return attenuation and phase delay per mm from density (g/cm³) and mass fractions."""
    import xraylib

    weights: dict[int, float] = {}
    for formula, fraction in fractions.items():
        parsed = xraylib.CompoundParser(formula)
        for z, w in zip(parsed["Elements"], parsed["massFractions"], strict=True):
            weights[z] = weights.get(z, 0.0) + fraction * w
    mu_cm = density * sum(w * xraylib.CS_Total(z, ENERGY) for z, w in weights.items())
    electrons = sum(
        w * (z + xraylib.Fi(z, ENERGY)) / xraylib.AtomicWeight(z) for z, w in weights.items()
    )
    # Refractive decrement times the wave number, in radians per centimetre.
    radius_cm, wavelength_cm, avogadro = 2.8179403262e-13, 1.23984198e-7 / ENERGY, 6.02214076e23
    phase_cm = radius_cm * wavelength_cm * avogadro * density * electrons
    return np.array([mu_cm, phase_cm]) / 10


def optics() -> dict[str, np.ndarray]:
    """Embedded solids replace the same length of their enclosing material."""
    epoxy = material(1.25, C21H24O4=1)
    glass = material(2.55, SiO2=0.54, CaO=0.22, Al2O3=0.14, B2O3=0.07, MgO=0.03)
    copper = material(8.96, Cu=1)
    resist = material(1.3, C21H24O4=1)
    mold = material(1.95, C21H24O4=0.12, SiO2=0.88)
    aluminium = material(2.7, Al=1)
    solder = material(7.38, Sn=0.965, Ag=0.03, Cu=0.005)
    return {
        "laminate": epoxy,
        "cloth": glass - epoxy,
        "plane": copper - epoxy,
        "barrel": copper - epoxy,
        "routing": copper,
        "fanout": copper,
        "resist": resist,
        "finish": material(8.9, Ni=1),
        "tent": resist,
        "carrier": material(1.42, C22H10N2O5=1),
        "silicon": material(2.33, Si=1) - mold,
        "attach": material(1.45, SiO2=0.28, C21H24O4=0.72) - mold,
        "rdl": aluminium - mold,
        "aluminium": aluminium - mold,
        "mold": mold,
        "bond": material(19.32, Au=1) - mold,
        "solder": solder,
        "gas": -solder,
    }


class Chords:
    """Integrate closed solids. Along +y, front-facing facets enter and back-facing facets exit."""

    def __init__(self, root: Path, coeff: dict[str, np.ndarray]) -> None:
        import moderngl as gl

        c = self.ctx = gl.create_standalone_context(backend="egl")
        self.screen = c.simple_framebuffer((NU * SUP, NV * SUP), components=2, dtype="f4")
        self.screen.use()
        c.enable_only(gl.BLEND)
        c.blend_func = gl.ONE, gl.ONE
        self.program = c.program(
            vertex_shader="""#version 330
            uniform mat4 pose;
            uniform vec2 span;
            in vec3 point;
            in vec2 coefficient;
            out vec2 optical;
            void main(){
                vec3 lab=(pose*vec4(point,1.)).xyz;
                gl_Position=vec4(2.*lab.xz/span,0.,1.);
                optical=coefficient*lab.y;
            }""",
            fragment_shader="""#version 330
            in vec2 optical;
            out vec2 value;
            void main(){value=gl_FrontFacing ? -optical : optical;}
            """,
        )
        self.program["span"].value = (NU * PITCH, NV * PITCH)
        dtype = np.dtype([("normal", "<3f4"), ("tri", "<9f4"), ("tag", "<u2")])
        self.art = []
        for name, value in coeff.items():
            records: np.ndarray = np.fromfile(root / f"{name}.stl", dtype=dtype, offset=84)
            tri = records["tri"].reshape(-1, 3)
            buf = c.buffer(
                np.column_stack([tri, np.broadcast_to(value, (len(tri), 2))]).astype("f4")
            )
            self.art.append(c.vertex_array(self.program, [(buf, "3f 2f", "point", "coefficient")]))

    def render(self, pose: np.ndarray) -> np.ndarray:
        """Project a single view onto a super-sampled detector."""
        self.screen.clear()
        self.program["pose"].write(np.ascontiguousarray(pose.T, dtype="f4"))
        for part in self.art:
            part.render()
        return np.frombuffer(self.screen.read(components=2, dtype="f4"), np.float32).reshape(
            NV * SUP, NU * SUP, 2
        )


def crosscheck(root: Path) -> None:
    """Compare with independent gVXR mesh paths at an oblique angle."""
    from gvxrPython3 import gvxr as g

    co = optics()
    g.createNewContext("EGL")
    g.useParallelBeam()
    g.setDetectorNumberOfPixels(NU, NV)
    g.setDetectorPixelSize(PITCH, PITCH, "mm")
    g.setMonoChromatic(ENERGY, "keV", 1)
    for name in co:
        g.loadMeshFile(name, str(root / f"{name}.stl"), "mm")
        g.setCompound(name, "Si")
        g.setDensity(name, 1.0, "g/cm3")
        g.addPolygonMeshAsInnerSurface(name)
    poses = np.load(root / "motion.npz")["poses"]
    for i, view in enumerate([0, 73]):
        pose = poses[view]
        r, t = pose[:3, :3], pose[:3, 3]
        # Interlace native-resolution detector grids to keep gVXR's path
        # buffers small while testing every ray of the supersampled image.
        g.setDetectorUpVector(*(r.T @ [0, 0, 1]))
        ref = np.zeros((NV * SUP, NU * SUP, 2), np.float32)
        offsets = ((np.arange(SUP) + 0.5) / SUP - 0.5) * PITCH
        for row, dz in enumerate(offsets):
            for col, dx in enumerate(offsets):
                g.setSourcePosition(*(r.T @ ([dx, -100, dz] - t)), "mm")
                g.setDetectorPosition(*(r.T @ ([dx, 100, dz] - t)), "mm")
                block = ref[row::SUP, col::SUP]
                for name, value in co.items():
                    block += (
                        10 * np.asarray(g.computePathLength(name), np.float32)[:, :, None] * value
                    )
        candidate = np.load(root / f"fields{i}.npy")
        for channel, label in enumerate(("attenuation", "phase")):
            baseline = ref[:, :, channel]
            error = np.linalg.norm(candidate[:, :, channel] - baseline) / np.linalg.norm(baseline)
            print(f"gVXR comparison {view} {label}: {error:.6g}")
            if not error < 0.002:
                raise ValueError(f"{label} failed independent path check")
    g.destroy()


def plan(root: Path, n: int) -> tuple[np.ndarray, Grid, Detector, np.ndarray]:
    """Record the nominal geometry separately from the hidden stage movement."""
    from scipy.ndimage import gaussian_filter1d

    import tomojax as tj
    from tomojax.geometry import stack_view_poses

    angles = np.linspace(0, 360, n, endpoint=False)
    grid = tj.Grid(832, 832, 192, PITCH, PITCH, PITCH)
    det = tj.Detector(NU, NV, PITCH, PITCH)
    geom = tj.LaminographyGeometry(grid, det, angles, tilt=TILT)
    pose = np.array(stack_view_poses(geom, n), dtype=np.float64)
    t = np.deg2rad(angles)
    rng = np.random.default_rng(1168)
    slip = 0.5 + 0.5 * np.tanh((t - 3.57) / 0.028)
    shift = np.column_stack(
        [
            0.105 * np.cos(2 * t + 0.45) + 0.38 * np.sin(0.7 * t),
            0.088 * np.sin(2 * t - 0.6) - 0.57 * np.cos(0.49 * t),
        ]
    )
    # A specimen that shifts in its mount remains displaced in the rotating
    # frame. As the stage continues, its shadow does not stay fixed on the camera.
    shift += (pose[:, [0, 2], :3] @ [-3.4, 1.2, -0.68]) * slip[:, None]
    walk = gaussian_filter1d(rng.standard_normal(shift.shape), 15, axis=0)
    shift += 0.78 * walk + rng.normal(0, 0.028, shift.shape)
    shift -= shift.mean(axis=0)
    pose[:, 0, 3] += PITCH * (shift[:, 0] - COR)
    pose[:, 2, 3] += PITCH * shift[:, 1]
    np.savez(root / "motion.npz", poses=pose, shift_px=shift, cor_px=COR, angles=angles)
    return angles, grid, det, pose


def _sensor() -> tuple[Any, Any]:
    import cupy as cp
    from cupyx.scipy.ndimage import gaussian_filter

    rng = cp.random.RandomState(5244)
    shape = (NV, NU)

    def noise() -> Any:
        return rng.standard_normal(shape, dtype=cp.float32)

    y, x = cp.mgrid[-1 : 1 : complex(NV), -1 : 1 : complex(NU)].astype(cp.float32)
    # Scintillator texture, beam envelope, fixed-pattern gain and dark current.
    beam = (
        36500
        * cp.exp(-0.119 * y * y - 0.057 * x * x)
        * (1 + 0.013 * cp.sin(14 * y + 1.5 * x) + 0.005 * cp.cos(57 * y - 3 * x))
    )
    gain = 1 + 0.006 * noise() + 0.024 * gaussian_filter(noise(), 1.7)
    # Dust on the scintillator and weak column variation survive imperfect
    # flat-fielding when the optical response changes over the scan.
    dust = cp.zeros_like(gain)
    defects = np.random.default_rng(42)
    for u, v, r in defects.uniform([-1, -1, 1.3], [1, 1, 7.0], size=(13, 3)):
        d2 = ((x - float(u)) * NU / 2) ** 2 + ((y - float(v)) * NV / 2) ** 2
        dust += float(defects.uniform(0.03, 0.17)) * cp.exp(-d2 / (2 * float(r) ** 2))
    gain *= 1 - dust
    columns = 0.0015 * noise()[:1]
    dark = 109 + 2.6 * noise() + 0.9 * noise()[:, :1]

    def expose(incident: Any) -> np.ndarray:
        # Ten detector counts per absorbed X-ray on average. Share shot noise
        # between pixels while preserving the separately integrated mean PSF.
        quanta = 10 * rng.poisson(incident / 10).astype(cp.float32)
        signal = incident + gaussian_filter(quanta - incident, 0.66)
        return cp.clip(cp.rint(signal + dark + 2.8 * noise()), 0, 65535).astype(cp.uint16).get()

    def record(intensity: Any, j: int, n: int) -> np.ndarray:
        flux = 1 - 0.004 * j / n + 0.0009 * np.sin(j / 11)
        response = (
            1 + (columns + 0.055 * dust) * np.sin(2 * np.pi * j / n) + 0.001 * y * np.sin(j / 76)
        )
        # Small vertical drift of the illumination pattern relative to flats.
        drift = float(np.sin(0.008 * j))
        moving = beam + abs(drift) * (cp.roll(beam, 1 if drift > 0 else -1, axis=0) - beam)
        glare = gaussian_filter(intensity, 6)
        return expose(moving * gain * (0.989 * intensity + 0.011 * glare) * flux * response)

    def calibration(amount: float) -> np.ndarray:
        return expose(beam * gain * amount)

    return record, calibration


def _propagate(depth: Any, delay: Any) -> Any:
    # First-order transport of intensity. The wave phase is -delay. Form
    # conservative face fluxes from the unwrapped delay before detector blur.
    import cupy as cp
    from cupyx.scipy.ndimage import gaussian_filter

    transmission = cp.exp(-cp.maximum(0, depth))
    scale = 10 * (1.23984198e-6 / ENERGY) / (2 * np.pi * (PITCH / SUP) ** 2)
    intensity = transmission.copy()
    for axis in (0, 1):
        avg = 0.5 * (transmission + cp.roll(transmission, -1, axis))
        flux = avg * (cp.roll(delay, -1, axis) - delay)
        intensity += scale * (flux - cp.roll(flux, 1, axis))
    blurred = gaussian_filter(intensity, 0.62 * SUP)
    return blurred.reshape(NV, SUP, NU, SUP).mean(axis=(1, 3))


def acquire(out: Path, n: int) -> None:
    """Generate raw detector frames, calibration frames and simulation diagnostics."""
    import cupy as cp
    from PIL import Image

    root = out / "truth"
    angles, grid, det, poses = plan(root, n)
    coef = optics()
    (root / "optics.json").write_text(
        json.dumps({k: v.tolist() for k, v in coef.items()}, indent=2)
    )
    tracer = Chords(root, coef)
    record, calibration = _sensor()
    frames = np.empty((n + 3 * N_CAL, NV, NU), np.uint16)

    for i in range(N_CAL):
        frames[i] = calibration(0)
        frames[i + N_CAL] = calibration(1)
        frames[-1 - i] = calibration(0.996)
    start = time.monotonic()
    total = None
    for j, pose in enumerate(poses):
        fields = tracer.render(pose)
        if j in (0, 73):
            np.save(root / f"fields{int(j > 0)}.npy", fields)
        if not np.all(np.isfinite(fields)):
            raise ValueError(f"nonfinite path, view {j}")
        optical = cp.asarray(fields)
        depth = optical[:, :, 0]
        if total is None:
            total = float(depth.sum())
        if abs(float(depth.sum()) / total - 1) > 0.003:
            raise ValueError(f"clipped view {j}")
        intensity = _propagate(depth, optical[:, :, 1])
        if not float(intensity.min()) > 0:
            raise ValueError(f"Intensity transport outside near-field regime in view {j}")
        counts = record(intensity, j, n)
        frames[j + 2 * N_CAL] = counts
        if j in (0, 73):
            Image.fromarray(np.uint8(255 * np.clip(counts / 38000, 0, 1) ** 0.7)).save(
                out / f"radiograph-{j}.png"
            )
        if j % 40 == 0:
            print(f"view {j}/{n} after {time.monotonic() - start:.1f} s", flush=True)
    _write(out / "inspection", frames, angles, grid, det)


def _write(raw: Path, frames: np.ndarray, angles: np.ndarray, grid: Grid, det: Detector) -> None:
    from tomojax.io.api import NXTomoMetadata, save_nxtomo

    raw.mkdir(exist_ok=True)
    n = len(angles)
    key = np.repeat([2, 1, 0, 1], [N_CAL, N_CAL, n, N_CAL]).astype(np.int32)
    meta = NXTomoMetadata(
        angles=np.pad(angles, (N_CAL * 2, N_CAL), mode="edge"),
        image_key=key,
        grid=grid.to_dict(),
        detector=det.to_dict(),
        geometry_type="lamino",
        geometry_meta={"tilt": TILT, "tilt_about": "x", "length_unit": "mm"},
        projection_domain="counts",
        sample_name="BGA-100 / synthetic",
        source_name="Simulated 54 keV parallel beam",
    )
    save_nxtomo(str(raw / "L0042.nxs"), frames, metadata=meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--views", default=960, type=int)
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    if args.reference:
        crosscheck(args.out / "truth")
    else:
        acquire(args.out, args.views)
