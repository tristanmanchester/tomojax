"""Render and verify the Studio workspaces with `uv run --no-sync python tools/verify_studio.py`."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

import h5py
import jax
import msgspec
import numpy as np
from PIL import Image, ImageStat

import tomojax as tj
from tomojax.io.api import registered_members

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tomojax.wire.arrays import Array

ROOT = Path(__file__).resolve().parents[1]
STUDIO = ROOT / "studio"
EXECUTABLE = "tomojax-studio"
PROJECT_MANIFEST = "project.tomojax.json"

# The start screen has no open project. The remaining views restore saved state.
PROJECT_VIEWS = {
    "Scans": ("scan", "Projection", "reconstruct"),
    "Recipes": ("scan", "Projection", "reconstruct"),
    "Reconstruct": ("scan", "Sinogram", "reconstruct"),
    "Explore": ("aligned", "Volume", "align"),
    "Compare": ("ramp", "Axial", "reconstruct"),
    "Jobs": ("ramp", "Axial", "reconstruct"),
}
# The recipe a new project starts with: flats and darks, the centre, and the reconstruction
# TomoJAX picks for the scan.
USUAL_RECIPE: dict[str, object] = {
    "id": "recipe-usual",
    "name": "Usual treatment",
    "steps": [
        {
            "id": f"step-{operation}",
            "operation": operation,
            "on": True,
            "keep": False,
            "ways": [
                {"id": f"way-{operation}", "name": name, "on": True, "do": {"settings": settings}}
            ],
        }
        for operation, name, settings in (
            ("flat_dark", "Flats and darks", {}),
            ("align", "Centre only", {"fit": "center"}),
            ("reconstruct", "Automatic", {}),
        )
    ],
}
CONNECTION_VIEWS = (
    "connections",
    "editor",
    "connect",
    "prompt-trust",
    "prompt-password",
    "prompt-passphrase",
    "prompt-code",
    "prompt-retry",
    "prompt-changed",
    "ssh-login",
    "ssh-needs-login",
    "ssh-worker-version",
    "ssh-platform-error",
    "ssh-upload-error",
    "ssh-discover",
    "ssh-environment",
    "ssh-install",
    "ssh-install-error",
    "resources-workstation",
    "resources-queue",
    "resources-cpu",
    "resources-gpu",
    "resources-refusal",
    "resources-many",
    "session-entry",
    "session-starting",
    "session-resources",
    "session-restarting",
    "session-restart",
    "session-gpu",
    "connecting",
    "closed",
    "reopen-needs-login",
    "login-needed",
    "logging-in",
    "blocked",
    "blocked-project",
    "results-unanswered",
    "results-checking",
    "results-unusable",
    "prepare-empty",
    "results",
    "browser",
    "copy-to",
    "copy-from",
    "starting",
    "connected",
    "executor-stopped",
    "not-live",
    "reconnected",
    "other-data",
)
# Workspaces captured again with a running TomoJAX executor, their forms validated.
READY_VIEWS = ("scans", "reconstruct")
ACTIVITY_STATES = ("queued", "running", "finished", "failed", "interrupted", "unknown", "cancelled")
VIEWS = ("start", *(workspace.lower() for workspace in PROJECT_VIEWS))
# Named scenes (studio/crates/tomojax-studio/src/scenes.rs), each over the saved project
# it starts from: menus, recipe steps, volume modes, series and the questions Studio asks.
MENU_VIEWS = {
    "project-menu": "scans",
    "project-settings": "scans",
    "location-menu": "scans",
    "activity": "scans",
    "new-project": "scans",
    "shortcuts": "scans",
    "agent-start": "scans",
    "agent-panel": "scans",
    "agent-approval": "scans",
    "overview": "scans",
    "result": "scans",
    "result-record": "scans",
    "compare-results": "scans",
    "compare-flip": "scans",
    "compare-difference": "scans",
    "scans-recipe": "scans",
    "scans-stop": "scans",
    "scans-queue": "scans",
    "scans-results": "scans",
    "scans-lamino": "scans",
    "scans-cone": "scans",
    "recipe-ways": "recipes",
    "recipe-four-ways": "recipes",
    "recipe-vary": "recipes",
    "recipe-removed": "recipes",
    "recipe-add": "recipes",
    "volume-planes": "jobs",
    "volume-3d": "jobs",
    "volume-both": "jobs",
    "tiff": "scans",
    "series": "scans",
    "series-review": "scans",
    "project-closed": "scans",
}


def locate_binary(*, binary: Path | None = None, build: bool = False) -> Path | None:
    """Use an explicit executable, a Cargo release build, or an installed Studio."""
    if binary is not None:
        return binary.resolve() if binary.is_file() and os.access(binary, os.X_OK) else None

    target = Path(os.environ.get("CARGO_TARGET_DIR", STUDIO / "target")).resolve()
    built = target / "release" / EXECUTABLE
    if build:
        _ = subprocess.run(
            [
                "cargo",
                "build",
                "--locked",
                "--release",
                "--manifest-path",
                str(STUDIO / "Cargo.toml"),
                "--target-dir",
                str(target),
                "--bin",
                EXECUTABLE,
                "--bin",
                "tomojax-worker",
            ],
            check=True,
        )
    candidates = (built,) if build else (built, Path(sys.executable).parent / EXECUTABLE)
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path.resolve()
    installed = None if build else shutil.which(EXECUTABLE)
    return Path(installed).resolve() if installed else None


# A fixed afternoon, so captures show dates a person would see and stay the same each run.
TAKEN = 1_796_133_600_000  # 1 Dec 2026, 14:00 UTC, in milliseconds
MINUTE = 60_000


def write_fixture(root: Path, size: int = 32, views: int = 64) -> dict[str, Path]:
    """Write one parallel-beam acquisition and saved project state for each workspace."""
    root.mkdir()
    with jax.default_device("cpu"):
        scan = tj.simulate("shepp", size=size, n_views=views, seed=0).scan
        tj.save(root / "scan.nxs", scan)
        results = {
            "ramp": tj.reconstruct(scan, "fbp", filter="ramp"),
            "hann": tj.reconstruct(scan, "fbp", filter="hann"),
        }
    detector = scan.detector

    def members(name: str) -> dict[str, Array]:
        with h5py.File(root / name) as file:
            return registered_members(file, Path(name))

    projections = members("scan.nxs")["projections"]
    scan_input: dict[str, object] = {
        "name": "Simulated Shepp scan",
        "path": "scan.nxs",
        "kind": "scan",
        "arrays": {"projections": projections},
    }
    assets: list[dict[str, object]] = [
        dict(scan_input, id="scan", managed=True, created=TAKEN, simulated=True)
    ]
    jobs: list[dict[str, object]] = []
    for name, result in results.items():
        path = f"{name}.nxs"
        tj.save(root / path, result)
        volume = members(path)["volume"]
        assets.append(
            {
                "id": name,
                "name": f"FBP · {name.title()}",
                "path": path,
                "kind": "reconstruction",
                "parent": "scan",
                "managed": True,
                "created": TAKEN + len(assets) * MINUTE,
                "simulated": False,
                "method": "fbp",
                "arrays": {"volume": volume},
            }
        )
        jobs.append(
            {
                "id": f"recon-{name}",
                "name": f"Reconstruct · {name.title()}",
                "operation": "reconstruct",
                "parameters": {"method": "fbp", "filter": name},
                "inputs": [dict(scan_input, asset="scan")],
                "submitted": TAKEN,
                "status": "completed",
                "stage": "Complete",
                "result": name,
                "destination": path,
            }
        )

    poses = np.zeros((views, 6))
    poses[:, 3] = 0.25 * np.sin(np.deg2rad(scan.angles))
    reference = results["ramp"]
    aligned = tj.Alignment(
        scan.with_poses(poses), {"fixture": True}, reference.volume, reference.grid
    )
    tj.save(root / "aligned.nxs", aligned)
    assets.append(
        {
            "id": "aligned",
            "name": "Aligned Shepp scan",
            "path": "aligned.nxs",
            "kind": "alignment",
            "parent": "scan",
            "managed": True,
            "created": TAKEN + len(assets) * MINUTE,
            "simulated": False,
            "arrays": members("aligned.nxs"),
        }
    )

    projects: dict[str, Path] = {}
    for workspace, (active, view, operation) in PROJECT_VIEWS.items():
        label = workspace.lower()
        project = root / label
        project.mkdir()
        for asset in ("scan", "aligned", *results):
            # Independent manifests and shared immutable file contents.
            _ = shutil.copyfile(root / f"{asset}.nxs", project / f"{asset}.nxs")
        state: dict[str, object] = {
            "active": active,
            "selected": ["ramp", "hann"] if workspace == "Compare" else [active],
            "compare": ["ramp", "hann"] if workspace == "Compare" else [None, None],
            "view": view,
            "workspace": workspace,
            "indices": [size // 2] * 3,
            "projection": views // 8,
            "sinogram": detector.nv // 2,
            "window": None,
            "colormap": "",
            "invert": False,
            "camera": [0, 0],
            "clip": [0, 0, 0],
            "density": 0,
            "lighting": 0,
            "zoom": 0,  # Studio restores its default camera and display settings.
            "pan": [0, 0],
            "operation": operation,
            "parameters": {"method": "fbp"} if operation == "reconstruct" else {},
        }
        document: dict[str, object] = {
            "version": 4,
            "id": "studio-verification",
            "name": "Studio verification",
            "created": TAKEN,
            "modified": TAKEN,
            "assets": assets,
            "jobs": jobs,
            "recipes": [USUAL_RECIPE],
            "runs": [],
            "workspace": state,
        }
        _ = (project / PROJECT_MANIFEST).write_bytes(msgspec.json.encode(document))
        projects[label] = project
    return projects


@dataclass(frozen=True)
class ImageStats:
    """PNG dimensions and mean spatial variance across visible RGB channels."""

    width: int
    height: int
    variance: float


def validate_png(path: Path, expected: tuple[int, int]) -> ImageStats:
    """Check a rendered PNG's format, dimensions and visible variation."""
    if not path.is_file():
        raise ValueError(f"{path.name} was not produced")
    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError(f"{path.name} is not a PNG")
        if image.size != expected:
            raise ValueError(
                f"{path.name} is {image.width}x{image.height}, expected {expected[0]}x{expected[1]}"
            )
        rgba = image.convert("RGBA")
        visible = Image.alpha_composite(Image.new("RGBA", image.size, "black"), rgba).convert("RGB")
    variance = sum(ImageStat.Stat(visible).var) / 3
    if variance < 1.0:
        raise ValueError(f"{path.name} is blank or nearly uniform (RGB variance {variance:.3g})")
    return ImageStats(*expected, round(variance, 3))


@dataclass(frozen=True)
class Viewport:
    """Logical viewport dimensions and device scale passed to Rune."""

    width: int
    height: int
    scale: float

    @property
    def size(self) -> str:
        """The logical size in Rune's width-by-height syntax."""
        return f"{self.width}x{self.height}"

    @property
    def pixels(self) -> tuple[int, int]:
        """Output dimensions using Rune's float32 multiplication and rounding."""
        with np.errstate(over="ignore", invalid="ignore"):
            scale = np.float32(self.scale)
            return (
                math.floor(float(np.float32(self.width) * scale) + 0.5),
                math.floor(float(np.float32(self.height) * scale) + 0.5),
            )


def capture_live(
    stage: Path, env: dict[str, str], viewport: Viewport
) -> dict[str, dict[str, object]]:
    """Exercise the export form and connection states with the native application tests."""
    views: dict[str, dict[str, object]] = {}
    expected = viewport.pixels
    # The export test runs the debug Studio and starts its sibling worker.
    _ = subprocess.run(
        ["cargo", "build", "--locked", "-p", "tomojax-worker"],
        cwd=STUDIO,
        env=env,
        check=True,
    )
    path = stage / "export.png"
    fixture = subprocess.run(
        [sys.executable, str(ROOT / "tests/_export_fixture.py"), str(stage / "package")],
        capture_output=True,
        text=True,
        check=True,
    )
    env["PYTHONPATH"] = fixture.stdout.strip()
    env["TOMOJAX_TEST_PYTHON"] = sys.executable
    env["TOMOJAX_EXPORT_UI_EVIDENCE"] = json.dumps([str(path), viewport.size, str(viewport.scale)])
    _ = subprocess.run(
        [
            "cargo",
            "test",
            "--locked",
            "-p",
            "tomojax-studio",
            "--bin",
            EXECUTABLE,
            "queued_exports_match_the_cli",
            "--",
            "--ignored",
        ],
        cwd=STUDIO,
        env=env,
        check=True,
        timeout=240,
    )
    views["export"] = {"file": path.name, **asdict(validate_png(path, expected))}
    # Real recipe runs: one job makes a result for each way, and a pinned centre holds.
    for test in (
        "a_run_makes_one_result_per_way_in_one_job",
        "a_pinned_centre_opens_every_run_there_and_leaves_the_fit",
    ):
        _ = subprocess.run(
            [
                "cargo",
                "test",
                "--locked",
                "-p",
                "tomojax-studio",
                "--bin",
                EXECUTABLE,
                test,
                "--",
                "--ignored",
            ],
            cwd=STUDIO,
            env=env,
            check=True,
            timeout=300,
        )
    for scene in READY_VIEWS:
        path = stage / f"{scene}-ready.png"
        env["TOMOJAX_READY_CAPTURE"] = json.dumps(
            [str(path), viewport.size, str(viewport.scale), scene]
        )
        _ = subprocess.run(
            [
                "cargo",
                "test",
                "--locked",
                "-p",
                "tomojax-studio",
                "--bin",
                EXECUTABLE,
                "ready_workspace_capture",
                "--",
                "--ignored",
            ],
            cwd=STUDIO,
            env=env,
            check=True,
            timeout=240,
        )
        views[f"{scene}-ready"] = {"file": path.name, **asdict(validate_png(path, expected))}
    del env["TOMOJAX_READY_CAPTURE"]
    env["TOMOJAX_CONNECTION_CAPTURES"] = json.dumps(
        [str(stage), viewport.size, str(viewport.scale)]
    )
    _ = subprocess.run(
        [
            "cargo",
            "test",
            "--locked",
            "-p",
            "tomojax-studio",
            "--bin",
            EXECUTABLE,
            "named_project_reads_and_reconnects",
            "--",
            "--ignored",
            "--nocapture",
        ],
        cwd=STUDIO,
        env=env,
        check=True,
        timeout=360,
    )
    _ = subprocess.run(
        [
            "cargo",
            "test",
            "--locked",
            "-p",
            "tomojax-studio",
            "--bin",
            EXECUTABLE,
            "batch_jobs_reconnect_with_the_session_executor_queued",
            "--",
            "--ignored",
            "--nocapture",
        ],
        cwd=STUDIO,
        env=env,
        check=True,
        timeout=240,
    )
    for label in (*CONNECTION_VIEWS, *(f"activity-{state}" for state in ACTIVITY_STATES)):
        path = stage / f"{label}.png"
        views[label] = {"file": path.name, **asdict(validate_png(path, expected))}
    return views


def capture(binary: Path | None, out_dir: Path, viewport: Viewport, *, build: bool = False) -> Path:
    """Capture saved workspaces and, with a source build, the live export form."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.json"
    with TemporaryDirectory(prefix=".verify-", dir=out_dir) as temporary:
        stage = Path(temporary).resolve()
        runtime = stage / "runtime"
        runtime.mkdir(mode=0o700)
        env = os.environ.copy()
        for key in (
            "TOMOJAX_STUDIO_INPUT",
            "TOMOJAX_STUDIO_DEMO",
            "RUNE_CONTRAST",
            "RUNE_INCREASE_CONTRAST",
            "RUNE_MOTION_GATE",
            "RUNE_HEADLESS_WAIT",
        ):
            _ = env.pop(key, None)
        env["XDG_RUNTIME_DIR"] = str(runtime)
        # Live workflows use Cargo's debug profile. They can run while Cargo
        # links the release program used for the saved workspaces.
        with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as workers:
            live_env = {**env, "TOMOJAX_STUDIO_SETTINGS": str(stage / "live-settings.json")}
            live = workers.submit(capture_live, stage, live_env, viewport) if build else None
            executable = locate_binary(binary=binary, build=build)
            if executable is None:
                raise ValueError("Studio executable not found. Use --binary PATH or --build.")
            # Keep the visible suffix of the navigator path stable.
            projects = write_fixture(stage / "studio-visual-verification-fixture")

            def capture_saved(label: str) -> tuple[str, dict[str, object]]:
                path = stage / f"{label}.png"
                scene_env = {
                    **env,
                    "TOMOJAX_STUDIO_SETTINGS": str(stage / f"{label}-settings.json"),
                }
                project = MENU_VIEWS.get(label, label)
                if project in projects:
                    # Each capture opens its own copy: a scene's changes are autosaved into the
                    # project, and the next capture of a shared folder would start from them.
                    copy = stage / "captures" / label / projects[project].parent.name / project
                    _ = shutil.copytree(projects[project], copy)
                    scene_env["TOMOJAX_STUDIO_INPUT"] = str(copy)
                scene = ["--scene", label] if label in MENU_VIEWS else []
                try:
                    # Studio preloads the saved arrays before frame zero. Capture there
                    # to minimize wall-clock autosave changes in the status bar.
                    _ = subprocess.run(
                        [
                            str(executable),
                            "--snap",
                            str(path),
                            "--size",
                            viewport.size,
                            "--scale",
                            str(viewport.scale),
                            "--theme",
                            "light",
                            "--at",
                            "0",
                            *scene,
                        ],
                        env=scene_env,
                        check=True,
                        timeout=120,
                    )
                    return label, {"file": path.name, **asdict(validate_png(path, viewport.pixels))}
                except (subprocess.SubprocessError, OSError, ValueError) as error:
                    raise ValueError(f"Studio capture failed for {label}: {error}") from error

            views = dict(workers.map(capture_saved, (*VIEWS, *MENU_VIEWS)))
            if live is not None:
                views.update(live.result())
        summary: dict[str, object] = {
            "size": viewport.size,
            "scale": viewport.scale,
            "views": views,
        }
        _ = (stage / manifest.name).write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        for label in views:
            filename = f"{label}.png"
            _ = (stage / filename).replace(out_dir / filename)
        _ = (stage / manifest.name).replace(manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    """Capture the Studio workspaces and report the validated manifest path."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    _ = source.add_argument("--binary", type=Path, help="Path to a compiled tomojax-studio")
    _ = source.add_argument("--build", action="store_true", help="Build the locked release binary")
    _ = parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / ".artifacts" / "studio-snap",
        help="Output directory (default .artifacts/studio-snap in the checkout)",
    )
    _ = parser.add_argument(
        "--size", default="1440x900", help="Logical WIDTHxHEIGHT (default 1440x900)"
    )
    _ = parser.add_argument("--scale", type=float, default=2.0, help="Device scale (default 2)")
    args = parser.parse_args(argv)
    size = cast("str", args.size)
    scale = cast("float", args.scale)
    try:
        width, height = (int(part) for part in size.split("x"))
        if min(width, height) < 1 or not math.isfinite(scale) or scale <= 0:
            raise ValueError
        viewport = Viewport(width, height, scale)
        if min(viewport.pixels) < 1:
            raise ValueError
    except (ValueError, OverflowError):
        parser.error(
            "--size must be positive WIDTHxHEIGHT and --scale must produce positive pixels"
        )
    try:
        manifest = capture(
            cast("Path | None", args.binary),
            cast("Path", args.out_dir),
            viewport,
            build=cast("bool", args.build),
        )
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"verify_studio: {error}", file=sys.stderr)
        return 1
    live = 1 + len(READY_VIEWS) + len(CONNECTION_VIEWS) + len(ACTIVITY_STATES)
    count = len(VIEWS) + len(MENU_VIEWS) + live * int(args.build)
    print(f"Verified {count} Studio screenshots. See {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
