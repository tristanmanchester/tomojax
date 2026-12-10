"""Rebuild the watch-movement Studio project and capture the README and docs pictures.

    just studio-gallery [--work DIR] [--rebuild] [--verified DIR]

``examples/studio_watch_scan.py`` writes a raw scan of the README's watch movement
with an off-centre axis, a wobbling and drifting sample, ringing detector columns
and zingers, so Correct and Align each have something to fix. Studio then imports
the scan, runs its recipe once without alignment and once fitting everything, and
captures each picture from the finished project with a live worker
(``watch_gallery`` in ``studio/crates/tomojax-studio/src/app/gallery_tests.rs``).
``tools/verify_studio.py`` stays the small, fast capture set of ``just studio-verify``.

Creating the scan and both reconstructions needs a CUDA GPU, Blender 4.5 and
the gVXR environment of ``bench/README.md`` (under ``.artifacts`` or ``--blender``
and ``--gvxr-python``). A source build of Studio can recapture a completed project
in ``--work`` with software rendering. ``--rebuild`` starts the project again
from the scan.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING, cast

from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Sequence

ROOT = Path(__file__).resolve().parents[1]
STUDIO = ROOT / "studio"
SCAN = "Watch movement.nxs"


def capture(work: Path, scan: Path, stage: Path, size: str, scale: float) -> None:
    """Make or reopen the project in Studio and capture every picture into ``stage``."""
    stage.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in ("TOMOJAX_STUDIO_INPUT", "TOMOJAX_STUDIO_DEMO"):
        _ = env.pop(key, None)
    env["TOMOJAX_STUDIO_PYTHON"] = sys.executable
    env["TOMOJAX_GALLERY"] = json.dumps(
        [str(scan), str(work / "Watch movement"), str(stage), size, str(scale)]
    )
    # The capture drives the worker beside the test binary, so build it from this checkout.
    _ = subprocess.run(
        ["cargo", "build", "--release", "--locked", "-p", "tomojax-worker"],
        cwd=STUDIO,
        env=env,
        check=True,
    )
    _ = subprocess.run(
        [
            "cargo",
            "test",
            "--release",
            "--locked",
            "-p",
            "tomojax-studio",
            "--bin",
            "tomojax-studio",
            "watch_gallery",
            "--",
            "--ignored",
            "--nocapture",
        ],
        cwd=STUDIO,
        env=env,
        check=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Write the scan if needed, capture the pictures and copy them into the docs."""
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument(
        "--work",
        type=Path,
        default=ROOT / ".artifacts" / "studio-gallery",
        help="Folder for the scan, the project and the captures (about 2 GB)",
    )
    _ = parser.add_argument(
        "--out", type=Path, default=ROOT / "docs" / "images", help="Where the pictures go"
    )
    _ = parser.add_argument(
        "--verified",
        type=Path,
        help="Also publish the six guide scenes from a completed just studio-verify capture",
    )
    _ = parser.add_argument(
        "--rebuild", action="store_true", help="Make the project again from the scan"
    )
    _ = parser.add_argument("--blender", type=Path, help="Blender 4.5, if not under .artifacts")
    _ = parser.add_argument(
        "--gvxr-python", type=Path, help="Python of the gVXR environment, if not under .artifacts"
    )
    args = parser.parse_args(argv)
    work = cast("Path", args.work).resolve()
    scan = work / SCAN
    if not scan.exists():
        tools: list[str] = []
        for flag, path in (
            ("--blender", cast("Path | None", args.blender)),
            ("--gvxr-python", cast("Path | None", args.gvxr_python)),
        ):
            if path is not None:
                tools += [flag, str(path)]
        _ = subprocess.run(
            [sys.executable, str(ROOT / "examples" / "studio_watch_scan.py"), str(scan), *tools],
            check=True,
        )
    if cast("bool", args.rebuild):
        shutil.rmtree(work / "Watch movement", ignore_errors=True)
    stage = work / "captures"
    shutil.rmtree(stage, ignore_errors=True)
    capture(work, scan, stage, "1440x900", 2.0)
    out = cast("Path", args.out)
    pictures = sorted(stage.glob("*.png"))
    verified = cast("Path | None", args.verified)
    if verified is not None:
        scenes = (
            "start",
            "series-review",
            "overview",
            "activity-queued",
            "export",
            "agent-approval",
        )
        pictures.extend(verified / f"{scene}.png" for scene in scenes)
    for png in pictures:
        # Lossy WebP keeps the 2x captures sharp at a fifth of the PNG's size.
        with Image.open(png) as image:
            image.convert("RGB").save(out / f"studio-{png.stem}.webp", "WEBP", quality=90, method=6)
    print(f"Wrote {len(pictures)} pictures to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
