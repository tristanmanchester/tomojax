r"""Replay an input sequence through Studio and record what the user would have seen.

Runs a release Studio headless in real time on a simulated project, feeds it a Rune input
script (drags, wheel bursts, keys, trackpad gestures), and writes the frames as a strip
plus each frame's CPU time while the input was happening::

    uv run --no-sync python tools/replay_studio_input.py drag.json \
        --out .artifacts/replay --view Volume --size 128

A script is Rune's headless script format: a list of timed events such as
``{"t": 1.0, "type": "drag", "x": 700, "y": 450, "dx": 200, "dy": 0, "dur": 0.5}`` or
``{"t": 1.0, "type": "wheel", "x": 700, "y": 450, "dy": 120, "precise": false}``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from typing import cast

import verify_studio

VIEWS = ("Volume", "Axial", "Coronal", "Sagittal", "Projection", "Sinogram")
FPS = 60


def project(root: Path, size: int, view: str, clip: list[float]) -> Path:
    """A simulated project open in Explore on the aligned volume, showing `view`.

    `clip` keeps fractions of the volume in x, y and z; a cut face makes its turning visible.
    """
    projects = verify_studio.write_fixture(root, size=size, views=max(64, size))
    path = projects["explore"]
    manifest = path / verify_studio.PROJECT_MANIFEST
    document = cast("dict[str, dict[str, object]]", json.loads(manifest.read_text()))
    # Studio restores the camera only with a zoom; these are its defaults.
    document["workspace"].update(
        view=view, zoom=1, camera=[35, 25], clip=clip, density=1, lighting=0.7, threshold=0.08
    )
    _ = manifest.write_text(json.dumps(document))
    return path


def input_span(script: Path) -> tuple[float, float]:
    """When the script's first event starts and its last one ends, in seconds."""
    loaded = cast(
        "list[dict[str, float]] | dict[str, list[dict[str, float]]]",
        json.loads(script.read_text()),
    )
    events = loaded["events"] if isinstance(loaded, dict) else loaded
    return (
        min(e.get("t", 0.0) for e in events),
        max(e.get("t", 0.0) + e.get("dur", 0.0) for e in events),
    )


def frame_times(trace: Path, start: float, end: float) -> list[float]:
    """CPU milliseconds of each frame drawn between `start` and `end` seconds, GPU excluded."""
    times: list[float] = []
    for line in trace.read_text().splitlines():
        record = cast("dict[str, float | dict[str, float]]", json.loads(line))
        t, quality = record.get("t"), record.get("quality")
        if isinstance(t, float) and isinstance(quality, dict) and start * 1000 <= t <= end * 1000:
            times.append(quality["cpu_ms"])
    return times


def main(argv: list[str] | None = None) -> int:
    """Replay one script and print the frame-time summary as JSON."""
    parser = argparse.ArgumentParser(description="Replay an input script through Studio.")
    _ = parser.add_argument("script", type=Path)
    _ = parser.add_argument("--out", type=Path, required=True)
    _ = parser.add_argument("--binary", type=Path)
    _ = parser.add_argument(
        "--project", type=Path, help="Copy this project folder instead of simulating one"
    )
    _ = parser.add_argument("--size", type=int, default=128, help="Simulated volume edge")
    _ = parser.add_argument("--view", choices=VIEWS, default="Volume")
    _ = parser.add_argument("--viewport", default="1440x900")
    _ = parser.add_argument("--scale", default="1", help="Device pixels per point")
    _ = parser.add_argument("--every", type=int, default=4, help="Keep every Nth frame")
    _ = parser.add_argument("--cols", type=int, default=6)
    _ = parser.add_argument("--crop", help="x,y,w,h in points; default the whole window")
    _ = parser.add_argument("--clip", default="1,1,1", help="Kept fraction of x,y,z")
    args = parser.parse_args(argv)
    script, out = cast("Path", args.script), cast("Path", args.out)
    crop = cast("str | None", args.crop)

    binary = verify_studio.locate_binary(binary=cast("Path | None", args.binary))
    if binary is None:
        parser.error("no Studio executable; build it or pass --binary")
    start, end = input_span(script)
    out.mkdir(parents=True, exist_ok=True)
    # Studio saves the camera into the project, so each run starts from a fresh copy.
    template = cast("Path | None", args.project)
    if template is not None:
        folder = Path(shutil.copytree(template, out / "project" / template.name))
    else:
        folder = project(
            out / "project",
            cast("int", args.size),
            cast("str", args.view),
            [float(v) for v in cast("str", args.clip).split(",")],
        )
    trace = out / "trace.jsonl"
    command = [
        str(binary),
        "--script", str(script),
        "--realtime",
        "--size", cast("str", args.viewport),
        "--scale", cast("str", args.scale),
        "--theme", "light",
        "--trace", str(trace),
        "--strip", str(out / "strip.png"),
        "--start", f"{start}",
        "--frames", str(int((end - start + 0.5) * FPS)),
        "--every", str(cast("int", args.every)),
        "--cols", str(cast("int", args.cols)),
    ]  # fmt: skip
    if crop:
        command += ["--crop", crop]
    env = dict(os.environ, TOMOJAX_STUDIO_INPUT=str(folder))
    run = subprocess.run(command, env=env, check=True, capture_output=True, text=True)
    # Rune reports how many frames a real-time run managed: under the display's rate, frames
    # took longer than a refresh on CPU and GPU together.
    report = (run.stdout + run.stderr).splitlines()
    ms = sorted(frame_times(trace, start, end + 0.5))
    summary: dict[str, object] = {
        "frames": len(ms),
        "median_ms": round(statistics.median(ms), 2) if ms else None,
        "p95_ms": round(ms[int(0.95 * (len(ms) - 1))], 2) if ms else None,
        "max_ms": round(ms[-1], 2) if ms else None,
        "whole_run": next((line for line in report if "wall" in line), ""),
        "gpu": [line for line in report if line.startswith("3D ray pass")],
    }
    _ = (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
