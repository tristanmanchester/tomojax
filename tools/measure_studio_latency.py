r"""Time Studio's real window from input to the screen, for scroll, drag and zoom.

Runs a nested Hyprland in a window of the current Wayland session, opens Studio inside it on
a simulated project, and moves its pointer through the wlroots virtual-pointer protocol
(`cargo build --release --example wayland_input`). Studio's latency log
(`TOMOJAX_STUDIO_LATENCY`) records each input's time from arrival in Studio's window to the
nested compositor's presentation report for the first frame showing its result, and to that
frame's encoding. The nested compositor reports when it showed the frame in its own window,
which the session's compositor puts on the panel a frame or so later::

    uv run --no-sync python tools/measure_studio_latency.py --out .artifacts/latency

Linux with a running Wayland compositor and Hyprland installed. Each run opens and closes one
window; nothing stays open.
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
import time
from typing import cast

import replay_studio_input
import verify_studio

CONFIG = """
hl.monitor({ output = "", mode = "%s", position = "0x0", scale = 1 })
hl.config({
    general = { gaps_in = 0, gaps_out = 0, border_size = 0 },
    decoration = { rounding = 0, shadow = { enabled = false }, blur = { enabled = false } },
    animations = { enabled = false },
    misc = { disable_hyprland_logo = true, disable_splash_rendering = true },
})
"""

# The main pane of each view: the 2D image or the 3D volume.
PANES = {"Axial": "scientific-canvas-9", "Volume": "scientific-canvas-8"}


def hyprctl(instance: str, *args: str) -> object:
    """A JSON reply from the Hyprland instance `instance`."""
    env = dict(os.environ, HYPRLAND_INSTANCE_SIGNATURE=instance)
    reply = subprocess.check_output(["hyprctl", "-j", *args], env=env, timeout=10)
    return cast("object", json.loads(reply))


def wait_for(what: str, check: object, seconds: float = 60) -> object:
    """Polls `check` until it returns something, for at most `seconds`."""
    deadline = time.monotonic() + seconds
    while True:
        found = check() if callable(check) else None
        if found:
            return found
        if time.monotonic() > deadline:
            raise TimeoutError(what)
        time.sleep(0.1)


class Nested:
    """A Hyprland inside the current session, stopped on exit."""

    def __init__(self, root: Path, mode: str) -> None:
        config = root / "hyprland.lua"
        _ = config.write_text(CONFIG % mode)
        self.process = subprocess.Popen(
            ["Hyprland", "-c", str(config)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        host = os.environ.get("HYPRLAND_INSTANCE_SIGNATURE") or ""

        def mine() -> dict[str, object] | None:
            for item in cast("list[dict[str, object]]", hyprctl(host, "instances")):
                if item["pid"] == self.process.pid:
                    return item
            return None

        found = cast("dict[str, object]", wait_for("the nested Hyprland", mine))
        self.instance = cast("str", found["instance"])
        self.socket = cast("str", found["wl_socket"])
        monitor = cast("list[dict[str, float]]", hyprctl(self.instance, "monitors"))[0]
        self.size = (int(monitor["width"]), int(monitor["height"]))
        self.hz = monitor["refreshRate"]

    def close(self) -> None:
        """Stops the nested Hyprland and removes its runtime directory."""
        self.process.terminate()
        try:
            _ = self.process.wait(10)
        except subprocess.TimeoutExpired:
            self.process.kill()
        shutil.rmtree(
            Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "hypr" / self.instance,
            ignore_errors=True,
        )


def pane_centre(trace: Path, key: str) -> tuple[int, int] | None:
    """The centre of element `key` in the last frame of a native trace that drew it."""
    names: dict[int, str] = {}
    centre: dict[int, tuple[int, int]] = {}
    if not trace.exists():
        return None
    for line in trace.read_bytes().splitlines():
        try:
            frame = cast("dict[str, list[object]]", json.loads(line))
        except json.JSONDecodeError:
            break
        for item in cast("list[dict[str, object]]", frame.get("m", [])):
            names[cast("int", item["id"])] = cast("str", item["nm"]).rsplit("/", 1)[-1]
        for row in cast("list[list[float]]", frame.get("e", [])):
            index, x, y, w, h = row[:5]
            centre[int(index)] = (round(x + w / 2), round(y + h / 2))
    return next((centre[i] for i, name in names.items() if name == key and i in centre), None)


def script(view: str, at: tuple[int, int]) -> list[dict[str, object]]:
    """Inputs for `view`, starting a second after the pointer arrives."""
    x, y = at
    events: list[dict[str, object]] = [{"t": 0.0, "type": "move", "x": x, "y": y}]
    if view == "Axial":
        # Notches a quarter second apart step slices; then a drag moves the crosshair.
        events += [
            {"t": 1.0 + 0.25 * i, "type": "wheel", "x": x, "y": y, "dy": 120 * (-1) ** (i // 6)}
            for i in range(24)
        ]
        events.append({"t": 8.0, "type": "drag", "x": x, "y": y, "dx": 200, "dy": 60, "dur": 1.5})
    else:
        events.append({"t": 1.0, "type": "drag", "x": x, "y": y, "dx": 300, "dy": 80, "dur": 1.5})
        events += [
            {"t": 3.5 + 0.25 * i, "type": "wheel", "x": x, "y": y, "dy": 120 * (-1) ** (i // 6)}
            for i in range(24)
        ]
    return events


def studio(
    binary: Path, nested: Nested, project: Path, extra: dict[str, str], *args: str
) -> subprocess.Popen[bytes]:
    """Opens Studio on `project` inside `nested`."""
    env = dict(
        os.environ,
        WAYLAND_DISPLAY=nested.socket,
        TOMOJAX_STUDIO_INPUT=str(project),
        **extra,
    )
    _ = env.pop("DISPLAY", None)
    return subprocess.Popen(
        [str(binary), *args], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )


def stop(app: subprocess.Popen[bytes]) -> None:
    """Closes Studio as the window manager would, killing it if it does not exit."""
    app.terminate()
    try:
        _ = app.wait(15)
    except subprocess.TimeoutExpired:
        app.kill()


def measure(
    binary: Path, driver: Path, out: Path, view: str, size: int, mode: str
) -> dict[str, object]:
    """Times `view` in its own nested Hyprland and summarises the latency log."""
    root = out / view
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    nested = Nested(root, mode)
    try:
        settings = {"TOMOJAX_STUDIO_SETTINGS": str(root / "settings")}
        # Where the pane is, from a traced launch.
        located = replay_studio_input.project(root / "located", size, view, [1.0, 1.0, 1.0])
        trace = root / "trace.jsonl"
        app = studio(binary, nested, located, settings, "--native", "--trace", str(trace))
        try:
            at = cast(
                "tuple[int, int]",
                wait_for("the pane", lambda: pane_centre(trace, PANES[view])),
            )
            time.sleep(1)
            at = pane_centre(trace, PANES[view]) or at
        finally:
            stop(app)
        # The measured launch, untraced.
        project = replay_studio_input.project(root / "measured", size, view, [1.0, 1.0, 1.0])
        log = root / "latency.jsonl"
        app = studio(binary, nested, project, {**settings, "TOMOJAX_STUDIO_LATENCY": str(log)})
        try:
            time.sleep(8)
            moves = root / "script.json"
            _ = moves.write_text(json.dumps(script(view, at)))
            env = dict(os.environ, WAYLAND_DISPLAY=nested.socket)
            _ = subprocess.run(
                [str(driver), str(moves), f"{nested.size[0]}x{nested.size[1]}"],
                env=env,
                check=True,
                timeout=60,
            )
            time.sleep(1)
        finally:
            stop(app)
        return {"view": view, "output": [*nested.size, nested.hz], **summary(log)}
    finally:
        nested.close()


def summary(log: Path) -> dict[str, object]:
    """Median and 95th percentile per input kind, in milliseconds."""
    rows = [cast("dict[str, object]", json.loads(line)) for line in log.read_text().splitlines()]
    out: dict[str, object] = {}
    for kind in sorted({cast("str", r["input"]) for r in rows}):
        mine = [r for r in rows if r["input"] == kind]
        result: dict[str, object] = {"inputs": len(mine)}
        for field in ("present_ms", "encode_ms"):
            values = sorted(cast("float", r[field]) for r in mine if r[field] is not None)
            if values:
                result[field] = {
                    "median": round(statistics.median(values), 1),
                    "p95": round(values[int(0.95 * (len(values) - 1))], 1),
                    "max": round(values[-1], 1),
                }
        out[kind] = result
    return out


def main(argv: list[str] | None = None) -> int:
    """Measures each view and prints the summary as JSON."""
    parser = argparse.ArgumentParser(description="Time Studio from input to the screen.")
    _ = parser.add_argument("--out", type=Path, required=True)
    _ = parser.add_argument("--binary", type=Path)
    _ = parser.add_argument("--size", type=int, default=128, help="Simulated volume edge")
    _ = parser.add_argument("--mode", default="1600x1000@120", help="Nested output mode")
    _ = parser.add_argument("--view", choices=sorted(PANES), action="append")
    args = parser.parse_args(argv)
    if not os.environ.get("WAYLAND_DISPLAY"):
        # Without a session to nest in, Hyprland would try to take the display itself.
        parser.error("run inside a Wayland session: WAYLAND_DISPLAY is not set")
    binary = verify_studio.locate_binary(binary=cast("Path | None", args.binary))
    if binary is None:
        parser.error("no Studio executable; build it or pass --binary")
    target = Path(os.environ.get("CARGO_TARGET_DIR", verify_studio.STUDIO / "target"))
    driver = target / "release" / "examples" / "wayland_input"
    if not driver.is_file():
        parser.error(f"no {driver}; run cargo build --release --example wayland_input")
    out = cast("Path", args.out)
    results = [
        measure(binary, driver, out, view, cast("int", args.size), cast("str", args.mode))
        for view in cast("list[str] | None", args.view) or sorted(PANES)
    ]
    text = json.dumps(results, indent=1)
    _ = (out / "summary.json").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
