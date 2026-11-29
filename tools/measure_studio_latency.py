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
# Each scene: the view its project opens on, and the controls its script points at.
SCENES: dict[str, tuple[str, tuple[str, ...]]] = {
    # Slice steps, a crosshair drag, then the pointer moving over the slice.
    "Axial": ("Axial", ("scientific-canvas-9",)),
    # A turn of the 3D view, a pan, then zoom notches.
    "Volume": ("Volume", ("scientific-canvas-8",)),
    # Opens in 3D, so the volume refines at the 3D pane's size, then switches to the axial
    # slice at once and steps through it while the refinement goes on behind.
    "Refining": ("Volume", ("scientific-canvas-8", "thumbnail-Axial")),
}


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

        self.instance = ""
        try:
            found = cast("dict[str, object]", wait_for("the nested Hyprland", mine))
            self.instance = cast("str", found["instance"])
            self.socket = cast("str", found["wl_socket"])
            monitors = cast(
                "list[dict[str, float]]",
                wait_for("its output", lambda: hyprctl(self.instance, "monitors")),
            )
        except BaseException:
            self.close()
            raise
        self.size = (int(monitors[0]["width"]), int(monitors[0]["height"]))
        self.hz = monitors[0]["refreshRate"]

    def origin(self, pid: int) -> tuple[int, int]:
        """Where the window of process `pid` sits, in pointer coordinates."""
        return window_origin(self.instance, pid)

    def close(self) -> None:
        """Stops the nested Hyprland and removes its runtime directory."""
        self.process.terminate()
        try:
            _ = self.process.wait(10)
        except subprocess.TimeoutExpired:
            self.process.kill()
        if self.instance:
            shutil.rmtree(
                Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "hypr" / self.instance,
                ignore_errors=True,
            )


def window_origin(instance: str, pid: int) -> tuple[int, int]:
    """The top-left corner of the window of process `pid` in Hyprland `instance`."""

    def find() -> tuple[int, int] | None:
        for client in cast("list[dict[str, object]]", hyprctl(instance, "clients")):
            if client["pid"] == pid:
                x, y = cast("list[int]", client["at"])
                return (x, y)
        return None

    return cast("tuple[int, int]", wait_for("Studio's window", find))


class Live:
    """The current Hyprland session, on an empty workspace that is left when done.

    The virtual pointer moves the session's own cursor, so nobody should be using the machine.
    A blanked panel is turned on for the run; the workspace, the focused window, the cursor
    and the panel's power are put back on close.
    """

    def __init__(self) -> None:
        self.instance = os.environ.get("HYPRLAND_INSTANCE_SIGNATURE") or cast(
            "str", cast("list[dict[str, object]]", hyprctl("", "instances"))[0]["instance"]
        )
        self.socket = os.environ["WAYLAND_DISPLAY"]
        workspace = cast("dict[str, object]", hyprctl(self.instance, "activeworkspace"))
        window = cast("dict[str, object]", hyprctl(self.instance, "activewindow"))
        cursor = cast("dict[str, int]", hyprctl(self.instance, "cursorpos"))
        self.restore = (workspace["id"], window.get("address"), (cursor["x"], cursor["y"]))
        monitors = cast("list[dict[str, float]]", hyprctl(self.instance, "monitors", "all"))
        # An idle session blanks the panel, and a window on a blank panel draws no frames.
        self.blank = not all(m.get("dpmsStatus", True) for m in monitors)
        right = max(m["x"] + m["width"] / m["scale"] for m in monitors)
        bottom = max(m["y"] + m["height"] / m["scale"] for m in monitors)
        self.size = (round(right), round(bottom))
        self.hz = monitors[0]["refreshRate"]
        if self.blank:
            self.dispatch('hl.dsp.dpms({ action = "on" })')
            time.sleep(1)
        self.dispatch('hl.dsp.focus({ workspace = "empty" })')

    def dispatch(self, action: str) -> None:
        """Runs a Hyprland dispatcher, written in its Lua form, in the session."""
        env = dict(os.environ, HYPRLAND_INSTANCE_SIGNATURE=self.instance)
        _ = subprocess.run(
            ["hyprctl", "dispatch", action], env=env, check=True, timeout=10, capture_output=True
        )

    def origin(self, pid: int) -> tuple[int, int]:
        """Where the window of process `pid` sits, in pointer coordinates."""
        return window_origin(self.instance, pid)

    def close(self) -> None:
        """Returns to the workspace, window and cursor position that were showing."""
        workspace, window, (x, y) = self.restore
        self.dispatch(f"hl.dsp.focus({{ workspace = {workspace} }})")
        if window:
            self.dispatch(f'hl.dsp.focus({{ window = "address:{window}" }})')
        self.dispatch(f"hl.dsp.cursor.move({{ x = {x}, y = {y} }})")
        if self.blank:
            self.dispatch('hl.dsp.dpms({ action = "off" })')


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


def script(scene: str, at: dict[str, tuple[int, int]]) -> list[dict[str, object]]:
    """Inputs for `scene` at the controls' centres, starting a second after the pointer arrives."""
    x, y = at["scientific-canvas-9" if scene == "Axial" else "scientific-canvas-8"]
    events: list[dict[str, object]] = [{"t": 0.0, "type": "move", "x": x, "y": y}]

    def notches(start: float, gap: float, count: int) -> list[dict[str, object]]:
        return [
            {"t": start + gap * i, "type": "wheel", "x": x, "y": y, "dy": 120 * (-1) ** (i // 6)}
            for i in range(count)
        ]

    def drag(t: float, **extra: object) -> dict[str, object]:
        return {"t": t, "type": "drag", "x": x, "y": y, "dx": 300, "dy": 80, "dur": 1.5, **extra}

    if scene == "Axial":
        # The pointer rests and moves across the slice, as a mouse reports, reading values.
        hover: list[dict[str, object]] = [
            {"t": 10.0 + 0.008 * i, "type": "move", "x": x + i, "y": y + i // 3} for i in range(190)
        ]
        events += [*notches(1.0, 0.25, 24), drag(8.0), *hover]
    elif scene == "Volume":
        events += [drag(1.0), drag(3.0, button="middle"), *notches(5.0, 0.25, 24)]
    else:
        tx, ty = at["thumbnail-Axial"]
        events += [
            {"t": 0.2, "type": "drag", "x": tx, "y": ty, "dx": 0, "dy": 0, "dur": 0.02},
            *notches(1.0, 0.4, 40),
        ]
    return events


def studio(
    binary: Path,
    display: Nested | Live,
    project: Path,
    extra: dict[str, str],
    *args: str,
    log: Path | None = None,
) -> subprocess.Popen[bytes]:
    """Opens Studio on `project` in `display`, writing its output to `log`."""
    env = dict(
        os.environ,
        WAYLAND_DISPLAY=display.socket,
        TOMOJAX_STUDIO_INPUT=str(project),
        **extra,
    )
    _ = env.pop("DISPLAY", None)
    output = log.open("wb") if log else subprocess.DEVNULL
    return subprocess.Popen([str(binary), *args], env=env, stdout=output, stderr=output)


def copy_project(template: Path | None, root: Path, size: int, view: str) -> Path:
    """A project to open showing `view`: simulated, or a copy of `template`.

    The copy links to the template's data files, so a large volume is not copied.
    """
    if template is None:
        return replay_studio_input.project(root, size, view, [1.0, 1.0, 1.0])
    folder = root / template.name
    folder.mkdir(parents=True)
    for item in template.iterdir():
        if item.name == verify_studio.PROJECT_MANIFEST:
            document = cast("dict[str, dict[str, object]]", json.loads(item.read_text()))
            document["workspace"]["view"] = view
            _ = (folder / item.name).write_text(json.dumps(document))
        else:
            (folder / item.name).symlink_to(item.resolve())
    return folder


def stop(app: subprocess.Popen[bytes]) -> None:
    """Closes Studio as the window manager would, killing it if it does not exit."""
    app.terminate()
    try:
        _ = app.wait(15)
    except subprocess.TimeoutExpired:
        app.kill()


def measure(
    binary: Path,
    driver: Path,
    out: Path,
    view: str,
    size: int,
    display: Nested | Live,
    template: Path | None = None,
) -> dict[str, object]:
    """Times `view` in `display` and summarises the latency log and the 3D passes."""
    root = out / view
    try:
        settings = {"TOMOJAX_STUDIO_SETTINGS": str(root / "settings")}
        # Where the pane is, from a traced launch.
        opens, keys = SCENES[view]
        located = copy_project(template, root / "located", size, opens)
        trace = root / "trace.jsonl"
        app = studio(binary, display, located, settings, "--native", "--trace", str(trace))
        try:

            def found() -> dict[str, tuple[int, int]] | None:
                centres = {key: pane_centre(trace, key) for key in keys}
                return {k: c for k, c in centres.items() if c} if all(centres.values()) else None

            _ = wait_for("the controls", found)
            time.sleep(1)
            at = cast("dict[str, tuple[int, int]]", found())
        finally:
            stop(app)
        # The measured launch, untraced.
        project = copy_project(template, root / "measured", size, opens)
        log = root / "latency.jsonl"
        output = root / "studio.log"
        extra = {**settings, "TOMOJAX_STUDIO_LATENCY": str(log)}
        app = studio(binary, display, project, extra, log=output)
        try:
            origin = display.origin(app.pid)
            # The refinement scene starts while the volume still loads; the others once settled.
            time.sleep(3 if view == "Refining" else 8 if template is None else 20)
            moves = root / "script.json"
            placed = {k: (origin[0] + x, origin[1] + y) for k, (x, y) in at.items()}
            _ = moves.write_text(json.dumps(script(view, placed)))
            env = dict(os.environ, WAYLAND_DISPLAY=display.socket)
            _ = subprocess.run(
                [str(driver), str(moves), f"{display.size[0]}x{display.size[1]}"],
                env=env,
                check=True,
                timeout=60,
            )
            time.sleep(1)
        finally:
            stop(app)
        passes = [
            line
            for line in output.read_text(errors="replace").splitlines()
            if "3D ray pass" in line
        ]
        return {
            "view": view,
            "output": [*display.size, display.hz],
            **summary(log),
            "gpu": passes,
        }
    finally:
        display.close()
        # The projects are throwaway copies; the log and script stay.
        for copy in ("located", "measured"):
            shutil.rmtree(root / copy, ignore_errors=True)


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
    _ = parser.add_argument("--view", choices=sorted(SCENES), action="append")
    _ = parser.add_argument(
        "--live",
        action="store_true",
        help="Use the current Hyprland session on an empty workspace; moves its cursor",
    )
    _ = parser.add_argument(
        "--project", type=Path, help="Open this project's data instead of a simulated volume"
    )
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
    results: list[dict[str, object]] = []
    for view in cast("list[str] | None", args.view) or sorted(SCENES):
        root = out / view
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        display = Live() if cast("bool", args.live) else Nested(root, cast("str", args.mode))
        template = cast("Path | None", args.project)
        size = cast("int", args.size)
        results.append(measure(binary, driver, out, view, size, display, template))
    text = json.dumps(results, indent=1)
    _ = (out / "summary.json").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
