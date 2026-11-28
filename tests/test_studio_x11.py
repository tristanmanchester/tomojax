"""Send native X11 input to Studio on the isolated display of the Studio CI job."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import time

import msgspec
import pytest
from tools import verify_studio


class _Workspace(msgspec.Struct):
    zoom: float
    indices: list[int]


class _Project(msgspec.Struct):
    workspace: _Workspace


@pytest.mark.surface
def test_native_ctrl_wheel_zoom_and_plain_wheel_step(tmp_path: Path) -> None:
    binary = os.environ.get("TOMOJAX_TEST_X11_STUDIO")
    if binary is None:
        pytest.skip("Run under Xvfb with TOMOJAX_TEST_X11_STUDIO set to the Studio executable")
    project = verify_studio.write_fixture(tmp_path / "projects")["explore"]
    manifest = project / verify_studio.PROJECT_MANIFEST
    document = msgspec.json.decode(manifest.read_bytes(), type=dict[str, object])
    workspace = document["workspace"]
    assert isinstance(workspace, dict)
    workspace["view"] = "Axial"
    manifest.write_bytes(msgspec.json.encode(document))
    env = dict(
        os.environ,
        TOMOJAX_STUDIO_INPUT=str(project),
        TOMOJAX_STUDIO_SETTINGS=str(tmp_path / "settings"),
    )
    env.pop("WAYLAND_DISPLAY", None)
    with subprocess.Popen([binary], env=env) as app:

        def saved(zoom: float, index: int, reason: str) -> None:
            deadline = time.monotonic() + 30
            while True:
                state = msgspec.json.decode(manifest.read_bytes(), type=_Project).workspace
                if state.zoom == pytest.approx(zoom) and state.indices[0] == index:
                    return
                assert app.poll() is None, f"Studio exited before {reason}"
                assert time.monotonic() < deadline, (
                    f"{reason}: expected ({zoom}, {index}), saved {state}"
                )
                time.sleep(0.05)

        try:

            def xdo(*args: str) -> str:
                return subprocess.check_output(["xdotool", *args], text=True, timeout=30).strip()

            window = xdo("search", "--sync", "--onlyvisible", "--pid", str(app.pid))
            saved(1.0, 16, "the Explore workspace to open")
            xdo("windowfocus", "--sync", window, "mousemove", "--window", window, "640", "440")
            # winit maps each synthetic X11 button edge to a line delta. Send one edge
            # per notch. Headless wheel scripts bypass this host-to-pinch conversion.
            xdo("keydown", "Control_L", "mousedown", "4", "keyup", "Control_L")
            saved(1.2, 16, "viewer::wheel::on_magnify needs Rune Ctrl+wheel to zoom in by 1.2")
            xdo("mousedown", "5")
            saved(1.2, 17, "viewer::wheel::handle needs one plain notch to step one image")
        finally:
            app.terminate()
