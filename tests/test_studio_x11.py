"""Send native X11 input to Studio on the isolated display of the Studio CI job."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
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


class _Element(msgspec.Struct):
    id: int
    nm: str


class _Frame(msgspec.Struct):
    m: list[_Element] = msgspec.field(default_factory=list)
    e: list[list[float]] = msgspec.field(default_factory=list)
    g: list[int] = msgspec.field(default_factory=list)


def _visible_controls(trace: Path) -> dict[str, tuple[int, int]]:
    """Locate controls from the real window's rendered frames, including removals."""
    names: dict[int, str] = {}
    centers: dict[int, tuple[int, int]] = {}
    if trace.exists():
        for line in trace.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"):
                break
            frame = msgspec.json.decode(line, type=_Frame)
            for item in frame.m:
                names[item.id] = item.nm.rsplit("/", 1)[-1]
            for item in frame.e:
                index, x, y, width, height = item[:5]
                centers[int(index)] = (round(x + width / 2), round(y + height / 2))
            for index in frame.g:
                _ = centers.pop(index, None)
    return {names[i]: center for i, center in centers.items() if i in names}


def _login_peer(root: Path) -> None:
    peer = root / "ssh"
    peer.write_text(
        """#!/bin/sh
set -eu
case "$1" in -G) echo "hostname $3"; exit;; esac
case "$*" in
*' -O check '*) test -f "$HOME/signed-in"; exit;;
*' -O stop '*) rm -f "$HOME/signed-in"; exit;;
*'BatchMode=yes'*)
    if test ! -f "$HOME/signed-in"; then echo 'Permission denied (keyboard-interactive).' >&2; exit 255; fi
    case "$*" in *'uname -sm'*) echo 'Linux x86_64'; exit;; esac
    echo 'Disk quota exceeded' >&2
    exit 1;;
esac
test "$("$SSH_ASKPASS" "Facility password:")" = native-password || exit 255
touch "$HOME/first-accepted"
while test ! -f "$HOME/next-challenge"; do sleep .02; done
test "$("$SSH_ASKPASS" "One-time code:")" = 291034 || exit 255
touch "$HOME/signed-in"
""",
        encoding="utf-8",
    )
    peer.chmod(0o700)


def _login_environment(tmp_path: Path, entry: str) -> dict[str, str]:
    _login_peer(tmp_path)
    env = dict(
        os.environ,
        HOME=str(tmp_path),
        TOMOJAX_STUDIO_PYTHON=sys.executable,
        XDG_CONFIG_HOME=str(tmp_path / "config"),
        TOMOJAX_STUDIO_SETTINGS=str(tmp_path / "settings"),
        PATH=f"{tmp_path}:{os.environ['PATH']}",
    )
    env.pop("WAYLAND_DISPLAY", None)
    env.pop("TOMOJAX_STUDIO_INPUT", None)
    if entry != "new":
        profiles = tmp_path / "config/tomojax/connections.toml"
        profiles.parent.mkdir(parents=True)
        _ = profiles.write_text(
            "[Beamline]\nssh=['scientist@beamline.example']\n", encoding="utf-8"
        )
        project = verify_studio.write_fixture(tmp_path / "projects")["explore"]
        manifest = project / verify_studio.PROJECT_MANIFEST
        document = msgspec.json.decode(manifest.read_bytes(), type=dict[str, object])
        document["connection"] = "Beamline"
        document["version"] = 3
        _ = manifest.write_bytes(msgspec.json.encode(document))
        env["TOMOJAX_STUDIO_INPUT"] = str(project)
    return env


@pytest.mark.surface
@pytest.mark.parametrize("entry", ["new", "status", "catalog"])
def test_native_ssh_prompts_take_typing_and_return_without_a_click(
    tmp_path: Path, entry: str
) -> None:
    from tempfile import TemporaryDirectory

    binary = os.environ.get("TOMOJAX_TEST_X11_STUDIO")
    if binary is None:
        pytest.skip("Run under Xvfb with TOMOJAX_TEST_X11_STUDIO set to the Studio executable")
    env = _login_environment(tmp_path, entry)
    trace = tmp_path / "window.jsonl"
    # Unix sockets have a short pathname limit on both supported client platforms.
    with (
        TemporaryDirectory(dir="/tmp") as runtime,
        subprocess.Popen(
            [binary, "--native", "--trace", str(trace)], env={**env, "XDG_RUNTIME_DIR": runtime}
        ) as app,
    ):

        def xdo(*args: str) -> str:
            return subprocess.check_output(["xdotool", *args], text=True, timeout=30).strip()

        def control(key: str, *, visible: bool = True) -> tuple[int, int]:
            deadline = time.monotonic() + 25
            while True:
                controls = _visible_controls(trace)
                if (key in controls) == visible:
                    return controls.get(key, (0, 0))
                assert app.poll() is None and time.monotonic() < deadline, (
                    key,
                    visible,
                    controls.keys(),
                )
                time.sleep(0.03)

        def click(key: str) -> None:
            x, y = control(key)
            _ = xdo("mousemove", "--window", window, str(x), str(y), "click", "1")

        try:
            window = xdo("search", "--sync", "--onlyvisible", "--pid", str(app.pid)).splitlines()[0]
            _ = xdo("windowfocus", "--sync", window)
            if entry == "new":
                _ = control("connect-elsewhere")
                _ = control("without-tomojax", visible=False)
                click("connect-elsewhere")
                click("host")
                _ = xdo("type", "scientist@beamline.example")
                click("save-profile")
            else:
                _ = control("connection-failure")
                if entry == "catalog":
                    click("failure-connections")
                    click("login")
                else:
                    click("connections")
            # From here the only input is keyboard input to the already-focused window.
            _ = control("ssh-answer")
            _ = xdo("type", "native-password")
            _ = xdo("key", "Return")
            _ = control("ssh-answer", visible=False)
            _ = (tmp_path / "next-challenge").touch()
            _ = control("ssh-answer")
            _ = xdo("type", "291034")
            _ = xdo("key", "Return")
            _ = control("ssh-form-error" if entry == "new" else "connection-failure")
            assert (tmp_path / "first-accepted").exists() and (tmp_path / "signed-in").exists()
        finally:
            app.terminate()
