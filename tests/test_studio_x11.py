"""Send native X11 input to Studio on the isolated display of the Studio CI job."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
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


class _Window:
    def __init__(self, app: subprocess.Popen[bytes], trace: Path) -> None:
        self.app = app
        self.trace = trace
        self.window = self.xdo(
            "search", "--sync", "--onlyvisible", "--pid", str(app.pid)
        ).splitlines()[0]
        _ = self.xdo("windowfocus", "--sync", self.window)

    @staticmethod
    def xdo(*args: str) -> str:
        return subprocess.check_output(["xdotool", *args], text=True, timeout=30).strip()

    def control(self, key: str, *, visible: bool = True) -> tuple[int, int]:
        deadline = time.monotonic() + 30
        while True:
            controls = _visible_controls(self.trace)
            if (key in controls) == visible:
                return controls.get(key, (0, 0))
            if self.app.poll() is not None or time.monotonic() >= deadline:
                trace = self.trace.read_bytes() if self.trace.exists() else None
                threads = subprocess.run(
                    ["ps", "-L", "-p", str(self.app.pid), "-o", "comm,state,wchan"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                raise AssertionError(
                    f"{key=} {visible=} controls={list(controls)} pid={self.app.pid} "
                    f"returncode={self.app.returncode} trace={self.trace} "
                    f"size={len(trace) if trace is not None else 'missing'} "
                    f"first_bytes={trace[:300] if trace else trace!r}\n{threads.stdout}"
                )
            time.sleep(0.03)

    def click(self, key: str) -> None:
        x, y = self.control(key)
        _ = self.xdo("mousemove", "--window", self.window, str(x), str(y), "click", "1")


@contextmanager
def _window(binary: str, env: dict[str, str], trace: Path) -> Iterator[_Window]:
    with subprocess.Popen([binary, "--native", "--trace", str(trace)], env=env) as app:
        try:
            yield _Window(app, trace)
        finally:
            app.terminate()


@pytest.fixture
def native_studio() -> str:
    binary = os.environ.get("TOMOJAX_TEST_X11_STUDIO")
    if binary is None:
        pytest.skip("Run under Xvfb with TOMOJAX_TEST_X11_STUDIO set to the Studio executable")
    return binary


@pytest.mark.surface
@pytest.mark.parametrize("entry", ["new", "status", "catalog"])
def test_native_ssh_prompts_take_typing_and_return_without_a_click(
    tmp_path: Path, entry: str, native_studio: str
) -> None:
    _login_peer(tmp_path)
    env = _login_environment(tmp_path, entry)
    with (
        TemporaryDirectory(dir="/tmp") as runtime,
        _window(
            native_studio, {**env, "XDG_RUNTIME_DIR": runtime}, tmp_path / "window.jsonl"
        ) as window,
    ):
        if entry == "new":
            _ = window.control("connect-elsewhere")
            _ = window.control("without-tomojax", visible=False)
            window.click("connect-elsewhere")
            _ = window.control("host")
            _ = window.xdo("type", "scientist@beamline.example")
            window.click("save-profile")
        else:
            _ = window.control("login-needed")
            assert "connection-failure" not in _visible_controls(window.trace)
            window.click("connections")
            if entry == "catalog":
                _ = window.control("ssh-answer")
                window.click("close-files")
                _ = window.control("ssh-answer", visible=False)
                window.click("login")
        _ = window.control("ssh-answer")
        _ = window.xdo("type", "native-password")
        _ = window.xdo("key", "Return")
        _ = window.control("ssh-answer", visible=False)
        (tmp_path / "next-challenge").touch()
        _ = window.control("ssh-answer")
        _ = window.xdo("type", "291034")
        _ = window.xdo("key", "Return")
        _ = window.control("ssh-form-error" if entry == "new" else "connection-failure")
        assert (tmp_path / "first-accepted").exists() and (tmp_path / "signed-in").exists()


@contextmanager
def _sshd(root: Path) -> Iterator[Path]:
    # Only the matching throwaway client key can authorize a session on this loopback port.
    daemon = shutil.which("sshd") or "/usr/sbin/sshd"
    if not Path(daemon).is_file():
        pytest.skip("The native project-reopen test requires OpenSSH sshd")
    with socket.socket() as port_socket:
        port_socket.bind(("127.0.0.1", 0))
        port = port_socket.getsockname()[1]
    for key, phrase in [("host_key", ""), ("client_key", "fixture-passphrase")]:
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", phrase, "-f", root / key], check=True
        )
    remote = root / "remote"
    remote.write_text(
        f'#!/bin/sh\nexport HOME={shlex.quote(str(root))}\ncd "$HOME" && exec /bin/sh -c "$SSH_ORIGINAL_COMMAND"\n'
    )
    remote.chmod(0o700)
    config = root / "sshd.conf"
    config.write_text(f"""ListenAddress 127.0.0.1
Port {port}
HostKey {root}/host_key
PidFile {root}/sshd.pid
AuthorizedKeysFile {root}/client_key.pub
StrictModes no
UsePAM no
PasswordAuthentication no
KbdInteractiveAuthentication no
ForceCommand {remote}
""")
    client = root / "client.conf"
    client.write_text(f"""Host beamline.example
 HostName 127.0.0.1
 Port {port}
 ControlPath {root}/master
 IdentityFile {root}/client_key
 IdentitiesOnly yes
 IdentityAgent none
 UserKnownHostsFile {root}/known
 GlobalKnownHostsFile /dev/null
""")
    ssh = root / "ssh"
    ssh.write_text(f'#!/bin/sh\nexec /usr/bin/ssh -F {client} "$@"\n')
    ssh.chmod(0o700)
    with subprocess.Popen([daemon, "-D", "-e", "-f", config], stderr=subprocess.PIPE) as server:
        try:
            assert server.stderr is not None
            line = server.stderr.readline()
            assert b"Server listening on" in line, line
            yield ssh
        finally:
            subprocess.run(
                [ssh, "-O", "exit", "beamline.example"],
                capture_output=True,
                timeout=10,
                check=False,
            )
            server.terminate()


@pytest.mark.surface
def test_native_reopen_after_openssh_master_expires(tmp_path: Path, native_studio: str) -> None:
    env = _login_environment(tmp_path, "reopen")
    with TemporaryDirectory(dir="/tmp") as runtime, _sshd(Path(runtime)) as ssh:
        env.update(XDG_RUNTIME_DIR=runtime, PATH=f"{runtime}:{env['PATH']}")
        profile = tmp_path / "config/tomojax/connections.toml"
        profile.write_text(f"[Beamline]\nssh=['beamline.example']\npython='{sys.executable}'\n")
        # Connect, trust and sign in through Studio. Return must cancel an unverified key.
        with _window(native_studio, env, tmp_path / "first.jsonl") as first:
            _ = first.control("login-needed")
            first.click("connections")
            _ = first.control("ssh-fingerprint")
            _ = first.xdo("key", "Return")
            _ = first.control("ssh-fingerprint", visible=False)
            _ = first.control("login")
            assert not (Path(runtime) / "known").exists()
            first.click("login")
            _ = first.control("ssh-fingerprint")
            first.click("ssh-submit")
            _ = first.control("ssh-answer")
            _ = first.xdo("type", "fixture-passphrase")
            _ = first.xdo("key", "Return")
            first.click("choose-worker-path")
            _ = first.control("choose-worker-path", visible=False)
            manifest = Path(env["TOMOJAX_STUDIO_INPUT"]) / verify_studio.PROJECT_MANIFEST
            assert msgspec.json.decode(manifest.read_bytes())["results"]
        subprocess.run([ssh, "-O", "exit", "beamline.example"], check=True, timeout=10)
        with _window(native_studio, env, tmp_path / "reopen.jsonl") as reopened:
            _ = reopened.control("login-needed")
            assert "connection-failure" not in _visible_controls(reopened.trace)
            reopened.click("connections")
            _ = reopened.control("ssh-answer")
            _ = reopened.xdo("type", "fixture-passphrase")
            _ = reopened.xdo("key", "Return")
            _ = reopened.control("browse")
            assert "connection-failure" not in _visible_controls(reopened.trace)
