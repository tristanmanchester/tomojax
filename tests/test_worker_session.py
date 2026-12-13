"""A session a launcher allocates starts when work needs it and stays stopped when stopped."""

import json
import queue
import subprocess
import threading

import pytest

from tests._checks import required

from .worker_process import command as worker_command

pytestmark = pytest.mark.surface


def test_an_allocated_session_starts_on_need_and_stays_stopped(tmp_path):
    # `env` stands in for srun: a launcher in front of the executor, as on a cluster.
    with subprocess.Popen(
        worker_command("--session", "env", "--results", str(tmp_path)),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    ) as proc:
        rows: queue.Queue[dict] = queue.Queue()

        def read():
            for line in required(proc.stdout):
                rows.put(json.loads(line))

        threading.Thread(target=read, daemon=True).start()

        def send(rid, command):
            assert proc.stdin is not None
            proc.stdin.write(json.dumps({"id": rid, "command": command}) + "\n")
            proc.stdin.flush()

        def until(match, seconds=120):
            seen = []
            while True:
                row = rows.get(timeout=seconds)
                seen.append(row)
                if match(row):
                    return seen

        try:
            assert rows.get(timeout=60)["type"] == "ready"
            assert rows.get(timeout=60) == {
                "type": "executor",
                "state": "idle",
                "detail": None,
                "generation": 0,
            }
            # Browsing needs no session.
            send("list", {"type": "list", "path": str(tmp_path)})
            listed = until(lambda r: r.get("request") == "list")
            assert all(r["type"] != "executor" for r in listed), listed
            # Asking TomoJAX something starts the session; the request waits for it.
            send("describe", {"type": "describe"})
            seen = until(lambda r: r.get("request") == "describe" and r["type"] != "progress")
            states = [r["state"] for r in seen if r["type"] == "executor"]
            assert states[0] == "starting" and "ready" in states, states
            assert seen[-1]["type"] == "result", seen[-1]
            # Stop ends it, and nothing starts it again by itself.
            send("stop", {"type": "session_startup", "enabled": False})
            stopped = until(lambda r: r["type"] == "executor" and r["state"] == "gone")
            assert stopped[-1]["detail"] == "Session stopped"
            later = []
            try:
                while True:
                    later.append(rows.get(timeout=3))
            except queue.Empty:
                pass
            assert all(r.get("state") != "starting" for r in later), later
        finally:
            proc.kill()
