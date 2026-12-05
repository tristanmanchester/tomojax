"""Submit a local Git commit to the Diamond CUDA gate."""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess
import tarfile
import tempfile
from typing import cast
from uuid import uuid4

RUNNER = Path(__file__).with_suffix(".sh")


def git(*args: str) -> str:
    """Return one line of Git output."""
    return subprocess.check_output(["git", *args], text=True).strip()


def remote(command: str) -> list[str]:
    """Pass the command through the two noninteractive facility SSH hops.

    Keep-alives hold both hops open through the quiet minutes of the shared test phase.
    """
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ServerAliveInterval=30",
        "diamond",
        shlex.join(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ServerAliveInterval=30",
                "wilson.diamond.ac.uk",
                command,
            ]
        ),
    ]


def main() -> int:
    """Send only objects missing beyond the common commit, then stream the Slurm result."""
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("commit", nargs="?", default="HEAD")
    _ = parser.add_argument("--gpus", type=int, choices=(2, 4), default=2)
    options = parser.parse_args()
    revision = cast("str", options.commit)
    gpus = cast("int", options.gpus)
    head = git("rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}")
    # The remote main may have advanced past the laptop's last fetch. Its older
    # local merge base still excludes published history from an unpublished bundle.
    published = subprocess.run(
        ["git", "merge-base", head, "origin/main"], check=False, capture_output=True, text=True
    ).stdout.strip()
    request_bases = shlex.join(["bash", "-s", "--", "bases", head, published])
    with RUNNER.open("rb") as runner:
        known = subprocess.check_output(remote(request_bases), stdin=runner, text=True)
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        bundle = directory / "commit.bundle"
        if head not in known.splitlines():
            refs: list[str] = []
            for tip in known.splitlines():
                result = subprocess.run(
                    ["git", "merge-base", head, tip], capture_output=True, text=True, check=False
                )
                if result.returncode == 0:
                    refs.append("^" + result.stdout.strip())
            ref = f"refs/tomojax-gate/{uuid4().hex}"
            _ = git("update-ref", ref, head)
            try:
                _ = git("bundle", "create", str(bundle), ref, *refs)
            finally:
                _ = git("update-ref", "-d", ref, head)
        archive = directory / "request.tar"
        with tarfile.open(archive, "w") as request:
            request.add(RUNNER, arcname="runner.sh")
            if bundle.exists():
                request.add(bundle, arcname="commit.bundle")
        print(f"Sending {archive.stat().st_size:,} bytes for {head}", flush=True)
        command = (
            'set -eu; umask 077; root="/dls/tmp/$(id -un)/tomojax-gate"; '
            'run=$(mktemp -d "$root/runs/gate.XXXXXXXX"); '
            'tar -xf - -C "$run"; exec bash "$run/runner.sh" submit ' + f"{head} {gpus}"
        )
        with archive.open("rb") as request:
            return subprocess.run(remote(command), stdin=request, check=False).returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error
