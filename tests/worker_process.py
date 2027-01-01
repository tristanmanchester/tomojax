"""Start the worker built from this checkout with the active test interpreter."""

from functools import cache
import json
import os
from pathlib import Path
import subprocess
import sys


@cache
def worker_schema():
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource

    directory = Path(__file__).resolve().parents[1] / "docs/protocol"
    docs = [json.loads(p.read_text()) for p in directory.glob("*.schema.json")]
    registry = Registry().with_resources((d["$id"], Resource.from_contents(d)) for d in docs)
    return Draft202012Validator(
        next(d for d in docs if d["$id"].endswith("/worker.schema.json")), registry=registry
    )


@cache
def binary() -> str:
    if executable := os.environ.get("TOMOJAX_TEST_WORKER"):
        return executable
    studio = Path(__file__).resolve().parents[1] / "studio"
    build = subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "-p",
            "tomojax-worker",
            "--message-format=json",
        ],
        cwd=studio,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return next(
        row["executable"]
        for line in build.stdout.splitlines()
        if (row := json.loads(line)).get("executable") and row["target"]["name"] == "tomojax-worker"
    )


def command(*args: str) -> list[str]:
    return [binary(), "serve", "--python", sys.executable, *args]
