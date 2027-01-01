from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import shutil
import subprocess
from typing import IO, TYPE_CHECKING, TypedDict, Unpack

if TYPE_CHECKING:
    from collections.abc import Sequence


def _normalize_command(cmd: Sequence[str]) -> list[str]:
    args = [str(part) for part in cmd]
    if not args or not args[0]:
        raise ValueError("command must include an executable")
    executable = args[0]
    if not Path(executable).is_absolute():
        resolved = shutil.which(executable)
        if resolved is None:
            raise FileNotFoundError(f"Unable to resolve executable {executable!r}")
        executable = resolved
    args[0] = str(Path(executable).resolve())
    return args


class _RunOptions(TypedDict, total=False):
    check: bool
    capture_output: bool
    stdout: int | IO[bytes] | None
    stderr: int | IO[bytes] | None
    stdin: int | IO[bytes] | None
    timeout: float | None
    env: Mapping[str, str] | None
    cwd: str | Path | None
    text: bool
    encoding: str | None
    errors: str | None
    input: str | bytes | None


def run_resolved_command(
    cmd: Sequence[str], **kwargs: Unpack[_RunOptions]
) -> subprocess.CompletedProcess[bytes | str]:
    """Run a resolved command with shell disabled."""
    normalized = _normalize_command(cmd)
    return subprocess.run(normalized, shell=False, **kwargs)  # noqa: PLW1510  # nosec B603


def check_output_resolved_command(
    cmd: Sequence[str],
    *,
    stderr: int | None = None,
    text: bool = False,
) -> bytes | str:
    """Run a resolved command and return stdout with shell disabled."""
    normalized = _normalize_command(cmd)
    return subprocess.check_output(  # nosec B603
        normalized,
        shell=False,
        stderr=stderr,
        text=text,
    )
