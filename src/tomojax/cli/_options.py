"""Conventions every `tomojax` command shares.

Commands read ``INPUT`` (positional) and write ``-o/--output``, which must not
exist unless ``--force`` is given. ``--help`` lists the options most runs
need; expert settings stay out of it. A command with ``--config`` takes them in
that TOML file, whose keys ``--config-keys`` prints; the others take them as
options that ``--help`` does not list. Exit status is 0 on
success, 1 on operational failure, 2 on usage errors and 130 on interruption.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, Protocol

from tomojax._typed_arrays import object_list
from tomojax.core.input_files import check_output, reading

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from tomojax.cli._progress import ProgressParser
    from tomojax.cli._watch import WatchDirectory
    from tomojax.core.json_values import JsonValue

EXPERT_EPILOG = (
    "Expert settings are TOML keys for --config; --config-keys lists them with their defaults."
)
HIDDEN_EPILOG = "Expert options are accepted but not listed here; the documentation describes them."
EXIT_STATUS = "Exit status: 0 success, 1 failure, 2 usage error, 130 interrupted."


def add_output(parser: argparse.ArgumentParser, description: str) -> None:
    """Add ``-o/--output`` (stored as ``out``) and ``--force``."""
    _ = parser.add_argument(
        "-o", "--output", dest="out", required=True, metavar="OUTPUT", help=description
    )
    add_force(parser)


def add_force(parser: argparse.ArgumentParser) -> None:
    """Add ``--force``, which allows replacing existing outputs."""
    _ = parser.add_argument(
        "--force", action="store_true", help="Replace the output if it already exists"
    )


def add_grid(parser: argparse.ArgumentParser) -> None:
    """Resample the chosen physical field of view to user-supplied voxel counts."""
    _ = parser.add_argument(
        "--grid",
        type=int,
        nargs=3,
        metavar=("NX", "NY", "NZ"),
        default=None,
        help="Resample the selected field of view to NX x NY x NZ voxels",
    )


def add_checkpoint(parser: argparse.ArgumentParser) -> None:
    """Add ``--checkpoint DIR``, the Python ``checkpoint`` keyword."""
    _ = parser.add_argument(
        "--checkpoint",
        metavar="DIR",
        default=None,
        help="Keep the run's state in DIR: SIGTERM or Ctrl-C saves it and stops (exit 130), "
        "and the same command run again resumes, also after a time limit or a failed node; "
        "DIR is deleted when the run ends",
    )


def checkpointed[T](
    path: str | None, operation: Callable[[], T], *, request: JsonValue = None
) -> T:
    """Run ``operation`` owning the checkpoint at ``path`` (None: none) until it has saved.

    The checkpoint records ``request``, by default this command line and its
    working directory, so a later reader knows what to run again.
    """
    if path is None:
        return operation()
    import shlex
    import sys

    from tomojax.core.checkpoint import opened

    if request is None:
        command = f"{sys.argv[0]} {shlex.join(sys.argv[1:])}"  # argv[0] is "tomojax COMMAND"
        request = {"command": command, "cwd": str(Path.cwd())}
    with opened(path, request=request):
        return operation()


def options(parser: argparse.ArgumentParser) -> list[argparse.Action]:
    """The parser's arguments (argparse has no public way to list them)."""
    return parser._actions  # noqa: SLF001


def hide_expert(
    parser: argparse.ArgumentParser, public: Iterable[str], *, settings: str | None = None
) -> None:
    """Keep only ``public`` options (and positionals) in ``--help``; record the others' help.

    The help ends with ``settings``, what the expert settings are (a command with
    its own kind of settings says so; by default ``--config`` where the command has
    it, else the hidden options), and the exit statuses.
    """
    if settings is None:
        has_config = any("--config" in action.option_strings for action in options(parser))
        settings = EXPERT_EPILOG if has_config else HIDDEN_EPILOG
    keep = set(public) | {"-h", "--help", "--config", "--config-keys", "-o", "--output", "--force"}
    for action in options(parser):
        if action.option_strings and set(action.option_strings).isdisjoint(keep):
            if action.help != argparse.SUPPRESS:
                vars(action)["expert_help"] = action.help
            action.help = argparse.SUPPRESS
    ending = f"{settings.rstrip()}\n{EXIT_STATUS}"
    parser.epilog = ending if parser.epilog is None else f"{parser.epilog}\n\n{ending}"


class _Settings(Protocol):
    def __call__(self, *, method: str | None = None) -> Mapping[str, object]: ...


class _ConfigKeys(argparse.Action):
    def __init__(
        self,
        option_strings: Sequence[str],
        dest: str,
        settings: Mapping[str, object] | Callable[[], Mapping[str, object]] | None = None,
        method_settings: _Settings | None = None,
        method_flags: tuple[str, ...] = (),
    ) -> None:
        super().__init__(
            option_strings,
            dest,
            nargs=0,
            default=argparse.SUPPRESS,
            help="Print a TOML template for --config and exit",
        )
        self._settings = settings
        self._method_settings = method_settings
        self.method_flags = method_flags

    @cached_property
    def settings(self) -> Mapping[str, object]:
        """Resolve method defaults only for config validation or listing."""
        settings = self._settings
        if not isinstance(settings, Mapping) and settings is not None:
            return settings() or {}
        return settings or {}

    def _setting_entries(self, namespace: argparse.Namespace) -> dict[str, str]:
        method: object = getattr(namespace, "method", None)
        selected = (
            self._method_settings(method=method)
            if isinstance(method, str) and self._method_settings is not None
            else self.settings
        )
        # Setting a solver default can select that solver. Leave conditional
        # settings commented until the user chooses the method.
        inactive = self._method_settings is not None and method in (None, "auto")
        formatted: dict[str, str] = {}
        for key, value in selected.items():
            if value is None:
                formatted[key] = f"# {key} = ..."
            elif isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], str):
                default_val, note = value
                rhs = "..." if default_val is None else _toml(default_val)
                prefix = "# " if inactive or default_val is None else ""
                formatted[key] = f"{prefix}{key} = {rhs}  # {note}"
            else:
                prefix = "# " if inactive else ""
                formatted[key] = f"{prefix}{key} = {_toml(value)}"
        return formatted

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        *_args: object,
        **_kwargs: object,
    ) -> NoReturn:
        entries: dict[str, str] = {}
        settings = self._setting_entries(namespace)
        for action in options(parser):
            if not action.option_strings or action.dest in {"help", "config", "out", "force"}:
                continue
            if isinstance(action, _ConfigKeys):
                continue
            if action.dest in self.settings and action.dest not in settings:
                continue
            text = getattr(action, "expert_help", None) or action.help
            text = "" if text in (None, argparse.SUPPRESS) else str(text)
            # A flag that stores False documents what false means.
            constant: object = action.const
            negated = action.nargs == 0 and constant is False
            if negated:
                text = f"false: {text}" if text else ""
            default: object = (
                getattr(namespace, "method", action.default)
                if action.dest == "method"
                else action.default
            )
            suffix = f"  # {text}" if text else ""
            prefix = "# " if default is None else ""
            rhs = "..." if default is None else _toml(default)
            line = f"{prefix}{action.dest} = {rhs}{suffix}"
            if action.dest not in entries or not negated:
                _ = entries.setdefault(action.dest, line)
        for key, line in settings.items():
            _ = entries.setdefault(key, line)
        print("\n".join(entries[key] for key in sorted(entries)))
        parser.exit(0)


def _toml(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f'"{value}"'
    items = object_list(value)
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_toml(v) for v in items) + "]"
    return str(value)


def add_config(
    parser: argparse.ArgumentParser,
    *,
    settings: Mapping[str, object] | Callable[[], Mapping[str, object]] | None = None,
    method_settings: _Settings | None = None,
    method_flags: tuple[str, ...] = (),
) -> None:
    """Add ``--config FILE`` and ``--config-keys``.

    A config file's keys are the parser's options, and ``settings``: expert
    settings with no option, by name and default, which
    :func:`tomojax.cli.config.parse_args_with_config` returns as given. A callable
    defers loading method defaults until config validation or listing needs them.
    ``method_flags`` are method-dependent options included in the template
    that the parser already validates.
    """
    _ = parser.add_argument(
        "--config", metavar="FILE", help="Read option defaults (and expert settings) from TOML"
    )
    _ = parser.add_argument(
        "--config-keys",
        action=_ConfigKeys,
        settings=settings,
        method_settings=method_settings,
        method_flags=method_flags,
    )


def config_settings(parser: argparse.ArgumentParser) -> Mapping[str, object]:
    """The expert settings ``parser``'s config file may hold besides its options."""
    for action in options(parser):
        if isinstance(action, _ConfigKeys):
            return {k: v for k, v in action.settings.items() if k not in action.method_flags}
    return {}


def check_paths(
    parser: ProgressParser,
    *,
    inputs: Iterable[str | Path | None] = (),
    outputs: Iterable[str | Path | None] = (),
    force: bool = False,
    watch: WatchDirectory | None = None,
) -> None:
    """Require existing inputs and check for colliding destinations and existing outputs."""
    resolved_inputs: set[Path] = set()
    for path in inputs:
        if path is not None:
            candidate = Path(path)
            if not candidate.exists():
                raise FileNotFoundError(f"input not found: {path}")
            resolved_inputs.add(candidate)
    try:
        with reading(*resolved_inputs):
            paths = tuple(Path(p) for p in outputs if p is not None)
            check_destinations(paths, force=force)
    except FileExistsError as exc:
        parser.fail(str(exc), hint="pass --force to replace it")
    except ValueError as exc:
        parser.error(str(exc))
    if watch is not None:
        check_destinations((*paths, *watch.destinations), force=True)


def check_destinations(outputs: Iterable[Path], *, force: bool) -> None:
    """Check all caller-owned destinations against their inputs and each other."""
    from tomojax.errors import InvalidParameter

    destinations = tuple(outputs)
    seen: set[Path] = set()
    for path in destinations:
        resolved = path.resolve()
        if resolved in seen:
            raise InvalidParameter("path", f"duplicate output destination: {path}")
        seen.add(resolved)
        check_output(path)
    if not force:
        for path in destinations:
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"output already exists: {path}")


__all__ = [
    "EXPERT_EPILOG",
    "add_config",
    "add_force",
    "add_grid",
    "add_output",
    "check_paths",
    "config_settings",
    "hide_expert",
    "options",
]
