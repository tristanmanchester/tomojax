"""Hold the code to its recorded shape: public API, CLI vocabulary and debt ratchets.

Package line counts appear in the guardrails report. After an intended API
change or debt reduction, run ``python tools/guardrails.py --write`` and commit
the updated records with the change.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import tomllib
from types import ModuleType

import pytest

import tomojax

pytestmark = pytest.mark.surface

ROOT = Path(__file__).resolve().parents[1]
UPDATE = "run `python tools/guardrails.py --write` and commit the result"


def _guardrails() -> ModuleType:
    spec = importlib.util.spec_from_file_location("guardrails", ROOT / "tools" / "guardrails.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_public_api_matches_the_recorded_surface() -> None:
    guardrails = _guardrails()
    recorded = guardrails.SURFACE_FILE.read_text(encoding="utf-8").splitlines()
    current = guardrails.api_surface().splitlines()
    diff = list(difflib.unified_diff(recorded, current, "recorded", "current", lineterm=""))
    assert not diff, "the public API changed; if intended, " + UPDATE + ":\n" + "\n".join(diff[:80])


class _NoTorch:
    """Make ``import torch`` fail as it does where torch is not installed."""

    def find_spec(self, name: str, *_args: object) -> None:
        if name.partition(".")[0] == "torch":
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)


def test_optional_torch_surface_needs_no_torch_installation(monkeypatch):
    # Not sys.modules["torch"] = None: libraries that look torch up there
    # (SciPy's array API support) would then fail where torch is merely absent.
    for name in [name for name in sys.modules if name.partition(".")[0] == "torch"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_NoTorch(), *sys.meta_path])
    surface = _guardrails().api_surface()
    assert "class tomojax.torch.Projector(" in surface
    assert (
        ".adjoint(self, projections: torch.Tensor, *, poses: torch.Tensor | None=None)" in surface
    )


def _compare(name: str, recorded: object, current: object, problems: list[str]) -> None:
    if isinstance(recorded, dict) and isinstance(current, dict):
        for key in sorted(set(recorded) | set(current)):
            _compare(f"{name}.{key}", recorded.get(key, 0), current.get(key, 0), problems)
    elif isinstance(recorded, list) and isinstance(current, list):
        added = sorted(set(current) - set(recorded))
        removed = sorted(set(recorded) - set(current))
        if added:
            problems.append(f"{name} gained {added}: fix these rather than raise the ratchet")
        if removed:
            problems.append(f"{name} lost {removed}: well done; {UPDATE} to lock it in")
    elif current != recorded:
        assert isinstance(current, int) and isinstance(recorded, int)
        verb = "rose" if current > recorded else "fell"
        advice = "bring it back down" if verb == "rose" else f"well done; {UPDATE} to lock it in"
        problems.append(f"{name} {verb} from {recorded} to {current}: {advice}")


def test_code_health_ratchets_only_tighten() -> None:
    guardrails = _guardrails()
    recorded = json.loads(guardrails.RATCHET_FILE.read_text(encoding="utf-8"))
    problems: list[str] = []
    _compare("ratchets", recorded, guardrails.ratchets(), problems)
    assert not problems, "\n".join(problems)


def test_package_line_growth_passes_but_new_debt_fails(tmp_path, monkeypatch):
    guardrails = _guardrails()
    src = tmp_path / "src" / "tomojax"
    src.mkdir(parents=True)
    monkeypatch.setattr(guardrails, "ROOT", tmp_path)
    monkeypatch.setattr(guardrails, "SRC", src)
    monkeypatch.setattr(guardrails, "STUDIO_CRATES", tmp_path / "studio" / "crates")
    module = src / "example.py"
    module.write_text("pi = 3.14\n", encoding="utf-8")
    recorded = guardrails.ratchets()
    assert guardrails._code_lines() == {"(modules)": 1}

    module.write_text("pi = 3.14\ntau = 2 * pi\n", encoding="utf-8")
    assert guardrails._code_lines() == {"(modules)": 2}
    problems = []
    _compare("ratchets", recorded, guardrails.ratchets(), problems)
    assert problems == []

    module.write_text("from typing import Any\n\npi: Any = 3.14\n", encoding="utf-8")
    _compare("ratchets", recorded, guardrails.ratchets(), problems)
    assert problems == ["ratchets.explicit_any rose from 0 to 1: bring it back down"]


def test_no_subpackage_shares_a_root_name() -> None:
    # A subpackage named like a root function replaces it once imported.
    package = ROOT / "src" / "tomojax"
    directories = {entry.name for entry in package.iterdir() if entry.is_dir()}
    modules = {
        entry.stem for entry in package.iterdir() if entry.suffix == ".py" and entry.is_file()
    }
    for name in tomojax.__all__:
        assert name not in directories, f"tomojax.{name} is also a subpackage"
        assert name not in modules, f"tomojax.{name} is also a module"


_STANDARD_OPTIONS = {"-h", "--help", "-o", "--output", "--force", "--config", "--config-keys"}
# Public CLI options and the Python keyword each one is, by command. An option
# with no Python equivalent says why it is command-line only.
_CLI_VOCABULARY: dict[str, dict[str, tuple[str, str] | str]] = {
    "serve": {},
    "mcp": {"--connection": "names the machine that runs the executor"},
    "reconstruct": {
        "--dry-run": "prints the resolved reconstruction plan",
        "--method": ("reconstruct", "method"),
        "--filter": ("reconstruct", "filter"),
        "--iterations": ("reconstruct", "iterations"),
        "--tv-weight": ("reconstruct", "tv_weight"),
        "--nonnegative": ("reconstruct", "nonnegative"),
        "--warm-start": ("reconstruct", "warm_start"),
        "--grid": ("reconstruct", "grid"),
        "--slices": ("reconstruct", "slices"),
        "--region": ("reconstruct", "region"),
        "--apply-poses": ("load", "apply_poses"),
        "--include-scan": ("save", "include_scan"),
        "--preview": "file output",
        "--watch-dir": "file output: images of the solve as it progresses (progress.previews)",
        "--checkpoint": ("reconstruct", "checkpoint"),
        "--progress": "terminal display",
    },
    "align": {
        "--progress": "progress reporting",
        "--fit": ("align", "fit"),
        "--grid": ("align", "grid"),
        "--region": ("align", "region"),
        "--method": ("align", "method"),
        "--iterations": ("align", "iterations"),
        "--image-iterations": ("align", "image_iterations"),
        "--tolerance": ("align", "tolerance"),
        "--motion": ("align", "motion"),
        "--interpolation": ("align", "interpolation"),
        "--resolution": ("align", "resolution"),
        "--apply-poses": ("load", "apply_poses"),
        "--checkpoint": ("align", "checkpoint"),
        "--watch-dir": "file output: images of the solve as it progresses (progress.previews)",
        "--dry-run": "prints the selected parameters and grid without fitting",
    },
    "correct": {
        "--flats": ("load", "flats"),
        "--darks": ("load", "darks"),
        "--angles": ("load", "angles"),
        "--pixel-size": ("load", "pixel_size"),
        "--geometry": ("load", "geometry"),
        "--tilt": "a field of the geometry --geometry declares",
        "--dry-run": "prints what would be written (and writes --preview) without correcting",
        "--binning": "Frames.corrected(binning=), or Scan.binned",
        "--views": "index ranges; Python calls Frames.selected",
        "--crop": "Y0:Y1,X0:X1; Python calls Frames.cropped",
        "--progress": "progress.watch and its command-line rendering",
        "--reject-views": "the RejectViews step",
        "--zingers": "the Zingers step",
        "--rings": "the Rings step",
        "--preview": "file output",
    },
}
_HELP_BUDGET = 16


def _actions(command: str) -> list[argparse.Action]:
    from tomojax.cli._options import options  # check-public-imports: allow-private

    module = f"tomojax.cli.{command}"
    parser_module = importlib.import_module(module)
    build = getattr(parser_module, "build_parser", None) or parser_module._build_parser
    return options(build())


def _public_options(command: str) -> set[str]:
    return {
        option
        for action in _actions(command)
        if action.help != argparse.SUPPRESS
        for option in action.option_strings
        if option.startswith("--")
        and option not in _STANDARD_OPTIONS
        # --no-x is --x's other half, not an option of its own.
        and not (isinstance(action, argparse.BooleanOptionalAction) and option.startswith("--no-"))
    }


@pytest.mark.parametrize("command", sorted(_CLI_VOCABULARY))
def test_cli_options_use_the_python_names(command: str) -> None:
    vocabulary = _CLI_VOCABULARY[command]
    assert _public_options(command) == set(vocabulary), (
        "every public option needs an entry in _CLI_VOCABULARY: its Python keyword, "
        "or why it is command-line only"
    )
    for option, target in vocabulary.items():
        if isinstance(target, tuple):
            function, keyword = target
            parameters = inspect.signature(getattr(tomojax, function)).parameters
            assert keyword in parameters, f"{option} names tomojax.{function}({keyword}=...)"
            assert option.removeprefix("--").replace("-", "_") == keyword


def _configuration_fields(command: str) -> set[str]:
    from dataclasses import fields

    from tomojax.recon import (
        CGLSConfig,
        FBPConfig,
        FISTAConfig,
        FourierConfig,
        MLEMConfig,
        SIRTConfig,
        SPDHGConfig,
    )

    if command == "align":  # every AlignConfig field but the everyday ones, which are options
        from tomojax.alignment import AlignConfig

        everyday = {
            "motion",
            "iterations",
            "image_iterations",
            "tolerance",
            "interpolation",
            "resolution",
        }
        return {item.name for item in fields(AlignConfig)} - everyday
    configs = (
        FBPConfig,
        FourierConfig,
        CGLSConfig,
        FISTAConfig,
        SPDHGConfig,
        SIRTConfig,
        MLEMConfig,
    )
    # Arrays and devices have no TOML form.
    return {item.name for c in configs for item in fields(c) if item.init} - {"support", "devices"}


@pytest.mark.parametrize("command", ["align", "reconstruct"])
def test_options_are_stored_under_their_own_names(command: str) -> None:
    # A --config key is the option's dest, so it must be the option's name; the
    # file's other keys, its expert settings, are the configuration's fields.
    from tomojax.cli._options import config_settings  # check-public-imports: allow-private

    module = importlib.import_module(f"tomojax.cli.{command}")
    for action in _actions(command):
        for option in action.option_strings:
            if option.startswith("--") and option not in _STANDARD_OPTIONS:
                name = option.removeprefix("--").removeprefix("no-").replace("-", "_")
                assert name == action.dest, f"{option} stores {action.dest!r}"
    assert set(config_settings(module.build_parser())) == _configuration_fields(command)


@pytest.mark.parametrize("command", _guardrails().CLI_COMMANDS)
def test_cli_help_lists_only_the_options_most_runs_need(command: str) -> None:
    count = len(_public_options(command))
    assert count <= _HELP_BUDGET, (
        f"tomojax {command} --help lists {count} options; move expert ones to --config "
        "with tomojax.cli._options.hide_expert"
    )


def test_version_matches_the_package_metadata() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert tomojax.__version__ == project["project"]["version"]


def test_size_ratchets_exclude_only_docstrings():
    source = "\n".join(
        [
            '"""Module prose."""',
            "def f():",
            '    """Summary.',
            "    More prose.",
            '    """',
            "    # Keep comments in the measure.",
            '    return "a runtime string"',
        ]
    )
    count = _guardrails()._code_line_count
    assert count(source) == 3
    assert count(source, ast.parse(source).body[1]) == 3
    assert count('def f(): """Summary."""; return 1') == 1
    assert count('"""λλλλ"""; 1') == 1
    assert count('"""Module prose."""  # A comment') == 1


def test_kernel_switch_ratchet_skips_python_comments():
    switches = _guardrails().CUDA_SWITCH.findall
    assert len(switches("#ifndef A\n#if B\n  #ifdef C\n#include <d>\n# if a comment\n")) == 3


def test_helper_ratchet_counts_tiny_forwarding_and_chained_helpers():
    source = """
def public():
    return _outer()
def _outer():
    return _middle()
def _middle():
    return _inner(1)
def _inner(x):
    return x + 1
def _shared():
    return 1
def a():
    return _shared() + _shared()
"""
    debt = _guardrails()._helper_debt([ast.parse(source)])
    assert debt == {"tiny": 3, "forwarders": 2, "chained": 1}


def test_python_debt_counts_ast_references_and_handlers():
    source = """
from typing import Any, cast
from typing import Any as Opaque, cast as unchecked
import typing as t
import typing

# Any, cast(float, value), except Exception:
prose = "typing.Any, cast(float, value), except Exception:"
def f(value: Any, other: list[typing.Any], quoted: "Any") -> t.Any:
    try:
        return cast(float, value), typing.cast(str, other), unchecked(Opaque, other)
    except ValueError:
        return utils.cast(value)
    except (KeyError, Exception):
        raise

try:
    f(None, [], None)
except Exception as error:
    raise
except:
    raise
"""
    debt = _guardrails()._python_debt(
        [ast.parse(source), ast.parse("from typing import Any, cast\n")]
    )
    assert debt == {"explicit_any": 5, "type_casts": 3, "broad_except": 3}


def test_quoted_annotations_count_only_in_type_positions():
    source = """
from typing import Annotated, Any as Unknown, Literal
import typing as t

type Values = dict[str, "Unknown"]
label: Literal["Unknown"]
def run(backend: "str", **settings: "object") -> "Annotated[t.Any, 'Unknown']":
    return "Unknown"
"""
    guardrails = _guardrails()
    tree = ast.parse(source)
    assert guardrails._python_debt([tree])["explicit_any"] == 2
    path = guardrails.SRC / "recon/example.py"
    debt = guardrails._solver_contracts({path: (source, tree)})
    assert debt["open_choices"] == ["example.run.backend"]
    assert debt["open_settings"] == ["example.run"]


def _locked_closure(lock: dict[str, list[dict[str, object]]], package: str) -> set[str]:
    """Names of ``package`` and every package it depends on, in any profile, per Cargo.lock."""
    found: set[str] = set()
    pending = [package]
    while pending:
        name = pending.pop()
        if name in found:
            continue
        found.add(name)
        for entry in lock["package"]:
            if entry["name"] == name:
                dependencies = entry.get("dependencies", [])
                assert isinstance(dependencies, list)
                pending += [str(dependency).split()[0] for dependency in dependencies]
    return found


def test_studio_core_builds_without_window_gpu_or_hdf5_libraries() -> None:
    """studio-core's state and protocol tests must not compile or link Rune, wgpu, winit or HDF5."""
    lock = tomllib.loads((ROOT / "studio" / "Cargo.lock").read_text(encoding="utf-8"))
    native = ("rune", "wgpu", "winit", "hdf5")

    def linked(package: str) -> set[str]:
        closure = _locked_closure(lock, package)
        return {prefix for prefix in native if any(n.startswith(prefix) for n in closure)}

    assert linked("tomojax-studio") == set(native)
    assert not linked("studio-core"), (
        "studio-core depends on native window, GPU or HDF5 crates; "
        "move that code into studio/crates/tomojax-studio"
    )


def test_studio_debt_ignores_prose_and_excludes_test_items(tmp_path, monkeypatch):
    guardrails = _guardrails()
    crates = tmp_path / "studio" / "crates"
    studio = crates / "app" / "src"
    contracts = crates / "core" / "tests"
    studio.mkdir(parents=True)
    contracts.mkdir(parents=True)
    monkeypatch.setattr(guardrails, "ROOT", tmp_path)
    monkeypatch.setattr(guardrails, "STUDIO_CRATES", crates)
    source = r"""
#![allow(dead_code)]
// .unwrap() .expect("no") #[allow(dead_code)] #[cfg(test)]
#[expect(unused_variables)]
fn production() {
    let _ = "escaped \" // .unwrap() #[allow(dead_code)]";
    let _ = br##" .expect("} #") #[allow(dead_code)] "##;
    /* .unwrap() /* nested */ .expect("no") */
    Some(1).unwrap /* comment */ ();
    Some(2)
        .expect("must exist");
    #[cfg(test)]
    let _ = { Some(3).unwrap() };
}
#[cfg(test)]
mod tests;
#[allow(dead_code)]
#[cfg (
    test
)]
mod inline {
    fn long_test() {
        Some(4).unwrap();
"""
    body = '        Some(0).expect("test");\n' * 801
    (studio / "main.rs").write_text(source + body + "    }\n}\n", encoding="utf-8")
    for name in ("tests.rs", "jobs_tests.rs"):
        (studio / name).write_text(
            "#[allow(dead_code)]\nfn long_test() {\n" + body + "}\n", encoding="utf-8"
        )
    # An integration test's opt-outs count; its length is test code, so it does not.
    (contracts / "worker_contract.rs").write_text(
        "#[allow(dead_code)]\nfn long_test() {\n" + body + "}\n", encoding="utf-8"
    )
    assert guardrails._studio_debt() == {
        "studio_allows": 6,
        "studio_long_files": {},
        "studio_long_functions": {},
    }


def test_studio_long_functions_track_braces_and_thresholds(tmp_path, monkeypatch):
    guardrails = _guardrails()
    monkeypatch.setattr(guardrails, "ROOT", tmp_path)
    crates = tmp_path / "crates"
    studio = crates / "app" / "src"
    studio.mkdir(parents=True)
    monkeypatch.setattr(guardrails, "STUDIO_CRATES", crates)
    head = r"""fn render<'a>(text: &'a str) -> Fixed<{ 1 }> {
    let _ = r##" } "#
        fn fake() { .unwrap() }
    "##;
    let _ = '}';
    /* } /* { */ } */
    // }
    if true { nested(); }
"""
    boundary = "fn short() {\n" + "    nested();\n" * 98 + "}\n"
    test_item = "    #[cfg(test)]\n    { nested(); }\n"
    source = head + test_item + "    nested();\n" * 92 + "}\n" + boundary
    source += "// filler\n" * 600
    (studio / "large.rs").write_text(source, encoding="utf-8")
    (studio / "boundary.rs").write_text("// filler\n" * 800, encoding="utf-8")
    debt = guardrails._studio_debt()
    assert debt["studio_long_files"] == {"crates/app/src/large.rs": 801}
    assert debt["studio_long_functions"] == {"crates/app/src/large.rs::render": 101}


def test_solver_ratchets_distinguish_typed_records_from_open_options():
    guardrails = _guardrails()
    source = """
def run(state: dict[str, bool], backend: str, *, solve: Callable[..., int], **settings: object) -> dict[str, object]:
    state["failed"] = False
    return {}

def checked(state: Flags, backend: Backend, *, solve: Solve, **settings: Unpack[Options]) -> Report:
    state.failed = False
    return solve(**settings)

class Solver:
    def indirect(self) -> bool:
        def step() -> bool:
            flags = {}
            return flags.get("verified")
        return step()

def indirect(flags) -> None:
    flags["verified"] = True
"""
    path = guardrails.SRC / "recon/example.py"
    assert guardrails._solver_contracts({path: (source, ast.parse(source))}) == {
        "open_reports": ["example.run"],
        "state_dicts": ["example.Solver.indirect.step", "example.indirect", "example.run"],
        "open_choices": ["example.run.backend"],
        "untyped_callbacks": ["example.run.solve"],
        "open_settings": ["example.run"],
    }


def test_solver_ratchets_cover_mapping_results_and_named_state():
    guardrails = _guardrails()
    source = """
def missing(): ...
def bare() -> tuple[Array, dict]: ...
def loose() -> "Mapping[str, object]": ...
def nested() -> dict[str, typing.Mapping[str, object]]: ...
def typed() -> tuple[Array, Mapping[str, float]]: ...
def label() -> Annotated[Literal["dict"], "Mapping"]: ...
def progress(solver_state: Mapping[str, float]) -> None: ...
def recorded(self) -> bool:
    return self.stop_flags["converged"]
def restored(iteration_state) -> int:
    return iteration_state.get("step", 0)
"""
    path = guardrails.SRC / "recon/example.py"
    debt = guardrails._solver_contracts({path: (source, ast.parse(source))})
    assert debt["open_reports"] == [
        "example.bare",
        "example.loose",
        "example.missing",
        "example.nested",
    ]
    assert debt["state_dicts"] == ["example.progress", "example.recorded", "example.restored"]


def test_method_config_rejects_settings_specific_to_other_methods():
    from tomojax.recon.api import method_config

    # The shared keyword vocabulary is static. Applicability depends on the selected solver.
    with pytest.raises(ValueError, match="tv_weight"):
        method_config("cgls", tv_weight=0.1)
    with pytest.raises(ValueError, match="backend"):
        method_config("cgls", backend="numpy")


def test_wire_reconstruction_choices_match_dispatch():
    from typing import get_args

    from tomojax.cli import operations
    from tomojax.recon.api import MethodConfig, method_config

    types = get_args(MethodConfig.__value__)
    methods = {cls.method for cls in types}
    assert len(types) == len(methods)
    assert methods | {"auto"} == set(get_args(operations.Method.__value__))
    assert {cls.__name__ for cls in types} == {
        cls.__struct_config__.tag for cls in get_args(operations.Config.__value__)
    }
    for cls in types:
        assert type(method_config(cls.method)) is cls


def test_solver_keyword_and_report_fields_match_implementations():
    from dataclasses import fields
    from typing import get_args

    from tomojax.recon import types
    from tomojax.recon.api import MethodConfig

    configs = get_args(MethodConfig.__value__)
    names = {field.name for config in configs for field in fields(config) if field.init}
    assert set(types.MethodSettings.__annotations__) == names | {"nonnegative"}
    for report in (
        types.CGLSReport,
        types.FISTAReport,
        types.MLEMReport,
        types.SIRTReport,
        types.SPDHGReport,
    ):
        assert report.__annotations__.keys() <= types.ReconstructionReport.__annotations__.keys()
