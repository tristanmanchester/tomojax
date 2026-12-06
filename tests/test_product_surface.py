from __future__ import annotations

import importlib
import os
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = pytest.mark.surface


def test_cli_imports_do_not_configure_jax_allocator(monkeypatch: pytest.MonkeyPatch) -> None:
    # The library sets its default on first import. Isolate the subsequent CLI imports.
    importlib.import_module("tomojax")
    for name in ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_ALLOCATOR"):
        monkeypatch.delenv(name, raising=False)

    for module_name in (
        "tomojax.cli.main",
        "tomojax.cli.reconstruct",
        "tomojax.cli.simulate",
        "tomojax.cli.align",
    ):
        module = importlib.import_module(module_name)
        importlib.reload(module)

    assert "XLA_PYTHON_CLIENT_PREALLOCATE" not in os.environ
    assert "XLA_PYTHON_CLIENT_ALLOCATOR" not in os.environ


@pytest.mark.parametrize(
    "explicit", [None, "XLA_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_MEM_FRACTION"]
)
def test_python_and_the_shell_share_one_allocator_policy(explicit):
    # Python kept JAX's 75% ceiling while the shell's commands set 90% and its align the
    # releasing platform allocator: the same call had two memory budgets. One policy now,
    # set at import: the pool, grown on demand, to JAX's 75%; explicit settings win. (90%
    # left 0.3 GiB outside a grown pool, and K11 67208's refinement could not load a kernel.)
    env = {k: v for k, v in os.environ.items() if not k.startswith("XLA_")}
    if explicit:
        env.update({explicit: "0.6", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"})
    script = f"""
import os, jax, tomojax
from jaxlib.xla_client import generate_pjrt_gpu_plugin_options
options = generate_pjrt_gpu_plugin_options()
assert options['preallocate'] == {bool(explicit)!r}
assert options.get('memory_fraction') == {0.6 if explicit else None!r}
from tomojax.cli.main import main
for command in ('reconstruct', 'align', 'simulate'):
    try: main([command, '--help'])
    except SystemExit: pass
    assert generate_pjrt_gpu_plugin_options().get('memory_fraction') == {0.6 if explicit else None!r}
    assert 'XLA_PYTHON_CLIENT_ALLOCATOR' not in os.environ
"""
    subprocess.run([sys.executable, "-c", script], env=env, check=True)


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (None, "--xla_gpu_autotune_level=0"),
        ("--xla_dump_to=/tmp/x", "--xla_dump_to=/tmp/x --xla_gpu_autotune_level=0"),
        ("--xla_gpu_autotune_level=4", "--xla_gpu_autotune_level=4"),
    ],
)
def test_fresh_processes_compile_without_autotuning(given, expected):
    # XLA timed alternative kernels for each fusion as it compiled, so two fresh
    # processes summed the same reductions in different orders; an explicit level wins.
    env = {k: v for k, v in os.environ.items() if k != "XLA_FLAGS"}
    if given is not None:
        env["XLA_FLAGS"] = given
    script = "import os, tomojax; print(os.environ['XLA_FLAGS'])"
    done = subprocess.run(
        [sys.executable, "-c", script], env=env, check=True, capture_output=True, text=True
    )
    assert done.stdout.strip() == expected


def test_cli_lists_the_product_commands(capsys: pytest.CaptureFixture[str]) -> None:
    from tomojax.cli import product_command_names
    from tomojax.cli.main import main

    assert product_command_names() == (
        "inspect",
        "correct",
        "reconstruct",
        "align",
        "export",
        "simulate",
        "serve",
        "mcp",
        "studio",
        "skill",
    )
    assert main(["--help"]) == 0
    captured = capsys.readouterr()
    assert "tomojax inspect scan.nxs" in captured.out
    assert "tomojax reconstruct aligned.nxs -o recon.nxs" in captured.out


def test_every_command_takes_input_and_a_guarded_output(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tomojax.cli import product_command_names
    from tomojax.cli.main import main

    for command in product_command_names():
        with pytest.raises(SystemExit) as exc_info:
            main([command, "--help"])

        assert exc_info.value.code == 0
        captured = capsys.readouterr()
        # One shape for every command: INPUT, then -o OUTPUT guarded by --force.
        usage = captured.out.split("\n\n", 1)[0]
        if command == "serve":
            assert usage == "usage: tomojax serve [-h]"
            continue
        if command == "mcp":
            assert usage == "usage: tomojax mcp [-h] [--connection NAME]"
            continue
        if command == "studio":
            assert "PROJECT_OR_INPUT" in usage
            assert "--demo" in usage
            continue
        if command not in ("simulate", "skill"):
            assert "INPUT" in usage
        if command != "inspect":
            assert "-o OUTPUT" in usage
        assert "--force" in captured.out


def test_help_names_only_the_settings_route_a_command_has(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tomojax.cli.main import main

    for command, has_config in (
        ("inspect", False),
        ("export", False),
        ("correct", True),
        ("simulate", True),
    ):
        with pytest.raises(SystemExit) as exc_info:
            main([command, "--help"])
        assert exc_info.value.code == 0
        out = capsys.readouterr().out
        assert ("--config" in out) == has_config, command
        assert ("--config-keys" in out) == has_config, command


def test_cli_prints_its_version(capsys: pytest.CaptureFixture[str]) -> None:
    from tomojax import __version__
    from tomojax.cli.main import main

    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"tomojax {__version__}"


def test_cli_lists_expert_settings_as_config_keys(capsys: pytest.CaptureFixture[str]) -> None:
    from tomojax.cli.main import main

    with pytest.raises(SystemExit) as exc_info:
        main(["reconstruct", "--help"])
    assert exc_info.value.code == 0
    assert "--views-per-batch" not in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc_info:
        main(["reconstruct", "--config-keys"])
    assert exc_info.value.code == 0
    keys = capsys.readouterr().out
    assert "views_per_batch = " in keys
    assert "method = " in keys


def test_private_import_guard_blocks_tests_from_internal_data_namespace(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    bad_test = tmp_path / "test_bad_data_import.py"
    bad_test.write_text("from tomojax._data.phantoms import make_phantom\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "tools/check_public_imports.py", str(bad_test)],
        cwd=root,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 1
    assert "private data implementation" in result.stderr


def test_private_import_guard_expands_root_package_from_imports(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    bad_test = tmp_path / "test_bad_root_import.py"
    bad_test.write_text("from tomojax import _data\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "tools/check_public_imports.py", str(bad_test)],
        cwd=root,
        check=False,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 1
    assert "private data implementation" in result.stderr
    assert "imports tomojax._data" in result.stderr


def test_config_files_set_on_off_flags_and_expert_settings(tmp_path: Path) -> None:
    from tomojax.cli.config import parse_args_with_config
    from tomojax.cli.reconstruct import build_parser

    config = tmp_path / "recon.toml"
    _ = config.write_text("apply_poses = false\nviews_per_batch = 7\n", encoding="utf-8")
    args, metadata = parse_args_with_config(
        build_parser(), ["scan.nxs", "-o", "out.nxs", "--config", str(config)]
    )
    assert args.apply_poses is False
    assert metadata["settings"] == {"views_per_batch": 7}


def test_config_files_name_the_valid_keys_for_an_unknown_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tomojax.cli.main import main

    config = tmp_path / "recon.toml"
    _ = config.write_text("iteration = 3\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        _ = main(
            ["reconstruct", "scan.nxs", "-o", str(tmp_path / "out.nxs"), "--config", str(config)]
        )
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "unknown config key(s)" in err
    assert "iterations" in err


def test_config_files_name_the_new_key_for_a_retired_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tomojax.cli.main import main

    config = tmp_path / "recon.toml"
    _ = config.write_text("lambda_tv = 0.01\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        _ = main(
            ["reconstruct", "scan.nxs", "-o", str(tmp_path / "out.nxs"), "--config", str(config)]
        )
    assert exc.value.code == 2
    assert "config key 'lambda_tv'" in (err := capsys.readouterr().err)
    assert "was renamed 'tv_weight'" in err


def test_recon_help_does_not_import_jax() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from tomojax.cli.main import main; "
            "import atexit; atexit.register(lambda: print('JAX_IMPORTED', 'jax' in sys.modules)); "
            "main(['reconstruct', '--help'])",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "JAX_IMPORTED False" in result.stdout


@pytest.mark.parametrize(
    ("caller", "allowed"),
    [
        ("src/tomojax/_workflow/smooth_alignment.py", True),
        ("src/tomojax/_workflow/operations.py", False),
        ("src/tomojax/cli/align.py", False),
        ("src/tomojax/cli/recon.py", False),
        ("examples/custom_alignment.py", False),
    ],
)
def test_alignment_integration_is_not_a_public_facade(tmp_path, caller, allowed):
    from tools.check_public_imports import find_violations

    source = tmp_path / caller
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("from tomojax.alignment._integration import fit_poses\n")
    assert (not find_violations([source], root=tmp_path)) == allowed
