"""Guard lightweight CLI help and imports, and generated wire files."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tomojax.cli import product_command_names

pytestmark = pytest.mark.surface

ROOT = Path(__file__).resolve().parents[1]

CLI = """\
import sys
from tomojax.cli.main import run
sys.argv[0] = "tomojax"
sys.exit(run())
"""


def _python(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )


def _without_accelerator_imports(source: str) -> str:
    # argparse exits with SystemExit on --help, so inspect the child in finally.
    return (
        "import sys\ntry:\n"
        + "\n".join(f"    {line}" for line in source.splitlines())
        + """
finally:
    loaded = {name.partition(".")[0] for name in sys.modules} & {"jax", "cupy"}
    if loaded:
        raise SystemExit(
            f"Imported {', '.join(sorted(loaded))}. Defer accelerator imports until compute."
        )
"""
    )


@pytest.mark.parametrize("command", ["", *product_command_names()], ids=lambda c: c or "root")
def test_cli_help_is_lazy(command: str) -> None:
    args = [command, "--help"] if command else ["--help"]
    result = _python("-c", _without_accelerator_imports(CLI), *args)
    assert result.returncode == 0, f"tomojax {' '.join(args)}\n{result.stderr}"
    assert result.stdout.lower().startswith("usage: tomojax")


@pytest.mark.parametrize("module", ["tomojax.errors", "tomojax.wire"])
def test_lightweight_module_import_is_lazy(module: str) -> None:
    result = _python("-c", _without_accelerator_imports(f"import {module}"))
    assert result.returncode == 0, f"import {module} exited {result.returncode}\n{result.stderr}"


def test_host_plane_and_export_reads_do_not_import_accelerators() -> None:
    script = """
import numpy as np
import tomojax as tj
from tomojax._loading.files import export_source
from tomojax.core.registration import planes

grid = tj.Grid(3, 3, 3, 1, 1, 1)
volume = np.ones(grid.shape)
planes(volume, grid)
geometry = tj.ParallelGeometry(grid, tj.Detector(3, 3, 1, 1), [0])
item = tj.Reconstruction(volume, geometry, "test", {})
export_source(item).read((slice(0, 1),) * 3)
"""
    result = _python("-c", _without_accelerator_imports(script))
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("generator", ["build_wire_options.py", "build_wire_schemas.py"])
def test_wire_files_are_current(generator: str) -> None:
    result = _python(f"tools/{generator}", "--check")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("generator", "files"),
    [
        (
            "build_wire_options.py",
            ["src/tomojax/cli/wire_options.py", "src/tomojax/cli/parameters.json"],
        ),
        ("build_wire_schemas.py", ["docs/protocol/arrays.schema.json"]),
    ],
)
def test_wire_check_reports_stale_files_without_writing(
    tmp_path: Path, generator: str, files: list[str]
) -> None:
    # The scripts resolve output paths relative to their own location.
    script = tmp_path / "tools" / generator
    script.parent.mkdir()
    shutil.copyfile(ROOT / "tools" / generator, script)
    if generator == "build_wire_options.py":
        guide = tmp_path / "docs/export.md"
        guide.parent.mkdir()
        guide.write_text("<!-- formats -->\nstale table\n<!-- /formats -->\n")
    if generator == "build_wire_schemas.py":
        schema_dir = tmp_path / "docs/protocol"
        schema_dir.mkdir(parents=True)
        for schema in (ROOT / "docs/protocol").glob("*.schema.json"):
            shutil.copyfile(schema, schema_dir / schema.name)
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stale\n")

    result = _python(str(script), "--check")

    assert result.returncode == 1
    assert f"uv run python tools/{generator}" in result.stderr
    if generator == "build_wire_options.py":
        assert "docs/export.md" in result.stderr
        assert "stale table" in guide.read_text()
    for name in files:
        assert name in result.stderr
        assert (tmp_path / name).read_bytes() == b"stale\n"


def test_solver_contracts_reject_mutations(tmp_path: Path) -> None:
    source = tmp_path / "mutations.py"
    source.write_text(
        """from tomojax.recon._cgls_host import _Flags
from tomojax.recon._cgls_jax import PoseStack, ProjectionStack, Volume, _laid_out
from tomojax.recon.mlem import _Static
from tomojax.recon.types import CGLSReport, ReconstructionReport
from tomojax.recon.api import method_config
def invalid_config(report: ReconstructionReport) -> None:
    method_config("cgls", iteratons=3)
    method_config("sirt", backend="gpu")
    report["slab_stoping"] = []
    report["termination"] = "limit_reached"

def bad(flags: _Flags, report: CGLSReport, poses: PoseStack, data: ProjectionStack, start: Volume) -> None:
    flags.verifed = True
    report["termination"] = "convergd"
    report["effective_iters"] = 4
    _laid_out(None, data, start, poses)

def configure(settings: _Static) -> None:
    settings["batchsize"] = 4
"""
    )
    result = _python("-m", "ty", "check", "--output-format", "concise", str(source))
    assert result.returncode == 1, result.stderr
    for error, name in (
        ("missing-attribute", "verifed"),
        ("invalid-assignment", "convergd"),
        ("invalid-typed-dict-key", "effective_iters"),
        ("invalid-argument-type", "PoseStack"),
        ("invalid-typed-dict-key", "batchsize"),
        ("unknown-argument", "iteratons"),
        ("invalid-argument-type", "gpu"),
        ("invalid-typed-dict-key", "slab_stoping"),
        ("invalid-assignment", "limit_reached"),
    ):
        assert any(
            f"error[{error}]" in line and name in line for line in result.stdout.splitlines()
        ), result.stdout
