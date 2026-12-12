"""Build the Lean proofs and check that each rejects a faulty formula."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

FORMAL = Path(__file__).resolve().parents[1] / "formal"
SOURCES = FORMAL / "TomoJAX"

# Each change must leave a proof obligation unsolved. A missing import,
# a broken compiler or a stale replacement must fail the check.
MUTATIONS = (
    ("Projector", "if i = 1 then t else 0", "if i = 1 then 1-t else 0"),
    ("Alignment", "J *ᵥ b + T *ᵥ parent.solve", "J *ᵥ b - T *ᵥ parent.solve"),
    ("Steps", "length * ratio / (2 * peak)", "length * ratio / peak"),
)


def check_mutations() -> None:
    """Compile altered copies outside the project, leaving Lake's build intact."""
    with TemporaryDirectory() as directory:
        for module, original, changed in MUTATIONS:
            source = (SOURCES / f"{module}.lean").read_text()
            if source.count(original) != 1:
                raise SystemExit(f"Update the {module} mutation for the current formula.")
            copy = Path(directory) / f"{module}.lean"
            copy.write_text(source.replace(original, changed))
            result = subprocess.run(
                ["lake", "env", "lean", str(copy)],
                cwd=FORMAL,
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                raise SystemExit(f"{module} accepted the incorrect formula {changed!r}")
            if result.returncode != 1 or "error: unsolved goals" not in result.stdout:
                raise SystemExit(result.stdout + result.stderr)
            print(f"{module} rejected {changed!r}")


def main() -> None:
    """Use the same pinned toolchain and dependency cache locally and in CI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", action="store_true", help="only fetch compiled dependencies")
    args = parser.parse_args()
    os.environ["PATH"] += os.pathsep + str(Path.home() / ".elan/bin")
    if not shutil.which("lake"):
        raise SystemExit("Install Elan to check the Lean proofs (see formal/README.md).")
    if args.cache or not (FORMAL / ".lake/packages/mathlib/.lake/build/lib/lean/Mathlib").is_dir():
        imports = {
            module
            for path in SOURCES.glob("*.lean")
            for module in re.findall(r"^import (Mathlib\.\S+)", path.read_text(), re.MULTILINE)
        }
        subprocess.run(["lake", "exe", "cache", "get", *sorted(imports)], cwd=FORMAL, check=True)
    if not args.cache:
        subprocess.run(["lake", "build"], cwd=FORMAL, check=True)
        check_mutations()


if __name__ == "__main__":
    main()
