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
    ("Bounds", "(|a.ib| + |a.ic|) * r", "(|a.ib| - |a.ic|) * r"),
    ("Slabs", "⌈hi⌉ + 2", "⌈hi⌉ + 1"),
    ("Majorizer", "K i p * |A p j|", "K i p * A p j"),
    ("Alignment", "J *ᵥ b + T *ᵥ parent.solve", "J *ᵥ b - T *ᵥ parent.solve"),
    ("Steps", "length * ratio / (2 * peak)", "length * ratio / peak"),
    ("Pose", "tap c b i * tap c e j * dp", "0"),
    ("Operators", "c * (u (next i) - u i)", "c * (u (next i) + u i)"),
    ("Operators", "fun i => r i -", "fun i => r i +"),
    ("Coverage", "⌊lo⌋ ≤ pixel ∧ pixel ≤ ⌈hi⌉", "⌊lo⌋ < pixel ∧ pixel ≤ ⌈hi⌉"),
    ("Operators", "weight i * f i", "f i"),
    ("Mirror", "mid - offset / pitch", "mid + offset / pitch"),
    ("RoundedSteps", "201/200", "101/100"),
)

# The geometry proofs close their final goals with arithmetic solvers.
ARITHMETIC_FAILURES = {
    "Bounds": "linarith failed to find a contradiction",
    "Coverage": "omega could not prove the goal",
    "Slabs": "omega could not prove the goal",
}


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
            expected = ARITHMETIC_FAILURES.get(module, "unsolved goals")
            if result.returncode != 1 or f"error: {expected}" not in result.stdout:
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
    cache = FORMAL / ".lake/packages/mathlib/.lake/build/lib/lean"
    imports = {
        module
        for path in SOURCES.glob("*.lean")
        for module in re.findall(r"^import (Mathlib\.\S+)", path.read_text(), re.MULTILINE)
    }
    if args.cache or any(
        not (cache / name.replace(".", "/")).with_suffix(".olean").is_file() for name in imports
    ):
        subprocess.run(["lake", "exe", "cache", "get", *sorted(imports)], cwd=FORMAL, check=True)
    if not args.cache:
        subprocess.run(["lake", "build"], cwd=FORMAL, check=True)
        check_mutations()


if __name__ == "__main__":
    main()
