"""Check that a change keeps TomoJAX's results as accurate as, and equal to, before.

Each case simulates a standard phantom (Shepp-Logan for parallel and cone
beams, the laminography disk for laminography), then reconstructs it, or
aligns it after random per-view shifts, and measures the result against the
ground truth: reconstruction NRMSE and RMSE, pose error, data residual and
wall time.

``--save-baseline`` records these with each case's output. ``--compare-baseline``
reruns the baseline's cases and fails (exit status 1) when

* the ground-truth error (NRMSE, or pose error for alignment) is worse than
  the baseline's, or
* the output is not equal to the baseline's.

"Equal" means equal to a precision that matters physically, not bit for bit.
A reconstruction matches when the root-mean-square of its difference from the
baseline is at most 1e-3 of the baseline volume's own, and no voxel differs by
more than 2e-3 of the phantom's contrast (its brightest minus its darkest
value), under half a grey level on an 8-bit display of that contrast. An
alignment matches when no fitted translation differs by more than 0.01 voxel.
Differences this small are far below the noise of any real scan. One float32
step of noise in the projections, what a reordered sum leaves, moves FBP,
SIRT and FISTA by about 1e-6 of the contrast, CGLS by up to 1e-3 and
alignment by up to 0.002 voxel. The ground-truth error may rise by
``--tolerance`` plus what a difference within these limits could add, since
float noise moves a small error by more than 1%.

Each case runs twice: the first run includes compilation, the second is timed
warm and judged. Residual and time are reported, never judged: a lower
residual or a faster run only counts at an equal or lower error.

Typical use::

    python tools/check_numerical_equivalence.py --quick --save-baseline before.npz
    # ... change the code ...
    python tools/check_numerical_equivalence.py --compare-baseline before.npz
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING, Literal, cast
import zipfile

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt

    from tomojax.geometry import ScanGeometry

type Geometry = Literal["parallel", "cone", "lamino"]
type Method = Literal["fbp", "cgls", "sirt", "fista", "align"]
type Device = Literal["cpu", "gpu"]
type Float32Array = npt.NDArray[np.float32]

GEOMETRIES: tuple[Geometry, ...] = ("parallel", "cone", "lamino")
METHODS: tuple[Method, ...] = ("fbp", "cgls", "sirt", "fista", "align")
DEVICES: tuple[Device, ...] = ("cpu", "gpu")
DEFAULT_METHODS: tuple[Method, ...] = ("fbp", "cgls", "align")
PHANTOMS: dict[Geometry, Literal["shepp", "lamino_disk"]] = {
    "parallel": "shepp",
    "cone": "shepp",
    "lamino": "lamino_disk",
}
# Standard deviation of the simulated per-view shifts that alignment must recover, in voxels.
SHIFT_SIGMA = 1.0
# Largest root-mean-square difference from the baseline volume, relative to the baseline's.
VOLUME_RMS = 1e-3
# Largest difference in any voxel, as a fraction of the phantom's contrast.
VOXEL = 2e-3
# Largest difference in any fitted translation, in voxels.
POSE = 0.01


@dataclass(frozen=True)
class Case:
    """One simulated problem and the method run on it."""

    geometry: Geometry
    method: Method
    size: int
    n_views: int
    iterations: int | None  # None for fbp and align, which take no iteration count

    @property
    def name(self) -> str:
        """``geometry/method``, as the summary table and the records name the case."""
        return f"{self.geometry}/{self.method}"

    @property
    def error_metric(self) -> Literal["nrmse", "pose_error"]:
        """The ground-truth error a comparison judges."""
        return "pose_error" if self.method == "align" else "nrmse"


def plan_cases(
    geometries: Sequence[Geometry], methods: Sequence[Method], *, quick: bool
) -> list[Case]:
    """Every geometry with every method; ``quick`` cases take seconds on a CPU."""
    size, n_views, iterations = (24, 48, 20) if quick else (64, 128, 50)
    return [
        Case(g, m, size, n_views, None if m in ("fbp", "align") else iterations)
        for g in geometries
        for m in methods
    ]


@dataclass(frozen=True)
class Measured:
    """A case's metrics and output from this process.

    ``scale`` is the size differences are judged against: the phantom's
    contrast for a reconstruction, the voxel size for an alignment's
    translations.
    """

    case: Case
    metrics: dict[str, float]
    output: Float32Array
    scale: float


@dataclass(frozen=True)
class BaselineCase:
    """A case as a baseline recorded it: its metrics and output."""

    case: Case
    metrics: dict[str, float]
    output: Float32Array


@dataclass(frozen=True)
class Baseline:
    """A saved run to compare against: the device it ran on and its cases by name."""

    device: Device
    cases: dict[str, BaselineCase]


@dataclass(frozen=True)
class Check:
    """One pass/fail judgment of a case against its baseline."""

    name: Literal["error", "difference"]
    passed: bool
    detail: str


def pose_error(estimated: np.ndarray, true: np.ndarray, geometry: ScanGeometry) -> float:
    """RMS detector-plane translation error after removing the best common object shift.

    Shifting the whole object is invisible to alignment (the image moves with
    it), so that gauge is fitted by least squares and removed. ``estimated`` and
    ``true`` are ``(views, 6)`` pose tables as :attr:`tomojax.Scan.poses` gives
    them; the result is in the geometry's length unit.
    """
    n_views = len(true)
    rotations = np.array([np.asarray(geometry.pose_matrix(i))[:3, :3] for i in range(n_views)])
    # Rows x and z of world-from-object: how an object shift moves each view on the detector.
    gauge = rotations[:, [0, 2], :].reshape(-1, 3)
    error = (estimated[:, 3:5] - true[:, 3:5]).reshape(-1)
    shift = np.linalg.lstsq(gauge, error, rcond=None)[0]
    remaining = error - gauge @ shift
    return float(np.linalg.norm(remaining)) / math.sqrt(n_views)


def measure(case: Case) -> Measured:
    """Simulate ``case``, run its method twice (cold, then warm) and score the warm run."""
    import tomojax as tj

    simulation = tj.simulate(
        PHANTOMS[case.geometry],
        size=case.size,
        n_views=case.n_views,
        geometry=case.geometry,
        translation_sigma=SHIFT_SIGMA if case.method == "align" else 0.0,
    )
    scan, truth = simulation.scan, simulation.phantom
    measured = np.asarray(scan.projections)

    def run() -> tuple[np.ndarray, ScanGeometry, Float32Array, dict[str, float]]:
        if case.method == "align":
            result = tj.align(scan, fit="translations", grid=scan.grid)
            if result.image is None or simulation.true_poses is None:
                raise RuntimeError("aligning a simulated scan must give an image and true poses")
            values = {"pose_error": pose_error(result.poses, simulation.true_poses, scan.geometry)}
            # The fitted translations: float32 in the fit, so the float32 cast is exact.
            output = result.poses[:, 3:].astype(np.float32)
            return np.asarray(result.image), result.scan.geometry, output, values
        recon = tj.reconstruct(scan, case.method, iterations=case.iterations)
        volume = np.asarray(recon.volume)
        difference = volume - truth
        values = {
            "nrmse": float(np.linalg.norm(difference) / np.linalg.norm(truth)),
            "rmse": float(np.linalg.norm(difference)) / math.sqrt(difference.size),
        }
        return volume, recon.geometry, volume.astype(np.float32, copy=False), values

    start = time.perf_counter()
    _ = run()
    cold = time.perf_counter() - start
    start = time.perf_counter()
    volume, geometry, output, values = run()
    warm = time.perf_counter() - start
    predicted = np.asarray(tj.project(geometry, volume))
    values["residual"] = float(np.linalg.norm(predicted - measured) / np.linalg.norm(measured))
    values["cold_seconds"], values["warm_seconds"] = cold, warm
    # Simulated voxels are cubes, so one edge is the voxel size.
    scale = scan.grid.vx if case.method == "align" else float(np.ptp(truth))
    return Measured(case, values, output, scale)


def difference(current: Measured, baseline: BaselineCase) -> Check:
    """Whether ``current``'s output equals ``baseline``'s to a physically meaningful precision.

    The limits are the module constants :data:`VOLUME_RMS`, :data:`VOXEL` and
    :data:`POSE`; the module docstring says what they mean.
    """
    if current.output.shape != baseline.output.shape:
        return Check(
            "difference",
            False,
            f"output shape {current.output.shape}, baseline {baseline.output.shape}",
        )
    change = current.output.astype(np.float64) - baseline.output
    # "At most the limit" fails a NaN, where "not above it" would pass one.
    largest = float(np.max(np.abs(change))) / current.scale
    if current.case.method == "align":
        return Check("difference", largest <= POSE, f"largest {largest:.2g} voxel (limit {POSE:g})")
    rms = float(np.linalg.norm(change) / np.linalg.norm(baseline.output))
    detail = (
        f"RMS {rms:.2g} of the baseline's (limit {VOLUME_RMS:g}), "
        f"largest {largest:.2g} of contrast (limit {VOXEL:g})"
    )
    return Check("difference", rms <= VOLUME_RMS and largest <= VOXEL, detail)


def compare(current: Measured, baseline: BaselineCase, *, tolerance: float) -> list[Check]:
    """Judge ``current`` against ``baseline``: its ground-truth error and its output difference.

    The error may rise by ``tolerance`` (relative) plus as much as an output
    within the difference limits could add: :data:`VOLUME_RMS` to an NRMSE,
    :data:`POSE` voxel to a pose error.
    """
    metric = current.case.error_metric
    value, before = current.metrics[metric], baseline.metrics[metric]
    allowance = POSE * current.scale if metric == "pose_error" else VOLUME_RMS
    limit = before * (1 + tolerance) + allowance
    detail = f"{metric} {value:.4g}, limit {limit:.4g} (baseline {before:.4g})"
    return [Check("error", value <= limit, detail), difference(current, baseline)]


def save_baseline(path: Path, device: Device, measured: Sequence[Measured]) -> None:
    """Write the metrics as ``meta.json`` and each case's output as ``.npy``.

    The file is a zip that ``numpy.load`` also reads; it refuses an existing ``path``.
    """
    meta: dict[str, object] = {
        "device": device,
        "cases": [{"case": asdict(m.case), "metrics": m.metrics} for m in measured],
    }
    with zipfile.ZipFile(path, "x") as archive:
        archive.writestr("meta.json", json.dumps(meta, indent=1))
        for i, m in enumerate(measured):
            with archive.open(f"output_{i}.npy", "w") as stream:
                np.lib.format.write_array(stream, m.output, allow_pickle=False)


def load_baseline(path: Path) -> Baseline:
    """Read a file :func:`save_baseline` wrote; raise ValueError if it holds something else."""
    with zipfile.ZipFile(path) as archive:
        meta = _record(cast("object", json.loads(archive.read("meta.json"))), "baseline")
        device: Device = _choice(meta.get("device"), DEVICES, "device")
        cases: dict[str, BaselineCase] = {}
        for i, raw in enumerate(_records(meta.get("cases"), "cases")):
            spec = _record(raw.get("case"), f"cases[{i}].case")
            iterations = spec.get("iterations")
            case = Case(
                _choice(spec.get("geometry"), GEOMETRIES, f"cases[{i}] geometry"),
                _choice(spec.get("method"), METHODS, f"cases[{i}] method"),
                _int(spec.get("size"), f"cases[{i}] size"),
                _int(spec.get("n_views"), f"cases[{i}] n_views"),
                None if iterations is None else _int(iterations, f"cases[{i}] iterations"),
            )
            raw_metrics = _record(raw.get("metrics"), f"{case.name} metrics")
            metrics = {k: _float(v, f"{case.name} {k}") for k, v in raw_metrics.items()}
            if case.error_metric not in metrics:
                raise ValueError(f"{case.name} has no {case.error_metric}")
            with archive.open(f"output_{i}.npy") as stream:
                output = np.lib.format.read_array(stream, allow_pickle=False)
            if output.dtype != np.float32:
                raise ValueError(f"{case.name} output is {output.dtype}, not float32")
            cases[case.name] = BaselineCase(case, metrics, output)
    return Baseline(device, cases)


def _record(value: object, where: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a JSON object")
    return {str(k): v for k, v in cast("dict[object, object]", value).items()}


def _records(value: object, where: str) -> list[dict[str, object]]:
    if not isinstance(value, list):
        raise ValueError(f"{where} must be a JSON list")
    return [_record(v, f"{where}[{i}]") for i, v in enumerate(cast("list[object]", value))]


def _choice[T: str](value: object, options: tuple[T, ...], where: str) -> T:
    for option in options:
        if value == option:
            return option
    raise ValueError(f"{where} must be one of {', '.join(options)}, not {value!r}")


def _int(value: object, where: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{where} must be an integer, not {value!r}")
    return value


def _float(value: object, where: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ValueError(f"{where} must be a number, not {value!r}")
    return float(value)


def summary_table(measured: Sequence[Measured], checks: Mapping[str, list[Check]]) -> str:
    """One row per case, then each failed check spelled out."""
    header = ("case", "error", "residual", "cold s", "warm s", "result")
    rows: list[tuple[str, ...]] = [header]
    failures: list[str] = []
    for m in measured:
        judged = checks.get(m.case.name, [])
        result = "-" if not judged else "PASS" if all(c.passed for c in judged) else "FAIL"
        failures += [f"{m.case.name} {c.name}: {c.detail}" for c in judged if not c.passed]
        rows.append(
            (
                m.case.name,
                f"{m.case.error_metric} {m.metrics[m.case.error_metric]:.4g}",
                f"{m.metrics['residual']:.4g}",
                f"{m.metrics['cold_seconds']:.2f}",
                f"{m.metrics['warm_seconds']:.2f}",
                result,
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    lines = [
        "  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip() for row in rows
    ]
    return "\n".join(lines + failures)


class Options(argparse.Namespace):
    """The parsed command line, typed."""

    quick: bool = False
    geometries: list[Geometry] | None = None
    methods: list[Method] | None = None
    device: Device | None = None
    tolerance: float = 0.01
    save_baseline: Path | None = None
    compare_baseline: Path | None = None
    json_out: Path | None = None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check reconstruction and pose error, and that outputs match a baseline.",
        epilog="Exit status: 0 all checks pass, 1 a check failed, 2 usage error.",
    )
    _ = parser.add_argument("--quick", action="store_true", help="small cases for a CPU")
    _ = parser.add_argument("--geometries", nargs="+", choices=GEOMETRIES, help="default: all")
    _ = parser.add_argument(
        "--methods", nargs="+", choices=METHODS, help=f"default: {' '.join(DEFAULT_METHODS)}"
    )
    _ = parser.add_argument("--device", choices=DEVICES, help="default: JAX's default backend")
    _ = parser.add_argument("--tolerance", type=float, help="relative error growth allowed (0.01)")
    baseline = parser.add_mutually_exclusive_group()
    _ = baseline.add_argument("--save-baseline", type=Path, metavar="NPZ")
    _ = baseline.add_argument("--compare-baseline", type=Path, metavar="NPZ")
    _ = parser.add_argument("--json-out", type=Path, metavar="JSON", help="the full record")
    return parser


def _parse(argv: Sequence[str] | None) -> tuple[Options, Baseline | None, argparse.ArgumentParser]:
    """Parse and check the command line and read the baseline, all before JAX starts."""
    parser = _parser()
    options = parser.parse_args(argv, namespace=Options())
    for path in (options.save_baseline, options.json_out):
        if path is not None and path.exists():
            parser.error(f"{path} exists; choose a new path")
    if options.compare_baseline is None:
        return options, None, parser
    if options.quick:
        parser.error("--quick sizes new cases; a comparison reruns the baseline's")
    try:
        baseline = load_baseline(options.compare_baseline)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(f"cannot read baseline {options.compare_baseline}: {exc}")
    cases = {
        name: c
        for name, c in baseline.cases.items()
        if (options.geometries is None or c.case.geometry in options.geometries)
        and (options.methods is None or c.case.method in options.methods)
    }
    if not cases:
        parser.error("no baseline case matches --geometries and --methods")
    return options, Baseline(baseline.device, cases), parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the cases, print the summary table and return the exit status."""
    options, baseline, parser = _parse(argv)
    if options.device is not None:
        os.environ["JAX_PLATFORMS"] = "cpu" if options.device == "cpu" else "cuda,cpu"
    import jax

    device: Device = "cpu" if jax.default_backend() == "cpu" else "gpu"
    if options.device is not None and device != options.device:
        parser.error(f"--device {options.device} requested but JAX runs on {device}")
    if baseline is not None and baseline.device != device:
        parser.error(f"the baseline ran on {baseline.device}; compare on the same device")
    cases = (
        plan_cases(
            options.geometries or GEOMETRIES,
            options.methods or DEFAULT_METHODS,
            quick=options.quick,
        )
        if baseline is None
        else [c.case for c in baseline.cases.values()]
    )

    measured: list[Measured] = []
    checks: dict[str, list[Check]] = {}
    for case in cases:
        print(f"running {case.name}", file=sys.stderr, flush=True)
        m = measure(case)
        measured.append(m)
        if baseline is not None:
            checks[case.name] = compare(m, baseline.cases[case.name], tolerance=options.tolerance)
    passed = all(c.passed for judged in checks.values() for c in judged)

    print(f"device {device}")
    print(summary_table(measured, checks))
    if baseline is not None:
        print("PASS" if passed else "FAIL")
    if options.save_baseline is not None:
        save_baseline(options.save_baseline, device, measured)
    if options.json_out is not None:
        record: dict[str, object] = {
            "device": device,
            "tolerance": options.tolerance,
            "baseline": None if options.compare_baseline is None else str(options.compare_baseline),
            "passed": passed,
            "cases": [
                {
                    "case": asdict(m.case),
                    "metrics": m.metrics,
                    "checks": [asdict(c) for c in checks.get(m.case.name, [])],
                }
                for m in measured
            ],
        }
        _ = options.json_out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
