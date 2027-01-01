"""Time each stage of the pipeline on a synthetic raw scan and score every answer against truth.

Stages run in order on one dataset from ``synthetic_scan.py``: load the raw
file, correct it, find the center, fit each requested ``fit=`` setting,
reconstruct from the last fit and save it. Each stage runs ``--repeats`` times
in one fresh process per GPU count: the first run is cold (compilation, empty
caches), later runs are warm. ``--path job`` runs the same stages through
``tomojax serve``, the executor behind Studio and MCP jobs. Every row carries
the time and, where the stage returns a geometry, the landmark error against
the true rays, so a faster stage with a worse answer shows as such.

    python bench/pipeline_speed.py DATASET --gpus 1 2 4 --output rows.jsonl
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from typing import TYPE_CHECKING, Any

import numpy as np
from synthetic_scan import Truth, scan_rays, score

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    import tomojax as tj
    from tomojax.geometry import ScanGeometry

STAGES = ("load", "correct", "center", "align", "reconstruct", "save")
FITS = ("center", "translations", "translations+rotations", "center+tilt+roll")


def declared(truth: Truth) -> dict[str, Any]:
    """The geometry a user would declare: nothing for parallel rays, else the nominal setup."""
    a = truth.acquisition
    if a.geometry == "parallel":
        return {}
    return (
        {"kind": a.geometry, "tilt": a.tilt}
        if a.geometry == "lamino"
        else {
            "kind": "cone",
            "source_to_axis": a.source_to_axis,
            "source_to_detector": a.source_to_detector,
        }
    )


def python_geometry(truth: Truth) -> ScanGeometry | None:
    """``declared`` as a TomoJAX geometry for ``tj.load_frames``."""
    import tomojax as tj

    a = truth.acquisition
    if a.geometry == "parallel":
        return None
    grid = tj.Grid(a.nu, a.nu, a.nv, 1.0, 1.0, 1.0)
    detector = tj.Detector(a.nu, a.nv, 1.0, 1.0)
    if a.geometry == "lamino":
        return tj.LaminographyGeometry(grid, detector, a.angles, tilt=a.tilt)
    beam = tj.ConeBeam(a.source_to_axis, a.source_to_detector)
    return tj.ConeGeometry(grid, detector, a.angles, beam)


def true_geometry(truth: Truth, grid: tj.Grid | None = None) -> ScanGeometry:
    """The true global geometry (center, tilt, roll) with the true per-view poses.

    A cone geometry has no tilt, so there the true tilt is part of the poses.
    """
    import tomojax as tj

    a, offsets = truth.acquisition, truth.offsets
    grid = grid or tj.Grid(a.nu, a.nu, a.nv, 1.0, 1.0, 1.0)
    detector = tj.Detector(a.nu, a.nv, 1.0, 1.0, (offsets["center_u"], offsets["center_v"]))
    roll, tilt = offsets["roll"], a.tilt + offsets["tilt"]
    if a.geometry == "cone":
        beam = tj.ConeBeam(a.source_to_axis, a.source_to_detector, detector_roll=roll)
        geometry = tj.ConeGeometry(grid, detector, a.angles, beam)
    elif tilt:
        geometry = tj.LaminographyGeometry(grid, detector, a.angles, tilt=tilt, detector_roll=roll)
    else:
        geometry = tj.ParallelGeometry(grid, detector, a.angles, detector_roll=roll)
    empty = np.broadcast_to(np.float32(0), (a.views, a.nv, a.nu))
    table = truth.table(a.tilt if a.geometry == "cone" else None)
    return tj.Scan(empty, geometry).with_poses(table).geometry


def band_grid(truth: Truth, rows: int) -> tj.Grid:
    """The full slice over the central ``rows`` detector rows, one voxel per pixel."""
    import tomojax as tj

    a = truth.acquisition
    rows = min(rows, a.nv)
    return tj.Grid(a.nu, a.nu, rows, 1.0, 1.0, 1.0)


class Accuracy:
    """Landmark errors of fitted scans against the true rays."""

    def __init__(self, truth: Truth) -> None:
        self.truth = truth
        self.rays = truth.rays()
        self.points = truth.landmarks()

    def of(self, scan: tj.Scan, calibration: object = None) -> dict[str, Any]:
        """RMS and worst-view landmark error in pixels, and the center's error if fitted."""
        rms, worst, _ = score(scan_rays(scan), self.rays, self.points)
        row: dict[str, Any] = {"pose_rms_px": rms, "worst_view_px": worst}
        if isinstance(calibration, dict) and "center" in calibration:
            value = calibration["center"]["value"]
            u = value[0] if isinstance(value, list | tuple) else value
            row["center_error_px"] = float(u) - self.truth.offsets["center_u"]
        for name in ("tilt", "roll"):
            if isinstance(calibration, dict) and name in calibration:
                value = float(calibration[name]["value"])
                nominal = self.truth.acquisition.tilt if name == "tilt" else 0.0
                row[f"{name}_error_deg"] = value - nominal - self.truth.offsets[name]
        return row


def breakdown(info: Mapping[str, Any]) -> dict[str, Any]:
    """Where a joint fit spent its time: seconds and steps per level, and refinement."""
    levels = info.get("levels")
    if not levels:
        return {}
    row: dict[str, Any] = {
        "fit_seconds": info.get("seconds"),
        "levels": [
            {"binning": x.get("binning"), "seconds": x.get("seconds"), "steps": x.get("iterations")}
            for x in levels
        ],
    }
    refinement = info.get("refinement") or {}
    if isinstance(refinement, dict) and "seconds" in refinement:
        row["refine_seconds"] = refinement["seconds"]
    return row


class Phases:
    """Seconds spent in each named progress task, grouped by the level or refinement it ran in."""

    def __init__(self) -> None:
        self.open: dict[int, tuple[str, str, float]] = {}
        self.seconds: dict[str, dict[str, float]] = {}

    def __call__(self, event: object) -> None:
        """Record one progress event."""
        from tomojax import progress

        if isinstance(event, progress.Started):
            group = self.open[event.parent][1] if event.parent in self.open else "outside"
            if event.name in ("level", "refine"):
                group = event.label
            self.open[event.task] = (event.name, group, event.time)
        elif isinstance(event, progress.Finished) and event.task in self.open:
            name, group, start = self.open.pop(event.task)
            phase = self.seconds.setdefault(group, {})
            phase[name] = phase.get(name, 0.0) + event.time - start


def memory() -> dict[str, float]:
    """Process high-water marks: host RSS and the largest device allocator peak, in GiB."""
    import jax

    peak = 0
    for device in jax.local_devices():
        stats = device.memory_stats() or {}
        peak = max(peak, stats.get("peak_bytes_in_use", 0))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return {"rss_gib": rss / 2**30, "device_peak_gib": peak / 2**30}


@dataclass(frozen=True)
class Begin:
    """A stage about to run, so a failure can name it."""

    stage: str
    repeat: int
    fit: str | None = None


def python_stages(
    dataset: Path, truth: Truth, args: argparse.Namespace, scratch: Path
) -> Iterator[Begin | dict[str, Any]]:
    """Run the stages through the Python API, yielding one row per stage."""
    import tomojax as tj
    from tomojax import progress

    nexus = next(dataset.glob("*.nxs"))
    accuracy = Accuracy(truth)
    geometry = python_geometry(truth)
    for repeat in range(args.repeats):
        # Release the last repeat's scan first: two full-size scans exceed a node's memory.
        frames = scan = None
        result: tj.Alignment | None = None
        yield Begin("load", repeat)
        t = time.perf_counter()
        frames = tj.load_frames(nexus, geometry=geometry)
        yield {"stage": "load", "repeat": repeat, "seconds": time.perf_counter() - t}
        if "correct" not in args.stages:
            continue
        yield Begin("correct", repeat)
        t = time.perf_counter()
        scan = frames.corrected()
        yield {"stage": "correct", "repeat": repeat, "seconds": time.perf_counter() - t}
        if repeat == 0:
            yield {"stage": "declared", "repeat": repeat, "seconds": 0.0} | accuracy.of(scan)
        for fit in args.fit:
            stage = "center" if fit == "center" else "align"
            if stage not in args.stages:
                continue
            phases = Phases()
            yield Begin(stage, repeat, fit)
            t = time.perf_counter()
            with progress.watch(phases):
                result = tj.align(scan, fit=tuple(fit.split("+")))
            seconds = time.perf_counter() - t
            calibration = result.info.get("calibration", {})
            yield (
                {
                    "stage": stage,
                    "fit": fit,
                    "repeat": repeat,
                    "seconds": seconds,
                    "method": result.info.get("method"),
                    "phases": phases.seconds,
                }
                | accuracy.of(result.scan, calibration)
                | breakdown(result.info)
            )
        if result is None:
            continue
        if "reconstruct" in args.stages:
            yield Begin("reconstruct", repeat)
            t = time.perf_counter()
            recon = tj.reconstruct(result.scan, grid=band_grid(truth, args.rows))
            np.asarray(recon.volume)
            yield {
                "stage": "reconstruct",
                "repeat": repeat,
                "seconds": time.perf_counter() - t,
                "method": recon.method,
            }
        if "save" in args.stages:
            target = scratch / f"aligned-{repeat}.nxs"
            yield Begin("save", repeat)
            t = time.perf_counter()
            tj.save(target, result)
            yield {"stage": "save", "repeat": repeat, "seconds": time.perf_counter() - t}
            target.unlink()


class Executor:
    """A ``tomojax serve`` process spoken to in JSON Lines, one request at a time."""

    def __init__(self) -> None:
        command = [str(Path(sys.executable).parent / "tomojax"), "serve"]
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
        self.count = 0
        ready = self.read()
        if ready.get("type") != "ready":
            raise RuntimeError(f"tomojax serve did not start: {ready}")

    def read(self) -> dict[str, Any]:
        """The next reply line."""
        assert self.process.stdout is not None
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("tomojax serve exited")
        return json.loads(line)

    def __call__(self, command: dict[str, Any]) -> dict[str, Any]:
        """Send one command and return its result value, skipping progress records."""
        assert self.process.stdin is not None
        self.count += 1
        request = f"r{self.count}"
        self.process.stdin.write(json.dumps({"id": request, "command": command}) + "\n")
        self.process.stdin.flush()
        while True:
            reply = self.read()
            if reply.get("request") != request or reply["type"] == "progress":
                continue
            if reply["type"] != "result":
                raise RuntimeError(f"{command['type']} failed: {reply}")
            return reply["result"]

    def run(self, operation: dict[str, Any]) -> dict[str, Any]:
        """Run one operation."""
        return self({"type": "run", "operation": operation})

    def timed(self, operation: dict[str, Any]) -> tuple[dict[str, Any], float]:
        """Run one operation and return its result with the seconds it took."""
        start = time.perf_counter()
        result = self.run(operation)
        return result, time.perf_counter() - start

    def close(self) -> None:
        """Shut the executor down."""
        self({"type": "shutdown"})
        self.process.wait(60)


def job_stages(
    dataset: Path, truth: Truth, args: argparse.Namespace, scratch: Path
) -> Iterator[Begin | dict[str, Any]]:
    """Run the stages through ``tomojax serve``, as a Studio or MCP job does."""
    import tomojax as tj

    nexus = next(dataset.glob("*.nxs"))
    accuracy = Accuracy(truth)
    executor = Executor()
    geometry = declared(truth)
    try:
        for repeat in range(args.repeats):
            yield Begin("load", repeat)
            t = time.perf_counter()
            opened = executor(
                {"type": "open", "kind": "frames", "path": str(nexus)}
                | ({"geometry": geometry} if geometry else {})
            )
            frames = opened["value"]["handle"]
            handles = [frames]  # closed at the end of the repeat
            yield {"stage": "load", "repeat": repeat, "seconds": time.perf_counter() - t}
            if "correct" not in args.stages:
                continue
            yield Begin("correct", repeat)
            t = time.perf_counter()
            source = {"type": "member", "handle": frames, "member": "self"}
            corrected = executor.run({"type": "correct", "source": source})
            handles.append(corrected["value"]["handle"])
            scan = {"type": "member", "handle": handles[-1], "member": "self"}
            yield {"stage": "correct", "repeat": repeat, "seconds": time.perf_counter() - t}
            last = None
            for fit in args.fit:
                stage = "center" if fit == "center" else "align"
                if stage not in args.stages:
                    continue
                yield Begin(stage, repeat, fit)
                fitted, seconds = executor.timed(
                    {"type": "align", "source": scan, "fit": fit.split("+")}
                )
                handle = fitted["value"]["handle"]
                handles.append(handle)
                # Score from the saved alignment, read back as any user would.
                target = scratch / f"{stage}-{repeat}.nxs"
                yield Begin("save", repeat, fit)
                _, saving = executor.timed(
                    {
                        "type": "save",
                        "source": {"type": "member", "handle": handle, "member": "self"},
                        "path": str(target),
                    }
                )
                loaded = tj.load_alignment(target)
                calibration = loaded.info.get("calibration", {})
                yield (
                    {
                        "stage": stage,
                        "fit": fit,
                        "repeat": repeat,
                        "seconds": seconds,
                        "method": fitted["info"]["summary"].get("method"),
                    }
                    | accuracy.of(loaded.scan, calibration)
                    | breakdown(loaded.info)
                )
                yield {"stage": "save", "fit": fit, "repeat": repeat, "seconds": saving}
                target.unlink()
                last = handle
            if last is not None and "reconstruct" in args.stages:
                grid = band_grid(truth, args.rows)
                yield Begin("reconstruct", repeat)
                t = time.perf_counter()
                recon = executor.run(
                    {
                        "type": "reconstruct",
                        "source": {"type": "member", "handle": last, "member": "scan"},
                        "grid": {
                            "nx": grid.nx,
                            "ny": grid.ny,
                            "nz": grid.nz,
                            "vx": 1.0,
                            "vy": 1.0,
                            "vz": 1.0,
                        },
                    }
                )
                yield {
                    "stage": "reconstruct",
                    "repeat": repeat,
                    "seconds": time.perf_counter() - t,
                }
                handles.append(recon["value"]["handle"])
            for handle in handles:
                executor({"type": "close", "handle": handle})
    finally:
        executor.close()


def child(args: argparse.Namespace) -> int:
    """Run every stage in this process and print one JSON row per stage."""
    import jax

    dataset = args.dataset
    truth = Truth.load(dataset)
    a = truth.acquisition
    common = {
        "dataset": dataset.name,
        "detector": [a.nu, a.nv],
        "views": a.views,
        "geometry": a.geometry,
        "scene": truth.scene,
        "detector_effects": truth.detector,
        "path": args.path,
        "gpus": len(jax.local_devices(backend="gpu")) if jax.default_backend() == "gpu" else 0,
    }
    scratch = Path(tempfile.mkdtemp(prefix="pipeline-", dir=args.scratch))
    stages = python_stages if args.path == "python" else job_stages
    running = None
    try:
        for row in stages(dataset, truth, args, scratch):
            if isinstance(row, Begin):
                running = row
            else:
                print(json.dumps(common | row | memory()), flush=True)
    except Exception as error:
        if running is None:
            raise
        failed = asdict(running) | {"error": f"{type(error).__name__}: {error}"}
        print(json.dumps(common | failed), flush=True)
        raise
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


TABLE = (
    "stage",
    "fit",
    "path",
    "gpus",
    "repeat",
    "seconds",
    "pose_rms_px",
    "worst_view_px",
    "center_error_px",
    "rss_gib",
    "device_peak_gib",
)


def table(rows: list[dict[str, Any]]) -> str:
    """A Markdown table of the rows' main columns."""

    def cell(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.3g}" if abs(value) < 100 else f"{value:.0f}"
        return "" if value is None else str(value)

    lines = ["| " + " | ".join(TABLE) + " |", "|" + "---|" * len(TABLE)]
    lines += ["| " + " | ".join(cell(r.get(k)) for k in TABLE) + " |" for r in rows]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the stages once per GPU count and path in fresh processes."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", type=Path, help="a synthetic_scan.py dataset directory")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument(
        "--fit", nargs="+", default=list(FITS), help="fit= settings, names joined by +"
    )
    parser.add_argument("--gpus", type=int, nargs="+", default=[1])
    parser.add_argument("--path", nargs="+", choices=("python", "job"), default=["python"])
    parser.add_argument("--repeats", type=int, default=2, help="the first is cold")
    parser.add_argument("--rows", type=int, default=64, help="detector rows to reconstruct")
    parser.add_argument("--scratch", type=Path, help="directory for saved results (deleted)")
    parser.add_argument("--output", type=Path, help="append rows to this JSON lines file")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child:
        args.path = args.path[0]
        return child(args)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    pool = visible.split(",") if visible else [str(i) for i in range(max(args.gpus))]
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    for path in args.path:
        for count in args.gpus:
            if count > len(pool):
                parser.error(f"{count} GPUs asked for, {len(pool)} visible")
            env = os.environ | {"CUDA_VISIBLE_DEVICES": ",".join(pool[:count])}
            command = [
                sys.executable,
                __file__,
                str(args.dataset),
                "--child",
                "--path",
                path,
                "--stages",
                *args.stages,
                "--fit",
                *args.fit,
                "--repeats",
                str(args.repeats),
                "--rows",
                str(args.rows),
            ] + (["--scratch", str(args.scratch)] if args.scratch else [])
            with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, text=True) as p:
                assert p.stdout is not None
                for line in p.stdout:
                    row = json.loads(line)
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    if args.output is not None:
                        with args.output.open("a") as out:
                            out.write(line)
            if p.returncode:
                failed = next((r for r in reversed(rows) if "error" in r), None)
                where = (
                    "before its first stage"
                    if failed is None
                    else (
                        f"in stage {failed['stage']}"
                        + (f" ({failed['fit']})" if failed.get("fit") else "")
                        + f", repeat {failed['repeat']}: {failed['error']}"
                    )
                )
                failures.append(f"{path} with {count} GPUs failed {where}")
    print(table(rows))
    for failure in failures:
        print(failure, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
