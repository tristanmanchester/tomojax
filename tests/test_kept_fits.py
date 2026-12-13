"""Kept fits across independent acquisitions, interrupted writes and portable results."""

import os
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from tests._checks import required
import tomojax as tj
from tomojax.cli import products
from tomojax.core import fit_store
from tomojax.core.input_files import InputFiles
from tomojax.core.projections import ProjectionSource
from tomojax.corrections import RejectViews, Rings

from . import test_worker_adapters
from .test_worker_adapters import output
from .test_worker_correction_slice import _raw_band_file

worker = test_worker_adapters.worker


def test_native_rows_grow_and_upstream_fits_survive_downstream_changes(tmp_path, monkeypatch):
    from tomojax.corrections import calibration

    path = _raw_band_file(tmp_path)
    root = fit_store.FitStore(tmp_path / "fits", "fixture")
    calibrations, bands, selection = [], [], []
    original_flat = calibration.calibration
    original_ring = Rings.fit
    original_select = RejectViews.select

    def flat(*args, **kwargs):
        calibrations.append(1)
        return original_flat(*args, **kwargs)

    def ring(step, data):
        bands.append(data.shape[1])
        return original_ring(step, data)

    def select(step, *args):
        selection.append(1)
        return original_select(step, *args)

    monkeypatch.setattr(calibration, "calibration", flat)
    monkeypatch.setattr(Rings, "fit", ring)
    monkeypatch.setattr(RejectViews, "select", select)

    def read(*steps, rows):
        with fit_store.using(root):
            scan = tj.load_frames(path).corrected(*steps)
        assert isinstance(scan.projections, ProjectionSource)
        return scan.projections.rows(*rows), [c.to_dict() for c in scan.corrections]

    sample, _ = read(Rings(), rows=(3, 5))
    repeat, _ = read(Rings(), rows=(2, 6))
    np.testing.assert_array_equal(repeat[:, 1:3], sample)
    assert sum(bands) == 4 and len(calibrations) == 1
    all_views, history = read(Rings(), RejectViews(), rows=(2, 6))
    assert len(selection) == 1 and sum(bands) == 20
    again, findings = read(Rings(), RejectViews(), rows=(2, 6))
    assert len(selection) == 1 and sum(bands) == 20 and len(calibrations) == 1
    np.testing.assert_array_equal(all_views, again)
    assert findings[-1] == history[-1]
    read(Rings(views=8), rows=(3, 5))
    assert len(calibrations) == 1 and sum(bands) == 22
    before = path.stat()
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
    read(Rings(), rows=(3, 5))
    assert len(calibrations) == 2 and sum(bands) == 24


def test_fit_identity_survives_mounting_the_same_file_on_another_node(tmp_path):
    path = tmp_path / "input.nxs"
    root = fit_store.FitStore(tmp_path, "input")

    def observed(dev, inode):
        group = InputFiles()
        group.add(
            path,
            path,
            stat=Mock(spec=os.stat_result, st_dev=dev, st_ino=inode, st_size=512, st_mtime_ns=300),
        )
        assert (dev, inode) in group.identities
        return root.acquisition([group]).key

    assert observed(58, 777) == observed(59, 777)
    assert observed(58, 777) != observed(58, 778)


def test_partial_fit_batch_rolls_back_and_first_committed_fit_wins(tmp_path):
    store = fit_store.FitStore(tmp_path, "fit")

    def interrupted():
        yield 2, b"row two"
        raise RuntimeError("interrupted during fit")

    with fit_store.connections():
        with pytest.raises(RuntimeError, match="interrupted"):
            store.save(interrupted())
        assert store.read(2, 3) == {}

    def competing():
        store.save([(0, b"first")])
        return "second"

    assert store.fitted(competing, str.encode, bytes.decode) == "first"
    # Flush uncommitted pages to disk, then lose the process before SQLite commits.
    child = """
import os, sys
from pathlib import Path
from tomojax.core.fit_store import FitStore, connections
with connections(), FitStore(Path(sys.argv[1]), "fit").connection() as db:
    db.execute("PRAGMA cache_size=2")
    db.execute("INSERT INTO fits VALUES(2, zeroblob(131072))")
    os._exit(23)
"""
    assert (
        subprocess.run([sys.executable, "-c", child, str(tmp_path)], check=False).returncode == 23
    )
    assert store.read(0, 3) == {0: b"first"}


def test_kept_joint_fit_survives_reopen_with_the_same_calibration_values(tmp_path, worker):
    path = _raw_band_file(tmp_path, views=72)
    directory = tmp_path / "fits"

    def run(offset, name):
        # Each Python call publishes a new lease for the angles, including equal arrays.
        result = output(worker("python", code=f"register(np.arange(72) * 5.0 + {offset})"))["value"]
        angles = result["handles"][result["value"]]["array"]["storage"]
        opened = output(
            worker("open", kind="scan", path=str(path), angles=angles, fit_directory=str(directory))
        )["value"]["handle"]
        events = []
        fit = output(
            worker(
                "run",
                operation={
                    "type": "align",
                    "source": {"type": "member", "handle": opened, "member": "self"},
                    "fit": ["translations"],
                    "iterations": 1,
                    "image_iterations": 1,
                },
                events=events,
            )
        )["value"]
        target = tmp_path / f"{name}.nxs"
        output(
            worker(
                "run",
                operation={
                    "type": "save",
                    "source": {"type": "member", "handle": fit["handle"], "member": "self"},
                    "path": str(target),
                },
            )
        )
        return tj.load_alignment(target), {
            p.name: p.stat().st_mtime_ns for p in directory.iterdir()
        }

    first, initial = run(0, "first")
    restored, reused = run(0, "second")
    assert initial == reused and first.image is not None
    np.testing.assert_array_equal(restored.image, first.image)
    np.testing.assert_array_equal(restored.poses, first.poses)
    np.testing.assert_array_equal(restored.scan.projections, first.scan.projections)
    assert restored.grid == first.grid
    changed, later = run(1, "changed")
    assert set(later) > set(initial)
    np.testing.assert_array_equal(changed.scan.angles, first.scan.angles + 1)


def test_branch_memory_and_records_through_worker(worker, tmp_path):
    path = _raw_band_file(tmp_path, views=72)
    directory = tmp_path / "fits"
    frame = output(worker("open", kind="frames", path=str(path), fit_directory=str(directory)))[
        "value"
    ]["handle"]
    original = {"type": "member", "handle": frame, "member": "self"}
    correction = {
        "type": "correct",
        "source": original,
        "binning": 2,
        "corrections": [{"type": "Rings"}],
    }
    align = {"type": "align", "fit": "center", "source": original}
    recon = {"type": "reconstruct", "method": "fbp", "source": original}
    branches = {
        "binned": [correction, align, recon],
        "native": [{**correction, "binning": 1}, align, recon],
    }
    peak = output(worker("plan", operation={"type": "branches", "branches": branches}))["value"]
    assert peak["type"] == "branches"
    assert peak["host_bytes"] == max(x["host_bytes"] for x in peak["branches"].values())
    assert peak["device_bytes"] == max(x["device_bytes"] for x in peak["branches"].values())
    assert peak["branches"]["native"]["host_bytes"] > peak["branches"]["binned"]["host_bytes"]
    path_ref = {"type": "path", "path": str(path)}
    angle_path = tmp_path / "angles.npy"
    np.save(angle_path, np.arange(72) * 5.0)
    declaration = {
        "type": "open",
        "kind": "frames",
        "path": str(path),
        "angles": {"type": "npy", "path": str(angle_path)},
        "geometry": {"kind": "parallel"},
        "fit_directory": str(directory),
    }
    from_paths = {
        key: [declaration, *({**step, "source": path_ref} for step in steps)]
        for key, steps in branches.items()
    }
    assert (
        output(worker("plan", operation={"type": "branches", "branches": from_paths}))["value"]
        == peak
    )
    assert not directory.exists()
    corrected = output(worker("run", operation=correction))["value"]["handle"]
    aligned_reply = worker("run", operation={**align, "source": {**original, "handle": corrected}})
    fitted = output(aligned_reply)["value"]["scan"]
    settings = [
        {"operation": "align", "way": "Centre", "settings": {"fit": "center"}},
        {"operation": "correct.Rings", "way": "Skip", "settings": None},
    ]
    labels = {
        "run_id": "job",
        "key": "f" * 64,
        "steps": settings,
        "source": {
            "path": str(path),
            "name": "Test",
            "open": {"geometry": {"kind": "parallel", "tilt": None}, "pixel_size": [1, 1]},
        },
        "extent": {"type": "middle", "count": 3},
    }
    rows = tmp_path / "corrected-rows.nxs"
    saved = output(
        worker(
            "run",
            operation={
                "type": "save",
                "source": {**original, "handle": corrected},
                "path": str(rows),
                "slices": labels["extent"],
                "result": labels,
            },
        )
    )["value"]["made"]
    assert saved["devices"] and saved == required(tj.inspect(rows)["record"])["made"]
    trial = {**recon, "source": fitted, "slices": labels["extent"]}
    volume = tmp_path / "trial.nxs"
    result = output(worker("run", operation={**trial, "path": str(volume), "result": labels}))[
        "value"
    ]
    made = result["made"]
    assert made == output(worker("inspect", path=str(volume)))["value"]["report"]["record"]["made"]
    assert all(made[key] == value for key, value in labels.items())
    assert (
        made["started"] > 0 and made["took"] > 0 and made["devices"] and made["versions"]["tomojax"]
    )
    assert "center" in made["found"][aligned_reply["request"]]["calibration"]
    kept = {p.name: p.stat().st_mtime_ns for p in directory.iterdir()}
    corrected_again = output(worker("run", operation=correction))["value"]["handle"]
    events = []
    second = output(
        worker(
            "run",
            operation={**align, "source": {**original, "handle": corrected_again}},
            events=events,
        )
    )
    assert (
        second["info"]["summary"]["calibration"]
        == output(aligned_reply)["info"]["summary"]["calibration"]
    )
    assert not any(e.get("event") == "started" and e.get("unit") == "fit" for e in events)
    assert second["info"]["summary"]["fit_reused"]
    assert kept == {p.name: p.stat().st_mtime_ns for p in directory.iterdir()}
    held = output(worker("run", operation=trial))["value"]
    for extension in ("nxs", "h5", "raw", "tif", "ome.tif", "zarr"):
        dest = tmp_path / f"exported.{extension}"
        op = "save" if extension == "nxs" else "export"
        reply = output(
            worker(
                "run",
                operation={
                    "type": op,
                    "source": {**original, "handle": held["handle"]},
                    "result": labels,
                    "path": str(dest),
                },
            )
        )
        assert required(tj.inspect(dest)["record"])["made"] == reply["value"]["made"]


def test_overview_reads_one_layout_per_declaration_and_no_detector_pixels(tmp_path, monkeypatch):
    import h5py

    from tomojax import progress
    from tomojax.cli import execution, operations as op, wire_options

    from .worker_adapter import Stage, execute

    path = _raw_band_file(tmp_path)
    angle_reads = []
    original = h5py.Dataset.__getitem__

    def read(field, key):
        if field.name.endswith("/rotation_angle"):
            angle_reads.append(key)
        return original(field, key)

    def unexpected(*args):
        pytest.fail("Overview read detector pixels")

    monkeypatch.setattr(type(tj.load_frames(path).counts), "__getitem__", unexpected)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", read)
    first = op.Open(str(path), "frames")
    wider = op.Open(str(path), "frames", grid=wire_options.Grid(48, 48, 20, 1, 1, 1))
    source = op.PathInput(str(path))
    steps = op.Correct(source), op.Reconstruct(source, method="fbp")
    branches = op.Branches(
        {"one": (first, *steps), "same": (first, *steps), "wider": (wider, *steps)}
    )
    context = execution.ExecutionContext(
        {}, progress.Control(), lambda _: None, lambda _: None, Stage(tmp_path)
    )
    execute(op.Plan(op.Branches({"one": (first, *steps)})), context)
    reads_per_scan = len(angle_reads)
    angle_reads.clear()
    result = execute(op.Plan(branches), context).value
    assert reads_per_scan > 0 and len(angle_reads) == 2 * reads_per_scan
    assert isinstance(result, products.BranchPlan)
    assert result.branches["one"] == result.branches["same"]
    assert result.branches["wider"] != result.branches["one"]
