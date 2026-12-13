"""Plans people read: one resolution per run, its header, dry runs and memory hints."""

from __future__ import annotations

import json

import h5py
import numpy as np
import pytest

from tests._checks import required
import tomojax as tj
from tomojax import progress
from tomojax.cli._plan_view import plan_header, plan_text  # check-public-imports: allow-private
from tomojax.cli.main import main
from tomojax.wire.progress import PREPARATION_TASKS
from tomojax.wire.resources import Placement, Snapshot

pytestmark = pytest.mark.surface


@pytest.fixture(scope="module")
def scan_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("scan") / "scan.nxs"
    assert main(["simulate", "-o", str(path), "--size", "16", "--progress", "none"]) == 0
    return path


@pytest.mark.parametrize("method", ["fbp", "fourier"])
def test_raw_dry_run_needs_only_metadata_and_bounded_slabs(tmp_path, monkeypatch, capsys, method):
    # A sparse HDF5 dataset with 80 GiB of logical counts and no allocated chunks.
    views, rows, cols = 8192, 2560, 2048
    raw = tmp_path / "raw.nxs"
    with h5py.File(raw, "w") as handle:
        entry = handle.create_group("entry")
        entry.attrs["definition"] = "NXtomo"
        detector = entry.create_group("instrument/detector")
        data = detector.create_dataset(
            "data", (views + 2, rows, cols), dtype="u2", chunks=(1, rows, cols)
        )
        assert data.id.get_storage_size() == 0
        detector["image_key"] = np.r_[2, 1, np.zeros(views, np.int32)]
        rotation = entry.create_dataset(
            "sample/transformations/rotation_angle",
            data=np.r_[0, 0, np.arange(views) * 180 / views],
        )
        rotation.attrs["units"] = "degree"
    from tomojax.core.projections import ProjectionSource

    def forbid_pixels(*args, **kwargs):
        pytest.fail("raw dry run read corrected projections")

    monkeypatch.setattr(ProjectionSource, "views", forbid_pixels)
    monkeypatch.setattr(ProjectionSource, "__getitem__", forbid_pixels)
    monkeypatch.setattr(ProjectionSource, "held", forbid_pixels)
    assert (
        main(["reconstruct", str(raw), "--method", method, "--dry-run", "--progress", "json"]) == 0
    )
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])["info"]["summary"]
    assert summary["method"] == method and summary["grid"]["nz"] == rows
    plan = summary["placement"]
    assert plan["strategy"] == "slabbed" and plan["devices"]
    assert 0 < plan["host_bytes"] < views * rows * cols * 2


def test_plan_text_names_the_method_grid_and_estimated_memory(scan_path):
    from tomojax._workflow.planning import resolve_reconstruction
    from tomojax.cli._plans import plan_product  # check-public-imports: allow-private

    scan = tj.load(scan_path)
    work = resolve_reconstruction(scan, "fista", region="cyl", iterations=7)
    unknown = Placement(
        ("gpu:0",),
        "slabbed",
        3 * 2**20,
        5 * 2**30,
        (Snapshot(0, "gpu:0", "jax", None, None, None),),
    )
    rows = plan_text(scan, work, unknown).splitlines()
    assert rows[0] == "method      fista: Explicit method selection."
    assert rows[1] == "iterations  7"
    assert rows[2].startswith("grid        ") and "voxels at 1 scan units" in rows[2]
    assert rows[3] == "region      cyl, zeroed outside the cylinder"
    assert rows[4] == (
        "placement   estimated: slabbed on gpu:0; needs host 3.0 MiB, device 5.0 GiB; "
        "available unknown"
    )
    assert plan_product(scan, work).method == "fista"


def test_the_header_compares_device_memory_with_device_memory(scan_path):
    from tomojax._workflow.planning import resolve_reconstruction

    scan = tj.load(scan_path)
    work = resolve_reconstruction(scan, "fbp")
    gpu = Snapshot(0, "gpu:0", "jax", None, None, 8 * 2**30)
    slabbed = Placement(("gpu:0",), "slabbed", 16 * 2**30, 2 * 2**30, (gpu,))
    assert plan_header("reconstruct", scan, work, slabbed).endswith(
        "slabbed on gpu:0, 2.0 GiB of 8.0 GiB on the device, 16.0 GiB on the host"
    )
    cpu = Snapshot(0, "cpu:0", "host", None, None, 8 * 2**30)
    resident = Placement(("cpu:0",), "resident", 3 * 2**30, 0, (cpu,))
    assert plan_header("reconstruct", scan, work, resident).endswith(
        "resident on cpu:0, 3.0 GiB of 8.0 GiB"
    )


def _count_resolutions(monkeypatch):
    from tomojax._workflow import planning as _planning

    calls = []
    resolve = _planning.resolve_reconstruction

    def counted(*args, **kwargs):
        calls.append(kwargs)
        return resolve(*args, **kwargs)

    monkeypatch.setattr(_planning, "resolve_reconstruction", counted)
    return calls


def test_a_run_resolves_once_and_says_what_it_will_do(monkeypatch, tmp_path, scan_path, capsys):
    calls = _count_resolutions(monkeypatch)
    argv = ["reconstruct", str(scan_path), "-o", str(tmp_path / "r.nxs"), "--method", "sirt"]
    assert main([*argv, "--iterations", "2", "--progress", "json"]) == 0
    assert len(calls) == 1
    notes = [
        r["message"]
        for r in map(json.loads, capsys.readouterr().out.splitlines())
        if r["event"] == "note"
    ]
    assert any(
        n.startswith("reconstruct: sirt, 2 iterations · 16x16x16 at 1 scan units · ") for n in notes
    )


def test_running_out_of_memory_says_what_the_plan_needed(monkeypatch, tmp_path, scan_path, capsys):
    from tomojax._workflow import operations as _workflow, planning as _planning

    def exhausted(*_args, **_kwargs):
        raise MemoryError("out of memory allocating the volume")

    monkeypatch.setattr(_workflow, "reconstruct_resolved", exhausted)
    argv = ["reconstruct", str(scan_path), "-o", str(tmp_path / "r.nxs"), "--region", "cyl"]
    assert main(argv) == 1
    err = capsys.readouterr().err.splitlines()
    assert err[0] == "tomojax reconstruct: error: out of memory allocating the volume"
    assert err[1].startswith("  hint: the plan estimated ")
    assert "--region cyl" not in err[1] and "a smaller --grid" in err[1]
    # Before any plan exists there is nothing to say about memory.
    monkeypatch.setattr(_planning, "resolve_reconstruction", exhausted)
    assert main([*argv, "--force"]) == 1
    assert capsys.readouterr().err.splitlines() == [
        "tomojax reconstruct: error: out of memory allocating the volume"
    ]


def _tree(events):
    """(name, label, depth) of every task under the outer align task, in order.

    Compilation happens only on a cold cache, so it is left out.
    """
    depth, rows = {}, []
    for event in events:
        outer = isinstance(event, progress.Started) and event.name == "align" and not depth
        if isinstance(event, progress.Started) and (outer or event.parent in depth):
            depth[event.task] = 0 if event.parent not in depth else depth[event.parent] + 1
            if event.name not in PREPARATION_TASKS:
                rows.append((event.name, event.label, depth[event.task]))
    return rows


@pytest.mark.slow
def test_the_cli_alignment_has_the_task_tree_of_tj_align(tmp_path, scan_path, capsys):
    events = []
    with progress.watch(events.append):
        tj.align(tj.load(scan_path), iterations=1, image_iterations=2)
    argv = ["align", str(scan_path), "-o", str(tmp_path / "a.nxs"), "--progress", "json"]
    assert main([*argv, "--iterations", "1", "--image-iterations", "2"]) == 0
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    started = [
        progress.Started(
            r["task"], r["parent"], r["name"], r["label"], r["total"], r["unit"], r["time"]
        )
        for r in records
        if r["event"] == "started"
    ]
    library = _tree(events)
    assert library and _tree(started) == library


def test_alignment_previews_are_zero_outside_the_cylinder_at_every_level(scan_path):
    from tomojax._workflow.smooth_alignment import JointSelection, resolve_alignment

    scan = tj.load(scan_path)
    selection = resolve_alignment(scan, region="cyl")
    assert isinstance(selection, JointSelection)
    radius = required(selection.cylinder).radius
    planes = []

    def keep(event):
        if isinstance(event, progress.Preview) and "z" in event.arrays:
            planes.append(event.arrays["z"])

    with progress.watch(keep, previews=True):
        tj.align(scan, region="cyl", iterations=1, image_iterations=2)
    shapes = {plane.data.shape for plane in planes}
    assert len(shapes) >= 2  # a coarse level and the final one
    for plane in planes:
        rows, columns = plane.axes
        y = rows.coordinates.origin + np.arange(plane.data.shape[0]) * rows.coordinates.spacing
        x = (
            columns.coordinates.origin
            + np.arange(plane.data.shape[1]) * columns.coordinates.spacing
        )
        outside = np.hypot(x[None, :], y[:, None]) > radius * (1 + 1e-9)
        assert outside.any() and not plane.data[outside].any()


def test_a_long_path_survives_the_inspect_report_whole(tmp_path):
    import subprocess
    import sys

    deep = tmp_path / ("a_rather_long_directory_name_" * 4) / "scan_with_a_long_name.nxs"
    deep.parent.mkdir()
    assert main(["simulate", "-o", str(deep), "--size", "8", "--progress", "none"]) == 0
    process = subprocess.run(
        [sys.executable, "-m", "tomojax.cli.main", "inspect", str(deep)],
        capture_output=True,
        text=True,
        check=True,
        env={"COLUMNS": "40", "PATH": "/usr/bin:/bin", "JAX_PLATFORMS": "cpu"},
    )
    lines = process.stdout.splitlines()
    assert lines[:2] == ["File", f"  path: {deep}"]
    assert lines[-1] == "Valid: yes"
    assert "\x1b[" not in process.stdout
