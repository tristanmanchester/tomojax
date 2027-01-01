from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Literal

import h5py
import numpy as np
import pytest

from tests._checks import mapping, required
from tomojax.cli.main import main
from tomojax.geometry import Grid
from tomojax.io import load_dataset, save_dataset

from ._helpers import (
    make_projection_dataset,
    write_projection_dataset,
    write_raw_nxtomo,
)

pytestmark = pytest.mark.surface


def test_recon_cli_defaults_defer_policy_and_report_limitations(monkeypatch, tmp_path, caplog):
    import tomojax as tj
    from tomojax._workflow import operations as _workflow

    path, output = tmp_path / "scan.nxs", tmp_path / "result.nxs"
    write_projection_dataset(path)
    automatic = {"status": "limited", "reasons": ["Rotation axis metadata is missing."]}

    def automatic_result(plan, *, out=None, checkpoint=None):
        assert plan.info["automatic"]["method"] == plan.method  # the policy chose it
        scan = plan.scan
        volume = np.zeros((scan.grid.nz, scan.grid.ny, scan.grid.nx), np.float32)
        return tj.Reconstruction(volume, scan.geometry, "fbp", {"automatic": automatic}, scan)

    monkeypatch.setattr(_workflow, "reconstruct_resolved", automatic_result)
    assert main(["reconstruct", str(path), "-o", str(output)]) == 0
    assert load_dataset(output).volume is not None
    assert "Rotation axis metadata is missing" in caplog.text
    record = mapping(required(tj.inspect(output)["record"])["provenance"])["resolved_config"]
    assert record["reconstruction"]["automatic"] == automatic


def test_raw_cli_requires_a_native_volume_destination(tmp_path, capsys):
    raw = tmp_path / "raw.nxs"
    out = tmp_path / "recon.npz"
    write_raw_nxtomo(raw)
    assert main(["reconstruct", str(raw), "-o", str(out)]) == 1
    assert "path ending in" in capsys.readouterr().err
    assert not out.exists()


def test_raw_cli_streams_a_checkpointed_volume_without_procfs(tmp_path, capsys, monkeypatch):
    import tomojax as tj

    raw, out, checkpoint = (tmp_path / name for name in ("raw.nxs", "recon.nxs", "checkpoint"))
    from tomojax.core import host_volume

    monkeypatch.setattr(host_volume, "_mapped_region", lambda *args, **kwargs: None)
    write_raw_nxtomo(raw)
    expected = tj.reconstruct(tj.load(raw))
    args = [
        "reconstruct",
        str(raw),
        "-o",
        str(out),
        "--checkpoint",
        str(checkpoint),
        "--progress",
        "json",
    ]
    assert main(args) == 0
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert records[-1]["method"] == expected.method
    assert set(records[-1]["arrays"]) == {"volume"}
    with h5py.File(out) as handle:
        assert handle.attrs["file_name"] == out.name
        storage = records[-1]["arrays"]["volume"]["storage"]
        np.testing.assert_allclose(handle[storage["dataset"]][:], expected.volume, atol=1e-6)
        provenance = json.loads(handle["entry/record"][()])["provenance"]
        assert provenance["command"] == "tomojax reconstruct"
        assert (
            provenance["resolved_config"]["reconstruction"]["automatic"]["method"]
            == expected.method
        )
    actual = tj.load_reconstruction(out)
    np.testing.assert_allclose(actual.volume, expected.volume, atol=1e-6)
    assert actual.method == mapping(actual.info["automatic"])["method"] == expected.method
    assert mapping(actual.info["source"])["path"] == str(raw)
    assert mapping(actual.info["source"])["views_sha256"] is None
    assert "method" not in actual.info
    assert actual.info["host_slabs"] and "truncation" in actual.info
    assert not checkpoint.exists()


@pytest.mark.skipif(not Path("/proc/self/maps").is_file(), reason="checks live Linux mappings")
@pytest.mark.parametrize("method", ["fbp", "fourier"])
def test_direct_file_slabs_and_cylinder_are_written_before_mapping(tmp_path, monkeypatch, method):
    import tomojax as tj

    raw, output = tmp_path / "input.nxs", tmp_path / "output.nxs"
    write_raw_nxtomo(raw)
    expected = tj.reconstruct(tj.load(raw), method, region="cyl").volume
    written = 0
    write = os.pwrite

    def checked(fd, data, offset):
        nonlocal written
        if ".output.nxs.partial-" in os.readlink(f"/proc/self/fd/{fd}"):
            inode = str(os.fstat(fd).st_ino)
            assert all(
                row.split()[4] != inode for row in Path("/proc/self/maps").read_text().splitlines()
            )
            written += len(data)
        return write(fd, data, offset)

    monkeypatch.setattr(os, "pwrite", checked)
    assert (
        main(["reconstruct", str(raw), "-o", str(output), "--method", method, "--region", "cyl"])
        == 0
    )
    with h5py.File(output) as file:
        volume = file["entry/volume/data"]
        assert written >= volume.nbytes
        np.testing.assert_allclose(volume[:], expected, atol=1e-6)


@pytest.mark.parametrize(
    ("selection", "indices", "extra"),
    [
        ("1:5:2", [1, 3], []),
        ("::2", [0, 2, 4], ["--include-scan"]),
        ("0", [0], []),
        ("2", [2], ["--include-scan"]),
    ],
)
def test_reconstruct_cli_saves_selected_planes_at_their_world_positions(
    tmp_path, selection, indices, extra
):
    import tomojax as tj
    from tomojax.geometry import grid_volume_origin

    grid = tj.Grid(7, 7, 5, 1, 1, 0.8, vol_center=(0, 0, 2))
    geometry = tj.ParallelGeometry(grid, tj.Detector(7, 5, 1, 0.8, (0, 2)), [0, 60, 120])
    pixels = np.random.default_rng(42).uniform(size=(3, 5, 7)).astype(np.float32)
    source, output = tmp_path / "scan.nxs", tmp_path / "selected.nxs"
    tj.save(source, tj.Scan(pixels, geometry))
    full = tj.reconstruct(tj.load(source), "fourier")
    assert (
        main(
            [
                "reconstruct",
                str(source),
                "-o",
                str(output),
                "--method",
                "fourier",
                "--slices",
                selection,
                *extra,
            ]
        )
        == 0
    )
    selected = tj.load_reconstruction(output)
    np.testing.assert_allclose(selected.volume, full.volume[indices], atol=1e-6)
    assert selected.grid.vz == (2 if len(indices) > 1 else 1) * grid.vz
    assert grid_volume_origin(selected.grid)[2] == pytest.approx(
        grid_volume_origin(grid)[2] + indices[0] * grid.vz
    )
    resolved = mapping(required(tj.inspect(output)["record"])["provenance"])["resolved_config"]
    assert resolved["volume_shape"] == list(selected.volume.shape)
    assert resolved["reconstruction_grid"] == selected.grid.to_dict()


def test_recon_cli_requires_a_method_for_expert_settings(tmp_path, capsys):
    path, output, config = tmp_path / "scan.nxs", tmp_path / "result.nxs", tmp_path / "expert.toml"
    write_projection_dataset(path)
    config.write_text("views_per_batch = 2\n")
    with pytest.raises(SystemExit) as error:
        main(["reconstruct", str(path), "-o", str(output), "--config", str(config)])
    assert error.value.code == 2
    assert "explicit --method" in capsys.readouterr().err


def test_preprocess_rejects_unverified_vendor_hardening(capsys):
    with pytest.raises(SystemExit) as error:
        main(["correct", "raw.nxs", "-o", "scan.nxs", "--beam-hardening", "recorded"])
    assert error.value.code == 2
    assert "unrecognized arguments: --beam-hardening recorded" in capsys.readouterr().err


def test_inspect_cli_describes_and_checks_a_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "scan.nxs"
    write_projection_dataset(path)

    assert main(["inspect", str(path)]) == 0
    assert "Valid: yes" in capsys.readouterr().out
    assert main(["inspect", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert payload["issues"] == []
    assert payload["projection"]["shape"] == [2, 2, 4]
    assert payload["angles"]["coverage"] == 90.0
    assert payload["volume"]["found"] is False


def test_inspect_raw_acquisition_reports_required_cli_inputs(tmp_path, capsys):
    path = tmp_path / "raw.h5"
    with h5py.File(path, "w") as file:
        file["exchange/data"] = np.ones((2, 2, 4), np.uint16)
        file["exchange/theta"] = [0, 90]
    assert main(["inspect", str(path), "--json"]) == 1
    issues = json.loads(capsys.readouterr().out)["issues"]
    assert len(issues) == 2  # no pixel size is not an issue: it loads in pixel units
    assert "--flats" in issues[0] and "--darks" in issues[1]
    # The library and MCP name the same inputs as tj.load's parameters.
    import tomojax as tj

    library = tj.inspect(path)["issues"]
    assert "flats=" in library[0] and "darks=" in library[1]
    assert main(["inspect", str(path)]) == 1
    assert "tomojax correct takes these options" in capsys.readouterr().out
    with h5py.File(path, "a") as file:
        file["exchange/data_white"] = np.ones((1, 2, 4))
        file["exchange/data_dark"] = np.zeros((1, 2, 4))
    assert main(["inspect", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["issues"] == []


@pytest.mark.parametrize("units", ["degrees", "rad"])
def test_inspection_angle_range_uses_degrees_of_sample_frames_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], units: str
) -> None:
    path = tmp_path / "scan.nxs"
    angles = np.asarray([30.0, 999.0, 60.0, -400.0])
    write_projection_dataset(path, projections=np.ones((4, 2, 4), np.float32), angles=angles)
    with h5py.File(path, "a") as handle:
        handle["entry/instrument/detector/image_key"][...] = [0, 3, 0, 3]
        stored = handle["entry/sample/rotation_angle"]
        stored[...] = np.radians(angles) if units == "rad" else angles
        stored.attrs["units"] = units
    assert main(["inspect", str(path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["issues"] == []
    assert report["angles"]["count"] == 4
    assert report["angles"]["min"] == pytest.approx(30.0, abs=1e-5)
    assert report["angles"]["max"] == pytest.approx(60.0, abs=1e-5)


def test_inspect_cli_exits_1_for_an_invalid_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "scan.nxs"
    write_raw_nxtomo(path)
    with h5py.File(path, "a") as handle:
        del handle["/entry/sample/transformations/rotation_angle"]

    assert main(["inspect", str(path)]) == 1
    assert "Issues (" in capsys.readouterr().out


def test_inspect_cli_previews_a_reconstruction(tmp_path: Path) -> None:
    path = tmp_path / "recon.nxs"
    dataset = make_projection_dataset()
    dataset.volume = np.arange(4 * 4 * 2, dtype=np.float32).reshape(2, 4, 4)
    save_dataset(path, dataset)
    previews = tmp_path / "previews"

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from tomojax.cli.main import main; "
            "assert main(sys.argv[1:]) == 0; assert 'jax' not in sys.modules",
            "inspect",
            str(path),
            "--preview-dir",
            str(previews),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    names = sorted(p.name for p in previews.iterdir())
    assert names == ["projection.png", "slice_x_2.png", "slice_y_2.png", "slice_z_1.png"]
    with pytest.raises(SystemExit) as exc_info:
        main(["inspect", str(path), "--preview-dir", str(previews)])
    assert exc_info.value.code == 2
    assert main(["inspect", str(path), "--preview-dir", str(previews), "--force"]) == 0


def test_unknown_command_reports_the_name(capsys):
    with pytest.raises(SystemExit) as error:
        main(["not-a-command"])
    assert error.value.code == 2
    assert "unknown command 'not-a-command'" in capsys.readouterr().err


def test_correct_declares_a_geometry_the_file_does_not_record(tmp_path, capsys):
    # tomojax correct supplies what the file lacks, the geometry included,
    # and resolves it inside the loader before file geometry is required.
    import tomojax as tj

    write_raw_nxtomo(tmp_path / "raw.nxs")
    output = tmp_path / "scan.nxs"
    args = ["correct", str(tmp_path / "raw.nxs"), "-o", str(output), "--pixel-size", "0.5"]
    with pytest.raises(SystemExit) as exc:
        main([*args, "--geometry", "lamino"])
    assert exc.value.code == 2
    assert "needs --tilt" in capsys.readouterr().err and not output.exists()
    with pytest.raises(SystemExit) as exc:
        main([*args, "--tilt", "47"])
    assert exc.value.code == 2
    assert "requires --geometry" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        main(
            ["correct", str(tmp_path / "raw.nxs"), "-o", str(output), "--pixel-size", "1", "2", "3"]
        )
    assert exc.value.code == 2
    assert "one value, or two" in capsys.readouterr().err
    lamino = ["--geometry", "lamino", "--tilt", "47", "--detector-roll", "1.25"]
    assert main([*args, *lamino, "--detector-center", "0.1", "0.0"]) == 0
    loaded = tj.load(output)
    geometry = loaded.geometry
    assert isinstance(geometry, tj.LaminographyGeometry) and geometry.tilt == 47
    assert geometry.detector_roll == 1.25 and geometry.detector.center == (0.1, 0.0)
    assert geometry.detector.du == 0.5
    assert loaded.source is not None
    assert loaded.source.geometry_metadata.get("detector_center_status") == "provided"


def test_correct_cli_writes_a_native_scan(tmp_path: Path) -> None:
    nxs_path = tmp_path / "scan.nxs"
    copy_path = tmp_path / "corrected.nxs"
    write_projection_dataset(nxs_path)

    assert main(["correct", str(nxs_path), "-o", str(copy_path)]) == 0

    dataset = load_dataset(copy_path)
    assert dataset.projections is not None
    assert dataset.projections.shape == (2, 2, 4)
    np.testing.assert_allclose(dataset.angles, [0.0, 90.0])


def _fail_reconstruction(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    from tomojax._workflow import operations

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(operations, "reconstruct_resolved", fail)


def test_main_formats_expected_subcommand_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scan = tmp_path / "scan.nxs"
    recon = tmp_path / "recon.nxs"
    write_projection_dataset(scan)
    _fail_reconstruction(monkeypatch, ValueError("bad detector metadata"))

    assert main(["reconstruct", str(scan), "-o", str(recon)]) == 1
    captured = capsys.readouterr()
    assert captured.err == "tomojax reconstruct: error: bad detector metadata\n"


def test_main_does_not_swallow_programmer_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    scan = tmp_path / "scan.nxs"
    recon = tmp_path / "recon.nxs"
    write_projection_dataset(scan)
    _fail_reconstruction(monkeypatch, TypeError("wrong internal call shape"))

    with pytest.raises(TypeError, match="wrong internal call shape"):
        main(["reconstruct", str(scan), "-o", str(recon)])


def test_recon_cli_executes_fbp_and_writes_volume_metadata(tmp_path: Path) -> None:
    scan = tmp_path / "scan.nxs"
    recon = tmp_path / "recon.nxs"
    config = tmp_path / "recon.toml"
    write_projection_dataset(scan)
    _ = config.write_text('scale = 0.5\nexterior = "zero"\n', encoding="utf-8")

    args = [
        "reconstruct",
        str(scan),
        "-o",
        str(recon),
        "--method",
        "fbp",
        "--grid",
        "4",
        "4",
        "2",
    ]
    assert main([*args, "--config", str(config)]) == 0

    loaded = load_dataset(recon)
    assert loaded.volume is not None
    assert loaded.volume.shape == (2, 4, 4)
    assert np.isfinite(loaded.volume).all()
    assert loaded.grid is not None
    assert (loaded.grid.nx, loaded.grid.ny, loaded.grid.nz) == (4, 4, 2)
    assert loaded.detector is not None
    with h5py.File(recon) as handle:
        assert list(handle["entry/volume"].attrs["axes"]) == ["z", "y", "x"]
        embedded = json.loads(handle["entry/record"][()])["provenance"]
        assert embedded["command"] == "tomojax reconstruct"
        assert embedded["devices"]["devices"] and embedded["versions"]["python"]["version"]
    assert loaded.geometry_metadata["reconstruction_method"] == "fbp"

    with h5py.File(recon) as file:
        resolved = json.loads(file["entry/record"][()])["provenance"]["resolved_config"]
    assert resolved["method"] == "fbp"
    assert resolved["settings"] == {"scale": 0.5, "exterior": "zero"}
    assert mapping(loaded.geometry_metadata["reconstruction_info"])["config"]["exterior"] == "zero"
    settings = resolved["reconstruction"]["config"]
    assert (settings["filter"], settings["scale"]) == ("ramp", 0.5)
    assert resolved["reconstruction_grid"]["nx"] == 4
    assert resolved["region"] == {
        "requested": None,
        "grid_changed": False,
        "cylindrical_output_mask": False,
    }
    assert resolved["volume_shape"] == [2, 4, 4]


@pytest.mark.parametrize("warm_start", [False, True])
@pytest.mark.parametrize("exterior", ["cylinder", "zero"])
def test_recon_cli_runs_cgls_like_the_python_solver(
    tmp_path: Path, exterior: Literal["zero", "cylinder"], *, warm_start: bool
) -> None:
    scan = tmp_path / "scan.nxs"
    recon = tmp_path / "recon.nxs"
    write_projection_dataset(scan)
    config = tmp_path / "cgls.toml"
    _ = config.write_text(f'exterior = "{exterior}"\n', encoding="utf-8")
    args = [
        "--config",
        str(config),
        "--grid",
        "4",
        "4",
        "2",
        "--iterations",
        "6",
        *(["--warm-start"] if warm_start else []),
    ]
    command = ["reconstruct", str(scan), "-o", str(recon), "--method", "cgls"]
    assert main([*command, *args]) == 0
    loaded = load_dataset(recon)
    assert loaded.volume is not None
    assert loaded.volume.shape == (2, 4, 4)
    with h5py.File(recon) as file:
        resolved = json.loads(file["entry/record"][()])["provenance"]["resolved_config"]
    assert resolved["method"] == "cgls"
    assert resolved["reconstruction"]["warm_start"] == warm_start
    assert resolved["reconstruction"]["config"]["iterations"] == 6
    assert resolved["reconstruction"]["config"]["exterior"] == exterior
    assert 1 <= resolved["reconstruction"]["effective_iterations"] <= 6
    # The saved image is the Python solver's on the same scan, grid and start.
    import tomojax as tj

    source = tj.load(scan)
    grid = source.grid.resampled(shape=(2, 4, 4))
    from tomojax.recon import CGLSConfig

    expected = tj.reconstruct(
        source,
        "cgls",
        grid=grid,
        config=CGLSConfig(exterior=exterior, iterations=6),
        warm_start=warm_start,
    )
    np.testing.assert_allclose(loaded.volume, np.asarray(expected.volume), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_recon_cli_auto_roi_does_not_depend_on_physical_units(tmp_path: Path, scale: float) -> None:
    import tomojax as tj

    grid = tj.Grid(11, 11, 5, scale, scale, scale)
    detector = tj.Detector(9, 3, scale, scale)
    geometry = tj.ParallelGeometry(grid, detector, np.array([0.0, 90.0]))
    scan_path, recon_path = tmp_path / "scan.nxs", tmp_path / "recon.nxs"
    tj.save(scan_path, tj.Scan(np.zeros((2, 3, 9), np.float32), geometry))

    args = [
        "reconstruct",
        str(scan_path),
        "-o",
        str(recon_path),
        "--method",
        "cgls",
        "--region",
        "auto",
    ]
    assert main([*args, "--iterations", "0"]) == 0

    actual = tj.load_reconstruction(recon_path)
    assert (actual.grid.nx, actual.grid.ny, actual.grid.nz) == (9, 9, 3)
    assert (actual.grid.vx, actual.grid.vy, actual.grid.vz) == (scale, scale, scale)
    np.testing.assert_array_equal(actual.volume, np.zeros((3, 9, 9), np.float32))


def test_recon_cli_cylinder_masks_fista_after_solving(tmp_path: Path) -> None:
    import numpy as np

    import tomojax as tj

    scan_path, recon_path = tmp_path / "scan.nxs", tmp_path / "recon.nxs"
    write_projection_dataset(scan_path)
    command = ["reconstruct", str(scan_path), "-o", str(recon_path), "--method", "fista"]
    assert main([*command, "--region", "cyl", "--iterations", "4"]) == 0

    scan = tj.load(scan_path)
    grid = tj.load_reconstruction(recon_path).grid
    # check-public-imports: allow-private
    from tomojax._workflow.field_of_view import cylinder_support, region_grid

    # --region cyl solves unconstrained on the cylinder grid and masks outside afterwards.
    _, cylinder = region_grid(scan, "cyl")
    assert cylinder is not None
    mask = cylinder_support(grid, cylinder)
    expected = tj.reconstruct(scan, "fista", grid=grid, iterations=4).volume
    actual = tj.load_reconstruction(recon_path).volume
    np.testing.assert_allclose(actual, np.where(mask, expected, 0), rtol=1e-5, atol=1e-6)
    # Python region="cyl" matches CLI --region cyl identically.
    py_cyl = tj.reconstruct(scan, "fista", region="cyl", iterations=4).volume
    np.testing.assert_allclose(actual, np.asarray(py_cyl), rtol=1e-5, atol=1e-6)


def test_recon_cli_applies_method_settings_from_config(tmp_path: Path) -> None:
    scan = tmp_path / "scan.nxs"
    config = tmp_path / "recon.toml"
    write_projection_dataset(scan)
    _ = config.write_text(
        'regularizer = "huber_tv"\nhuber_delta = 0.05\ntv_weight = 0.01\n', encoding="utf-8"
    )

    args = ["reconstruct", str(scan), "-o", str(tmp_path / "out.nxs"), "--method", "fista"]
    assert main([*args, "--config", str(config)]) == 0

    loaded = load_dataset(tmp_path / "out.nxs")
    cfg = mapping(loaded.geometry_metadata["reconstruction_info"])["config"]
    assert (cfg["regularizer"], cfg["huber_delta"], cfg["iterations"]) == ("huber_tv", 0.05, 200)
    assert cfg["tv_weight"] == 0.01


@pytest.mark.parametrize(
    ("toml", "options", "message"),
    [
        (
            "tv_prox_iterations = 3\n",
            ["--method", "fbp"],
            "method 'fbp' does not take tv_prox_iterations",
        ),
        ("", ["--method", "fbp", "--iterations", "5"], "method 'fbp' does not take iterations"),
        ("", ["--method", "fbp", "--warm-start"], "method 'fbp' does not take warm_start"),
        ("tau = 0.1\n", ["--method", "fista"], "method 'fista' does not take tau"),
    ],
)
def test_recon_cli_refuses_settings_the_method_does_not_take(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    toml: str,
    options: list[str],
    message: str,
) -> None:
    scan = tmp_path / "scan.nxs"
    config = tmp_path / "recon.toml"
    write_projection_dataset(scan)
    _ = config.write_text(toml, encoding="utf-8")

    args = ["reconstruct", str(scan), "-o", str(tmp_path / "out.nxs"), "--config", str(config)]
    with pytest.raises(SystemExit) as exc:
        main([*args, *options])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert message in err
    if toml:
        assert "has " in err and "backend" in err  # the valid ones


def test_inspect_cli_previews_central_slices_of_xyz_disk_volumes(tmp_path: Path) -> None:
    path = tmp_path / "recon.nxs"
    previews = tmp_path / "previews"
    volume = np.zeros((3, 4, 5), dtype=np.float32)
    for x in range(volume.shape[0]):
        for y in range(volume.shape[1]):
            for z in range(volume.shape[2]):
                volume[x, y, z] = (100 * x) + (10 * y) + z
    dataset = make_projection_dataset(grid=Grid(3, 4, 5, 1, 1, 1))
    dataset.volume = volume.transpose(2, 1, 0)
    save_dataset(path, dataset)

    from tomojax.cli import _previews  # check-public-imports: allow-private

    assert main(["inspect", str(path), "--preview-dir", str(previews)]) == 0
    # Central slices, displayed as (y, x), (z, x) and (z, y).
    for axis, index, plane in (
        ("z", 2, volume[:, :, 2].T),
        ("y", 2, volume[:, 2, :].T),
        ("x", 1, volume[1, :, :].T),
    ):
        assert (previews / f"slice_{axis}_{index}.png").exists()
        np.testing.assert_array_equal(_previews.saved_plane(path, axis, index), plane)


@pytest.mark.parametrize("progress", [None, "bar", "none", "json"])
def test_inspect_reports_a_missing_input_in_every_progress_mode(tmp_path, capsys, progress):
    missing = str(tmp_path / "missing.nxs")
    options = ["--progress", progress] if progress else []
    assert main(["inspect", missing, *options]) == 1
    captured = capsys.readouterr()
    assert f"input not found: {missing}" in captured.err
    if progress == "json":
        error = json.loads(captured.out)
        assert error["event"] == "error" and error["kind"] == "input"
        assert missing in error["message"]


def test_simulate_cli_saves_the_selected_phantom_and_artifacts(tmp_path: Path) -> None:
    import tomojax as tj

    out_path = tmp_path / "synthetic.nxs"
    # Phantom details and detector artifacts are config-file settings.
    settings = tmp_path / "simulate.toml"
    _ = settings.write_text("single_rotate = false\nzinger_fraction = 0.25\n", encoding="utf-8")

    assert (
        main(
            [
                "simulate",
                "--config",
                str(settings),
                "-o",
                str(out_path),
                "--grid",
                "4",
                "6",
                "8",
                "--detector",
                "2",
                "2",
                "--n-views",
                "8",
                "--phantom",
                "cube",
                "--translation-sigma",
                "0.25",
            ]
        )
        == 0
    )

    sim = tj.load_simulation(out_path)
    expected = np.zeros((8, 6, 4), np.float32)
    expected[3:5, 2:4, 1:3] = 1
    np.testing.assert_array_equal(sim.phantom, expected)
    assert sim.scan.projections.shape == (8, 2, 2)
    assert sim.scan.source is not None
    metadata = mapping(sim.scan.source.geometry_metadata["simulation_info"])["simulation"]
    assert metadata["artifacts"]["zinger_count"] == 8
    assert sim.scan.poses is None
    assert sim.true_poses is not None and np.any(sim.true_poses)


@pytest.mark.parametrize("layout", ["nxtomo", "exchange", "gda"])
def test_inspect_and_preview_share_raw_acquisition_discovery(tmp_path, capsys, layout):
    path = tmp_path / "raw.h5"
    sample = np.arange(8, dtype=np.uint16).reshape(2, 4) + 10
    with h5py.File(path, "w") as handle:
        if layout == "exchange":
            data_path, key_path, angles_path = "/exchange/data", None, "/exchange/theta"
            frames, angles = [sample, sample * 2], [0, np.pi]
            handle.create_dataset("exchange/data_white", data=[sample * 10])
            handle.create_dataset("exchange/data_dark", data=[sample * 0])
        else:
            data_path, key_path, angles_path = (
                (
                    "/entry/instrument/detector/data",
                    "/entry/instrument/detector/image_key",
                    "/entry/sample/rotation_angle",
                )
                if layout == "nxtomo"
                else (
                    "/entry/imaging/data",
                    "/entry/instrument/EtherCAT/image_key",
                    "/entry/imaging/smaract_zrot_value_set",
                )
            )
            frames, angles = [sample, sample * 2, sample * 10, sample * 0], [0, 180, 0, 0]
            handle.create_dataset(key_path, data=[0, 0, 1, 2])
        handle.create_dataset(data_path, data=frames)
        handle.create_dataset(angles_path, data=angles).attrs["units"] = (
            "radians" if layout == "exchange" else "mm" if layout == "gda" else "degree"
        )
    previews = tmp_path / "previews"
    assert main(["inspect", str(path), "--json", "--preview-dir", str(previews)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] and report["issues"] == []
    assert report["projection"]["path"] == data_path
    assert report["angles"]["path"] == angles_path
    assert report["angles"]["coverage"] == pytest.approx(180)
    assert report["flats_darks"]["sample_count"] == 2
    assert report["flats_darks"]["flat_count"] == report["flats_darks"]["dark_count"] == 1
    assert report["flats_darks"]["image_key_path"] == key_path
    from tomojax.cli import _previews  # check-public-imports: allow-private

    assert (previews / "projection.png").exists()
    np.testing.assert_array_equal(_previews.projection_image(path), sample * 2)


@pytest.mark.parametrize("roi", [None, "auto", "cyl"])
def test_cli_grid_resamples_the_cropped_scan_field_of_view(tmp_path, roi):
    import tomojax as tj
    from tomojax.geometry import grid_volume_origin

    # The field (radius 6.5) reaches a voxel center in each of the 12 columns.
    grid, detector = tj.Grid(12, 12, 10, 1, 1, 1), tj.Detector(14, 10, 1, 1)
    scan = tj.Scan(
        np.ones((20, 10, 14), np.float32),
        tj.ParallelGeometry(grid, detector, np.linspace(0, 180, 20, endpoint=False)),
    ).cropped(slice(6, 8), slice(None))
    src, out = tmp_path / "scan.nxs", tmp_path / "recon.nxs"
    tj.save(src, scan)
    region_flags = [] if roi is None else ["--region", roi]
    assert (
        main(["reconstruct", str(src), "-o", str(out), "--grid", "6", "6", "2", *region_flags]) == 0
    )
    result = tj.load_reconstruction(out)
    assert (result.grid.vx, result.grid.vy, result.grid.vz) == (2, 2, 5 if roi is None else 1)
    assert grid_volume_origin(result.grid)[2] == (-2.5 if roi is None else 1.5)
    if roi == "cyl":
        assert not np.asarray(result.volume)[:, 0, 0].any()


@pytest.mark.parametrize("auxiliary", ["--preview"])
def test_recon_refuses_to_replace_an_existing_auxiliary_output(tmp_path: Path, auxiliary):
    scan = tmp_path / "scan.nxs"
    write_projection_dataset(scan)
    existing = tmp_path / ("preview.png" if auxiliary == "--preview" else "run.json")
    existing.write_text("keep")
    command = [
        "reconstruct",
        str(scan),
        "-o",
        str(tmp_path / "recon.nxs"),
        auxiliary,
        str(existing),
    ]
    with pytest.raises(SystemExit) as exit_info:
        main(command)
    assert exit_info.value.code == 2 and existing.read_text() == "keep"


def test_raw_export_refuses_to_replace_an_existing_sidecar(tmp_path: Path):
    from tomojax.geometry import Detector, Grid
    from tomojax.io import ProjectionDataset

    dataset = ProjectionDataset(
        projections=np.zeros((2, 4, 6), np.float32),
        angles=np.asarray([0.0, 90.0], np.float32),
        volume=np.ones((4, 5, 6), np.float32),
        detector=Detector(6, 4, 1.0, 1.0),
        grid=Grid(6, 5, 4, 0.5, 0.5, 0.25),
    )
    save_dataset(tmp_path / "recon.nxs", dataset)
    (tmp_path / "volume.raw.json").write_text("keep")
    with pytest.raises(SystemExit) as exit_info:
        main(["export", str(tmp_path / "recon.nxs"), "-o", str(tmp_path / "volume.raw")])
    assert exit_info.value.code == 2 and (tmp_path / "volume.raw.json").read_text() == "keep"


def test_correct_cli_supports_config_slices_and_open_crop(tmp_path: Path, capsys) -> None:
    import tomojax as tj

    raw = tmp_path / "raw.nxs"
    write_raw_nxtomo(raw)
    cfg = tmp_path / "correct.toml"
    cfg.write_text("zingers_size = 3\n", encoding="utf-8")
    out = tmp_path / "scan.nxs"

    with pytest.raises(SystemExit) as info:
        main(["correct", "--config-keys"])
    assert info.value.code == 0
    keys_out = capsys.readouterr().out
    assert "zingers_size" in keys_out and "paganin =" in keys_out

    assert (
        main(
            [
                "correct",
                str(raw),
                "-o",
                str(out),
                "--config",
                str(cfg),
                "--views",
                "::2",
                "--crop",
                "0:2,:1",
                "--zingers",
            ]
        )
        == 0
    )
    loaded = tj.load(out)
    assert loaded.projections.shape == (1, 2, 1)

    for bad_flag in (["--views", "bad"], ["--crop", "bad"], ["--paganin", "100,,10,1"]):
        with pytest.raises(SystemExit) as exc:
            main(["correct", str(raw), "-o", str(tmp_path / "bad.nxs"), *bad_flag])
        assert exc.value.code == 2


def test_correct_cli_no_apply_poses_preserves_nominal_geometry(tmp_path: Path) -> None:
    import tomojax as tj

    src = tmp_path / "posed.nxs"
    out = tmp_path / "nominal.nxs"
    write_raw_nxtomo(src)
    with h5py.File(src, "a") as handle:
        geom = handle.require_group("entry/geometry")
        geom.attrs["align_params_json"] = json.dumps(
            [[1.0, 2.0, 0.0, 0.0, 0.0], [0.5, -1.0, 0.0, 0.0, 0.0]]
        )
    assert main(["correct", str(src), "-o", str(out), "--no-apply-poses"]) == 0
    loaded = tj.load(out)
    assert loaded.poses is None


def test_cli_rejects_duplicate_and_self_overwrite_outputs_even_with_force(
    tmp_path: Path, capsys
) -> None:
    scan = tmp_path / "scan.nxs"
    write_projection_dataset(scan)
    with pytest.raises(SystemExit) as exc:
        main(["reconstruct", str(scan), "-o", str(scan), "--force"])
    assert exc.value.code == 2
    assert "output path must differ from input path" in capsys.readouterr().err

    same = tmp_path / "out.nxs"
    with pytest.raises(SystemExit) as exc:
        main(["reconstruct", str(scan), "-o", str(same), "--preview", str(same), "--force"])
    assert exc.value.code == 2
    assert "duplicate output" in capsys.readouterr().err


def test_cli_config_validation_rejects_bad_types_and_forbidden_keys(tmp_path: Path, capsys) -> None:
    scan = tmp_path / "scan.nxs"
    write_projection_dataset(scan)

    for toml_text, args, fragment in (
        (
            "force = true\n",
            ["reconstruct", str(scan), "-o", str(tmp_path / "a.nxs")],
            "unknown config key",
        ),
        (
            'out = "x.nxs"\n',
            ["reconstruct", str(scan), "-o", str(tmp_path / "b.nxs")],
            "unknown config key",
        ),
        (
            "iterations = 8.9\n",
            ["reconstruct", str(scan), "-o", str(tmp_path / "c.nxs"), "--method", "cgls"],
            "integer",
        ),
        (
            "levels = 2\n",
            ["align", str(scan), "-o", str(tmp_path / "d.nxs")],
            "levels",
        ),
    ):
        cfg = tmp_path / "bad.toml"
        cfg.write_text(toml_text, encoding="utf-8")
        with pytest.raises(SystemExit) as exc:
            main([*args, "--config", str(cfg)])
        assert exc.value.code == 2
        assert fragment in capsys.readouterr().err


def test_reconstruct_help_defaults_config_keys_and_boolean_overrides(
    tmp_path: Path, capsys
) -> None:
    import tomllib

    from tomojax.recon import CGLSConfig, FISTAConfig, MLEMConfig, SIRTConfig, SPDHGConfig

    with pytest.raises(SystemExit) as help_exit:
        main(["reconstruct", "--help"])
    assert help_exit.value.code == 0
    help_text = capsys.readouterr().out
    assert "cgls/sirt up to 50" in help_text
    assert f"mlem {MLEMConfig().iterations}" in help_text
    assert CGLSConfig().iterations is None
    assert SIRTConfig().iterations is None
    assert f"fista up to {FISTAConfig().iterations}" in " ".join(help_text.split())
    assert SPDHGConfig().iterations is None
    assert "spdhg one block per update" in " ".join(help_text.split())

    with pytest.raises(SystemExit) as keys_exit:
        main(["reconstruct", "--method", "fista", "--config-keys"])
    assert keys_exit.value.code == 0
    keys_text = capsys.readouterr().out
    parsed = tomllib.loads(keys_text)
    assert "regularizer" in parsed and "tau" not in parsed

    scan = tmp_path / "scan.nxs"
    write_projection_dataset(scan)
    cfg = tmp_path / "recon.toml"
    cfg.write_text("nonnegative = true\nwarm_start = true\n", encoding="utf-8")
    assert (
        main(
            [
                "reconstruct",
                str(scan),
                "-o",
                str(tmp_path / "r.nxs"),
                "--method",
                "fista",
                "--config",
                str(cfg),
                "--no-nonnegative",
                "--no-warm-start",
            ]
        )
        == 0
    )
    info = mapping(load_dataset(tmp_path / "r.nxs").geometry_metadata["reconstruction_info"])
    assert info["config"]["lower_bound"] is None
    assert not info["warm_start"]

    for bad_auto in (["--iterations", "5"], ["--no-warm-start"]):
        with pytest.raises(SystemExit) as auto_exc:
            main(["reconstruct", str(scan), "-o", str(tmp_path / "a.nxs"), *bad_auto])
        assert auto_exc.value.code == 2
        assert "explicit --method" in capsys.readouterr().err


def test_simulate_cli_grid_derives_view_count_like_python(tmp_path: Path) -> None:
    import tomojax as tj

    out_path = tmp_path / "asym.nxs"
    assert (
        main(["simulate", "-o", str(out_path), "--grid", "6", "5", "4", "--phantom", "sphere"]) == 0
    )
    loaded = tj.load(out_path)
    py_scan, _ = tj.simulate("sphere", grid=tj.Grid(6, 5, 4, 1, 1, 1))
    assert len(loaded.angles) == len(py_scan.angles) == 12
    assert loaded.grid.shape == (4, 5, 6)


def test_opposite_views_cli_dry_run_and_saved_settings(tmp_path: Path, capsys) -> None:
    import tomojax as tj

    scan = tmp_path / "scan.nxs"
    grid = tj.Grid(8, 8, 4, 1.0, 1.0, 1.0)
    detector = tj.Detector(10, 4, 1.0, 1.0)
    angles = np.array([0.0, 90.0, 180.0, 270.0], np.float32)
    geom = tj.ParallelGeometry(grid, detector, angles)
    x = np.linspace(-1.0, 1.0, 10, dtype=np.float32)
    proj = np.zeros((4, 4, 10), np.float32)
    proj[0] = np.exp(-((x - 0.2) ** 2) / 0.15)
    proj[1] = np.exp(-((x + 0.1) ** 2) / 0.2)
    proj[2] = np.exp(-((-x - 0.2) ** 2) / 0.15)
    proj[3] = np.exp(-((-x + 0.1) ** 2) / 0.2)
    tj.save(scan, tj.Scan(proj, geom))

    def document(*options):
        assert main(["align", str(scan), "--dry-run", "--progress", "json", *options]) == 0
        result = json.loads(capsys.readouterr().out.splitlines()[-1])
        assert result["event"] == "result" and result["outputs"] == []
        return result["info"]["summary"]

    plan = document()
    assert plan["output_path"] is None and plan["method"] == "joint"
    assert plan["fit"] == ["translations"]
    center = document("--method", "opposite-views")
    assert center["type"] == "opposite_views_plan" and center["fit"] == ["center"]
    assert plan["bounded_working_grid"] is True
    assert plan["type"] == "joint_plan" and plan["config"]["levels"]
    assert document("--region", "auto")["bounded_working_grid"] is False
    assert main(["align", str(scan), "--dry-run"]) == 0  # people get text
    assert capsys.readouterr().out.startswith("method")

    for extra in (
        ["--fit", "translations"],
        ["--fit", "center", "--grid", "4", "4", "2"],
        ["--fit", "center", "--iterations", "2"],
        ["--fit", "center", "--region", "auto"],
    ):
        with pytest.raises(SystemExit) as exc:
            main(["align", str(scan), "--dry-run", "--method", "opposite-views", *extra])
        assert exc.value.code == 2

    out = tmp_path / "aligned.nxs"
    assert (
        main(
            [
                "align",
                str(scan),
                "-o",
                str(out),
                "--method",
                "opposite-views",
            ]
        )
        == 0
    )
    assert "Shared corrections  center" in capsys.readouterr().out
    with h5py.File(out) as file:
        resolved = json.loads(file["entry/record"][()])["provenance"]["resolved_config"]
    assert resolved["method"] == "opposite-views" and resolved["fit"] == ["center"]
    assert "explicit_cli_keys" in resolved and "effective_options" in resolved


def test_align_cli_prints_fitted_motion_and_stop_reason(tmp_path, capsys):
    import tomojax as tj

    path, out = tmp_path / "motion.nxs", tmp_path / "aligned.nxs"
    sim = tj.simulate("shepp", size=12, n_views=20, translation_sigma=0.3)
    tj.save(path, sim)
    config = tmp_path / "alignment.toml"
    config.write_text('detector_columns = "fixed"\nexclude_views = [[2, 4]]\n')
    assert (
        main(
            [
                "align",
                "--config",
                str(config),
                str(path),
                "-o",
                str(out),
                "--fit",
                "translations",
                "rotations",
                "--iterations",
                "1",
                "--progress",
                "none",
            ]
        )
        == 0
    )
    summary, warning = capsys.readouterr()
    assert "weakly determined" in warning
    assert "relying on them. Review" in warning
    assert "https://tomojax.dev/align-a-scan/#check-the-result" in warning
    info = tj.load_alignment(out).info
    # Nothing crossed the field of view, so the summary says nothing about it.
    assert (
        mapping(info["disturbed_views"])["ranges"] == []
        and mapping(info["disturbed_views"])["message"] is None
    )
    assert "crossing" not in summary and "crosses" not in summary
    assert mapping(info["disturbed_views"])["score"][2:4] == [None, None]
    assert mapping(info["config"])["detector_columns"] == "fixed"
    report = info["report"]
    dx = mapping(report)["poses"]["x"]
    assert "Per-view shifts (RMS/max, native px)" in summary
    assert f"x {dx['rms']:.3g}/{dx['max']:.3g}" in summary
    assert "Per-view rotations (RMS/max, deg)" in summary
    assert "Stopped  level 1" in summary and "step limit reached (1 step)" in summary


def test_export_cli_validates_flags_cleans_stale_tiffs_and_fails_without_volume(
    tmp_path: Path, capsys
) -> None:
    from tomojax.geometry import Detector, Grid
    from tomojax.io import ProjectionDataset

    no_vol = tmp_path / "scan.nxs"
    write_projection_dataset(no_vol)
    assert main(["export", str(no_vol), "-o", str(tmp_path / "out.raw"), "--member", "volume"]) == 1
    assert "no reconstructed volume" in capsys.readouterr().err

    recon = tmp_path / "recon.nxs"
    dataset = ProjectionDataset(
        projections=np.zeros((2, 4, 6), np.float32),
        angles=np.asarray([0.0, 90.0], np.float32),
        volume=np.ones((2, 4, 6), np.float32),
        detector=Detector(6, 4, 1.0, 1.0),
        grid=Grid(6, 4, 2, 0.5, 0.5, 0.25),
    )
    save_dataset(recon, dataset)

    for bad_args in (
        ["--dtype", "float32", "--range", "0", "1", "-o", str(tmp_path / "a.raw")],
        ["--dtype", "uint8", "--range", "1", "1", "-o", str(tmp_path / "b.raw")],
        ["--prefix", "img", "-o", str(tmp_path / "c.raw")],
    ):
        with pytest.raises(SystemExit) as exc:
            main(["export", str(recon), *bad_args])
        assert exc.value.code == 2

    tiffs = tmp_path / "slices"
    assert main(["export", str(recon), "-o", str(tiffs)]) == 0
    (tiffs / "slice_00099.tif").write_bytes(b"stale")
    assert main(["export", str(recon), "-o", str(tiffs), "--force"]) == 0
    assert not (tiffs / "slice_00099.tif").exists()
    assert sorted(p.name for p in tiffs.iterdir()) == [
        "slices.json",
        "slices_00000.tif",
        "slices_00001.tif",
    ]
    sidecar = json.loads((tiffs / "slices.json").read_text(encoding="utf-8"))
    assert dataset.grid is not None
    assert sidecar["geometry"]["grid"] == dataset.grid.to_dict()


def test_inspect_json_prints_even_if_preview_fails(tmp_path: Path, capsys) -> None:
    path = tmp_path / "scan.nxs"
    write_projection_dataset(path)
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file", encoding="utf-8")

    assert main(["inspect", str(path), "--json", "--preview-dir", str(blocker)]) == 1
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["valid"] is True
    assert payload["preview_error"]
    assert "preview failed" in captured.err


@pytest.mark.parametrize(
    "method", ["auto", "fbp", "fourier", "cgls", "sirt", "fista", "spdhg", "mlem"]
)
def test_method_templates_replay_the_same_plan_in_either_argument_order(tmp_path, capsys, method):
    import tomllib

    scan, config = tmp_path / "scan.nxs", tmp_path / "method.toml"
    write_projection_dataset(scan)
    for args in (["--method", method, "--config-keys"], ["--config-keys", "--method", method]):
        with pytest.raises(SystemExit) as exc:
            main(["reconstruct", *args])
        assert exc.value.code == 0
        text = capsys.readouterr().out
        assert tomllib.loads(text)["method"] == method
        if config.exists():
            assert text == config.read_text()
        config.write_text(text)
    if method == "fista":
        assert "filter =" not in text and "seed =" not in text
    plans = []
    for options in (["--method", method], ["--config", str(config)]):
        assert main(["reconstruct", str(scan), *options, "--dry-run", "--progress", "json"]) == 0
        plans.append(json.loads(capsys.readouterr().out.splitlines()[-1])["info"]["summary"])
    for key in ("method", "solver", "iterations", "grid", "reasons"):
        assert plans[0][key] == plans[1][key]


def test_center_template_never_switches_the_solver(tmp_path, capsys):
    import tomojax as tj

    path, config = tmp_path / "scan.nxs", tmp_path / "fit.toml"
    tj.save(path, tj.simulate("shepp", size=12, n_views=48).scan)
    args = ["align", str(path), "--dry-run", "--progress", "json"]
    for method in (None, "direct", "opposite-views", "joint"):
        with pytest.raises(SystemExit) as exc:
            main(["align", "--config-keys", *(["--method", method] if method else [])])
        assert exc.value.code == 0
        config.write_text(capsys.readouterr().out + '\nfit = "center"\n')
        assert main([*args, "--config", str(config)]) == 0
        doc = json.loads(capsys.readouterr().out.splitlines()[-1])["info"]["summary"]
        assert doc["method"] == (method or "direct") and doc["fit"] == ["center"]
    for options in (["--iterations", "8"], ["--region", "cube"], ["--grid", "4", "4", "4"]):
        with pytest.raises(SystemExit) as exc:
            main([*args, "--fit", "center", *options])
        assert exc.value.code == 2 and "--method joint" in capsys.readouterr().err


def test_correction_toml_matches_flags(tmp_path, capsys):
    import tomojax as tj

    raw = tmp_path / "raw.nxs"
    write_raw_nxtomo(raw)
    config = tmp_path / "correct.toml"
    config.write_text("zingers = true\nreject_views = false\npaganin = [100, 0.1, 25, 6.5e-7]\n")
    args = ["correct", str(raw), "-o"]
    a, b = tmp_path / "a.nxs", tmp_path / "b.nxs"
    assert main([*args, str(a), "--config", str(config)]) == 0
    assert main([*args, str(b), "--zingers", "--paganin", "100", "0.1", "25", "6.5e-7"]) == 0
    first, second = tj.load(a), tj.load(b)
    assert first.corrections == second.corrections
    np.testing.assert_array_equal(first.projections, second.projections)


@pytest.mark.parametrize("value", ["true", "123"])
def test_config_does_not_turn_scalars_into_paths(tmp_path, capsys, value):
    from tomojax.cli.config import parse_args_with_config
    from tomojax.cli.reconstruct import build_parser

    parser = build_parser()
    parser.add_argument("--directory", type=Path)
    path = tmp_path / "settings.toml"
    path.write_text(f"directory = {value}\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        parse_args_with_config(parser, ["--config", str(path)])
    assert exc.value.code == 2
    assert "expected a string" in capsys.readouterr().err


def test_config_accepts_integer_slice_index(tmp_path):
    from tomojax.cli.config import parse_args_with_config
    from tomojax.cli.reconstruct import build_parser

    path = tmp_path / "settings.toml"
    path.write_text("slices = 5\n", encoding="utf-8")
    args, _ = parse_args_with_config(build_parser(), ["scan.nxs", "--config", str(path)])
    assert args.slices == "5"
