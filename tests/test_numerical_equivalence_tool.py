"""tools/check_numerical_equivalence.py: the pose gauge and the pass/fail verdicts."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType
import zipfile

import numpy as np
import pytest

import tomojax as tj

ROOT = Path(__file__).resolve().parents[1]


def _tool() -> ModuleType:
    name = "check_numerical_equivalence"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses resolve their annotations through it
        spec.loader.exec_module(module)
    return sys.modules[name]


tool = _tool()


def _case(method="cgls"):
    return tool.Case("parallel", method, 8, 6, None if method in ("fbp", "align") else 5)


def _measured(case, output, *, error=0.1, scale=1.0):
    metrics = {case.error_metric: error, "residual": 0.1, "cold_seconds": 2.0, "warm_seconds": 1.0}
    return tool.Measured(case, metrics, np.asarray(output, np.float32), scale)


def _baseline(case, output, *, error=0.1):
    return tool.BaselineCase(case, {case.error_metric: error}, np.asarray(output, np.float32))


def _verdicts(current, baseline, tolerance=0.01):
    return {c.name: c.passed for c in tool.compare(current, baseline, tolerance=tolerance)}


def _volume():
    """An asymmetric 20 x 12 x 9 volume like a phantom: dark background, bright features.

    Its contrast is 1 and its root-mean-square about 0.27, so a difference
    spread over every voxel and one confined to a single voxel trip different
    limits.
    """
    z, y, x = np.mgrid[:20, :12, :9]
    volume = 0.6 * (((z - 8) / 6) ** 2 + ((y - 5) / 4) ** 2 + ((x - 3) / 3) ** 2 < 1)
    volume[14:17, 2:5, 5:8] = 1.0
    return volume.astype(np.float32)


@pytest.mark.surface
def test_a_reordered_float32_sum_matches():
    # The same volume summed from 400 float32 parts front to back and back to front: the
    # rounding differs in most bright voxels, and that is all that differs.
    rng = np.random.default_rng(3)
    parts = (_volume() / 400 * rng.uniform(0.5, 1.5, (400, 1, 1, 1))).astype(np.float32)
    forward, backward = np.zeros_like(parts[0]), np.zeros_like(parts[0])
    for part in parts:
        forward += part
    for part in parts[::-1]:
        backward += part
    assert np.count_nonzero(forward != backward) > np.count_nonzero(forward) // 2
    case = _case()
    assert _verdicts(_measured(case, backward), _baseline(case, forward)) == {
        "error": True,
        "difference": True,
    }


@pytest.mark.surface
def test_a_constant_offset_fails_though_no_voxel_moved_past_its_own_limit():
    # A 5e-4 offset everywhere, as a filter's lost DC term gives: a quarter of the per-voxel
    # limit, but twice the RMS limit relative to this mostly dark volume. A 1e-4 offset is
    # inside both.
    case, volume = _case(), _volume()
    assert _verdicts(_measured(case, volume + 1e-4), _baseline(case, volume))["difference"]
    assert not _verdicts(_measured(case, volume + 5e-4), _baseline(case, volume))["difference"]


@pytest.mark.surface
@pytest.mark.parametrize("sign", [1, -1])
def test_one_voxel_moved_past_the_limit_fails_though_the_rms_barely_moved(sign):
    # One voxel 3e-3 of the contrast out, as a hot pixel or edge artefact gives: the RMS
    # moves by 2.6e-4 of the volume's, well inside its limit. The contrast is 2, so a check
    # that forgot to divide by it would also fail the voxel 1.5e-3 of the contrast out.
    case, volume = _case(), 2 * _volume()
    inside, outside = volume.copy(), volume.copy()
    inside[3, 7, 1] += sign * 3e-3
    outside[3, 7, 1] += sign * 6e-3
    baseline = _baseline(case, volume)
    assert _verdicts(_measured(case, inside, scale=2.0), baseline)["difference"] is True
    assert _verdicts(_measured(case, outside, scale=2.0), baseline)["difference"] is False


@pytest.mark.surface
def test_a_nan_or_a_changed_shape_fails_the_difference_check():
    case, volume = _case(), _volume()
    broken = volume.copy()
    broken[0, 0, 0] = np.nan
    assert _verdicts(_measured(case, broken), _baseline(case, volume))["difference"] is False
    turned = volume.transpose(2, 1, 0)
    assert _verdicts(_measured(case, turned), _baseline(case, volume))["difference"] is False
    align, poses = _case("align"), np.zeros((6, 3))
    lost = poses.copy()
    lost[2, 0] = np.nan
    assert _verdicts(_measured(align, lost), _baseline(align, poses))["difference"] is False


@pytest.mark.surface
@pytest.mark.parametrize("sign", [1, -1])
def test_a_translation_moved_past_a_hundredth_of_a_voxel_fails(sign):
    # Voxels of 0.5: 0.004 is 0.008 voxel and passes, 0.006 is 0.012 voxel and fails (a
    # check in length units would pass it).
    case = _case("align")
    poses = np.random.default_rng(4).normal(size=(30, 3))
    near, far = poses.copy(), poses.copy()
    near[17, 1] += sign * 0.004
    far[17, 1] += sign * 0.006
    baseline = _baseline(case, poses)
    assert _verdicts(_measured(case, near, scale=0.5), baseline)["difference"] is True
    assert _verdicts(_measured(case, far, scale=0.5), baseline)["difference"] is False


@pytest.mark.surface
@pytest.mark.parametrize(
    ("method", "scale", "limit"),
    [
        # NRMSE 0.1: 1% of it, plus 1e-3, the most an output within the RMS limit can add.
        ("cgls", 1.0, 0.102),
        # Pose error 0.1 with voxels of 0.5: 1% of it, plus 0.01 voxel = 0.005.
        ("align", 0.5, 0.106),
    ],
)
def test_an_error_beyond_the_tolerance_fails_and_one_within_passes(method, scale, limit):
    case, output = _case(method), np.ones((4, 3))
    baseline = _baseline(case, output, error=0.1)

    def verdicts(error):
        return _verdicts(_measured(case, output, error=error, scale=scale), baseline)

    assert verdicts(limit - 1e-4) == {"error": True, "difference": True}
    assert verdicts(limit + 1e-4)["error"] is False
    assert verdicts(float("nan"))["error"] is False


@pytest.mark.surface
def test_float_noise_in_an_accurate_alignment_passes_the_error_check():
    # Measured: one float32 step of noise in the projections moved a quick parallel alignment's
    # pose error from 0.00815 to 0.00798 voxel, 2%; the other way would be as likely.
    case, poses = _case("align"), np.zeros((6, 3))
    baseline = _baseline(case, poses, error=0.00815)
    assert _verdicts(_measured(case, poses, error=0.00832), baseline)["error"] is True
    assert _verdicts(_measured(case, poses, error=0.02), baseline)["error"] is False


@pytest.mark.surface
def test_pose_error_removes_exactly_an_object_shift_in_parallel_beam():
    # Parallel beam: an object shift (x, y, z) moves view theta by a cos + b sin on u and by a
    # constant on v. Those three patterns are the gauge; what is left is the error.
    angles = np.linspace(0, 180, 23, endpoint=False) + 7.0
    geometry = tj.ParallelGeometry(tj.Grid(8, 8, 8, 1, 1, 1), tj.Detector(8, 8, 1, 1), angles)
    t = np.deg2rad(angles)
    rng = np.random.default_rng(5)
    true = np.zeros((len(t), 6))
    true[:, 3:5] = rng.normal(size=(len(t), 2))
    gauge_u = 0.7 * np.cos(t) - 0.4 * np.sin(t)
    estimated = true.copy()
    estimated[:, 3] += gauge_u
    estimated[:, 4] += 0.3
    assert tool.pose_error(estimated, true, geometry) < 1e-9
    noise = rng.normal(scale=0.1, size=(len(t), 2))
    estimated[:, 3:5] += noise
    u_basis = np.stack([np.cos(t), np.sin(t)], 1)
    u = noise[:, 0] - u_basis @ np.linalg.lstsq(u_basis, noise[:, 0], rcond=None)[0]
    v = noise[:, 1] - noise[:, 1].mean()
    expected = np.sqrt(np.mean(u**2 + v**2))
    np.testing.assert_allclose(tool.pose_error(estimated, true, geometry), expected, rtol=1e-9)


@pytest.mark.surface
@pytest.mark.parametrize("kind", ["cone", "lamino"])  # parallel: the test above
def test_a_shift_along_a_tilted_rotation_axis_is_gauge_but_one_moved_view_is_not(kind):
    grid, detector = tj.Grid(8, 8, 8, 1, 1, 1), tj.Detector(8, 8, 1, 1)
    angles = np.linspace(0, 360, 12, endpoint=False) + 7.0
    geometry = (
        tj.ConeGeometry(grid, detector, angles, tj.ConeBeam(40, 60), tilt=10.0)
        if kind == "cone"
        else tj.LaminographyGeometry(grid, detector, angles, tilt=30.0)
    )
    axis = np.asarray(geometry.rotation_axis())  # world (x, y, z): every view leaves it in place
    true = np.zeros((12, 6))
    estimated = true.copy()
    estimated[:, 3:5] = 0.8 * axis[[0, 2]]
    assert tool.pose_error(estimated, true, geometry) < 1e-6
    estimated[4, 3] += 1.0
    assert tool.pose_error(estimated, true, geometry) > 0.2


@pytest.mark.surface
def test_a_saved_baseline_reads_back_unchanged(tmp_path):
    case = _case()
    output = np.linspace(-1, 1, 6, dtype=np.float32).reshape(2, 3)
    measured = _measured(case, output, error=0.25)
    path = tmp_path / "baseline.npz"
    tool.save_baseline(path, "gpu", [measured])
    loaded = tool.load_baseline(path)
    assert loaded.device == "gpu"
    restored = loaded.cases[case.name]
    assert restored.case == case and restored.metrics == measured.metrics
    np.testing.assert_array_equal(restored.output, output)
    with pytest.raises(FileExistsError):
        tool.save_baseline(path, "gpu", [measured])


@pytest.mark.surface
@pytest.mark.parametrize(
    "arguments",
    [
        ["--quick", "--compare-baseline", "{baseline}"],
        ["--json-out", "{baseline}"],
        ["--compare-baseline", "{junk}"],
    ],
)
def test_usage_errors_exit_2_before_any_work(tmp_path, arguments):
    baseline = tmp_path / "baseline.npz"
    zipfile.ZipFile(baseline, "w").close()
    junk = tmp_path / "junk.npz"
    junk.write_text("not a zip")
    argv = [a.format(baseline=baseline, junk=junk) for a in arguments]
    with pytest.raises(SystemExit) as stop:
        tool.main(argv)
    assert stop.value.code == 2


def _rewrite(source, target, *, meta=None, array=None):
    """Copy a baseline, passing meta.json through ``meta`` and output_0.npy through ``array``."""
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(target, "x") as new:
        for name in old.namelist():
            if name == "meta.json" and meta is not None:
                new.writestr(name, json.dumps(meta(json.loads(old.read(name)))))
            elif name == "output_0.npy" and array is not None:
                with old.open(name) as stream:
                    out = array(np.lib.format.read_array(stream))
                with new.open(name, "w") as stream:
                    np.lib.format.write_array(stream, out)
            else:
                new.writestr(name, old.read(name))


@pytest.mark.numerical
def test_a_cpu_baseline_compares_equal_and_injected_regressions_exit_1(tmp_path):
    def run(*arguments):
        # Its own process: --device is settled before JAX starts, and pytest's JAX has started.
        command = [sys.executable, str(ROOT / "tools/check_numerical_equivalence.py")]
        command += ["--device", "cpu", "--geometries", "parallel", "--methods", "fbp", "cgls"]
        environment = {k: v for k, v in os.environ.items() if k != "JAX_PLATFORMS"}
        return subprocess.run(
            [*command, *map(str, arguments)],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )

    baseline = tmp_path / "baseline.npz"
    saved = run("--quick", "--save-baseline", baseline)
    assert saved.returncode == 0, saved.stderr
    record = tmp_path / "record.json"
    compared = run("--compare-baseline", baseline, "--json-out", record)
    assert compared.returncode == 0, compared.stdout
    saved = json.loads(record.read_text())
    assert saved["passed"] is True
    assert [c["case"]["method"] for c in saved["cases"]] == ["fbp", "cgls"]
    assert all(check["passed"] for c in saved["cases"] for check in c["checks"])

    def rounded_differently(volume):
        # Most voxels one or two float32 steps away, as a reordered sum leaves them.
        steps = np.random.default_rng(6).integers(-2, 3, volume.shape)
        return (volume * (1 + steps * np.finfo(np.float32).eps)).astype(np.float32)

    noisy = tmp_path / "noisy.npz"
    _rewrite(baseline, noisy, array=rounded_differently)
    assert run("--compare-baseline", noisy).returncode == 0

    def one_voxel_off(volume):
        volume = volume.copy()
        volume.flat[volume.size // 2] += 0.01  # 1% of the Shepp-Logan phantom's contrast
        return volume

    nudged = tmp_path / "nudged.npz"
    _rewrite(baseline, nudged, array=one_voxel_off)
    failed = run("--compare-baseline", nudged)
    assert failed.returncode == 1 and "parallel/fbp difference:" in failed.stdout

    def more_accurate(meta):
        meta["cases"][1]["metrics"]["nrmse"] *= 0.95
        return meta

    stricter = tmp_path / "stricter.npz"
    _rewrite(baseline, stricter, meta=more_accurate)
    failed = run("--compare-baseline", stricter)
    assert failed.returncode == 1
    assert "parallel/cgls error:" in failed.stdout and "difference:" not in failed.stdout
