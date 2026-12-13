"""Fourier inversion through the same context-carrying Python and CLI workflow."""

from dataclasses import asdict, replace
import subprocess
import sys

import jax
import numpy as np
import pytest

import tomojax as tj
from tomojax.recon import FourierConfig, fourier


def _scan():
    grid = tj.Grid(24, 24, 2, 1.0, 1.0, 1.0)
    detector = tj.Detector(40, 2, 1.0, 1.0, (-0.75, 0.0))
    angles = np.linspace(0, 180, 120, endpoint=False)
    theta = np.deg2rad(angles)
    u = np.arange(detector.nu) - (detector.nu - 1) / 2 + detector.center[0]
    position = 1.2 * np.cos(theta) + 0.8 * np.sin(theta)
    rows = np.sqrt(2 * np.pi) * 3 * np.exp(-0.5 * ((u[None, :] - position[:, None]) / 3) ** 2)
    data = np.broadcast_to(rows[:, None, :], (120, 2, 40)).astype(np.float32).copy()
    return tj.Scan(data, tj.ParallelGeometry(grid, detector, angles), name="gaussian")


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_fourier_workflow_preserves_geometry_and_recovers_independent_gaussian(backend):
    if backend == "cupy" and jax.default_backend() != "gpu":
        pytest.skip("requires CUDA")
    scan = _scan()
    grid = replace(scan.grid, nx=20, ny=22, vol_center=(0.4, -0.3, 0.0))
    cfg = FourierConfig(backend=backend, slices_per_batch=1)
    actual = tj.reconstruct(scan, "fourier", grid=grid, config=cfg)
    assert isinstance(actual.volume, np.ndarray)
    assert actual.method == "fourier" and actual.grid == grid
    assert actual.scan is not None
    assert actual.scan.name == scan.name and actual.scan.detector == scan.detector
    if backend == "numpy":
        devices = ("cpu:0",)
    else:
        devices = tuple(f"gpu:{card.id}" for card in jax.local_devices()[: grid.nz])
    info = dict(actual.info)
    truncation = info.pop("truncation")
    assert info == {
        "config": asdict(cfg),
        "solver": "fourier",
        "host_slabs": True,
        "backend": backend,
        "placement": {"devices": devices, "strategy": "slabbed", "retries": {}},
    }
    # The Gaussian's tails reach the detector's edges at under a thousandth of its peak.
    assert isinstance(truncation, dict)
    assert abs(truncation["edge_ratio"]) < 1e-2 and truncation["outside_fraction"] < 1e-2
    expected = fourier(scan.geometry, grid, scan.detector, scan.projections, config=cfg)
    np.testing.assert_array_equal(actual.volume, expected)
    x = (np.arange(grid.nx) - (grid.nx - 1) / 2) + 0.4
    y = (np.arange(grid.ny) - (grid.ny - 1) / 2) - 0.3
    truth = np.exp(-0.5 * ((x[None, :] - 1.2) ** 2 + (y[:, None] + 0.8) ** 2) / 9)
    assert np.linalg.norm(actual.volume[0] - truth) / np.linalg.norm(truth) < 0.02


def test_a_device_stack_is_checked_and_inverted_where_it_is():
    # A device stack went to the host whole: twice for the finite check, then per slab.
    scan = _scan()
    expected = tj.reconstruct(scan, "fourier").volume
    device = tj.Scan(jax.device_put(scan.projections), scan.geometry)
    np.testing.assert_allclose(tj.reconstruct(device, "fourier").volume, expected, atol=1e-5)
    data = np.array(scan.projections)
    data[7, 1, 20] = np.nan
    with pytest.raises(ValueError, match="sampled projection rows must be finite"):
        tj.reconstruct(tj.Scan(jax.device_put(data), scan.geometry), "fourier")


@pytest.mark.parametrize("filter", ["ramp", "hann", "shepp-logan"])
def test_fourier_detector_response_matches_fbp_on_offset_gaussian(filter):
    scan = _scan()
    expected = np.asarray(tj.reconstruct(scan, "fbp", filter=filter).volume)
    native = tj.reconstruct(scan, "fourier").volume
    actual = tj.reconstruct(scan, "fourier", filter=filter).volume
    assert np.linalg.norm(actual - expected) < 0.25 * np.linalg.norm(native - expected)


@pytest.mark.parametrize("nu", [30, 31])
def test_fine_fourier_grid_includes_multiple_shifted_detector_replicas(nu):
    angles = np.linspace(0, 180, 360, endpoint=False)
    grid = tj.Grid(41, 45, 1, 0.2, 0.24, 1, vol_center=(0.12, -0.21, 0))
    detector = tj.Detector(nu, 1, 1, 1, center=(0.35, 0))
    data = np.zeros((len(angles), 1, nu), np.float32)
    data[:, 0, nu // 2] = 1
    poses = np.zeros((len(angles), 6), np.float32)
    poses[:, 3] = 0.5 * np.sin(2 * np.deg2rad(angles))
    scan = tj.Scan(data, tj.ParallelGeometry(grid, detector, angles)).with_poses(poses)
    expected = np.asarray(tj.reconstruct(scan, "fbp").volume)
    actual = tj.reconstruct(scan, "fourier", filter="ramp").volume
    assert np.linalg.norm(actual - expected) < 0.05 * np.linalg.norm(expected)


@pytest.mark.parametrize("options", [{"iterations": 1}, {"warm_start": True}])
def test_fourier_refuses_inapplicable_workflow_options(options):
    with pytest.raises(ValueError, match="method 'fourier' does not take"):
        tj.reconstruct(_scan(), "fourier", **options)


def test_fourier_accepts_warm_start_false_as_a_no_op():
    scan = _scan()
    expected = tj.reconstruct(scan, "fourier")
    actual = tj.reconstruct(scan, "fourier", warm_start=False)
    np.testing.assert_array_equal(actual.volume, expected.volume)


def test_cli_fourier_uses_config_and_round_trips_context(tmp_path):
    from tomojax.cli.main import main

    scan = _scan()
    source, output = tmp_path / "scan.nxs", tmp_path / "recon.nxs"
    tj.save(source, scan)
    settings = tmp_path / "fourier.toml"
    settings.write_text('backend = "numpy"\nslices_per_batch = 1\n')
    assert (
        main(
            [
                "reconstruct",
                str(source),
                "-o",
                str(output),
                "--method",
                "fourier",
                "--filter",
                "hann",
                "--config",
                str(settings),
            ]
        )
        == 0
    )
    actual = tj.load_reconstruction(output)
    expected = tj.reconstruct(
        scan, "fourier", config=FourierConfig(filter="hann", backend="numpy", slices_per_batch=1)
    )
    np.testing.assert_allclose(actual.volume, expected.volume, atol=1e-6)
    assert actual.method == "fourier" and actual.grid == scan.grid
    assert actual.info["config"] == expected.info["config"]


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_default_fourier_matches_the_selected_device(backend):
    device = jax.devices("cpu" if backend == "numpy" else "gpu")[0]
    with jax.default_device(device):
        actual = tj.reconstruct(_scan(), "fourier")
        expected = tj.reconstruct(_scan(), "fourier", config=FourierConfig(backend=backend))
    np.testing.assert_array_equal(actual.volume, expected.volume)
    assert actual.info["backend"] == backend


def test_auto_fourier_handles_missing_cupy_without_hiding_errors(monkeypatch):
    import sys
    from types import SimpleNamespace

    scan = _scan()
    expected = tj.reconstruct(scan, "fourier", config=FourierConfig(backend="numpy"))
    device = SimpleNamespace(platform="gpu", local_hardware_id=0)
    monkeypatch.setattr(jax, "local_devices", lambda **_: [device])
    monkeypatch.setattr(
        "jax.extend.backend.get_backend", lambda _: SimpleNamespace(platform_version="CUDA")
    )
    monkeypatch.setitem(sys.modules, "cupy", None)
    np.testing.assert_array_equal(tj.reconstruct(scan, "fourier").volume, expected.volume)
    with pytest.raises(tj.InvalidParameter, match="requires") as error:
        tj.reconstruct(scan, "fourier", config=FourierConfig(backend="cupy"))
    assert error.value.path == "config.backend"
    runtime = SimpleNamespace(getDevice=lambda: 1)
    cuda = SimpleNamespace(is_available=lambda: True, runtime=runtime)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=cuda))
    np.testing.assert_array_equal(tj.reconstruct(scan, "fourier").volume, expected.volume)

    def broken_device():
        raise RuntimeError("device discovery failed")

    monkeypatch.setitem(
        sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(is_available=broken_device))
    )
    with pytest.raises(RuntimeError, match="device discovery failed"):
        tj.reconstruct(scan, "fourier")


def test_explicit_host_workflow_does_not_import_jax():
    code = """
import sys, numpy as np
import tomojax as tj
from tomojax.recon import FourierConfig
g, d = tj.Grid(4, 4, 3, 1, 1, 1), tj.Detector(4, 3, 1, 1)
scan = tj.Scan(np.zeros((2, 3, 4), np.float32), tj.ParallelGeometry(g, d, [0., 90.]))
result = tj.reconstruct(scan, 'fourier', config=FourierConfig(backend='numpy'))
assert 'jax' not in sys.modules and np.all(result.volume == 0)
assert result.scan is scan and result.info['backend'] == 'numpy'
part = tj.reconstruct(scan, 'fourier', config=FourierConfig(backend='numpy'), slices=slice(None, None, 2))
assert 'jax' not in sys.modules and np.array_equal(part.volume, result.volume[::2])
"""
    subprocess.run([sys.executable, "-c", code], check=True)
