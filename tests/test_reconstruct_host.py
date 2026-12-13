"""Public reconstruction keeps oversized volumes on the host and fills caller storage."""

from collections import namedtuple
from dataclasses import replace
import importlib
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests._checks import mapping
import tomojax as tj
import tomojax.backends
from tomojax.backends.host_stream import host_buffer, read_block, should_stream, write_block
from tomojax.recon import MLEMConfig, SIRTConfig


def test_measurement_placement_reserves_solver_workspace(monkeypatch):
    data = np.ones((4, 4, 4), np.float32)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(tomojax.backends, "device_free_memory_bytes", lambda: 1024)
    assert not should_stream(data)
    assert should_stream(data, reserve_bytes=512)
    assert should_stream(data, reserve_bytes=2048)
    assert not should_stream(jax.device_put(data), reserve_bytes=2048)
    # Weights and a data dual beside the measurements triple their footprint.
    assert should_stream(data, copies=2)


def test_host_block_read_stays_a_snapshot_after_a_later_write():
    def step(key, shape=(1, 2, 3)):  # the first read is consumed only after the write
        start = jnp.int32(0)
        old = read_block(key, start, shape)
        return old + write_block(key, start, jnp.ones(shape)), read_block(key, start, shape)

    with host_buffer((1, 2, 3)) as key:
        old, new = jax.jit(step)(key)
        assert not old.any() and new.all()  # read while the buffer is registered


@pytest.mark.parametrize("order", ["C", "F"])
def test_host_validation_preserves_mask_coordinates_across_layouts(order):
    check = importlib.import_module("tomojax.recon._host_arrays").validate_host_views
    data = np.array([[0, np.nan], [0, 0]], np.float32, order=order)
    check(data, weights=np.array([[1, 0], [1, 1]], np.float32))
    data[0, 1] = 1
    check(data)
    data[1, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        check(data)


def _scan(kind, nz=19):
    grid = tj.Grid(9, 7, nz, 0.8, 1.2, 0.7, vol_center=(1.2, -0.4, 0.31))
    detector = tj.Detector(11, 20, 0.9, 1.0, (0.23, -0.19))
    angles = np.linspace(0, 180, 13, endpoint=False)
    geometry = tj.ParallelGeometry(grid, detector, angles)
    if kind == "lamino":
        geometry = tj.LaminographyGeometry(grid, detector, angles * 2, tilt=25)
    elif kind == "rolled":
        geometry = replace(geometry, detector_roll=23.0)
    elif kind == "cone":
        geometry = tj.ConeGeometry(grid, detector, angles * 2, tj.ConeBeam(30, 45))
    data = np.random.default_rng(132).normal(size=(13, 20, 11)).astype(np.float32)
    return tj.Scan(data, geometry)


@pytest.mark.parametrize("kind", ["parallel", "lamino", "rolled"])
@pytest.mark.parametrize("device_input", [False, True])
def test_volume_larger_than_the_device_is_reconstructed_in_host_slabs(
    monkeypatch, kind, device_input
):
    scan = _scan(kind)
    if device_input:
        scan = replace(scan, projections=jax.device_put(scan.projections))
    devices = jax.local_devices()[:1]
    reference = tj.reconstruct(scan, "fbp", filter="hann", devices=devices)
    assert mapping(reference.info["placement"])["strategy"] == "resident"
    # The dispatch and the host module's own slab budget both see a tiny device.
    host = importlib.import_module("tomojax.recon.fbp_host")
    monkeypatch.setattr(tomojax.backends, "device_free_memory_bytes", lambda *, device=None: 4096)
    monkeypatch.setattr(host, "device_free_memory_bytes", lambda **kwargs: 4096)
    actual = tj.reconstruct(scan, "fbp", filter="hann", devices=devices)
    assert isinstance(actual.volume, np.ndarray) and actual.info["host_slabs"]
    np.testing.assert_allclose(actual.volume, reference.volume, atol=3e-6, rtol=5e-5)


def test_the_default_reconstructs_a_posed_laminography_scan_whose_volume_is_on_the_host(
    monkeypatch,
):
    # K11 54013 (704 x 704 x 234, 1441 views) on an 8 GB card: the automatic laminography
    # route asked for an ordered-subset start with resident projections, which put the volume
    # on the host path, and that path refused the start, so tj.reconstruct(scan) raised. The
    # default is FBP, as for every geometry, and it reconstructs there in host slabs.
    n, views = 16, 48
    grid = tj.Grid(n, n, n, 1, 1, 1)
    angles = np.linspace(0, 360, views, endpoint=False)
    geometry = tj.LaminographyGeometry(grid, tj.Detector(24, 24, 1, 1), angles, tilt=30)
    z, y, x = np.indices((n, n, n))
    volume = np.exp(-((x - 7.5) ** 2 + (y - 8.5) ** 2 + (z - 7) ** 2) / 12).astype(np.float32)
    scan = tj.Scan(np.asarray(tj.project(geometry, volume)), geometry)
    scan = scan.with_poses(np.zeros((views, 6)))  # a loaded alignment result
    expected = tj.reconstruct(scan)
    assert expected.method == "fbp" and mapping(expected.info["automatic"])["method"] == "fbp"
    host = importlib.import_module("tomojax.recon.fbp_host")
    monkeypatch.setattr(tomojax.backends, "device_free_memory_bytes", lambda *, device=None: 4096)
    monkeypatch.setattr(host, "device_free_memory_bytes", lambda **kwargs: 4096)
    actual = tj.reconstruct(scan)
    assert actual.method == "fbp" and actual.info["host_slabs"]
    np.testing.assert_allclose(
        actual.volume, expected.volume, atol=1e-5 * float(np.abs(expected.volume).max())
    )


@pytest.mark.parametrize("kind", ["parallel", "cone"])
def test_a_host_volume_too_large_for_memory_is_held_in_a_temporary_file(
    tmp_path, monkeypatch, kind
):
    # I13 159815 reconstructs to a 56 GB volume on a 30 GB machine: FBP's host slabs were
    # written into anonymous memory, which the kernel kills when it runs out. The volume
    # follows the corrected stack's rule: a temporary file past half of host memory.
    from tomojax.core import host_volume
    from tomojax.core.host_volume import scratch_directory

    scan = _scan(kind)
    host = importlib.import_module("tomojax.recon.fbp_host")
    monkeypatch.setattr(tomojax.backends, "device_free_memory_bytes", lambda **kwargs: 4096)
    monkeypatch.setattr(host, "device_free_memory_bytes", lambda **kwargs: 4096)
    expected = tj.reconstruct(scan)  # host slabs, in memory
    assert expected.method == "fbp" and expected.info["host_slabs"]
    assert scratch_directory(expected.volume) is None and "temporary_file" not in expected.info
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(host_volume, "host_available_memory_bytes", lambda: 1024)
    actual = tj.reconstruct(scan)
    assert scratch_directory(actual.volume) == tmp_path
    assert actual.info["temporary_file"] == str(tmp_path) and not list(tmp_path.iterdir())
    np.testing.assert_array_equal(np.asarray(actual.volume), np.asarray(expected.volume))
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr("tomojax.core.host_volume.shutil.disk_usage", lambda _: usage(1, 1, 0))
    with pytest.raises(MemoryError, match=r"TMPDIR"):
        tj.reconstruct(scan)


@pytest.mark.parametrize("config_type", [SIRTConfig, MLEMConfig])
def test_independent_axial_solvers_spill_above_half_available_host_memory(
    tmp_path, monkeypatch, config_type
):
    from tomojax.core import host_volume

    grid = tj.Grid(7, 5, 5, 0.8, 1.1, 1)
    detector = tj.Detector(9, 5, 0.9, 1, (0.25, 0))
    geometry = tj.ParallelGeometry(grid, detector, np.arange(0, 180, 15))
    truth = np.random.default_rng(42).uniform(0.1, 1, grid.shape).astype(np.float32)
    scan = tj.Scan(np.asarray(tj.project(geometry, truth)), geometry)
    cfg = config_type(iterations=3, exterior="zero")
    reference = tj.reconstruct(scan, cfg.method, config=cfg, warm_start=False)
    assert mapping(reference.info["placement"])["strategy"] == "resident"

    monkeypatch.setattr(tomojax.backends, "device_free_memory_bytes", lambda **_: 1)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    for available, spill in [(2 * truth.nbytes, False), (2 * truth.nbytes - 2, True)]:
        monkeypatch.setattr(host_volume, "host_available_memory_bytes", lambda n=available: n)
        result = tj.reconstruct(scan, cfg.method, config=cfg, warm_start=False)
        assert result.info["host_slabs"] and result.info["slices_per_batch"] == 1
        assert isinstance(result.volume, np.memmap) == spill
        assert result.info.get("temporary_file") == (str(tmp_path) if spill else None)
        np.testing.assert_allclose(result.volume, reference.volume, atol=3e-6, rtol=3e-5)
    assert not list(tmp_path.iterdir())
    planes = slice(1, 5, 2)
    out = np.empty_like(truth[planes])
    selected = tj.reconstruct(
        scan, cfg.method, config=cfg, warm_start=False, slices=planes, out=out
    )
    assert selected.volume is out and "temporary_file" not in selected.info
    np.testing.assert_allclose(out, reference.volume[planes], atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize("kind", ["parallel", "lamino", "rolled", "cone", "fourier"])
@pytest.mark.parametrize("storage", ["C", "F", "strided"])
def test_out_is_filled_and_returned(tmp_path, kind, storage):
    scan = _scan("parallel" if kind == "fourier" else kind, nz=4)
    method = "fourier" if kind == "fourier" else "fbp"
    expected = tj.reconstruct(scan, method)
    shape = (scan.grid.nz, scan.grid.ny, scan.grid.nx)
    if storage != "strided":
        path = tmp_path / "volume.dat"
        out = np.memmap(path, mode="w+", dtype=np.float32, shape=shape, order=storage)
    else:
        backing = np.full((*shape[:2], 2 * shape[2]), -71, np.float32)
        out = backing[:, :, ::2]
    result = tj.reconstruct(scan, method, out=out)
    assert result.volume is out and result.info["host_slabs"]
    if kind == "cone":
        # CUDA FDK scales its half-float textures to each row window's peak: slabs
        # agree with the whole volume to those 11 bits, not to float32 rounding.
        difference = np.linalg.norm(out - np.asarray(expected.volume))
        assert difference < 1e-3 * np.linalg.norm(expected.volume)
    else:
        np.testing.assert_allclose(out, np.asarray(expected.volume), rtol=5e-5, atol=3e-6)
    if storage == "strided":
        np.testing.assert_array_equal(backing[:, :, 1::2], -71)


def test_out_is_refused_where_it_cannot_be_honored():
    scan = _scan("parallel")
    out = np.zeros((19, 7, 9), np.float32)
    from tomojax.recon import CGLSConfig

    with pytest.raises(ValueError, match="supported Joseph geometry"):
        tj.reconstruct(scan, "cgls", out=out, config=CGLSConfig(backend="jax"))
    grid = tj.Grid(11, 20, 13, 1, 1, 1)
    with pytest.raises(ValueError, match="must not overlap"):
        tj.reconstruct(scan, grid=grid, out=scan.projections)


def test_fortran_output_with_ragged_axial_slabs(tmp_path):
    scan = _scan("parallel", nz=19)  # Balanced slabs contain 10 and 9 slices.
    shape = (scan.grid.nz + 2, scan.grid.ny, scan.grid.nx)
    path = tmp_path / "volume.dat"
    backing = np.memmap(path, mode="w+", dtype=np.float32, shape=shape, order="F")
    backing[:] = -71
    expected = tj.reconstruct(scan, "fbp", filter="hann")
    result = tj.reconstruct(scan, "fbp", filter="hann", out=backing[1:-1])
    np.testing.assert_allclose(result.volume, np.asarray(expected.volume), rtol=5e-5, atol=3e-6)
    np.testing.assert_array_equal(backing[[0, -1]], -71)


def test_fortran_output_propagates_write_failures(monkeypatch):
    scan = _scan("parallel", nz=19)
    writes = []

    def failing_copy(volume, target, **_):
        writes.append(target.__array_interface__["data"][0])
        raise OSError("output write failed")

    # Slabs reach the output through copy_to_host, not the array's __setitem__.
    monkeypatch.setattr(
        importlib.import_module("tomojax.recon.fbp_host"), "copy_to_host", failing_copy
    )
    out = np.empty((19, 7, 9), np.float32, order="F")
    with pytest.raises(OSError, match="output write failed"):
        tj.reconstruct(scan, "fbp", out=out, devices=jax.devices()[:1])
    # A GPU's two workers may each fail their own slab; no failed slab is written again.
    assert writes and len(writes) == len(set(writes))
