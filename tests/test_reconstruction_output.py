"""Reconstruction respects the backing storage of its input and caller-owned output."""

import mmap
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pytest

import tomojax as tj
from tomojax.recon import FourierConfig


def storage_layouts(*layouts):
    cases = [pytest.param("pytest", layout, id=layout) for layout in layouts]
    cases.extend(
        pytest.param("other", layout, id=f"second-filesystem-{layout}") for layout in layouts
    )
    return pytest.mark.parametrize(
        ("storage_directory", "layout"), cases, indirect=["storage_directory"]
    )


@pytest.fixture
def storage_directory(tmp_path, request):
    if request.param == "pytest":
        yield tmp_path
        return
    # Respect the site's scratch directory, even when it shares pytest's filesystem.
    roots = [os.environ["SCRATCH"]] if os.environ.get("SCRATCH") else ["/mnt/scratch", "/dev/shm"]
    for directory in map(Path, roots):
        if (
            directory.is_dir()
            and directory.stat().st_dev != tmp_path.stat().st_dev
            and os.access(directory, os.W_OK)
        ):
            with TemporaryDirectory(dir=directory) as temporary:
                yield Path(temporary)
            return
    pytest.skip("set SCRATCH to a second writable filesystem for alias checks")


@storage_layouts("mapped_view", "recast_view", "python_mmap", "unnamed_map", "unverifiable_map")
def test_slab_output_protects_input_after_its_hard_link_is_replaced(
    storage_directory, layout, monkeypatch
):
    angles = np.arange(7) * 180 / 7
    geometry = tj.ParallelGeometry(tj.Grid(7, 7, 7, 1, 1, 1), tj.Detector(7, 7, 1, 1), angles)
    counts = np.linspace(50, 90, 343, dtype=np.float32).reshape(geometry.grid.shape)
    path, alias = storage_directory / "input.h5", storage_directory / "alias.h5"
    with h5py.File(path, "w") as handle:
        handle["data"] = counts
    alias.hardlink_to(path)
    with h5py.File(alias, "r+") as held:
        dataset = held["data"]
        frames = tj.load_frames(path, geometry=geometry, angles=angles, flats=100, darks=0)
        target = dataset
        expected_error = path.name
        if layout == "python_mmap":
            with alias.open("r+b") as file:
                backing = mmap.mmap(file.fileno(), 0)
            target = np.ndarray(
                counts.shape, counts.dtype, buffer=backing, offset=dataset.id.get_offset()
            )
        else:
            with os.fdopen(os.open(alias, os.O_RDWR), "r+b") as file:
                mapped = np.memmap(
                    file if layout == "unnamed_map" else alias,
                    "f4",
                    "r+",
                    offset=dataset.id.get_offset(),
                    shape=counts.shape,
                )
            target = np.asarray(mapped)
            if layout == "recast_view":
                target = target.view(np.memmap)
            if layout == "unnamed_map":
                assert mapped.filename is None
            if layout == "unverifiable_map":
                original_open = Path.open

                def without_maps(self, *args, **kwargs):
                    if self == Path("/proc/self/maps"):
                        raise FileNotFoundError(self)
                    return original_open(self, *args, **kwargs)

                monkeypatch.setattr(Path, "open", without_maps)
                expected_error = "cannot verify"
        alias.unlink()
        alias.write_bytes(b"replacement")
        with pytest.raises(tj.InvalidParameter, match=expected_error):
            tj.reconstruct(
                frames.corrected(), "fourier", config=FourierConfig(backend="numpy"), out=target
            )
    with h5py.File(path) as original:
        np.testing.assert_array_equal(original["data"][:], counts)
    assert alias.read_bytes() == b"replacement"


@storage_layouts("private_input", "shared_output")
def test_slabs_can_write_python_mmap_without_changing_live_input(storage_directory, layout):
    angles = np.arange(7) * 180 / 7
    geometry = tj.ParallelGeometry(tj.Grid(7, 7, 7, 1, 1, 1), tj.Detector(7, 7, 1, 1), angles)
    counts = np.linspace(50, 90, 343, dtype=np.float32).reshape(geometry.grid.shape)
    source = storage_directory / "input.h5"
    with h5py.File(source, "w") as handle:
        data = handle.create_dataset("data", data=counts)
        offset = data.id.get_offset()
    frames = tj.load_frames(source, geometry=geometry, angles=angles, flats=100, darks=0)
    config = FourierConfig(backend="numpy")
    scan = frames.corrected()
    expected = tj.reconstruct(scan, "fourier", config=config).volume
    path, access = source, mmap.ACCESS_COPY
    if layout == "shared_output":
        path, access, offset = storage_directory / "output.bin", mmap.ACCESS_WRITE, 0
        path.write_bytes(bytes(counts.nbytes))
    with path.open("r+b") as file, mmap.mmap(file.fileno(), 0, access=access) as backing:
        target = np.ndarray(counts.shape, counts.dtype, buffer=backing, offset=offset)
        result = tj.reconstruct(scan, "fourier", config=config, out=target)
        assert result.volume is target
        np.testing.assert_array_equal(target, expected)
    with h5py.File(source) as handle:
        np.testing.assert_array_equal(handle["data"][:], counts)
    if layout == "shared_output":
        np.testing.assert_array_equal(
            np.fromfile(path, counts.dtype).reshape(counts.shape), expected
        )


def test_writable_dataset_mapping_uses_the_open_generation_without_procfs(tmp_path, monkeypatch):
    from tomojax.core import host_volume
    from tomojax.core.files import map_output_dataset
    from tomojax.core.input_files import reading

    monkeypatch.setattr(host_volume, "_mapped_region", lambda *args, **kwargs: None)
    source, output = tmp_path / "input.h5", tmp_path / "output.h5"
    with h5py.File(source, "w") as file:
        file["data"] = np.ones((2, 3, 4), np.float32)
    with h5py.File(output, "w") as file:
        dataset = file.create_dataset("data", data=np.zeros((2, 3, 4), np.float32))
        file.flush()
        target = map_output_dataset(dataset)
        original = output.rename(tmp_path / "original.h5")
        output.hardlink_to(source)
        with pytest.raises(OSError, match="replaced before mapping"):
            map_output_dataset(dataset)
        with reading(source):
            assert host_volume.output_mapping(target, field="out") is target
            slab = host_volume.slab_file(target)
            if slab is not None:
                descriptor, offset = slab
                try:
                    assert os.path.samestat(os.fstat(descriptor), original.stat())
                    assert offset == dataset.id.get_offset()
                finally:
                    os.close(descriptor)
            expected = np.full(target.shape, 7, np.float32)
            host_volume.store(target, expected)
            observed = np.empty_like(expected)
            host_volume.fetch(target, observed)
            np.testing.assert_array_equal(observed, expected)
            target.flush()
            # The mapping still identifies the original when its name disappears.
            output.unlink()
            assert host_volume.output_mapping(target, field="out") is target
            with (
                reading(original),
                pytest.raises(tj.InvalidParameter, match="different destination"),
            ):
                host_volume.output_mapping(target, field="out")
    with h5py.File(original) as file:
        np.testing.assert_array_equal(file["data"][...], 7)
    with h5py.File(source) as file:
        np.testing.assert_array_equal(file["data"][...], 1)
