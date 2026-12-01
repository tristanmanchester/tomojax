"""Owned raw-to-reconstruction slabs preserve their physical geometry and provenance."""

from dataclasses import replace
import mmap
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pytest

import tomojax as tj
from tomojax.corrections import RejectViews, Rings
from tomojax.geometry import ConeSegments, grid_volume_origin
from tomojax.recon import FBPConfig, FourierConfig, MLEMConfig, SIRTConfig, api

CASES = [
    ("fourier", FourierConfig(backend="numpy", slices_per_batch=4)),
    ("fourier", FourierConfig(backend="auto", filter="ramp")),
    ("fbp", FBPConfig(backend="jax")),
    pytest.param(
        "fourier", FourierConfig(backend="cupy", slices_per_batch=4), marks=pytest.mark.gpu
    ),
    pytest.param("fbp", FBPConfig(backend="cuda"), marks=pytest.mark.gpu),
]


def test_small_output_grid_reports_truncation_of_the_full_detector():
    grid = tj.Grid(13, 11, 7, 1, 1, 1)
    detector = tj.Detector(24, 97, 1, 1)
    angles = np.linspace(0, 180, 91, endpoint=False)
    geometry = tj.ParallelGeometry(grid, detector, angles)
    columns = np.arange(detector.nu) - (detector.nu - 1) / 2
    radii = np.linspace(7, 23, detector.nv)
    profiles = np.sqrt(np.maximum(radii[:, None] ** 2 - columns**2, 0))
    attenuation = np.linspace(0.01, 0.07, len(angles))[:, None, None] * profiles
    counts = (1000 * np.exp(-attenuation)).astype(np.float32)
    frames = tj.Frames(counts, geometry, white_level=1000)
    config = FourierConfig(backend="numpy", slices_per_batch=3)
    whole = tj.reconstruct(frames.corrected(), "fourier", config=config)
    info = {}
    with tj.reconstruct_slabs(frames, "fourier", config=config, info=info) as slabs:
        blocks = [block.info["truncation"] for _, block in slabs]
    assert len(blocks) == 3
    assert info["backend"] == whole.info["backend"]
    assert info["truncation"] == pytest.approx(whole.info["truncation"])
    assert all(block != info["truncation"] for block in blocks)


@pytest.mark.parametrize(("method", "cfg"), CASES)
def test_raw_slabs_match_corrected_scan_and_remain_reconstructible(tmp_path, method, cfg):
    assert "reconstruct_slabs" in api.__all__
    rng = np.random.default_rng(27)
    grid = tj.Grid(17, 19, 11, 0.9, 1.1, 0.6, vol_origin=(-7, -8, -3))
    detector = tj.Detector(23, 9, 1, 0.8, center=(0.7, 0.3))
    geometry = tj.ParallelGeometry(
        replace(grid, vol_origin=(-8, -9, -4)), detector, np.linspace(180, 0, 25)
    )
    raw = rng.uniform(200, 900, (25, 9, 23)).astype(">f4")
    flat = rng.normal(1000, 2, (4, 9, 23)).astype(np.float32)
    dark = np.ones((2, 9, 23), np.float32)
    path = tmp_path / "counts.hdf"
    with h5py.File(path, "w") as handle:
        handle["data"] = raw
    frames = tj.load_frames(path, geometry=geometry, angles=geometry.angles, flats=flat, darks=dark)
    frames = replace(frames, flat_positions=np.array([0, 0, 25, 25])).cropped(
        slice(1, 8), slice(None)
    )
    step = Rings()
    expected = tj.reconstruct(frames.corrected(step), method, grid=grid, config=cfg)
    info = {}
    with tj.reconstruct_slabs(
        frames, method, grid=grid, corrections=[step], config=cfg, info=info
    ) as slabs:
        collected = list(slabs)
    actual = np.concatenate([item.volume for _, item in collected], axis=0)
    assert info["truncation"] == pytest.approx(expected.info["truncation"])
    np.testing.assert_allclose(actual, expected.volume, rtol=3e-5, atol=2e-6)
    for section, item in collected:
        origin = grid_volume_origin(item.grid)
        np.testing.assert_allclose(origin, (-7, -8, -3 + section.start * 0.6))
        rows = slice(*item.info["source_rows"])
        independent = frames.cropped(rows, slice(None)).corrected(step)
        np.testing.assert_allclose(
            item.scan.projections, independent.held().projections, rtol=0, atol=0
        )
        assert item.scan.corrections == independent.corrections
        again = tj.reconstruct(item.scan, method, config=cfg)
        np.testing.assert_allclose(again.volume, item.volume, rtol=3e-5, atol=2e-6)
        assert item.info["truncation"] == pytest.approx(again.info["truncation"])
    tj.save(tmp_path / "slab.nxs", collected[0][1])
    reloaded = tj.load_reconstruction(tmp_path / "slab.nxs")
    np.testing.assert_array_equal(reloaded.volume, collected[0][1].volume)


@pytest.mark.parametrize(("method", "cfg"), CASES)
def test_slab_context_closes_on_early_exit_and_rejects_view_selection(method, cfg):
    grid = tj.Grid(17, 15, 9, 1, 1, 1)
    geometry = tj.ParallelGeometry(grid, tj.Detector(23, 9, 1, 1), np.linspace(0, 180, 25))
    frames = tj.Frames(np.full((25, 9, 23), 500, ">f4"), geometry, white_level=1000)
    with tj.reconstruct_slabs(frames, method, config=cfg) as slabs:
        _, retained = next(slabs)
        saved = retained.volume.copy()
    with pytest.raises(StopIteration):
        next(slabs)
    np.testing.assert_array_equal(retained.volume, saved)
    np.testing.assert_allclose(retained.scan.projections, np.log(2), rtol=1e-6)
    with (
        pytest.raises(ValueError, match="without view selection"),
        tj.reconstruct_slabs(frames, method, corrections=[RejectViews()], config=cfg),
    ):
        pass


@pytest.mark.parametrize("backend", ["jax", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("method", ["sirt", "mlem"])
@pytest.mark.parametrize("warm_start", [False, True])
def test_iterative_slabs_preserve_updates_masks_and_ownership(method, backend, warm_start):
    grid = tj.Grid(13, 15, 11, 0.8, 1.1, 0.5, vol_center=(0.3, -0.5, 2.0))
    detector = tj.Detector(17, 11, 1, 0.5, center=(0.6, 2.0))
    geometry = tj.ParallelGeometry(grid, detector, np.linspace(0, 180, 13))
    raw = np.random.default_rng(3).uniform(100, 800, (13, 11, 17)).astype(np.float32)
    frames = tj.Frames(raw, geometry, white_level=1000)
    support = np.ones((11, 15, 13), bool)
    support[::2, :, 0] = False
    settings = dict(iterations=2, subsets=3, support=support, backend=backend)
    cfg = (
        SIRTConfig(lower_bound=0, upper_bound=0.5, **settings)
        if method == "sirt"
        else MLEMConfig(**settings)
    )
    expected = tj.reconstruct(frames.corrected(), method, config=cfg, warm_start=warm_start)
    info = {}
    with tj.reconstruct_slabs(
        frames, method, config=cfg, warm_start=warm_start, info=info
    ) as slabs:
        collected = list(slabs)
    actual = np.concatenate([item.volume for _, item in collected], axis=0)
    np.testing.assert_allclose(actual, expected.volume, rtol=2e-5, atol=1e-6)
    assert info["effective_iterations"] == 2
    assert info["subset_updates"] == 6
    assert info["warm_start"] == warm_start
    assert len(collected) > 1
    assert np.count_nonzero(actual[~support]) == 0
    for section, item in collected:
        np.testing.assert_array_equal(
            item.scan.projections, frames.corrected().projections[:, section]
        )
        np.testing.assert_allclose(grid_volume_origin(item.grid)[2], -0.5 + section.start * 0.5)
        assert item.info["warm_start"] == warm_start
        assert item.info["config"].support.shape == item.volume.shape
    with tj.reconstruct_slabs(frames, method, config=cfg) as slabs:
        _, retained = next(slabs)
        saved = retained.volume.copy()
    with pytest.raises(StopIteration):
        next(slabs)
    np.testing.assert_array_equal(retained.volume, saved)


def test_iterative_slabs_refuse_coupled_planes():
    grid = tj.Grid(9, 9, 3, 1, 1, 1)
    geometry = tj.ParallelGeometry(grid, tj.Detector(13, 3, 1, 1), np.linspace(0, 180, 9))
    frames = tj.Frames(np.full((9, 3, 13), 500, np.float32), geometry, white_level=1000)
    target = replace(grid, vz=0.5)
    with (
        pytest.raises(tj.InvalidParameter, match="independent axial Joseph planes") as error,
        tj.reconstruct_slabs(frames, "sirt", config=SIRTConfig(), grid=target) as slabs,
    ):
        next(slabs)
    assert error.value.path == "grid"


@pytest.mark.parametrize("backend", ["jax", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_cone_raw_slabs_preserve_acquisition_weights_and_owned_rows(backend):
    class Windowed:
        def __init__(self, data, requests):
            self.data, self.requests = data, requests
            self.shape, self.dtype = data.shape, data.dtype

        def window(self, rows, cols):
            return Windowed(self.data[:, rows, cols], self.requests)

        def __getitem__(self, views):
            out = self.data[views]
            self.requests.append(out.shape)
            return out

        def __array__(self, *args, **kwargs):
            raise AssertionError("Raw input must be read in bounded windows")

    grid = tj.Grid(7, 9, 37, 0.8, 1.0, 0.3, vol_center=(0.2, -0.1, 0.1))
    detector = tj.Detector(23, 65, 1.0, 0.5, (0.7, -0.3))
    geometry = tj.ConeGeometry(
        grid,
        detector,
        np.linspace(0, 360, 16, endpoint=False),
        tj.ConeBeam(30, 45, detector_roll=1.5),
    )
    geometry = ConeSegments(
        (
            replace(geometry, angles=geometry.angles[:8]),
            replace(
                geometry, angles=geometry.angles[8:], detector=replace(detector, center=(1.1, 0.2))
            ),
        )
    )
    exposures, flat_exposures = np.linspace(0.7, 1.6, 16), np.array([0.3, 1.1, 0.5])
    raw = np.random.default_rng(91).uniform(200, 900, (16, 65, 23))
    raw = (11 + raw * exposures[:, None, None]).astype(">f4")
    flats = np.broadcast_to(
        (11 + np.array([1000, 1100, 900]) * flat_exposures)[:, None, None], (3, 65, 23)
    ).copy()
    eager = tj.Frames(
        raw,
        geometry,
        flats=flats,
        darks=np.full((1, 65, 23), 11),
        flat_positions=np.array([0, 7, 16]),
        view_positions=np.linspace(0.2, 15.8, 16),
        exposure_times=exposures,
        flat_exposure_times=flat_exposures,
    )
    requests = []
    frames = replace(eager, counts=Windowed(raw, requests))
    cfg, step = FBPConfig(backend=backend), Rings()
    direct = tj.reconstruct(eager.corrected(step), "fbp", config=cfg)
    expected, whole = direct.volume, direct.info["truncation"]
    info = {}
    with tj.reconstruct_slabs(frames, "fbp", config=cfg, corrections=[step], info=info) as slabs:
        collected = list(slabs)
    assert info["truncation"] == pytest.approx(whole)
    assert len(collected) == 2
    assert max(shape[1] for shape in requests) < detector.nv
    actual = np.concatenate([r.volume for _, r in collected], axis=0)
    if backend == "jax":
        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=2e-6)
    else:
        # CUDA normalizes half textures to each row window, as in fdk_host.
        assert np.linalg.norm(actual - expected) < 1e-3 * np.linalg.norm(expected)
    for section, recon in collected:
        rows = slice(*recon.info["source_rows"])
        independent = eager.cropped(rows, slice(None)).corrected(step)
        assert isinstance(recon.scan.projections, np.ndarray)
        np.testing.assert_allclose(
            recon.scan.projections, independent.held().projections, atol=1e-6
        )
        assert recon.scan.corrections == independent.corrections
        # A slab's record is of its own rows, over the scan's detector as its FDK is.
        record = recon.info["truncation"]
        assert record["field_of_view_radius"] == pytest.approx(whole["field_of_view_radius"])
        assert record["outside_fraction"] == pytest.approx(whole["outside_fraction"], rel=0.1)
        np.testing.assert_allclose(
            grid_volume_origin(recon.grid)[2],
            grid_volume_origin(grid)[2] + section.start * grid.vz,
        )


@pytest.mark.parametrize("backend", ["jax", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_cone_raw_slab_early_close_keeps_completed_result(backend):
    grid, detector = tj.Grid(5, 5, 35, 1, 1, 0.2), tj.Detector(9, 21, 1, 1)
    geometry = tj.ConeGeometry(
        grid, detector, np.linspace(0, 360, 8, endpoint=False), tj.ConeBeam(30, 45)
    )
    frames = tj.Frames(np.full((8, 21, 9), 500, np.uint16), geometry, white_level=1000)
    with tj.reconstruct_slabs(frames, "fbp", config=FBPConfig(backend=backend)) as slabs:
        _, retained = next(slabs)
        saved = retained.volume.copy()
    with pytest.raises(StopIteration):
        next(slabs)
    np.testing.assert_array_equal(retained.volume, saved)
    np.testing.assert_allclose(retained.scan.projections, np.log(2), atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["fourier", "fbp"])
def test_visible_devices_share_slabs_without_partitioning_calibration(method, tmp_path):
    import jax

    devices = jax.local_devices()
    if len(devices) < 2 or devices[0].platform != "gpu":
        pytest.skip("requires at least two GPUs")
    rng = np.random.default_rng(19)
    rows, cols, views = 41, 47, 61
    angles = np.linspace(0, 180, views, endpoint=False)
    geometry = tj.ParallelGeometry(
        tj.Grid(cols, cols, rows, 1, 1, 1), tj.Detector(cols, rows, 1, 1), angles
    )
    flats = rng.uniform(990, 1010, (4, rows, cols)).astype(np.float32)
    flats[2:, 12:34, ::2] += 100
    frames = tj.Frames(
        rng.uniform(300, 800, (views, rows, cols)).astype(np.float32),
        geometry,
        flats=flats,
        flat_positions=np.array([0, 0, views, views]),
    )
    info = {}
    with jax.default_device(devices[-1]), tj.reconstruct_slabs(frames, method, info=info) as single:
        reference = [(section, block.volume) for section, block in single]
    if method == "fourier":
        assert info["backend"] == "cupy"
    owners = set()
    with tj.reconstruct_slabs(frames, method) as parallel:
        for (section, block), (expected, volume) in zip(parallel, reference, strict=True):
            assert section == expected
            owners.update(block.scan.projections.devices())
            np.testing.assert_allclose(block.volume, volume, atol=3e-7, rtol=2e-6)
    assert len(owners) >= 2

    from tomojax.io.api import NXTomoMetadata, slab_volume

    expected = np.concatenate([v for _, v in reference])
    path = tmp_path / "volume.nxs"
    with slab_volume(path, NXTomoMetadata(), expected.shape) as output:
        output[0] = -3
        assert output[0, 0, 0] == -3
        with tj.reconstruct_slabs(frames, method) as slabs:
            slabs.write_to(output)
        np.testing.assert_allclose(output[:], expected, atol=3e-7, rtol=2e-6)
    with h5py.File(path) as file:
        np.testing.assert_allclose(file["entry/volume/data"][:], expected, atol=3e-7, rtol=2e-6)

    # An ordinary HDF5 file may cache earlier reads in its data sieve.
    with h5py.File(tmp_path / "existing.h5", "w") as file:
        output = file.create_dataset("v", data=np.full_like(expected, -7))
        assert output[0, 0, 0] == -7
        with tj.reconstruct_slabs(frames, method) as slabs:
            slabs.write_to(output)
        np.testing.assert_allclose(output[:], expected, atol=3e-7, rtol=2e-6)

    target = np.zeros_like(expected)
    target.flags.writeable = False
    with (
        tj.reconstruct_slabs(frames, method) as slabs,
        pytest.raises(ValueError, match="read-only"),
    ):
        slabs.write_to(target)


def test_write_remaining_slabs_preserves_prefix_and_checks_destination_shape():
    grid = tj.Grid(11, 11, 7, 1, 1, 1)
    geometry = tj.ParallelGeometry(grid, tj.Detector(11, 7, 1, 1), np.arange(18) * 10.0)
    counts = np.random.default_rng(783).uniform(200, 950, (18, 7, 11)).astype(np.float32)
    frames = tj.Frames(counts, geometry, white_level=1000)
    config = FourierConfig(backend="numpy", slices_per_batch=2)
    with tj.reconstruct_slabs(frames, "fourier", config=config) as slabs:
        expected = np.concatenate([s.volume for _, s in slabs])
    target = np.full(grid.shape, -17, np.float32)
    with tj.reconstruct_slabs(frames, "fourier", config=config) as slabs:
        with pytest.raises(ValueError, match="shape"):
            slabs.write_to(target[:, :, :-1])
        first, _ = next(slabs)
        slabs.write_to(target)
    np.testing.assert_array_equal(target[first], -17)
    np.testing.assert_array_equal(target[first.stop :], expected[first.stop :])


@pytest.mark.parametrize(
    "layout", ["contiguous", "strided", "copy_on_write", "replaced", "read_only"]
)
def test_write_slabs_respects_the_mapped_view(tmp_path, layout):
    grid = tj.Grid(11, 11, 7, 1, 1, 1)
    geometry = tj.ParallelGeometry(grid, tj.Detector(11, 7, 1, 1), np.arange(18) * 10.0)
    counts = np.random.default_rng(193).uniform(200, 950, (18, 7, 11)).astype(np.float32)
    frames = tj.Frames(counts, geometry, white_level=1000)
    config = FourierConfig(backend="numpy", slices_per_batch=2)
    with tj.reconstruct_slabs(frames, "fourier", config=config) as slabs:
        expected = np.concatenate([block.volume for _, block in slabs])

    path = tmp_path / "out.npy"
    sentinel = np.full((9, 11, 11), -17, dtype=np.float32)
    np.save(path, sentinel)
    backing = np.load(path, mmap_mode="c" if layout == "copy_on_write" else "r+")
    rows = slice(7, 0, -1) if layout == "strided" else slice(1, 8)
    target = np.asarray(backing)[rows]
    original = path
    if layout == "replaced":
        original = path.rename(tmp_path / "original.npy")
        np.save(path, sentinel + 5)
    if layout == "read_only":
        target.flags.writeable = False
        with (
            tj.reconstruct_slabs(frames, "fourier", config=config) as slabs,
            pytest.raises(ValueError, match="read-only"),
        ):
            slabs.write_to(target)
        np.testing.assert_array_equal(np.load(path), sentinel)
        return
    with tj.reconstruct_slabs(frames, "fourier", config=config) as slabs:
        first, _ = next(slabs)
        slabs.write_to(target)
    result = sentinel.copy()
    result[rows][first.stop :] = expected[first.stop :]
    np.testing.assert_array_equal(backing, result)
    backing.flush()
    np.testing.assert_array_equal(
        np.load(original), sentinel if layout == "copy_on_write" else result
    )
    if layout == "replaced":
        np.testing.assert_array_equal(np.load(path), sentinel + 5)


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


@storage_layouts("dataset", "mapped_view", "external_raw", "virtual")
def test_write_slabs_preserves_live_input_storage(storage_directory, layout):
    angles = np.arange(7) * 180 / 7
    geometry = tj.ParallelGeometry(tj.Grid(7, 7, 7, 1, 1, 1), tj.Detector(7, 7, 1, 1), angles)
    original = np.linspace(50, 90, 343, dtype=np.float32).reshape(geometry.grid.shape)
    path, alias = storage_directory / "counts.h5", storage_directory / "linked.h5"
    with h5py.File(path, "w") as source, h5py.File(storage_directory / "target.h5", "w") as output:
        data = source.create_dataset("data", data=original)
        source.flush()
        alias.hardlink_to(path)
        frames = tj.load_frames(path, geometry=geometry, angles=angles, flats=100, darks=0)
        offset = data.id.get_offset()
        if layout == "dataset":
            target = data
        elif layout == "mapped_view":
            mapped = np.memmap(alias, "f4", "r+", offset=offset, shape=original.shape)
            target = np.asarray(mapped)
        else:
            raw = output.create_dataset(
                "raw", original.shape, "f4", external=[(str(alias), offset, original.nbytes)]
            )
            target = raw
            if layout == "virtual":
                mapping = h5py.VirtualLayout(shape=original.shape, dtype="f4")
                mapping[:] = h5py.VirtualSource(raw)
                target = output.create_virtual_dataset("virtual", mapping)
        with (
            tj.reconstruct_slabs(frames, "fourier", config=FourierConfig(backend="numpy")) as slabs,
            pytest.raises(tj.InvalidParameter, match=path.name),
        ):
            slabs.write_to(target)
    with h5py.File(path) as source:
        np.testing.assert_array_equal(source["data"][:], original)


@storage_layouts(
    "dataset", "mapped_view", "recast_view", "python_mmap", "unnamed_map", "unverifiable_map"
)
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
        elif layout != "dataset":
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
        with (
            tj.reconstruct_slabs(frames, "fourier", config=FourierConfig(backend="numpy")) as slabs,
            pytest.raises(tj.InvalidParameter, match=expected_error),
        ):
            slabs.write_to(target)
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
    with tj.reconstruct_slabs(frames, "fourier", config=config) as slabs:
        expected = np.concatenate([slab.volume for _, slab in slabs])
    path, access = source, mmap.ACCESS_COPY
    if layout == "shared_output":
        path, access, offset = storage_directory / "output.bin", mmap.ACCESS_WRITE, 0
        path.write_bytes(bytes(counts.nbytes))
    with path.open("r+b") as file, mmap.mmap(file.fileno(), 0, access=access) as backing:
        target = np.ndarray(counts.shape, counts.dtype, buffer=backing, offset=offset)
        with tj.reconstruct_slabs(frames, "fourier", config=config) as slabs:
            slabs.write_to(target)
        np.testing.assert_array_equal(target, expected)
    with h5py.File(source) as handle:
        np.testing.assert_array_equal(handle["data"][:], counts)
    if layout == "shared_output":
        np.testing.assert_array_equal(
            np.fromfile(path, counts.dtype).reshape(counts.shape), expected
        )
