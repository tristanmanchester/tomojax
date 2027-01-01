"""Acquisition metadata must describe the same physical views in every HDF5 path."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from tests._checks import mapping, required
import tomojax as tj
from tomojax.io import load_dataset
from tomojax.io.api import inspect_dataset, load_nxtomo, locate_frames, validate_nxtomo

from ._helpers import make_projection_dataset, write_projection_dataset, write_raw_nxtomo
from ._options import Calibration, LoadOptions

pytestmark = pytest.mark.surface


@pytest.mark.parametrize("standard_path", [False, True])
def test_standard_nxtomo_angles_are_loaded_and_found_before_other_detectors(
    tmp_path, standard_path
):
    path = tmp_path / "scan.nxs"
    write_raw_nxtomo(path)
    angle_path = "/entry/sample/transformations/rotation_angle"
    with h5py.File(path, "a") as file:
        if standard_path:
            angle_path = "/entry/sample/rotation_angle"
            file.move("entry/sample/transformations/rotation_angle", angle_path)
        file["unrelated/rotation_angle"] = np.zeros(4)
    np.testing.assert_array_equal(load_nxtomo(str(path)).angles, [0, 0, 90, 0])
    np.testing.assert_array_equal(tj.load(path).angles, [0, 90])
    np.testing.assert_array_equal(tj.load_frames(path).geometry.angles, [0, 90])
    assert inspect_dataset(path)["angles"]["path"] == angle_path
    assert validate_nxtomo(str(path))["issues"] == []


@pytest.mark.parametrize("units", ["rad", "radian", " RADIANS ", np.bytes_("rad")])
def test_processed_nxtomo_angles_are_converted_to_degrees(tmp_path, units):
    path = tmp_path / "scan.nxs"
    dataset = write_projection_dataset(path, angles=np.asarray([-37.0, 113.0]))
    with h5py.File(path, "a") as handle:
        angles = handle["entry/sample/rotation_angle"]
        angles[...] = np.radians(dataset.angles)
        angles.attrs["units"] = units
    np.testing.assert_allclose(np.asarray(load_nxtomo(str(path)).angles), dataset.angles, atol=1e-5)
    np.testing.assert_allclose(load_dataset(path).angles, dataset.angles, atol=1e-5)
    np.testing.assert_allclose(tj.load(path).angles, dataset.angles, atol=1e-5)


@pytest.mark.parametrize("units", [None, "degree", "degrees", " DEG "])
def test_degree_angles_and_missing_units_keep_their_values(tmp_path, units):
    path = tmp_path / "scan.nxs"
    dataset = write_projection_dataset(path, angles=np.asarray([-37.0, 413.0]))
    with h5py.File(path, "a") as handle:
        angles = handle["entry/sample/rotation_angle"]
        del angles.attrs["units"]
        if units is not None:
            angles.attrs["units"] = units
    np.testing.assert_array_equal(load_dataset(path).angles, dataset.angles)
    np.testing.assert_array_equal(locate_frames(str(path)).angles, dataset.angles)
    with h5py.File(path, "a") as handle:
        group = handle["entry/instrument/detector"]
        sinogram = group["data"][:, 0, :]
        del group["data"]
        group["data"] = sinogram
    assert locate_frames(str(path)).stack.shape == (2, 1, 4)


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize(
    "values",
    [np.asarray([0.9, 0.0]), np.asarray([0, 99]), np.asarray([0, 2**32], np.uint64)],
)
def test_invalid_image_keys_are_not_cast_or_silently_dropped(tmp_path, raw, values):
    path = tmp_path / "scan.nxs"
    if raw:
        write_raw_nxtomo(path)
        values = np.concatenate([values, [0, 2]]).astype(values.dtype)
    else:
        write_projection_dataset(path)
    with h5py.File(path, "a") as handle:
        detector = handle["entry/instrument/detector"]
        del detector["image_key"]
        detector.create_dataset("image_key", data=values)
    for read in (tj.load, tj.load_frames, load_dataset):
        with pytest.raises(ValueError, match="image_key"):
            read(path)


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("invalid", ["nonfinite", "matrix", "units", "overflow"])
def test_invalid_angles_fail_instead_of_changing_the_acquisition(tmp_path, raw, invalid):
    path = tmp_path / "scan.nxs"
    (write_raw_nxtomo if raw else write_projection_dataset)(path)
    count = 4 if raw else 2
    values = np.arange(count, dtype=np.float64)
    if invalid == "nonfinite":
        values[0] = np.nan
    elif invalid == "overflow":
        values[0] = 1e40
    elif invalid == "matrix":
        values = values.reshape(1, count)
    with h5py.File(path, "a") as handle:
        transformations = handle["entry/sample/transformations" if raw else "entry/sample"]
        del transformations["rotation_angle"]
        angles = transformations.create_dataset("rotation_angle", data=values)
        angles.attrs["units"] = "turns" if invalid == "units" else "degree"
    for read in (tj.load, tj.load_frames, load_dataset):
        with pytest.raises(ValueError, match="angles|units"):
            read(path)


def test_calibration_frames_need_no_finite_rotation_angle(tmp_path):
    path = tmp_path / "raw.nxs"
    write_raw_nxtomo(path)
    with h5py.File(path, "a") as handle:
        angles = handle["entry/sample/transformations/rotation_angle"]
        angles[...] = [0.0, np.nan, np.pi / 2, np.nan]
        angles.attrs["units"] = "rad"
    for scan in (tj.load(path), tj.load_frames(path).corrected()):
        np.testing.assert_allclose(scan.angles, [0, 90], atol=1e-5)
        np.testing.assert_allclose(scan.projections[:, 0, 0], -np.log([0.4, 0.8]), rtol=1e-6)


def test_raw_load_can_ignore_saved_poses_and_angle_offsets(tmp_path):
    path = tmp_path / "raw.nxs"
    from tomojax.io.api import NXTomoMetadata, save_nxtomo

    params = np.asarray([[0, 0, 0, 0.25, 0.1, -0.2], [0, 0, 0, -0.4, -0.1, 0.3]], np.float32)
    key = np.array([0, 1, 0, 2])
    poses = np.zeros((4, 6), np.float32)
    poses[key == 0] = params
    save_nxtomo(
        str(path),
        np.array([5, 11, 9, 1], np.uint16)[:, None, None],
        metadata=NXTomoMetadata(
            angles=np.array([0, 0, 90, 0]),
            image_key=key,
            align_params=poses,
            detector=tj.Detector(1, 1, 1, 1),
            angle_offset=np.array([3, 0, -7, 0]),
            align_gauge={"pose_translation_frame": "detector"},
        ),
    )
    nominal = tj.load(path, apply_poses=False)
    assert nominal.poses is None
    np.testing.assert_array_equal(nominal.angles, [0, 90])
    corrected = tj.load(path)
    np.testing.assert_allclose(required(corrected.poses), params, atol=1e-7)
    np.testing.assert_array_equal(corrected.angles, [3, 83])


@pytest.mark.parametrize("poses", [False, True])
def test_processed_load_keeps_only_sample_frames_and_their_saved_poses(tmp_path, poses):
    path = tmp_path / "processed.nxs"
    grid = tj.Grid(3, 3, 2, 0.8, 1.1, 0.9)
    detector = tj.Detector(3, 2, 0.9, 1.0, (0.13, -0.24))
    angles = np.asarray([0.0, -37.0, 90.0, 113.0])
    values = np.arange(4 * 2 * 3, dtype=np.float32).reshape(4, 2, 3) / 20
    dataset = make_projection_dataset(
        projections=values,
        angles=angles,
        detector=detector,
        grid=grid,
        geometry_type="cone",
        geometry_metadata=tj.ConeGeometry(
            grid, detector, angles, tj.ConeBeam(40, 60)
        ).geometry_metadata(),
    )
    params = np.zeros((4, 6), np.float32)
    params[1, 3:] = [0.25, 0.1, -0.2]
    params[3, 3:] = [-0.4, -0.1, 0.3]
    from tomojax.io.api import save_nxtomo

    meta = dataset.to_nxtomo_metadata()
    meta.image_key = np.array([3, 0, 3, 0])
    meta.align_params = params
    meta.align_gauge = {"pose_translation_frame": "detector"}
    meta.angle_offset = np.array([0, 3, 0, -7])
    save_nxtomo(str(path), values, metadata=meta)
    with h5py.File(path, "a") as file:
        file["entry/sample/rotation_angle"][[0, 2]] = np.nan
    loaded = tj.load(path, apply_poses=poses)
    np.testing.assert_array_equal(loaded.held().projections, values[[1, 3]])
    np.testing.assert_array_equal(loaded.angles, [-34.0, 106.0] if poses else [-37.0, 113.0])
    assert (loaded.poses is not None) == poses
    saved = tmp_path / "samples.nxs"
    tj.save(saved, loaded)
    np.testing.assert_array_equal(tj.load(saved).held().projections, values[[1, 3]])
    np.testing.assert_array_equal(tj.load(saved).angles, loaded.angles)


@pytest.mark.parametrize("layout", ["beamline", "exchange"])
def test_external_hdf5_layouts_decode_the_same_angles_and_calibration(tmp_path, layout):
    path = tmp_path / "frames.h5"
    counts = np.stack([np.full((2, 3), v, np.uint16) for v in (500, 250)])
    with h5py.File(path, "w") as handle:
        if layout == "beamline":
            handle.create_dataset("entry1/tomo/data", data=counts)
            angles = handle.create_dataset("entry1/tomo/rotation_angle", data=[0, np.pi / 2])
        else:
            handle.create_dataset("exchange/data", data=counts)
            handle.create_dataset("exchange/data_white", data=np.full((1, 2, 3), 1000))
            handle.create_dataset("exchange/data_dark", data=np.zeros((1, 2, 3)))
            angles = handle.create_dataset("exchange/theta", data=[0, np.pi / 2])
        angles.attrs["units"] = "radians"
    frames = (
        tj.load_frames(path, flats=1000, detector=tj.Detector(3, 2, 1, 1), darks=0)
        if layout == "beamline"
        else tj.load_frames(path, detector=tj.Detector(3, 2, 1, 1), darks=0)
    )
    scan = frames.corrected()
    np.testing.assert_allclose(scan.angles, [0, 90], atol=1e-5)
    np.testing.assert_allclose(scan.projections[:, 0, 0], -np.log([0.5, 0.25]), rtol=1e-6)


@pytest.mark.parametrize("marked", [1, 2])
def test_separate_fields_fill_only_calibrations_missing_from_image_key(tmp_path, marked):
    path = tmp_path / "hybrid.h5"
    levels = (100 if marked == 1 else 4, 52, 28)
    counts = np.stack([np.full((2, 3), level, np.uint16) for level in levels])
    with h5py.File(path, "w") as handle:
        handle.create_dataset("exchange/data", data=counts)
        handle.create_dataset("exchange/image_key", data=[marked, 0, 0])
        handle.create_dataset("exchange/theta", data=[np.nan, 0, 90])
        # The marked calibration takes precedence; the sibling field fills the other.
        white = np.full((1, 2, 3), 999 if marked == 1 else 100)
        dark = np.full((1, 2, 3), 40 if marked == 2 else 4)
        handle.create_dataset("exchange/data_white", data=white)
        handle.create_dataset("exchange/data_dark", data=dark)
    located = locate_frames(str(path))
    assert (located.flats is None) == (marked == 1)
    assert (located.darks is None) == (marked == 2)
    # No pixel size recorded: the scan is in pixel units, and says so.
    assert required(tj.load(path).source).geometry_metadata["length_unit"] == "pixel"
    for scan in (tj.load_frames(path, detector=tj.Detector(3, 2, 1, 1)).corrected(),):
        np.testing.assert_array_equal(scan.angles, [0, 90])
        np.testing.assert_allclose(scan.projections[:, 0, 0], -np.log([0.5, 0.25]), rtol=1e-6)


def test_raw_nxtomo_does_not_discard_an_invalid_geometry_type(tmp_path):
    path = tmp_path / "raw.nxs"
    write_raw_nxtomo(path)
    with h5py.File(path, "a") as handle:
        handle["entry/geometry"].attrs["type"] = "unknown"
    for read in (tj.load, tj.load_frames):
        with pytest.raises(ValueError, match="geometry_type"):
            read(path)


@pytest.mark.numerical
def test_radian_file_recovers_the_same_volume_and_pose_geometry(tmp_path):
    grid = tj.Grid(5, 4, 3, 0.8, 1.1, 1.3)
    detector = tj.Detector(8, 5, 0.9, 1.2, (0.17, -0.23))
    angles = np.linspace(-17, 163, 18, endpoint=False)
    geometry = tj.ParallelGeometry(grid, detector, angles)
    truth = np.random.default_rng(6).uniform(size=(3, 4, 5)).astype(np.float32)
    scan = tj.Scan(np.asarray(tj.project(geometry, truth)), geometry)
    path = tmp_path / "radians.nxs"
    write_projection_dataset(
        path,
        projections=np.asarray(scan.held().projections),
        angles=angles,
        grid=grid,
        detector=detector,
    )
    with h5py.File(path, "a") as handle:
        stored = handle["entry/sample/rotation_angle"]
        stored[...] = np.radians(angles)
        stored.attrs["units"] = "radians"
    loaded = tj.load(path)
    for view in range(len(angles)):
        np.testing.assert_allclose(
            loaded.geometry.pose_matrix(view), geometry.pose_matrix(view), atol=3e-7
        )
    direct = np.asarray(tj.reconstruct(scan, "cgls", iterations=40).volume)
    actual = np.asarray(tj.reconstruct(loaded, "cgls", iterations=40).volume)
    np.testing.assert_allclose(actual, direct, rtol=3e-4, atol=3e-4)
    assert np.linalg.norm(actual - truth) / np.linalg.norm(truth) < 0.06


def _write_beamline_frames(path):
    with h5py.File(path, "w") as handle:
        entry = handle.create_group("entry1/tomo")
        entry.create_dataset("data", data=np.stack([np.full((2, 2), v) for v in (500, 1000, 250)]))
        entry.create_dataset("image_key", data=[0, 1, 0])
        entry.create_dataset("rotation_angle", data=[0.0, np.nan, 90.0]).attrs["units"] = "deg"


@pytest.mark.parametrize("name", ["image_key", "rotation_angle"])
@pytest.mark.parametrize("shape", [(1, 3), (3, 1), (2,), (4,), ()])
def test_unique_malformed_beamline_metadata_is_not_treated_as_absent(tmp_path, name, shape):
    path = tmp_path / "beamline.h5"
    _write_beamline_frames(path)
    with h5py.File(path, "a") as handle:
        entry = handle["entry1/tomo"]
        del entry[name]
        entry.create_dataset(name, data=np.zeros(shape, dtype=np.int32))
    for read in (lambda p: locate_frames(str(p)), tj.load_frames):
        with pytest.raises(ValueError, match="shape"):
            read(path)


def test_beamline_metadata_shape_still_disambiguates_different_detectors(tmp_path):
    path = tmp_path / "beamline.h5"
    _write_beamline_frames(path)
    with h5py.File(path, "a") as handle:
        entry = handle.create_group("entry2/tomo")
        entry.create_dataset("data", data=np.zeros((4, 2, 2)))
        entry.create_dataset("image_key", data=[0, 0, 0, 0])
        entry.create_dataset("rotation_angle", data=[0, 45, 90, 135]).attrs["units"] = "deg"
    first = tj.load_frames(
        path, data_path="/entry1/tomo/data", detector=tj.Detector(2, 2, 1, 1), darks=0
    ).corrected()
    np.testing.assert_array_equal(first.angles, [0, 90])
    np.testing.assert_allclose(first.projections[:, 0, 0], -np.log([0.5, 0.25]))
    second = tj.load_frames(
        path,
        data_path="/entry2/tomo/data",
        flats=1,
        detector=tj.Detector(2, 2, 1, 1),
        darks=0,
    )
    assert second.views == 4
    np.testing.assert_array_equal(second.geometry.angles, [0, 45, 90, 135])


@pytest.mark.parametrize("name", ["image_key", "rotation_angle"])
@pytest.mark.parametrize("matching", [False, True])
def test_ambiguous_beamline_metadata_requires_an_explicit_path(tmp_path, name, matching):
    path = tmp_path / "beamline.h5"
    _write_beamline_frames(path)
    with h5py.File(path, "a") as handle:
        if not matching:  # one entry past the frames, as when a scan stops early
            entry = handle["entry1/tomo"]
            planned = {"image_key": [0, 1, 0, 1], "rotation_angle": [0, np.nan, 90, 135]}
            del entry[name]
            entry.create_dataset(name, data=planned[name]).attrs["units"] = "deg"
        handle.create_dataset(f"entry2/{name}", data=np.zeros(3 if matching else 5, np.int32))
    with pytest.raises(KeyError, match=f"several '{name}' datasets"):
        tj.load_frames(path, darks=0)
    arguments = LoadOptions(detector=tj.Detector(2, 2, 1, 1))
    if name == "image_key":
        arguments["image_key_path"] = f"/entry1/tomo/{name}"
    else:
        arguments["angles_path"] = f"/entry1/tomo/{name}"
    frames = tj.load_frames(path, **arguments, darks=0)
    scan = frames.corrected()
    np.testing.assert_array_equal(scan.angles, [0, 90])
    np.testing.assert_allclose(scan.projections[:, 0, 0], -np.log([0.5, 0.25]))
    if not matching:  # the record a caller names may outrun the frames: it covers all three
        assert frames.source is not None
        records = mapping(frames.source.geometry_metadata["acquisition"])["frame_records"]
        assert (
            records["data"] == 3 and records["image_key" if name == "image_key" else "angles"] == 4
        )


def test_a_missing_beamline_image_key_remains_supported(tmp_path):
    path = tmp_path / "beamline.h5"
    _write_beamline_frames(path)
    with h5py.File(path, "a") as handle:
        del handle["entry1/tomo/image_key"]
        handle["entry1/tomo/rotation_angle"][...] = [0, 45, 90]
    frames = tj.load_frames(path, flats=1000, detector=tj.Detector(2, 2, 1, 1), darks=0)
    assert frames.views == 3 and frames.flats is None
    np.testing.assert_array_equal(frames.geometry.angles, [0, 45, 90])


def test_data_exchange_angles_take_priority_over_unmatched_rotation_datasets(tmp_path):
    path = tmp_path / "exchange.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("exchange/data", data=np.full((2, 2, 2), 500))
        handle.create_dataset("exchange/data_white", data=np.full((1, 2, 2), 1000))
        handle.create_dataset("exchange/theta", data=[0, np.pi / 2]).attrs["units"] = "rad"
        handle.create_dataset("unrelated/rotation_angle", data=[0, 45, 90])
    scan = tj.load_frames(path, detector=tj.Detector(2, 2, 1, 1), darks=0).corrected()
    np.testing.assert_allclose(scan.angles, [0, 90], atol=1e-5)
    np.testing.assert_allclose(scan.held().projections, np.log(2.0))


def test_missing_angles_are_not_replaced_by_zero_views(tmp_path):
    path = tmp_path / "scan.nxs"
    from tomojax.io.api import NXTomoMetadata, save_nxtomo

    save_nxtomo(
        str(path),
        np.ones((2, 2, 4), np.uint16),
        metadata=NXTomoMetadata(detector=tj.Detector(4, 2, 1, 1)),
    )
    assert load_nxtomo(str(path)).metadata.angles is None
    for read in (tj.load, tj.load_frames):
        with pytest.raises(ValueError, match="angles="):
            read(path)
    frames = tj.load_frames(path, angles=[11, 72], flats=100, darks=0)
    np.testing.assert_array_equal(frames.geometry.angles, [11, 72])


@pytest.mark.parametrize("raw", [False, True])
def test_missing_laminography_tilt_requires_geometry_before_materialization(tmp_path, raw):
    path = tmp_path / "scan.nxs"
    from tomojax.io.api import NXTomoMetadata, save_nxtomo

    detector = tj.Detector(2 if raw else 4, 2, 0.7, 0.8, (1.2, -0.3))
    if raw:
        write_raw_nxtomo(path)
        with h5py.File(path, "a") as handle:
            handle["entry/geometry"].attrs["type"] = "lamino"
    else:
        save_nxtomo(
            str(path),
            np.ones((2, 2, 4), np.uint16),
            metadata=NXTomoMetadata(
                angles=np.array([0, 90]), detector=detector, geometry_type="lamino"
            ),
        )
    for read in (tj.load, tj.load_frames):
        with pytest.raises(ValueError, match="geometry=.*tilt"):
            read(path, detector=detector)
    geometry = tj.LaminographyGeometry(tj.Grid(4, 4, 2, 0.7, 0.7, 0.8), detector, [0, 90], tilt=57)
    frames = tj.load_frames(
        path, geometry=geometry, **(Calibration() if raw else Calibration(flats=100, darks=0))
    )
    assert frames.geometry is geometry


def test_detector_without_center_keeps_its_pitches_and_takes_the_middle(tmp_path):
    from tomojax.io.api import NXTomoMetadata, save_nxtomo

    path = tmp_path / "partial.nxs"
    save_nxtomo(
        str(path),
        np.ones((2, 2, 3), np.uint16),
        metadata=NXTomoMetadata(
            angles=np.array([0, 90]), detector={"nu": 3, "nv": 2, "du": 0.2, "dv": 0.3}
        ),
    )
    frames = tj.load_frames(path, flats=100, darks=0)
    assert frames.geometry.detector == tj.Detector(3, 2, 0.2, 0.3)
    detector = tj.Detector(3, 2, 0.2, 0.3, (0.1, -0.2))
    assert tj.load_frames(path, detector=detector, flats=100, darks=0).geometry.detector == detector


def test_generic_motor_without_units_requires_explicit_angles(tmp_path):
    path = tmp_path / "beamline.h5"
    _write_beamline_frames(path)
    with h5py.File(path, "a") as handle:
        del handle["entry1/tomo/rotation_angle"].attrs["units"]
    assert locate_frames(str(path)).angles is None
    with pytest.raises(ValueError, match="angles="):
        tj.load_frames(path, detector=tj.Detector(2, 2, 1, 1), darks=0)
    frames = tj.load_frames(path, angles=[11, 72], detector=tj.Detector(2, 2, 1, 1), darks=0)
    np.testing.assert_array_equal(frames.geometry.angles, [11, 72])


@pytest.mark.parametrize("suffix", [".nx", ".h5"])
def test_unresolved_external_roots_do_not_hide_usable_frames(tmp_path, suffix):
    path = tmp_path / ("master" + suffix)
    with h5py.File(path, "w") as file:
        file["entry"] = h5py.ExternalLink("missing.h5", "/entry")
    for reader in (tj.load, tj.load_frames):
        with pytest.raises(ValueError, match="missing.h5:/entry.*Restore"):
            reader(path)
    with h5py.File(path, "a") as file:
        file["other/data"] = np.ones((3, 2, 2), np.float32)
    assert locate_frames(str(path)).stack.shape == (3, 2, 2)
