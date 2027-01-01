"""Small raw acquisitions, with geometry and calibrations owned by their files."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from tests._checks import mapping
import tomojax as tj
from tomojax.cli.main import main
from tomojax.io import validate_dataset
from tomojax.io.projection_layout import FrameStack

from ._options import LoadOptions


def _edf(path: Path, values: np.ndarray) -> None:
    integer = values.dtype.kind == "i"
    floating = "Float" if path.name.startswith("ref") else "FloatValue"
    data = np.asarray(values, ">i4" if integer else ">f4")
    fields = {
        "EDF_HeaderSize": 512,
        "ByteOrder": "HighByteFirst",
        "DataType": "SignedInteger" if integer else floating,
        "Dim_1": data.shape[1],
        "Dim_2": data.shape[0],
        "Size": data.nbytes,
    }
    header = ("{\n" + "".join(f"{k} = {v} ;\n" for k, v in fields.items())).encode()
    path.write_bytes(header + b" " * (510 - len(header)) + b"}\n" + data.tobytes())


def _check_inspection(path, frames, previews, capsys, *, missing_angles=False):
    assert main(["inspect", str(path), "--json", "--preview", str(previews)]) == missing_angles
    report = json.loads(capsys.readouterr().out)
    counts = np.asarray(frames.counts)
    assert report["valid"] == (not missing_angles)
    assert report["projection"]["shape"] == list(counts.shape)
    if missing_angles:
        assert len(report["issues"]) == 1 and "--angles" in report["issues"][0]
    assert report["projection"]["stats"]["mean"] == pytest.approx(float(counts.mean()))
    assert report["detector_metadata"]["du"] == frames.source.detector.du
    assert report["flats_darks"]["flat_count"] == len(frames.flats)
    if report["angles"]["coverage"] is not None:
        np.testing.assert_allclose(report["angles"]["coverage"], np.ptp(frames.source.angles))
    assert (previews / "projection.png").exists()


@pytest.mark.parametrize("prefix", ["sample", "sample10"])
def test_edf_acquisition_metadata_calibration_and_lazy_windows(tmp_path, capsys, prefix):
    shape = (3, 5)
    dark = np.full(shape, 20.25, np.float32)
    for i in range(4):
        _edf(tmp_path / f"{prefix}{i:04}.edf", dark + (100 + 5 * (i + 0.5)) * np.exp(-0.2))
    _edf(tmp_path / f"{prefix}0004.edf", dark)  # closing alignment image, not a sample view
    _edf(tmp_path / "other_scan0000.edf", dark)
    _edf(tmp_path / "darkend0000.edf", (4 * dark).astype(np.int32))
    _edf(tmp_path / "dark.edf", dark * 999)  # raw darkend takes precedence
    for p in (0, 4):
        _edf(tmp_path / f"ref0000_{p:04}.edf", dark + 100 + 5 * p)
    fields = dict(
        Prefix=prefix,
        TOMO_N=4,
        ScanRange=-180,
        REF_N=1,
        REF_ON=4,
        DARK_N=4,
        Dim_1=5,
        Dim_2=3,
        PixelSize=12.5,
        Distance=130,
    )
    metadata = tmp_path / "renamed.txt"
    metadata.write_text("\n".join(f"{k}={v}" for k, v in fields.items()))
    overrides: LoadOptions = {
        "detector": tj.Detector(5, 3, 0.0125, 0.0125),
        "angles": [0, -45, -90, -135],
    }
    with pytest.raises(ValueError, match="angles="):
        tj.load_frames(metadata)
    with pytest.raises(ValueError, match="angles="):
        tj.load_frames(metadata, detector=overrides["detector"])
    frames = tj.load_frames(metadata, **overrides)
    assert frames.counts.shape == (4, 3, 5)
    np.testing.assert_array_equal(frames.flat_positions, [0, 4])
    np.testing.assert_array_equal(frames.darks, dark[None])
    assert isinstance(frames.counts, FrameStack)
    np.testing.assert_array_equal(
        frames.counts.frames_at(np.array([3, 1])).window(slice(1, 3), slice(2, 5))[:],
        np.asarray(frames.counts)[[3, 1], 1:3, 2:5],
    )
    _check_inspection(metadata, frames, tmp_path / "previews", capsys, missing_angles=True)
    scan = frames.corrected()
    np.testing.assert_allclose(scan.held().projections, 0.2, atol=2e-7)
    np.testing.assert_allclose(scan.detector.du, 0.0125)
    np.testing.assert_array_equal(scan.angles, [0, -45, -90, -135])
    # XML discovery uses content too, without needing the original suffix/name.
    metadata.write_text(
        "<tomodb2><acquisition>"
        + "".join(f"<{k}>{v}</{k}>" for k, v in fields.items())
        + "</acquisition></tomodb2>"
    )
    np.testing.assert_array_equal(tj.load_frames(tmp_path, **overrides).counts[:], frames.counts[:])
    image = tmp_path / f"{prefix}0001.edf"
    image.rename(image.with_suffix(".missing"))
    with pytest.raises(ValueError, match="missing EDF projection 1"):
        tj.load_frames(metadata, **overrides)
    image.with_suffix(".missing").rename(image)
    metadata.write_text(metadata.read_text().replace("<Dim_1>5", "<Dim_1>50"))
    assert "cropped or resized" in validate_dataset(tmp_path)["issues"][0]
    with pytest.raises(ValueError, match="cropped or resized"):
        tj.load_frames(tmp_path)


def _write_bliss_sequence(path, rotation_path):
    """A Bliss dark/flat/projection sequence, its first projection block virtual.

    Returns the projection pixels, which encode each view, row and column.
    """
    rows, cols = np.mgrid[:3, :5]
    pixels = np.stack([20 + 20 * view + 4 * rows + cols for view in range(4)]).astype(np.float32)
    with h5py.File(path, "w") as file:
        file.attrs["default"] = "1.1"
        root = file.create_group("1.1")
        root["title"] = "tomo:fullturn"
        root["technique/scan/tomo_n"] = 4
        root["measurement/scan_numbers"] = [2, 3, 4, 5, 6]
        root["technique/detector/name"] = "camera"
        root["technique/tomoconfig/rotation"] = ["hrsrot"]
        root["technique/tomoconfig/rotation_is_clockwise"] = True
        for key, value, unit in (
            ("optic/sample_pixel_size", [0.01, 0.02], "mm"),
            ("scan/sample_detector_distance", 13, "cm"),
            ("scan/source_sample_distance", 145, "m"),
        ):
            data = root.create_dataset("technique/" + key, data=value)
            data.attrs["unit"] = unit
        for i, key, value in ((2, 2, 10), (3, 1, 110), (4, 0, 60), (5, 1, 110), (6, 0, 60)):
            entry = file.create_group(f"{i}.1")
            entry["technique/image_key"] = key
            camera = pixels[2:] if i == 6 else np.full((2, 3, 5), value)
            entry["measurement/camera"] = camera.astype(np.uint16)
            entry[rotation_path] = np.array([0, np.pi / 4]) + (np.pi / 2 if i == 6 else 0)
            entry[rotation_path].attrs["units"] = "radian"
            entry["instrument/positioners/hrsrot"] = 12345
            entry["instrument/positioners/hrsrot"].attrs["units"] = "degree"
        file["broken_link"] = h5py.ExternalLink("absent.h5", "/entry")
    with h5py.File(path.parent / "pixels.h5", "w") as file:
        file["data"] = pixels[:2]  # the first projection block, external and virtual
    with h5py.File(path, "a") as file:
        del file["4.1/measurement/camera"]
        layout = h5py.VirtualLayout((2, 3, 5), np.float32)
        layout[:] = h5py.VirtualSource("pixels.h5", "data", shape=(2, 3, 5))
        file.create_virtual_dataset("4.1/measurement/camera", layout)
    return pixels


@pytest.mark.parametrize(
    "rotation_path",
    ["measurement/calc_hrsrot", "measurement/hrsrot", "instrument/hrsrot/value"],
)
def test_bliss_raw_sequence_units_keys_and_virtual_pixels(tmp_path, capsys, rotation_path):
    path = tmp_path / "renamed.bin"
    pixels = _write_bliss_sequence(path, rotation_path)
    detector = tj.Detector(5, 3, 0.01, 0.02)
    assert tj.load_frames(path).geometry.detector == detector  # the recorded pitches, middle
    frames = tj.load_frames(path, detector=detector)
    np.testing.assert_array_equal(frames.flat_positions, [0, 0, 2, 2])
    assert isinstance(frames.counts, FrameStack)
    np.testing.assert_array_equal(
        frames.counts.frames_at(np.array([3, 0, 2])).window(slice(1, 3), slice(2, 4))[:],
        pixels[[3, 0, 2], 1:3, 2:4],
    )
    _check_inspection(path, frames, tmp_path / "previews", capsys)
    scan = frames.corrected()
    # Dark 10, flat 110: each view's own pixels, in acquisition order.
    np.testing.assert_allclose(scan.held().projections, -np.log((pixels - 10) / 100), rtol=1e-6)
    np.testing.assert_array_equal(scan.angles, [0, -45, -90, -135])
    assert frames.source is not None
    meta = mapping(frames.source.geometry_metadata["acquisition"])
    assert meta["sample_detector_distance"] == 130
    assert meta["source_sample_distance"] == 145000
    with h5py.File(path, "a") as file:
        for view in (4, 6):
            del file[f"{view}.1/{rotation_path}"]
    with pytest.raises(ValueError, match="angles="):
        tj.load_frames(path, detector=detector)
    tj.load_frames(path, detector=detector, angles=[0, -45, -90, -135])
    with h5py.File(tmp_path / "pixels.h5", "w") as file:
        file["data"] = np.empty((0,), np.float32)
    assert "missing virtual detector pixels" in validate_dataset(path)["issues"][0]
    with pytest.raises(ValueError, match="missing virtual detector pixels"):
        tj.load_frames(path)


def test_pyhst_file_owns_geometry_calibrations_and_projection_sampling(tmp_path):
    shape = (6, 8)
    q = np.arange(48, dtype=np.float32).reshape(shape) / 100
    for i, position in zip((5, 7), (0, 2), strict=True):
        _edf(tmp_path / f"part{i:04}.edf", 10 + (100 + 2 * position) * np.exp(-q))
    _edf(tmp_path / "dark.edf", np.full(shape, 10, np.float32))
    for i in (0, 4):
        _edf(tmp_path / f"refHST{i:04}.edf", np.full(shape, 110 + 2 * i, np.float32))
    path = tmp_path / "renamed.metadata"
    path.write_text(
        "FILE_PREFIX=/old/beamline/part\nNUM_FIRST_IMAGE=5\nNUM_LAST_IMAGE=7\n"
        "FILE_INTERVAL=2\nLENGTH_OF_NUMERICAL_PART=4\nFILE_POSTFIX=.edf\n"
        "NUM_IMAGE_1=8\nNUM_IMAGE_2=6\nIMAGE_PIXEL_SIZE_1=20\nIMAGE_PIXEL_SIZE_2=30\n"
        "ROTATION_AXIS_POSITION=4.2\nANGLE_OFFSET=17\nANGLE_BETWEEN_PROJECTIONS=15\n"
        "START_VOXEL_1=2\nEND_VOXEL_1=7\nSTART_VOXEL_2=1\nEND_VOXEL_2=5\n"
        "START_VOXEL_3=2\nEND_VOXEL_3=4\nOPTIONS={'axis_to_the_center': 'N'}\n"
        "TAKE_LOGARITHM=YES\nSUBTRACT_BACKGROUND=YES\nBACKGROUND_FILE=/old/dark.edf\n"
        "CORRECT_FLATFIELD=YES\nFLATFIELD_CHANGING=YES\nFF_PREFIX=/old/refHST\n"
        "FF_NUM_FIRST_IMAGE=0\nFF_NUM_LAST_IMAGE=4\nFF_FILE_INTERVAL=4\n"
        "FF_LENGTH_OF_NUMERICAL_PART=4\nFF_POSTFIX=.edf\n"
    )
    frames = tj.load_frames(path)
    assert frames.geometry.detector.center == pytest.approx((-0.014, 0))
    grid = frames.geometry.grid
    assert (grid.nx, grid.ny, grid.nz) == (6, 5, 3)
    assert (grid.vx, grid.vy, grid.vz) == pytest.approx((0.02, 0.02, 0.03))
    assert grid.vol_center == pytest.approx((-0.014, -0.044, -0.015))
    np.testing.assert_array_equal(frames.geometry.angles, [17, 32])
    np.testing.assert_array_equal(frames.flat_positions, [0, 4])
    np.testing.assert_array_equal(frames.view_positions, [0, 2])
    np.testing.assert_allclose(
        tj.load(path).held().projections, np.broadcast_to(q, (2, *shape)), atol=2e-7
    )
    path.write_text(path.read_text().replace("'N'", "'Y'"))
    assert tj.load_frames(path).geometry.grid.vol_center == (0, 0, -0.015)
    angle_file = tmp_path / "measured.txt"
    angle_file.write_text("12 28")
    path.write_text(path.read_text() + "ANGLES_FILE=measured.txt\n")
    np.testing.assert_array_equal(tj.load_frames(path).geometry.angles, [12, 28])
    path.write_text(path.read_text() + "MULTIFRAME=2\n")
    with pytest.raises(ValueError, match="single-image EDFs"):
        tj.load_frames(path)
    path.write_text(path.read_text().replace("TAKE_LOGARITHM=YES", "TAKE_LOGARITHM=NO"))
    with pytest.raises(ValueError, match="already logarithmic"):
        tj.load_frames(path)


def _edf_scan(path: Path) -> Path:
    """A four-view SPEC EDF scan whose metadata record the pixel size and no center."""
    dark = np.full((3, 5), 20.25, np.float32)
    for i in range(4):
        _edf(path / f"sample{i:04}.edf", dark + (100 + 5 * (i + 0.5)) * np.exp(-0.2))
    _edf(path / "darkend0000.edf", (4 * dark).astype(np.int32))
    for p in (0, 4):
        _edf(path / f"ref0000_{p:04}.edf", dark + 100 + 5 * p)
    fields = dict(Prefix="sample", TOMO_N=4, ScanRange=-180, REF_N=1, REF_ON=4, DARK_N=4,
                  Dim_1=5, Dim_2=3, PixelSize=12.5, Distance=130)  # fmt: skip
    metadata = path / "scan.txt"
    metadata.write_text("\n".join(f"{k}={v}" for k, v in fields.items()))
    return metadata


@pytest.mark.parametrize("kind", ["bliss", "edf"])
def test_a_file_without_a_recorded_center_loads_it_at_the_middle(kind, tmp_path, monkeypatch):
    # Recorded pixel sizes and no center: the scan loads with the center at the middle of
    # the detector and says the file recorded none; nothing estimates it.
    from tomojax.alignment import api as alignment

    def no_estimate(*_args, **_kwargs):
        raise AssertionError("loading estimated a center")

    monkeypatch.setattr(alignment, "estimate_center_report", no_estimate)
    if kind == "bliss":
        path, angles, pitches = tmp_path / "scan.h5", None, (0.01, 0.02)
        _write_bliss_sequence(path, "measurement/hrsrot")
    else:
        path, angles, pitches = _edf_scan(tmp_path), [0, -45, -90, -135], (0.0125, 0.0125)
    scan = tj.load(path) if angles is None else tj.load_frames(path, angles=angles).corrected()
    assert scan.detector.center == (0.0, 0.0)
    assert (scan.detector.du, scan.detector.dv) == pytest.approx(pitches)
    assert scan.source is not None
    assert scan.source.geometry_metadata["detector_center_status"] == "not_recorded"
    tj.save(tmp_path / "saved.nxs", scan)
    again = tj.load(tmp_path / "saved.nxs")
    assert again.detector == scan.detector
    assert again.source is not None
    assert again.source.geometry_metadata["detector_center_status"] == "not_recorded"


def test_a_collection_file_selects_a_sequence_by_its_prefixed_entry_name(tmp_path):
    # A sample-level Bliss file links each dataset's entries under "<dataset>: <scan>".
    pixels = _write_bliss_sequence(tmp_path / "dataset.h5", "measurement/hrsrot")
    with h5py.File(tmp_path / "dataset.h5") as dataset, h5py.File(tmp_path / "sample.h5", "w") as f:
        for name in dataset:
            if name[0].isdigit():
                f[f"dataset: {name}"] = h5py.ExternalLink("dataset.h5", name)
        f["dataset: 7.1/title"] = "tomo:fullturn"  # a second sequence makes the choice explicit
    with pytest.raises(ValueError, match=r"data_path: \('dataset: 1\.1', 'dataset: 7\.1'\)"):
        tj.load_frames(tmp_path / "sample.h5")
    frames = tj.load_frames(tmp_path / "sample.h5", data_path="dataset: 1.1")
    np.testing.assert_array_equal(frames.counts[:], pixels)
