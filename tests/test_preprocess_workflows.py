"""``tomojax correct``: raw frames to a scan of line integrals, through tj.load_frames."""

from __future__ import annotations

from typing import TYPE_CHECKING

import h5py
import imageio.v3 as iio
import numpy as np
import pytest

from tests._checks import required
import tomojax as tj
from tomojax.cli.main import main
from tomojax.io import load_dataset

from ._helpers import (
    write_angle_csv,
    write_projection_dataset,
    write_raw_nxtomo,
    write_tiff_stack,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.surface


def _preprocess(*args: object) -> int:
    return main(["correct", *(str(a) for a in args)])


def _set_pitches(raw: Path, sizes: tuple[float, float] | None) -> None:
    with h5py.File(raw, "a") as handle:
        detector = handle["entry/instrument/detector"]
        for name, value in zip(
            ("x_pixel_size", "y_pixel_size"), sizes or (None, None), strict=False
        ):
            if name in detector:
                del detector[name]
            if value is not None:
                detector.create_dataset(name, data=np.float32(value)).attrs["units"] = "mm"


@pytest.mark.parametrize("binning", [1, 2])
def test_a_raw_nxtomo_file_becomes_a_scan_that_records_its_corrections(tmp_path, binning):
    write_raw_nxtomo(tmp_path / "raw.nxs")  # sample 5, flat 11, sample 9, dark 1
    out = tmp_path / "scan.nxs"
    assert _preprocess(tmp_path / "raw.nxs", "-o", out, "--binning", binning) == 0
    scan = tj.load(tmp_path / "scan.nxs")
    np.testing.assert_allclose(
        np.asarray(scan.held().projections)[:, 0, 0], -np.log([0.4, 0.8]), rtol=1e-6
    )
    np.testing.assert_allclose(scan.angles, [0.0, 90.0])
    binned = ["binned"] if binning > 1 else []
    assert [c.name for c in scan.corrections] == ["flat_dark", "log", *binned]
    assert scan.detector.nu == 2 // binning and scan.detector.nv == 2 // binning


# The detector of a file that records none: unit pixels, centered.
DETECTOR = ("--pixel-size", 1, "--detector-center", 0, 0)


def test_tiff_frames_with_flats_darks_and_angles(tmp_path: Path) -> None:
    write_tiff_stack(tmp_path / "frames", [5.0, 9.0])
    write_tiff_stack(tmp_path / "flats", [11.0])
    write_tiff_stack(tmp_path / "darks", [1.0])
    write_angle_csv(tmp_path / "angles.csv", [0.0, 90.0])
    out = tmp_path / "scan.nxs"
    common = [
        *DETECTOR,
        "--flats",
        tmp_path / "flats",
        "--angles",
        tmp_path / "angles.csv",
    ]
    assert _preprocess(tmp_path / "frames", "-o", out, *common, "--darks", tmp_path / "darks") == 0
    np.testing.assert_allclose(
        required(load_dataset(out).projections)[:, 0, 0], -np.log([0.4, 0.8]), rtol=1e-6
    )
    # Levels stand in for frames: a flat of 11 everywhere, darks of 1.
    assert _preprocess(tmp_path / "frames", "-o", out, "--force", "--flats", 11, "--darks", 1,
                       "--angles", tmp_path / "angles.csv", *DETECTOR) == 0  # fmt: skip
    np.testing.assert_allclose(
        required(load_dataset(out).projections)[:, 0, 0], -np.log([0.4, 0.8]), rtol=1e-6
    )


@pytest.mark.parametrize("suffix", [".nxs", ".nx", ".data"])
def test_another_scans_file_supplies_its_flats_and_darks(tmp_path: Path, suffix) -> None:
    write_raw_nxtomo(tmp_path / "scan.nxs")  # sample 5, flat 11, sample 9, dark 1
    other = tmp_path / f"other{suffix}"
    write_raw_nxtomo(other)
    with h5py.File(other, "r+") as handle:
        frames = handle["entry/instrument/detector/data"]
        frames[1], frames[3] = 21.0, 3.0  # the other scan's flat and dark
    expected = -np.log([(5 - 3) / (21 - 3), (9 - 3) / (21 - 3)])
    borrowed = tj.load_frames(tmp_path / "scan.nxs", flats=other, darks=other)
    assert len(required(borrowed.flats)) == len(required(borrowed.darks)) == 1
    np.testing.assert_allclose(
        np.asarray(borrowed.corrected().held().projections)[:, 0, 0], expected, rtol=1e-6
    )
    out = tmp_path / "corrected.nxs"
    assert _preprocess(tmp_path / "scan.nxs", "-o", out, "--flats", other, "--darks", other) == 0
    np.testing.assert_allclose(
        required(load_dataset(out).projections)[:, 0, 0], expected, rtol=1e-6
    )


@pytest.mark.parametrize(("role", "missing"), [("flats", "flat"), ("darks", "dark")])
@pytest.mark.parametrize(
    "layout", ["key", "angles", "exchange", "projections", "sibling", "nxtomo", "legacy"]
)
def test_a_scan_missing_the_requested_calibration_cannot_donate_samples(
    tmp_path, role, missing, layout
):
    source, donor = tmp_path / "scan.nxs", tmp_path / "donor.h5"
    write_raw_nxtomo(source)
    paths = {
        "exchange": "exchange/data",
        "projections": "entry/data/projections",
        "nxtomo": "entry0000/instrument/detector/data",
        "legacy": "entry/instrument/detector/data",
    }
    with h5py.File(donor, "w") as file:
        file[paths.get(layout, "data")] = np.full((2, 2, 2), 5)
        if layout == "nxtomo":
            file["entry0000/definition"] = "NXtomo"
        if layout == "legacy":
            file["entry"].attrs["definition"] = "NXtomo"
            file.create_group("entry/geometry").attrs["type"] = "parallel"
        if layout == "key":
            file["image_key"] = [0, 2 if role == "flats" else 1]
        if layout == "angles":
            file["rotation_angle"] = [0, 90]
        if layout == "sibling":
            file["data_dark" if role == "flats" else "data_white"] = np.ones((1, 2, 2))
    with pytest.raises(ValueError, match=f"donor.h5.*no {missing} frames"):
        tj.load_frames(source, **{role: donor})


@pytest.mark.parametrize("layout", ["bare", "labelled", "exchange", "exchange_fields_only"])
def test_separate_calibration_stacks_supply_all_their_frames(tmp_path, layout):
    source = tmp_path / "scan.nxs"
    write_raw_nxtomo(source)
    flats, darks = tmp_path / "flat.h5", tmp_path / "dark.h5"
    for path, name, levels in ((flats, "data_white", [19, 21]), (darks, "data_dark", [1, 3])):
        with h5py.File(path, "w") as file:
            if layout == "exchange":
                file["exchange/data"] = np.zeros((1, 2, 2))  # never a calibration
            if layout == "labelled":
                file["image_key"] = [1, 1] if name == "data_white" else [2, 2]
            file[f"exchange/{name}" if layout.startswith("exchange") else "data"] = np.broadcast_to(
                np.asarray(levels)[:, None, None], (2, 2, 2)
            )
    scan = tj.load(source, flats=flats, darks=darks)
    np.testing.assert_allclose(scan.held().projections[:, 0, 0], -np.log([3 / 18, 7 / 18]))


@pytest.mark.parametrize("omitted", ["--flats", "--angles"])
def test_tiff_frames_need_flats_and_angles(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], omitted: str
) -> None:
    write_tiff_stack(tmp_path / "frames", [5.0, 9.0])
    write_tiff_stack(tmp_path / "flats", [11.0])
    write_angle_csv(tmp_path / "angles.csv", [0.0, 90.0])
    args = [
        *DETECTOR,
        "--flats",
        tmp_path / "flats",
        "--angles",
        tmp_path / "angles.csv",
    ]
    del args[args.index(omitted) : args.index(omitted) + 2]
    assert _preprocess(tmp_path / "frames", "-o", tmp_path / "scan.nxs", *args) == 1
    assert ("No flat fields" if omitted == "--flats" else "angles") in capsys.readouterr().err
    assert not (tmp_path / "scan.nxs").exists()


def test_detector_comes_from_the_record_or_an_explicit_override(tmp_path: Path) -> None:
    # Recorded pitches with no detector give those pitches and the middle; none give pixel
    # units; --pixel-size and --detector-center replace either.
    write_raw_nxtomo(tmp_path / "raw.nxs")
    for i, sizes in enumerate(((0.5, 0.75), None)):
        _set_pitches(tmp_path / "raw.nxs", sizes)
        out = tmp_path / f"scan{i}.nxs"
        assert _preprocess(tmp_path / "raw.nxs", "-o", out) == 0
        du, dv = sizes or (1.0, 1.0)
        assert tj.load(out).detector == tj.Detector(2, 2, du, dv)
        assert (required(tj.load(out).source).geometry_metadata.get("length_unit") == "pixel") == (
            sizes is None
        )
        out = tmp_path / f"configured{i}.nxs"
        assert _preprocess(tmp_path / "raw.nxs", "-o", out, *DETECTOR) == 0
        assert tj.load(out).detector == tj.Detector(2, 2, 1, 1)


def test_views_and_a_detector_block(tmp_path: Path) -> None:
    from tomojax.io.api import NXTomoMetadata, save_nxtomo

    counts = np.broadcast_to(np.array([5, 11, 9, 1], np.uint16)[:, None, None], (4, 2, 2))
    save_nxtomo(
        str(tmp_path / "raw.nxs"),
        counts,
        metadata=NXTomoMetadata(
            angles=np.array([0, 0, 90, 0]),
            image_key=np.array([0, 1, 0, 2]),
            detector=tj.Detector(2, 2, 2, 3, (10, 20)),
        ),
    )
    out = tmp_path / "part.nxs"
    assert _preprocess(tmp_path / "raw.nxs", "-o", out, "--views", "1", "--crop", "0:1,0:1") == 0
    scan = tj.load(out)
    np.testing.assert_allclose(np.asarray(scan.held().projections), [[[-np.log(0.8)]]], rtol=1e-6)
    np.testing.assert_allclose(scan.angles, [90.0])
    assert (scan.detector.nu, scan.detector.nv, scan.detector.center) == (1, 1, (9.0, 18.5))
    del scan  # Release the open destination before checking the out-of-bounds view range.
    assert _preprocess(tmp_path / "raw.nxs", "-o", out, "--force", "--views", "0:3") == 1


@pytest.mark.parametrize("rings", [False, True])
def test_steps_from_the_command_line(tmp_path: Path, rings: bool) -> None:
    views, nv, nu = 40, 3, 64
    u = np.arange(nu)[None, None, :]
    center = 32 + 12 * np.sin(np.linspace(0, 2 * np.pi, views))[:, None, None]
    truth = 2.0 * np.maximum(0.0, 1.0 - ((u - center) / 18.0) ** 2) * np.ones((1, nv, 1))
    gain = np.ones(nu)
    gain[[10, 31]] = [0.97, 1.03]  # pixels the flats do not describe
    (tmp_path / "frames").mkdir()
    for i, image in enumerate(1000.0 * np.exp(-truth) * gain):
        iio.imwrite(tmp_path / "frames" / f"p_{i:03d}.tif", image.astype(np.float32))
    write_angle_csv(tmp_path / "angles.csv", list(np.linspace(0.0, 360.0, views, endpoint=False)))
    out = tmp_path / "scan.nxs"
    assert _preprocess(tmp_path / "frames", "-o", out, "--darks", 0, "--flats", 1000, "--angles", tmp_path / "angles.csv",
                       "--zingers", *(["--rings"] if rings else []),
                       "--reject-views", *DETECTOR) == 0  # fmt: skip
    scan = tj.load(out)
    names = [c.name for c in scan.corrections]
    if rings:
        assert scan.corrections[3].settings == {"mirror_axis": (nu - 1) / 2, "views": 512}
        names.remove("rings")
    assert names == ["flat_dark", "zingers", "log", "reject_views"]
    assert np.isfinite(np.asarray(scan.held().projections)).all()


def test_correct_on_a_dataset_takes_only_its_line_integral_steps(tmp_path, capsys):
    # A saved scan holds line integrals: steps on them apply, and a step on transmission,
    # which must run before the log, is refused with what to run instead.
    write_projection_dataset(tmp_path / "scan.nxs")
    out = tmp_path / "corrected.nxs"
    assert _preprocess(tmp_path / "scan.nxs", "-o", out, "--rings", "--views", "0:2") == 0
    assert [c.name for c in tj.load(out).corrections][-2:] == ["selected", "rings"]
    assert _preprocess(tmp_path / "scan.nxs", "-o", tmp_path / "z.nxs", "--zingers") == 1
    assert "acts on transmission" in capsys.readouterr().err
    assert not (tmp_path / "z.nxs").exists()


def test_inspect_lists_the_corrections(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_raw_nxtomo(tmp_path / "raw.nxs")
    assert _preprocess(tmp_path / "raw.nxs", "-o", tmp_path / "scan.nxs") == 0
    _ = capsys.readouterr()
    main(["inspect", str(tmp_path / "scan.nxs")])
    assert "applied: flat_dark(flats=1, darks=1, flat_sets=1), log(epsilon=1e-06)" in (
        capsys.readouterr().out
    )
