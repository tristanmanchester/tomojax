"""Exercise Studio's correction slice comparison through the production worker."""

import numpy as np
import pytest

import tomojax as tj

from . import test_worker_adapters
from .test_worker_adapters import output

worker = test_worker_adapters.worker

pytestmark = pytest.mark.surface


def test_correction_slice_compares_reconstructed_line_integrals(worker, tmp_path):
    from tomojax.corrections import Rings

    grid = tj.Grid(24, 24, 6, 1, 1, 1)
    geometry = tj.ParallelGeometry(grid, tj.Detector(24, 6, 1, 1), np.arange(24) * 7.5)
    data = np.random.default_rng(8).uniform(0, 1, (24, 6, 24)).astype("f")
    data[:, :, 8] += 2
    path = tmp_path / "rings.nxs"
    tj.save(path, tj.Scan(data, geometry))
    result = output(
        worker(
            "correction_preview",
            source=dict(type="path", path=str(path)),
            rows=[1, 2],
            binning=2,
            corrections=[dict(type="Rings")],
            reconstruct_slice=True,
        )
    )["value"]
    scan = tj.load(path)
    planes = []
    for key, item in (("before", scan), ("after", scan.corrected(Rings()))):
        descriptor = result[key]
        assert [axis["name"] for axis in descriptor["axes"]] == ["y", "x"]
        binned = item.binned(2)
        index = binned.grid.nz // 2
        assert descriptor["fixed"][0]["index"] == index
        plane = np.load(descriptor["storage"]["path"])
        np.testing.assert_allclose(
            plane,
            tj.reconstruct(binned, grid=binned.grid).volume[index],
            atol=1e-5,
        )
        planes.append(plane)
    assert not np.allclose(*planes)


def test_raw_slice_before_correction_uses_flat_and_dark_fields(worker, tmp_path):
    import h5py

    angles = np.arange(18) * 10.0
    counts = np.random.default_rng(15).integers(60, 120, (18, 5, 12), dtype=np.uint16)
    path = tmp_path / "raw.h5"
    with h5py.File(path, "w") as file:
        file["exchange/data"] = counts
        file["exchange/theta"] = angles
    detector = tj.Detector(12, 5, 1, 1)
    geometry = tj.ParallelGeometry(tj.Grid(12, 12, 5, 1, 1, 1), detector, angles)
    handle = output(
        worker(
            "open",
            kind="frames",
            path=str(path),
            flats=160,
            darks=12,
            geometry=dict(kind="parallel"),
            detector=dict(nu=12, nv=5, du=1, dv=1),
        )
    )["value"]["handle"]
    result = output(
        worker(
            "correction_preview",
            source=dict(type="member", handle=handle, member="self"),
            rows=[2, 3],
            reconstruct_slice=True,
        )
    )["value"]
    reference = tj.Scan(-np.log((counts.astype("f") - 12) / (160 - 12)), geometry)
    expected = tj.reconstruct(reference, grid=reference.grid).volume[2]
    for side in ["before", "after"]:
        np.testing.assert_allclose(np.load(result[side]["storage"]["path"]), expected, atol=1e-5)


def _raw_band_file(tmp_path, *, views=36):
    """A raw NXtomo stack whose slices differ, with flats and darks in the same stack."""
    import h5py

    rows, cols = 20, 24
    angles = np.arange(views) * 5.0
    grid = tj.Grid(cols, cols, rows, 1, 1, 1)
    geometry = tj.ParallelGeometry(grid, tj.Detector(cols, rows, 1, 1), angles)
    volume = np.zeros(grid.shape, np.float32)
    for z in range(rows):
        volume[z, 4 + z // 3 : 12 + z // 3, 6:16] = 0.02 * (1 + z)
    counts = (1000 * np.exp(-np.asarray(tj.project(geometry, volume)))).astype(np.uint16)
    counts[:, :, 7] = counts[:, :, 7] * 0.9  # a column that rings
    flat = np.full((3, rows, cols), 1000, np.uint16)
    dark = np.full((3, rows, cols), 10, np.uint16)
    path = tmp_path / "raw-band.nxs"
    with h5py.File(path, "w") as file:
        file["entry/definition"] = "NXtomo"
        detector = file.create_group("entry/instrument/detector")
        detector["data"] = np.concatenate([dark, flat, counts])
        detector["image_key"] = np.r_[[2] * 3, [1] * 3, [0] * views]
        angle = file.create_dataset("entry/sample/rotation_angle", data=np.r_[np.zeros(6), angles])
        angle.attrs["units"] = "degree"
    return path


@pytest.mark.parametrize("index", [0, 9, 19])
def test_previews_of_raw_frames_correct_only_the_rows_they_need(worker, tmp_path, index):
    from tomojax.corrections import Rings

    path = _raw_band_file(tmp_path)
    handle = output(worker("open", kind="frames", path=str(path)))["value"]["handle"]
    frames_ref = dict(type="member", handle=handle, member="self")
    # Checking a reconstruction of raw frames needs only their layout.
    assert (
        output(worker("validate", operation=dict(type="reconstruct", source=frames_ref)))["value"][
            "type"
        ]
        == "validated"
    )
    expected = tj.reconstruct(tj.load_frames(path).corrected(Rings()), method="fbp")
    plane = output(
        worker(
            "slice",
            source=frames_ref,
            axis="z",
            index=index,
            method="fbp",
            corrections=[dict(type="Rings")],
        )
    )["value"]
    # The plane keeps its place in the scan's grid.
    fixed = plane["plane"]["fixed"][0]
    assert fixed["index"] == index
    assert fixed["coordinate"] == pytest.approx(index - (expected.grid.nz - 1) / 2)
    np.testing.assert_allclose(
        np.load(plane["plane"]["storage"]["path"]), expected.volume[index], atol=1e-4
    )
    sweep = output(
        worker(
            "center_sweep",
            source=frames_ref,
            axis="z",
            index=index,
            centers=[0.0, 1.5],
            method="fbp",
            corrections=[dict(type="Rings")],
        )
    )["value"]
    assert sweep["planes"]["fixed"][0]["index"] == index
    planes = np.load(sweep["planes"]["storage"]["path"])
    assert planes.shape[0] == 2
    np.testing.assert_allclose(planes[0], expected.volume[index], atol=1e-4)


def test_align_preview_of_raw_frames_aligns_the_corrected_binned_copy(worker, tmp_path):
    from tomojax.corrections import Rings

    path = _raw_band_file(tmp_path)
    corrected = tmp_path / "corrected.nxs"
    tj.save(corrected, tj.load_frames(path).corrected(Rings()))
    handle = output(worker("open", kind="frames", path=str(path)))["value"]["handle"]
    planes = {}
    for name, source, corrections in [
        ("raw", dict(type="member", handle=handle, member="self"), [dict(type="Rings")]),
        ("corrected", dict(type="path", path=str(corrected)), []),
    ]:
        value = output(
            worker(
                "align_preview",
                source=source,
                fit=["center"],
                binning=2,
                corrections=corrections,
            )
        )["value"]
        assert value["before"]["shape"] == [12, 12]
        planes[name] = {
            side: np.load(value[side]["storage"]["path"]) for side in ("before", "after")
        }
    for side in ("before", "after"):
        np.testing.assert_allclose(planes["raw"][side], planes["corrected"][side], atol=1e-4)


def test_frame_preview_keeps_native_view_and_per_frame_steps(worker, tmp_path):
    from tomojax.corrections import Zingers

    path = _raw_band_file(tmp_path)
    frames = tj.load_frames(path)
    handle = output(worker("open", kind="frames", path=str(path)))["value"]["handle"]
    value = output(
        worker(
            "correction_preview",
            source=dict(type="member", handle=handle, member="self"),
            rows=[0, 20],
            view=7,
            paired=True,
            corrections=[dict(type="Zingers"), dict(type="Rings")],
        )
    )["value"]
    expected = frames.corrected(Zingers())
    np.testing.assert_array_equal(np.load(value["views"]["storage"]["path"]), [7])
    np.testing.assert_array_equal(np.load(value["before"]["storage"]["path"]), frames.counts[7:8])
    np.testing.assert_allclose(
        np.load(value["after"]["storage"]["path"]), expected.projections[7:8], atol=1e-5
    )


def test_banded_recipe_checks_the_recorded_raw_measurements(worker, tmp_path):
    import json

    import h5py

    from tomojax.corrections import Rings

    raw = _raw_band_file(tmp_path, views=72)
    opening = dict(type="open", kind="frames", path=str(raw))
    handle = output(worker("open", kind="frames", path=str(raw)))["value"]["handle"]
    source = dict(type="member", handle=handle, member="self")
    volume = tmp_path / "volume.nxs"
    corrections = [dict(type="Rings")]
    run = dict(
        type="reconstruct_slabs",
        method="fourier",
        alignment=dict(type="align", method="opposite-views", fit=["center"]),
        path=str(volume),
        source=source,
        corrections=corrections,
    )
    output(worker("validate", operation=run))
    output(worker("run", operation=run))
    scan = tj.load_frames(raw).corrected(Rings())
    aligned = tj.align(scan, fit="center", method="opposite-views").scan
    expected = tj.reconstruct(aligned, method="fourier")
    saved = tj.load_reconstruction(volume)
    assert saved.scan is None
    np.testing.assert_allclose(saved.geometry.detector.center, aligned.detector.center, atol=0.01)
    np.testing.assert_allclose(saved.volume, expected.volume, atol=0.001 * np.ptp(expected.volume))
    with h5py.File(volume) as f:
        record = json.loads(f["entry/record"][()])
        assert [c["name"] for c in record["geometry"]["meta"]["corrections"]] == [
            c.name for c in scan.corrections
        ]
    handle = output(worker("open", kind="reconstruction", path=str(volume)))["value"]["handle"]
    checked = output(
        worker(
            "check_volume",
            source=dict(type="member", handle=handle, member="self"),
            acquisition=opening,
            correct=dict(type="correct", corrections=corrections),
        )
    )["value"]
    np.testing.assert_allclose(
        np.load(checked["measured"]["storage"]["path"]), scan.projections, atol=1e-5
    )
    predicted = tj.project(aligned.geometry, saved.volume, grid=saved.grid)
    np.testing.assert_allclose(
        np.load(checked["predicted"]["storage"]["path"]),
        predicted.reshape(scan.projections.shape),
        atol=1e-5,
    )


@pytest.mark.parametrize(("step", "banded"), [("Rings", True), ("Zingers", False)])
def test_recipe_job_publishes_the_volume_from_its_supported_route(worker, tmp_path, step, banded):
    import json
    import time

    import h5py

    raw = _raw_band_file(tmp_path)
    directory = tmp_path / "jobs" / "run"
    source = dict(type="member", handle="run.open", member="self")
    settings = dict(corrections=[dict(type=step)])
    recon = dict(type="reconstruct", method="fourier")
    script = [
        dict(id="run.open", command=dict(type="open", path=str(raw), kind="frames")),
        dict(
            id="run.correct",
            command=dict(type="run", operation=dict(type="correct", source=source, **settings)),
            slabs=dict(type="reconstruct_slabs", source=source, method="fourier", **settings),
        ),
        dict(
            id="run.result",
            command=dict(
                type="run", operation=dict(**recon, source={**source, "handle": "run.correct"})
            ),
        ),
    ]
    output(worker("submit", directory=str(directory), script=script))
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        job = output(worker("job", directory=str(directory), offset=0))
        if job["state"] not in ("running", "queued", "starting"):
            break
        time.sleep(0.1)
    assert job["state"] == "completed", job
    receipt = json.loads((directory / "result/receipt.json").read_text())
    assert receipt["product"] == "reconstruction"
    assert receipt["method"] == "fourier"
    assert "volume" in receipt["arrays"]
    with h5py.File(receipt["path"]) as f:
        assert "data" not in f["entry/instrument/detector"]
        record = json.loads(f["entry/record"][()])
        assert step.lower() in [c["name"] for c in record["geometry"]["meta"]["corrections"]]
    lines = (directory / "replies.jsonl").read_text().splitlines()
    ran_correct = any(json.loads(line).get("request") == "run.correct" for line in lines)
    assert ran_correct != banded
