"""Feature handles: masks made from shapes, seeds and bands, outlined and reused."""

import sys

import numpy as np
import pytest

from tests._checks import mapping, required, sequence
from tests.test_mcp_marks import images
from tests.test_mcp_python import python
from tests.test_mcp_stdio import connection

pytestmark = pytest.mark.surface

CYAN = (0, 229, 255)
BLOCK = (slice(8, 14), slice(10, 18), slice(12, 22))  # value 1 plus noise, background 0


def feature(c, **arguments):
    reply = c.rpc("tools/call", {"name": "feature", "arguments": arguments})["result"]
    assert not reply["isError"], reply
    return reply["structuredContent"]


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    with connection(tmp_path_factory.mktemp("features")) as c:
        made = python(
            c,
            """sim = tj.simulate(size=24, n_views=12)
rng = np.random.default_rng(3)
volume = rng.normal(0, 0.05, (24, 24, 24)).astype(np.float32)
volume[8:14, 10:18, 12:22] += 1
other = volume[::-1].copy()
small = tj.simulate(size=20, n_views=12).scan.geometry
[register(tj.Reconstruction(volume, sim.scan.geometry, "fbp", {})),
 register(tj.Reconstruction(other, sim.scan.geometry, "fbp", {})),
 register(tj.Reconstruction(volume[:20, :20, :20], small, "fbp", {}))]""",
        )["value"]
        yield c, made


@pytest.mark.parametrize(
    ("recipe", "voxels"),
    [
        ({"type": "box", "corners": [[2, 3, 4], [4, 6, 8]]}, 3 * 4 * 5),
        # Lattice points within radius 2: 1 + 6 + 12 + 8 + 6.
        ({"type": "sphere", "at": [12, 12, 12], "radius": 2}, 33),
        # A five-pixel disc across z over four planes.
        ({"type": "cylinder", "at": [0, 12, 12], "radius": 1, "axis": "z", "extent": [2, 5]}, 20),
        # A 4 x 4 square across z (edges included) over two planes.
        (
            {"type": "prism", "points": [[0, 2, 2], [0, 2, 5], [0, 5, 5], [0, 5, 2]], "axis": "z"}
            | {"extent": [0, 1]},
            32,
        ),
    ],
)
def test_shapes_cover_the_voxels_they_describe(session, recipe, voxels):
    c, (volume, _, _) = session
    made = feature(c, source=volume, recipe=recipe)
    assert made["kind"] == "feature" and made["voxels"] == voxels
    assert made["name"] == recipe["type"] and made["members"] == {"mask": made["handle"] + ".mask"}
    count = python(c, f"int(handles[{made['handle']!r}].mask.sum())")["value"]
    assert count == voxels


def test_a_seed_grows_into_the_block_and_a_band_surrounds_it(session):
    c, (volume, other, _) = session
    block = feature(
        c, source=volume, recipe={"type": "seeded", "seeds": [[10, 14, 16]]}, name="block"
    )
    assert block["name"] == "block" and block["bounds"] == [[8, 14], [10, 18], [12, 22]]
    # A three-sigma band leaves out about 0.3% of the block's noisy voxels.
    assert 0.99 * 480 <= block["voxels"] <= 480
    assert abs(block["mean"] - 1) < 0.02 and 0.03 < block["std"] < 0.07
    assert 0.03 < block["recipe"]["noise"] < 0.07  # the noise the volume was made with
    # Bands around an exact box, so the counts follow from its faces.
    box = feature(c, source=volume, recipe={"type": "box", "corners": [[8, 10, 12], [13, 17, 21]]})
    shell = feature(c, source=volume, recipe={"type": "band", "feature": box["handle"], "outer": 1})
    # Voxels one step from a face: 2 (8 x 10) + 2 (6 x 10) + 2 (6 x 8).
    assert shell["voxels"] == 2 * (80 + 60 + 48) and abs(shell["mean"]) < 0.02
    rim = feature(
        c, source=volume, recipe={"type": "band", "feature": box["handle"], "inner": -1, "outer": 0}
    )
    assert rim["voxels"] == 6 * 8 * 10 - 4 * 6 * 8 and rim["recipe"]["feature"] == "box"
    deep = feature(
        c, source=volume, recipe={"type": "band", "feature": box["handle"], "inner": -2, "outer": 0}
    )
    assert deep["voxels"] == 6 * 8 * 10 - 2 * 4 * 6

    # Outline the block on two planes of the volume, and on a second volume on the same grid.
    for source, axis in ((volume, "z"), (volume, "x"), (other, "z")):
        index = {"z": 11, "x": 16}[axis] if source == volume else 12
        reply = c.call("view", source=source, axis=axis, index=index, features=[block["handle"]])
        assert not reply["isError"], reply
        assert reply["structuredContent"]["features"] == [
            {"handle": block["handle"], "color": "cyan"}
        ]
        cyan = (images(reply)[0] == CYAN).all(axis=2)
        assert cyan.sum() > 40, (source, axis)
    off = c.call("view", source=volume, axis="z", index=20, features=[block["handle"]])
    assert not (images(off)[0] == CYAN).all(axis=2).any()  # the plane misses the block


def test_python_round_trip_and_grid_checks(session):
    c, (volume, other, small) = session
    box = feature(c, source=volume, recipe={"type": "box", "corners": [[8, 10, 12], [13, 17, 21]]})
    out = python(
        c,
        f"""mask = handles[{box["handle"]!r}].mask
again = register_feature(mask, like={other!r}, name="copy")
report = view({volume!r}, axis="y", index=14, features=[{box["handle"]!r}],
              marks=[{{"type": "point", "at": [10, 14, 16]}}])
# A feature registered in this call can be shown before the call publishes it.
same_call = view({other!r}, axis="y", index=14, features=[again])
assert handles[again].inside.sum() == 480  # handles sees it before it is published
[again, report]""",
    )
    again, report = out["value"]
    assert again in out["handles"] and out["handles"][again]["voxels"] == 6 * 8 * 10
    assert out["handles"][again]["name"] == "copy"
    assert report[0]["panels"][0]["drawn"] and abs(report[0]["panels"][0]["value"] - 1) < 0.2
    same = python(
        c, f"bool(np.array_equal(handles[{again!r}].mask, handles[{box['handle']!r}].mask))"
    )
    assert same["value"] is True
    reply = c.call("view", source=small, features=[box["handle"]])
    assert reply["isError"] and "grid" in reply["content"][0]["text"]
    not_feature = c.call("view", source=volume, features=[other])
    assert not_feature["isError"] and "not a feature" in not_feature["content"][0]["text"]
    wrong = c.rpc(
        "tools/call",
        {
            "name": "feature",
            "arguments": {
                "source": volume,
                "recipe": {"type": "sphere", "at": [1, 2], "radius": 1},
            },
        },
    )["result"]
    assert wrong["isError"] and "3 array indices (z, y, x)" in wrong["content"][0]["text"]


def test_features_on_saved_volumes_member_ids_and_scans(session, tmp_path):
    c, (volume, _, _) = session
    saved = tmp_path / "saved.nxs"
    assert not c.call("save", source=volume, path=str(saved))["isError"]
    # A saved volume is read through its slicing interface.
    box = feature(
        c, source=str(saved), recipe={"type": "box", "corners": [[8, 10, 12], [13, 17, 21]]}
    )
    assert box["voxels"] == 480 and abs(box["mean"] - 1) < 0.02
    seeded = feature(c, source=str(saved), recipe={"type": "seeded", "seeds": [[10, 14, 16]]})
    assert seeded["bounds"] == [[8, 14], [10, 18], [12, 22]]
    out = python(
        c,
        f"""made = register_feature(handles[{box["handle"]!r}].mask, like={volume + ".volume"!r})
report = view({volume + ".volume"!r}, axis="z", index=10, features=[made])
sim = tj.simulate(size=12, n_views=8).scan
scan = register(sim)
on_scan = register_feature(np.ones(sim.projections.shape, bool), like=sim)
[made, on_scan, scan]""",
    )
    made, on_scan, scan = out["value"]
    # The member ID keeps the volume's own axes, not axis0..axis2.
    axes = python(c, f"[a.name for a in handles[{made!r}].registration.axes]")["value"]
    assert axes == ["z", "y", "x"]
    # A feature made from an object of this call owns its view coordinates.
    c.call("control", action="close", target=scan)
    shown = c.call("view", source=on_scan, mode="projection", index=3)
    assert not shown["isError"], shown["content"][0]["text"]
    assert any("view[3]" in label for label in shown["structuredContent"]["panels"][0]["labels"])


def test_features_on_a_diamond_size_volume_touch_only_their_windows(tmp_path):
    from numpy.lib.format import open_memmap

    path = tmp_path / "large.npy"
    shape = (2160, 2560, 2560)  # 56.6 GB of float32, stored sparsely
    large = open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
    large[1000:1040, 1200:1260, 1300:1380] = 1
    large.flush()
    del large
    with connection(tmp_path) as c:
        recipe = {"type": "seeded", "seeds": [[1020, 1230, 1340]]}
        block = feature(
            c, source=str(path), recipe=recipe | {"tolerance_unit": "value"} | {"tolerance": 0.5}
        )
        assert block["voxels"] == 40 * 60 * 80 and block["mean"] == 1
        assert block["bounds"] == [[1000, 1040], [1200, 1260], [1300, 1380]]
        shell = feature(
            c, source=str(path), recipe={"type": "band", "feature": block["handle"], "outer": 1}
        )
        assert shell["voxels"] == 2 * (60 * 80 + 40 * 80 + 40 * 60) and shell["mean"] == 0
        ball = feature(
            c, source=str(path), recipe={"type": "sphere", "at": [1020, 1230, 1340], "radius": 2}
        )
        assert ball["voxels"] == 33
        saved = tmp_path / "bounded-mask.nxs"
        assert not c.call("save", source=block["handle"], path=str(saved))["isError"]
        import h5py

        with h5py.File(saved) as file:
            mask = file["entry/masks/seeded/data"]
            assert mask.shape == shape and mask[999, 1200, 1300] == 0
            assert mask[1000, 1200, 1300] == mask[1039, 1259, 1379] == 1
            assert mask.chunks is not None
            touched = np.prod(
                [
                    (stop - 1) // chunk - start // chunk + 1
                    for (start, stop), chunk in zip(block["bounds"], mask.chunks, strict=True)
                ]
            )
            assert mask.id.get_num_chunks() == touched
        shown = c.call(
            "view",
            source=str(path),
            axis="axis0",
            index=1020,
            roi=[[0, 2160], [1150, 1310], [1250, 1430]],
            features=[block["handle"], shell["handle"]],
        )
        assert not shown["isError"], shown["content"][0]["text"]
        assert (images(shown)[0] == CYAN).all(axis=2).sum() > 40
        peak = python(c, "import resource\nresource.getrusage(resource.RUSAGE_SELF).ru_maxrss")
        peak_bytes = peak["value"] if sys.platform == "darwin" else peak["value"] * 1024
        assert peak_bytes < 4 << 30


def test_a_feature_saves_reopens_and_exports(session, tmp_path):
    import h5py
    import tifffile

    c, (volume, _, _) = session
    box = feature(
        c,
        source=volume,
        name="sample/block",
        recipe={"type": "box", "corners": [[8, 10, 12], [13, 17, 21]]},
    )
    path = tmp_path / "block.h5"
    saved = c.call("save", source=box["handle"], path=str(path))
    assert not saved["isError"], saved["content"][0]["text"]
    with h5py.File(path) as file:
        field = file["/entry/masks/sample%2Fblock/data"]
        assert field.compression == "gzip" and field.dtype == np.uint8
        mask = field[...]
    import tomojax as tj

    record = tj.inspect(path)["record"]
    assert record is not None
    assert mapping(record["feature"])["name"] == "sample/block"
    assert mapping(record["feature"])["recipe"] == box["recipe"]
    assert mapping(record["provenance"])["lineage"]["operation"] == "save"
    assert mapping(record["arrays"])["mask"]["path"] == "/entry/masks/sample%2Fblock/data"
    assert mask.shape == (24, 24, 24) and mask.sum() == 480 and mask[8:14, 10:18, 12:22].all()
    preview = c.call("inspect", path=str(path), preview=True)
    assert not preview["isError"], preview
    (plane,) = images(preview)
    np.testing.assert_array_equal(plane[..., 0] > 0, mask[len(mask) // 2])
    reopened = c.call("open", path=str(path), kind="feature")["structuredContent"]
    assert reopened["kind"] == "feature" and reopened["voxels"] == 480
    assert reopened["name"] == "sample/block" and reopened["bounds"] == box["bounds"]
    assert reopened["recipe"] == box["recipe"]
    copy = tmp_path / "again.nxs"
    assert not c.call("save", source=reopened["handle"], path=str(copy))["isError"]
    assert sequence(required(tj.inspect(copy)["record"])["history"])[-1] == record["provenance"]
    shown = c.call("view", source=volume, axis="z", index=10, features=[reopened["handle"]])
    assert (images(shown)[0] == CYAN).all(axis=2).sum() > 40
    exported = c.call("export", source=box["handle"], path=str(tmp_path / "slices"))
    assert not exported["isError"], exported["content"][0]["text"]
    slices = sorted((tmp_path / "slices").glob("*.tif"))
    assert len(slices) == 24
    assert tifffile.imread(slices[10]).sum() == 8 * 10 and tifffile.imread(slices[0]).sum() == 0
    wrong = c.call("save", source=box["handle"], path=str(tmp_path / "block.tif"))
    assert wrong["isError"] and ".h5" in wrong["content"][0]["text"]


def test_a_malformed_recipe_gets_the_shape_to_send(session):
    c, (volume, _, _) = session
    calls = {
        "missing": {"source": volume},
        "untyped": {"source": volume, "recipe": {"seeds": [[1, 2, 3]]}},
        "misnamed": {"source": volume, "recipe": {"type": "seeded", "seed": [1, 2, 3]}},
    }
    hints = {}
    for key, arguments in calls.items():
        reply = c.rpc("tools/call", {"name": "feature", "arguments": arguments})["result"]
        assert reply["isError"]
        hints[key] = reply["structuredContent"]["next"]
    for hint in (hints["missing"], hints["untyped"]):
        assert hint.startswith('Give recipe as {type: "box", corners: ')
        assert all(f'type: "{t}"' in hint for t in ("sphere", "cylinder", "prism", "band"))
    # Naming the type narrows the hint to that recipe.
    assert hints["misnamed"] == (
        'Give recipe as {type: "seeded", seeds: [[number, ...], ...], tolerance?: number, '
        'tolerance_unit?: "noise" | "value", smoothing?: number, max_radius?: number}.'
    )


def test_save_names_the_suffixes_it_writes(session, tmp_path):
    c, (volume, _, _) = session
    reply = c.call("save", source=volume, path=str(tmp_path / "volume.tj"))
    assert reply["isError"]
    assert reply["structuredContent"]["message"] == (
        "cannot save to volume.tj: give a path ending in .h5, .hdf, .hdf5, .nx, .nxs"
    )


def test_equal_shapes_need_registered_coordinates(tmp_path):
    with connection(tmp_path) as c:
        made = python(
            c,
            """
import runpy
from importlib.resources import files
scores = runpy.run_path(str(files("tomojax") / "skill/tomojax/scripts/feature_scores.py"))["scores"]
def make(x=0., pitch=1., unit="mm"):
    grid = tj.Grid(7, 7, 7, pitch, 1., 1., vol_origin=(x, 0, 0))
    geometry = tj.ParallelGeometry(grid, tj.Detector(7, 7, 1., 1.), [0, 90])
    pixels = np.indices(grid.shape).sum(0).astype("f4")
    return register(tj.Reconstruction(pixels, geometry, "fbp", {}, length_unit=unit))
[make(), make(x=100.), make(pitch=2.), make(unit="um"), make(x=0.5e-6)]
""",
        )["value"]
        volume, shifted, stretched, microns, rounded = made
        box = feature(c, source=volume, recipe={"type": "box", "corners": [[3, 3, 3]] * 2})
        band = {"type": "band", "feature": box["handle"], "outer": 1}
        assert feature(c, source=rounded, recipe=band)["mean"] == 9
        for target, reason in [(shifted, "origin"), (stretched, "pitch"), (microns, "units")]:
            replies = [
                c.call("feature", source=target, recipe=band),
                c.call("view", source=target, features=[box["handle"]]),
                c.call("view", source=[volume, target], features=[box["handle"]]),
                c.call("view", source=volume, mode="difference", other=target),
                c.call("python", code=f"view({volume!r}, other={target!r})"),
                c.call(
                    "python",
                    code=f"scores(handles[{target!r}], handles[{box['handle']!r}], handles[{box['handle']!r}])",
                ),
                c.call("python", code=f"view({target!r}, features=[{box['handle']!r}])"),
                c.call(
                    "python", code=f"register_feature(handles[{box['handle']!r}], like={target!r})"
                ),
            ]
            for reply in replies:
                message = reply["content"][0]["text"]
                assert reply["isError"] and reason in message and "resample" in message, reply


def test_feature_checks_all_view_angles_even_on_a_single_plane(tmp_path):
    with connection(tmp_path) as c:
        first, equal, changed = python(
            c,
            """
def scan(angles):
    geom = tj.ParallelGeometry(tj.Grid(7,7,7,1,1,1), tj.Detector(7,7,1,1), angles)
    return tj.Scan(np.ones((3,7,7), np.float32), geom)
s = scan([0, 13, 80])
mask = register_feature(np.ones(s.projections.shape, bool), like=s)
view(s, features=[mask])
[register(s), register(scan([0,13,80])), register(scan([0,17,80]))]
""",
        )["value"]
        box = feature(c, source=first, recipe={"type": "box", "corners": [[1, 3, 3]] * 2})
        path = tmp_path / "angles.nxs"
        assert not c.call("save", source=box["handle"], path=str(path))["isError"]
        import h5py

        import tomojax as tj

        record = tj.inspect(path)["record"]
        assert record is not None
        angle_table = mapping(record["arrays"])["mask"]["axes"][0]["coordinates"]["table"]
        with h5py.File(path) as file:
            assert record is not None
            np.testing.assert_array_equal(
                file[mapping(record["tables"])[angle_table]["path"]], [0, 13, 80]
            )
        reopened = c.call("open", kind="feature", path=str(path))["structuredContent"]["handle"]
        from tomojax.cli.export import main as export_cli

        selected = tmp_path / "selected.h5"
        assert (
            export_cli([str(path), "--member", "box", "--crop", "1:3,:,:", "-o", str(selected)])
            == 0
        )
        live = tmp_path / "live.h5"
        assert not c.call("export", source=reopened, path=str(live), crop=[[1, 3], None, None])[
            "isError"
        ]
        for written in (selected, live):
            with h5py.File(written) as file:
                np.testing.assert_array_equal(file["entry/data/rotation_angle"], [13, 80])
                signal = file["entry/data/data"][:]
                assert signal.shape == (2, 7, 7) and signal.sum() == signal[0, 3, 3] == 1
            provenance = required(tj.inspect(written)["record"])["provenance"]
            assert mapping(provenance)["command"] in ("export", "tomojax export")
        band = {"type": "band", "feature": reopened, "outer": 1}
        assert feature(c, source=equal, recipe=band)["voxels"] == 6
        assert not c.call("view", source=equal, index=0, features=[box["handle"]])["isError"]
        for result in (
            c.call("feature", source=changed, recipe=band),
            c.call("view", source=changed, index=0, features=[box["handle"]]),
            c.call("python", code=f"view({changed!r}, features=[{box['handle']!r}])"),
        ):
            assert result["isError"] and "view coordinate[1]" in result["content"][0]["text"]


def test_band_refuses_reordered_axes_and_difference_transposes(tmp_path):
    import h5py

    with connection(tmp_path) as c:
        source = python(
            c,
            """
g = tj.ParallelGeometry(tj.Grid(7,7,7,1,1,1), tj.Detector(7,7,1,1), [0,90])
register(tj.Reconstruction(np.arange(7**3, dtype="f4").reshape(7,7,7), g, "fbp", {}))
""",
        )["value"]
        path = tmp_path / "permuted.h5"
        # The browse API compares arrays by their declared storage axes.
        # Build an equally spaced XYZ ramp to compare with the ZYX reconstruction.
        import json

        assert not c.call("save", source=source, path=str(path))["isError"]
        with h5py.File(path, "r+") as f:
            field = f["entry/volume/data"]
            field[...] = np.arange(7**3, dtype="f4").reshape(7, 7, 7).T
            f["entry/volume"].attrs["axes"] = ["x", "y", "z"]
            record = json.loads(f["entry/record"][()])
            record["arrays"]["volume"]["axes"].reverse()
            f["entry/record"][()] = json.dumps(record)
        dataset = str(path) + "::/entry/volume/data"
        box = feature(c, source=source, recipe={"type": "box", "corners": [[1, 2, 3]] * 2})
        band = c.call(
            "feature", source=dataset, recipe={"type": "band", "feature": box["handle"], "outer": 1}
        )
        assert band["isError"] and "axes in storage order" in band["content"][0]["text"]
        diff = c.call(
            "view", source=source, other=dataset, mode="difference", roi=[[1, 6], [2, 5], [4, 7]]
        )
        assert not diff["isError"] and diff["structuredContent"]["intensity_limits"] == [0, 0]


def test_fixed_plane_and_saved_mask_keep_their_registration(tmp_path):
    import h5py

    with connection(tmp_path) as c:
        scan, volume = python(
            c,
            """
grid = tj.Grid(5,5,5,1,1,1,vol_origin=(0,0,0))
geom = tj.ParallelGeometry(grid,tj.Detector(5,5,1,1), [0,90])
s = tj.Scan(np.ones((2,5,5), np.float32), geom)
[register(s), register(tj.Reconstruction(np.ones(grid.shape,np.float32), geom, 'fbp', {}, scan=s))]
""",
        )["value"]
        box = feature(c, source=volume, recipe={"type": "box", "corners": [[1, 2, 3]] * 2})
        path = tmp_path / "mask.h5"
        assert not c.call("save", source=box["handle"], path=str(path))["isError"]
        grid = dict(nx=5, ny=5, nz=5, vx=1, vy=1, vz=1, vol_origin=[100, 0, 0])
        config = {"type": "SIRTConfig", "support": str(path) + "::/entry/masks/box/data"}
        result = c.call(
            "reconstruct", source=scan, method="sirt", config=config, grid=grid, dry_run=True
        )
        assert result["isError"] and "x origin" in result["content"][0]["text"]

        # A snapshot from one fixed time carries that extra physical coordinate.
        with h5py.File(path, "r+") as f:
            import json

            record = f["entry/record"]
            a = json.loads(record[()])
            a["arrays"]["mask"]["fixed"] = [
                dict(name="time", frame="acquisition", unit="s", index=1, coordinate=0.5)
            ]
            record[()] = json.dumps(a)
        fixed = c.call("open", path=str(path), kind="feature")["structuredContent"]["handle"]
        result = c.call("view", source=volume, features=[fixed])
        assert result["isError"] and "fixed axes" in result["content"][0]["text"]


def test_inner_rim_counts_are_invariant_at_faces_edges_and_corners(tmp_path):
    with connection(tmp_path) as c:
        volume = python(c, "register(np.zeros((10,10,10), dtype='f4'))")["value"]
        for side, low in (
            (10, [0, 0, 0]),
            (5, [2, 2, 2]),
            (5, [0, 2, 2]),
            (5, [0, 5, 2]),
            (5, [5, 5, 0]),
        ):
            high = [v + side - 1 for v in low]
            box = feature(c, source=volume, recipe={"type": "box", "corners": [low, high]})
            rim = feature(
                c,
                source=volume,
                recipe={"type": "band", "feature": box["handle"], "inner": -1, "outer": 0},
            )
            assert rim["voxels"] == side**3 - (side - 2) ** 3
            if side == 10:
                shell = feature(
                    c, source=volume, recipe={"type": "band", "feature": box["handle"], "outer": 1}
                )
                assert (shell["voxels"], shell["mean"], shell["std"]) == (0, None, None)


def test_bands_match_nearest_lattice_point_with_exterior_background(tmp_path):
    with connection(tmp_path) as c:
        for shape in ((5,), (4, 5), (3, 4, 5), (2, 3, 3, 4)):
            points = np.indices(shape).reshape(len(shape), -1).T
            # Irregular mask with diagonals, interiors and boundaries in each dimension.
            inside = (points.sum(1) % 6 < 3).reshape(shape)
            volume, base = python(
                c,
                f"""v = np.zeros({shape}, dtype='f4')
f = register_feature(np.array({inside.tolist()!r}), like=v)
[register(v), f]""",
            )["value"]
            foreground = points[inside.ravel()]
            background = points[~inside.ravel()]
            distances = []
            for point in points:
                # Nearest exterior lattice point lies one step beyond one of the faces.
                exterior = np.minimum(point + 1, np.array(shape) - point).min()
                if inside[tuple(point)]:
                    nearest = min(np.linalg.norm(background - point, axis=1))
                    distances.append(1 - min(exterior, nearest))
                else:
                    distances.append(min(np.linalg.norm(foreground - point, axis=1)))
            signed = np.array(distances).reshape(shape)
            for lo, hi in ((-2, -0.25), (-1, 0), (-1.5, 1), (0, 1.5), (1, 2)):
                found = feature(
                    c,
                    source=volume,
                    recipe={"type": "band", "feature": base, "inner": lo, "outer": hi},
                )
                indices = python(c, f"np.flatnonzero(handles[{found['handle']!r}].mask).tolist()")[
                    "value"
                ]
                np.testing.assert_array_equal(
                    indices, np.flatnonzero((signed > lo) & (signed <= hi))
                )
