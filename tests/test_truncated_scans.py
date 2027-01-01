"""Scans whose object extends outside the field of view, through the public API.

A uniform cylinder about the rotation axis, wider than the detector, has exact
line integrals 2 mu sqrt(R^2 - s^2) at distance s from the axis, and the analytic
methods continue rows as such a cylinder: its attenuation inside the field of view
is the analytic answer for each of them.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests._checks import mapping, required
import tomojax as tj
from tomojax.recon import FBPConfig, FourierConfig

from ._options import ReconOptions

MU, RADIUS = 0.03, 1.6  # attenuation per length; cylinder radius over the field-of-view radius
NU, VIEWS = 64, 96


def _columns(nu: int = NU) -> np.ndarray:
    """Detector coordinates spanning the field of view [-1, 1]."""
    return (np.arange(nu) - (nu - 1) / 2) * 2.0 / nu


def _radius(width: int) -> np.ndarray:
    x = _columns(width)
    return np.hypot(x[None, :], x[:, None])


def _parallel(
    radius: float = RADIUS, *, rows: int = 2, width: int = NU, views: int = VIEWS
) -> tj.Scan:
    pitch = 2.0 / width
    grid = tj.Grid(width, width, rows, pitch, pitch, pitch)
    detector = tj.Detector(width, rows, pitch, pitch)
    angles = np.linspace(0.0, 180.0, views, endpoint=False)
    profile = 2 * MU * np.sqrt(np.maximum(radius**2 - _columns(width) ** 2, 0))
    data = np.broadcast_to(profile, (views, rows, width)).astype(np.float32)
    return tj.Scan(data, tj.ParallelGeometry(grid, detector, angles))


def _cone(radius: float = RADIUS, *, width: int = NU, views: int = 2 * VIEWS) -> tj.Scan:
    """One detector row in the source's plane: each ray's distance from the axis is exact."""
    source_to_axis, magnification = 12.0, 1.5
    pitch = 2.0 / width
    grid = tj.Grid(width, width, 1, pitch, pitch, pitch)
    detector = tj.Detector(width, 1, pitch * magnification, pitch * magnification)
    angles = np.linspace(0.0, 360.0, views, endpoint=False)
    beam = tj.ConeBeam(source_to_axis, source_to_axis * magnification)
    fan = np.arctan(_columns(width) * magnification / beam.source_to_detector)
    distance = source_to_axis * np.sin(fan)
    profile = 2 * MU * np.sqrt(np.maximum(radius**2 - distance**2, 0))
    data = np.broadcast_to(profile, (len(angles), 1, width)).astype(np.float32)
    return tj.Scan(data, tj.ConeGeometry(grid, detector, angles, beam))


def _level_and_bowl(volume: np.ndarray) -> tuple[float, float]:
    """Mean over the inner half of the field of view, and the outer ring's excess over the center."""
    r = _radius(volume.shape[-1])
    plane = np.asarray(volume)[np.asarray(volume).shape[0] // 2]
    return float(plane[r < 0.5].mean()), float(
        plane[(r > 0.8) & (r < 0.92)].mean() - plane[r < 0.3].mean()
    )


@pytest.mark.parametrize(
    ("method", "config"),
    [
        ("fbp", FBPConfig(exterior="cylinder")),
        ("fourier", FourierConfig(backend="numpy", exterior="cylinder")),
        ("fourier", FourierConfig(backend="numpy", filter="ramp", exterior="cylinder")),
    ],
)
def test_parallel_methods_recover_a_cylinder_wider_than_the_detector(method, config) -> None:
    # Zero beyond the detector would raise the level by a quarter here and bend it by more.
    level, bowl = _level_and_bowl(
        np.asarray(tj.reconstruct(_parallel(), method, config=config).volume)
    )
    assert level == pytest.approx(MU, rel=0.03)
    assert abs(bowl) < 0.03 * MU


@pytest.mark.parametrize("scan_factory", [_parallel, _cone])
@pytest.mark.parametrize("method", ["cgls", "sirt", "fista", "spdhg", "mlem"])
def test_iterative_fit_recovers_the_attenuation_and_flat_interior(scan_factory, method) -> None:
    scan = scan_factory(width=32, views=48 if scan_factory is _parallel else 96)
    original = np.asarray(scan.projections).copy()
    rec = tj.reconstruct(scan, method)
    level, bowl = _level_and_bowl(np.asarray(rec.volume))
    assert level == pytest.approx(MU, rel=0.04)
    assert abs(bowl) < 0.04 * MU
    expected = "additive_poisson" if method == "mlem" else "subtracted"
    assert mapping(rec.info["truncation"])["background_treatment"] == expected
    np.testing.assert_array_equal(scan.projections, original)


def test_sparse_views_preserve_the_flat_material_between_pores() -> None:
    width = 96
    scan = _parallel(radius=1.7, width=width, rows=1, views=25)
    u = _columns(width)
    angles = np.deg2rad(scan.angles)[:, None]
    x, y = np.meshgrid(u, u)
    # A homogeneous carrier extends outside the reconstruction. A disk and
    # two pores lie entirely inside it. Each disk projects to its exact chord.
    data = np.asarray(scan.projections).copy()
    contrast = 0.1
    flat = np.hypot(x - 0.05, y - 0.12) < 0.57
    for cx, cy, radius, value in (
        (0.05, 0.12, 0.65, contrast),
        (0.34, -0.08, 0.12, -0.075),
        (-0.28, 0.2, 0.08, -0.065),
    ):
        distance = u - cx * np.cos(angles) + cy * np.sin(angles)
        data[:, 0] += 2 * value * np.sqrt(np.maximum(radius**2 - distance**2, 0))
        if value < 0:
            flat &= np.hypot(x - cx, y - cy) > radius + 0.05
    result = tj.reconstruct(tj.Scan(data, scan.geometry), "fista")
    recovered = np.asarray(result.volume)[0, flat]
    # The known material should be flat to 2% of the disk's contrast and
    # preserve its level even though the carrier continues past the detector.
    assert recovered.std() < 0.02 * contrast
    assert recovered.mean() == pytest.approx(MU + contrast, abs=0.04 * contrast)


def test_a_truncated_cone_phantom_keeps_its_rows_where_little_lies_outside() -> None:
    # The 3-D Shepp phantom thins towards its top and bottom, so those rows carry
    # little attenuation beyond the detector. A gain fitted per row divided by
    # their small exterior predictions and doubled the error inside the field.
    n = 32
    sim = tj.simulate("shepp", size=n, n_views=60, geometry="cone", seed=1)
    nu = sim.scan.detector.nu
    scan = sim.scan.cropped(slice(None), slice(nu // 4, nu - nu // 4))
    lo, hi = n // 4, n - n // 4
    g = sim.scan.grid
    grid = tj.Grid(hi - lo, hi - lo, g.nz, g.vx, g.vy, g.vz, vol_center=(0.0, 0.0, 0.0))
    volume = np.asarray(tj.reconstruct(scan, "cgls", grid=grid, iterations=20).volume)
    truth = np.asarray(sim.phantom)[:, lo:hi, lo:hi]
    yy, xx = np.mgrid[: hi - lo, : hi - lo] - (hi - lo - 1) / 2
    inside = np.broadcast_to(np.hypot(yy, xx) < (hi - lo) / 2 - 1, volume.shape)
    error = np.linalg.norm((volume - truth)[inside]) / np.linalg.norm(truth[inside])
    # Per-row gains gave 0.093; zero beyond the detector gives more. Adding the coarse
    # fit's residual to the background, inside material it had not fitted, gave 0.056.
    assert error < 0.05


@pytest.mark.parametrize("method", ["cgls", "fista"])
@pytest.mark.multi_device
def test_view_sharing_uses_the_same_exterior_on_each_device(method) -> None:
    import jax

    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("requires two devices")
    scan = _parallel(rows=1, width=32, views=48)
    # Accumulate the same view blocks sequentially on one device and in parallel
    # on two. Regrouping a float32 transpose perturbs the fifth CGLS direction by
    # up to 0.2% of the image contrast on a GPU.
    from tomojax.recon import CGLSConfig, FISTAConfig

    config = (
        CGLSConfig(iterations=5, views_per_batch=len(scan.angles) // 2)
        if method == "cgls"
        else FISTAConfig(iterations=5, tv_weight=0.0)
    )
    single = tj.reconstruct(scan, method, devices=devices[:1], config=config)
    shared = tj.reconstruct(scan, method, devices=devices[:2], config=config)
    assert shared.info["truncation"] == single.info["truncation"]
    assert mapping(shared.info["truncation"])["outside_grid"] > 0
    single_volume = np.asarray(single.volume)
    contrast = np.ptp(single_volume)
    np.testing.assert_allclose(shared.volume, single_volume, rtol=0, atol=5e-3 * contrast)


@pytest.mark.parametrize("method", ["cgls", "sirt", "mlem"])
def test_truncated_cone_uses_the_same_model_in_host_output_and_resident_fits(method) -> None:
    scan = _cone(width=32, views=96)
    options: ReconOptions = {"warm_start": True, "iterations": 2}
    resident = tj.reconstruct(scan, method, **options)
    target = np.empty(scan.grid.shape, np.float32)
    streamed = tj.reconstruct(scan, method, out=target, **options)
    assert streamed.volume is target
    assert streamed.info["truncation"] == resident.info["truncation"]
    assert mapping(resident.info["truncation"])["outside_grid"] > 0
    np.testing.assert_allclose(target, resident.volume, atol=2e-6, rtol=3e-5)


@pytest.mark.parametrize("method", ["sirt", "mlem"])
def test_raw_slab_uses_the_same_exterior_as_the_whole_scan(method) -> None:
    # Keep a full slab and a tail with the same cylinder in each detector row,
    # so each slab must report the whole scan's exterior estimate.
    scan = _parallel(rows=9, width=25, views=33)
    frames = tj.Frames(
        1000 * np.exp(-np.asarray(scan.projections)), scan.geometry, white_level=1000
    )
    from tomojax.recon import MLEMConfig, SIRTConfig

    config = SIRTConfig(iterations=3) if method == "sirt" else MLEMConfig(iterations=3)
    options: ReconOptions = {"warm_start": True, "config": config}
    resident = tj.reconstruct(frames.corrected(), method, **options)
    result = tj.reconstruct(frames.corrected(), method, slices=slice(None, None, 3), **options)
    assert mapping(result.info["truncation"])["outside_grid"] > 0
    assert result.info["truncation"] == pytest.approx(resident.info["truncation"])
    np.testing.assert_allclose(result.volume, resident.volume[::3], atol=2e-6, rtol=3e-5)


def test_checkpoint_preserves_the_exterior_during_the_final_fit(tmp_path) -> None:
    from tomojax import progress
    from tomojax.errors import Canceled

    scan = _parallel(width=32, views=48)
    path = tmp_path / "exterior"
    plain = tj.reconstruct(scan, "sirt", iterations=12)
    control = progress.Control()
    tasks = set()

    def cancel(event):
        if isinstance(event, progress.Started) and event.label == "sirt":
            tasks.add(event.task)
        if isinstance(event, progress.Advanced) and event.task in tasks and event.done >= 2:
            control.cancel()

    with progress.watch(cancel, control=control), pytest.raises(Canceled):
        tj.reconstruct(scan, "sirt", iterations=12, checkpoint=path)
    saved = mapping(required(tj.inspect(path)["checkpoint"])["entries"])["projection-model-0"]
    assert saved["background_treatment"] == "subtracted"
    assert saved["outside_grid"] == mapping(plain.info["truncation"])["outside_grid"]
    resumed = tj.reconstruct(scan, "sirt", iterations=12, checkpoint=path)
    np.testing.assert_array_equal(resumed.volume, plain.volume)
    assert resumed.info["truncation"] == plain.info["truncation"]


@pytest.mark.parametrize("method", ["cgls", "mlem"])
def test_repeated_and_edited_scans_get_the_exterior_their_pixels_give(method) -> None:
    # Later solves of the same pixels reuse the exterior fit, even from another scan
    # object; pixels edited in place are fitted again. Doubling every pixel doubles
    # each step of the fit and of the solve exactly, so the volume doubles to the bit.
    scan = _cone(width=32, views=96)
    options: ReconOptions = {"warm_start": True, "iterations": 2}
    first = np.asarray(tj.reconstruct(scan, method, **options).volume)
    same = tj.Scan(np.array(scan.projections), scan.geometry)
    np.testing.assert_array_equal(tj.reconstruct(same, method, **options).volume, first)

    assert isinstance(scan.projections, np.ndarray)
    scan.projections[...] *= 2
    np.testing.assert_array_equal(tj.reconstruct(scan, method, **options).volume, 2 * first)


def test_fdk_recovers_a_cylinder_wider_than_the_detector() -> None:
    rec = tj.reconstruct(_cone(), "fbp", config=FBPConfig(exterior="cylinder"))
    level, bowl = _level_and_bowl(np.asarray(rec.volume))
    assert level == pytest.approx(MU, rel=0.04)
    assert abs(bowl) < 0.04 * MU


@pytest.mark.parametrize("method", ["fbp", "fourier"])
def test_a_contained_object_reconstructs_as_on_a_wider_detector_of_zeros(method) -> None:
    # Rows that end at zero continue as zero: more zero columns change nothing.
    scan = _parallel(0.7, rows=1)
    wide = NU + 32
    pitch = scan.detector.du
    padded = np.pad(np.asarray(scan.projections), ((0, 0), (0, 0), (16, 16)))
    geometry = tj.ParallelGeometry(scan.grid, tj.Detector(wide, 1, pitch, pitch), scan.angles)
    config = FourierConfig(backend="numpy") if method == "fourier" else None

    narrow = np.asarray(tj.reconstruct(scan, method, config=config).volume)
    wider = np.asarray(tj.reconstruct(tj.Scan(padded, geometry), method, config=config).volume)

    assert np.linalg.norm(narrow - wider) < 2e-3 * np.linalg.norm(wider)
    level, _ = _level_and_bowl(narrow)
    assert level == pytest.approx(MU, rel=0.01)


def test_the_record_says_how_much_lies_beyond_the_detector() -> None:
    record = tj.reconstruct(_parallel(), "fbp").info["truncation"]
    edge = (NU - 1) / NU  # distance of the outermost column's center from the axis
    s = np.linspace(-RADIUS, RADIUS, 200_001)
    profile = 2 * MU * np.sqrt(np.maximum(RADIUS**2 - s**2, 0))
    inside = np.abs(s) <= 1.0
    step = s[1] - s[0]
    # Independent of the library: numerical integrals of the cylinder's exact projection.
    beyond = profile[~inside].sum() / profile.sum()
    on_axis = -(profile[~inside] / s[~inside] ** 2).sum() * step / (2 * np.pi)
    at_edge = 2 * MU * np.sqrt(RADIUS**2 - edge**2)

    assert mapping(record)["radius"] == pytest.approx(RADIUS, rel=1e-3)
    assert mapping(record)["field_of_view_radius"] == pytest.approx(edge)
    assert mapping(record)["outside_fraction"] == pytest.approx(beyond, rel=0.02)
    assert mapping(record)["interior_shift"] == pytest.approx(on_axis, rel=0.03)
    assert mapping(record)["edge_ratio"] == pytest.approx(
        at_edge / profile[inside].mean(), rel=0.02
    )


def test_the_record_of_a_contained_object_is_zero() -> None:
    record = tj.reconstruct(_parallel(0.7), "fbp").info["truncation"]
    assert mapping(record)["edge_ratio"] == 0 and mapping(record)["outside_fraction"] == 0
    assert mapping(record)["interior_shift"] == 0


def test_every_method_carries_the_record() -> None:
    # The original measurements determine all five analytic fields before the solve.
    scan = _parallel(width=32, views=48)
    expected = tj.reconstruct(scan, "fbp").info["truncation"]
    record = tj.reconstruct(scan, "cgls", iterations=2).info["truncation"]
    assert {key: mapping(record)[key] for key in mapping(expected)} == expected
    assert (
        mapping(record)["data_model"] == "continued_exterior"
        and mapping(record)["outside_grid"] > 0
    )
    assert mapping(tj.reconstruct(_cone(width=32, views=96), "fbp").info["truncation"])[
        "radius"
    ] == pytest.approx(RADIUS, rel=1e-3)


@pytest.mark.parametrize("method", ["fbp", "cgls", "mlem"])
@pytest.mark.parametrize(("radius", "beyond"), [(RADIUS, True), (0.7, False)])
def test_the_command_line_and_the_mcp_summary_say_what_lies_beyond_the_detector(
    method, radius, beyond, tmp_path, capsys
) -> None:
    from tests.mcp_client import connection
    from tomojax.cli.main import main

    tj.save(tmp_path / "scan.nxs", _parallel(radius, width=25, views=33))
    arguments = ["reconstruct", str(tmp_path / "scan.nxs"), "-o", str(tmp_path / "out.nxs")]
    assert main([*arguments, "--method", method]) == 0
    line = capsys.readouterr().out.strip().splitlines()[-1]
    record = tj.load_reconstruction(tmp_path / "out.nxs").info["truncation"]
    with connection(tmp_path) as client:
        reply = client.call("reconstruct", source="scan.nxs", method=method)
        assert not reply["isError"], reply["content"][0]
        summary = reply["content"][0]["text"]

    share = f"{mapping(record)['outside_fraction']:.0%} of attenuation beyond the detector"
    assert (share in line) is beyond
    assert (share in summary) is beyond
    assert ("beyond the detector" in line + summary) is beyond
    assert ("modeled exterior" in line and "modeled exterior" in summary) == (
        method in {"cgls", "mlem"} and beyond
    )


@pytest.mark.parametrize(
    ("scan", "config"),
    [
        (_parallel, FBPConfig(exterior="zero")),
        (_parallel, FourierConfig(exterior="zero")),
        (_cone, FBPConfig(exterior="zero")),
    ],
)
def test_zero_exterior_keeps_the_truncated_cylinders_bright_rim(scan, config) -> None:
    rec = tj.reconstruct(scan(), config.method, config=config)
    level, bowl = _level_and_bowl(np.asarray(rec.volume))
    assert level > 1.2 * MU
    assert bowl > 0.2 * MU
    assert mapping(rec.info["config"])["exterior"] == "zero"


@pytest.mark.parametrize("method", ["cgls", "sirt", "fista", "spdhg", "mlem"])
def test_zero_exterior_fits_measured_rays_from_the_zero_padded_warm_start(method) -> None:
    from tomojax import recon
    from tomojax.recon.api import method_config

    scan = _cone()
    config = method_config(method, exterior="zero", iterations=2)
    actual = tj.reconstruct(scan, method, config=config, warm_start=True)
    initial = tj.reconstruct(scan, "fbp", config=FBPConfig(exterior="zero")).volume
    if method == "mlem":
        initial = np.maximum(initial, 0)
    expected, _ = getattr(recon, method)(
        scan.geometry, scan.grid, scan.detector, scan.projections, config=config, init_x=initial
    )
    np.testing.assert_array_equal(actual.volume, expected)
    assert mapping(actual.info["config"])["exterior"] == "zero"
    record = actual.info["truncation"]
    assert mapping(record)["data_model"] == "measured"
    assert mapping(record)["background_treatment"] == "none"
    assert mapping(record)["outside_grid"] == 0


@pytest.mark.gpu
def test_device_detector_means_preserve_host_rounding_for_every_leaf_width():
    # check-public-imports: allow-private
    from tomojax.recon._exterior_cuda import host_detector_block

    cp = pytest.importorskip("cupy")
    rng = np.random.default_rng(28)
    columns = 9
    for length in [*range(columns, 130 * columns, columns), 31]:
        data = rng.standard_normal((3, 4, length), dtype=np.float32)
        data[:, 0] = -0.0
        device = cp.asarray(data)
        for sample in (slice(None), slice(1, 3), slice(None, None, -1)):
            expected = np.ascontiguousarray(data[:, sample])
            width, remainder = divmod(length, columns)
            if not remainder and 2 <= width <= 128:
                expected = expected.reshape(*expected.shape[:-1], columns, width).mean(axis=-1)
            actual = host_detector_block(device[:, sample], columns)
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.mark.gpu
@pytest.mark.parametrize("placement", ["external", "reserved", "external_full"])
def test_private_exterior_storage_keeps_unmodeled_rows_zero(monkeypatch, placement):
    import jax

    # check-public-imports: allow-private
    from tomojax.recon._exterior_cuda import DeviceRows

    cp = pytest.importorskip("cupy")
    data = jax.device_put(np.ones((3, 4, 5), np.float32))
    rows = DeviceRows.on_selected_device(data)
    assert rows is not None
    (device,) = data.devices()
    size = data.nbytes if placement == "reserved" else 0
    monkeypatch.setattr(
        type(device), "memory_stats", lambda self: {"largest_free_block_bytes": size}
    )
    using_allocator = cp.cuda.using_allocator
    requests = []

    def external_allocator(allocator):
        requests.append(allocator)
        if placement == "external_full":
            raise cp.cuda.runtime.CUDARuntimeError(2)  # cudaErrorMemoryAllocation
        return using_allocator(allocator)

    monkeypatch.setattr(cp.cuda, "using_allocator", external_allocator)
    rows.write(slice(None), slice(1, 2), cp.full((3, 1, 5), 2.0, dtype=np.float32))
    background, share = rows.result()
    expected = np.zeros(data.shape, np.float32)
    expected[:, 1] = 2.0
    np.testing.assert_array_equal(background, expected)
    np.testing.assert_array_equal(data, np.ones_like(expected))
    assert share == 0.5
    assert requests == ([] if placement == "reserved" else [None])


@pytest.mark.gpu
def test_binned_detector_has_the_same_exterior_on_host_and_device():
    import jax

    columns, views = 640, 48
    pitch = 2.0 / columns
    grid = tj.Grid(columns, columns, 1, pitch, pitch, pitch)
    detector = tj.Detector(columns, 1, pitch, pitch)
    geometry = tj.ParallelGeometry(grid, detector, np.linspace(0, 180, views, endpoint=False))
    row = 2 * MU * np.sqrt(RADIUS**2 - _columns(columns) ** 2)
    data = np.broadcast_to(row.astype(np.float32), (views, 1, columns))
    host = tj.reconstruct(tj.Scan(data, geometry), "sirt", iterations=1)
    device = tj.reconstruct(tj.Scan(jax.device_put(data), geometry), "sirt", iterations=1)
    assert mapping(host.info["truncation"])["outside_grid"] > 0
    assert mapping(device.info["truncation"])["outside_grid"] == pytest.approx(
        mapping(host.info["truncation"])["outside_grid"], abs=1e-13, rel=0
    )
    np.testing.assert_array_equal(device.volume, host.volume)
