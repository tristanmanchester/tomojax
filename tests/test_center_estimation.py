"""Projection-only center estimation returns the scan with its physical detector-u center."""

from dataclasses import replace

import numpy as np
import pytest

from tests._checks import mapping, required, sequence
import tomojax as tj
from tomojax.geometry import Detector, Grid, ParallelGeometry


def _centered(scan):
    """The scan with its center from near-opposite views (``tj.align``'s method)."""
    return tj.align(scan, method="opposite-views").scan


def _scan(*, pitch=0.8, views=180, span=180):
    angles = 350 + np.linspace(0, span, views, endpoint=False)
    detector = Detector(64, 8, pitch, 1.3, (2.7, -4.2))
    grid = Grid(80, 80, 8, pitch, pitch, 1.3, vol_center=(0, 0, -4.2))
    true_u = -5.25 * pitch
    u = (np.arange(64) - 31.5) * pitch + true_u
    theta = np.deg2rad(angles)
    sino = np.zeros((views, 64))
    truth = np.zeros((80, 80))
    x, y = np.meshgrid(
        (np.arange(80) - 39.5) * pitch, (np.arange(80) - 39.5) * pitch, indexing="xy"
    )
    components = np.asarray([(5, 2, 3, 1), (-6, -3, 2, 0.7), (0, 9, 1.2, 0.4)])
    # Change physical units, not sampling bandwidth, with the pitch.
    components[:, :3] = components[:, :3] * pitch / 0.8
    for cx, cy, r, amplitude in components:
        projected = np.cos(theta) * cx - np.sin(theta) * cy
        sino += (
            amplitude * np.sqrt(2 * np.pi) * r * np.exp(-0.5 * ((u - projected[:, None]) / r) ** 2)
        )
        truth += amplitude * np.exp(-0.5 * ((x - cx) ** 2 + (y - cy) ** 2) / r**2)
    data = np.broadcast_to(sino[:, None], (views, 8, 64)).astype(np.float32).copy()
    return (
        tj.Scan(data, ParallelGeometry(grid, detector, angles), name="center fixture"),
        true_u,
        truth,
    )


def test_encoder_variations_do_not_concentrate_center_pairs_in_one_sector():
    from tomojax.alignment.api import estimate_center

    scan, true_u, _ = _scan(views=360, span=360)
    angles = scan.angles.copy()
    angles[180:] += np.linspace(0, 0.005, 180)
    selected = []

    class Rows:
        shape = scan.projections.shape

        def __getitem__(self, key):
            selected.extend(key[0].ravel())
            return scan.projections[key]

    result = estimate_center(replace(scan.geometry, angles=angles), Rows())
    directions = np.sort(angles[selected] % 180)
    assert np.max(np.diff(np.r_[directions, directions[0] + 180])) < 20
    assert abs(result.detector.center[0] - true_u) < 0.3 * scan.detector.du


def test_opposite_views_returns_the_scan_with_its_physical_center():
    scan, true_u, truth = _scan()
    result = _centered(scan)
    assert result.projections is scan.projections
    assert result.source is None
    assert result.grid is scan.grid
    assert result.detector.center[1] == scan.detector.center[1]
    assert abs(result.detector.center[0] - true_u) <= 0.3 * scan.detector.du
    assert scan.detector.center[0] == 2.7
    volume = np.asarray(tj.reconstruct(result).volume)
    assert volume.shape == (scan.grid.nz, scan.grid.ny, scan.grid.nx)
    assert np.linalg.norm(volume[4] - truth) / np.linalg.norm(truth) < 0.025


def test_opposite_views_after_crop_and_bin_keeps_absolute_physical_units():
    scan, true_u, _ = _scan()
    known = replace(
        scan,
        geometry=replace(scan.geometry, detector=replace(scan.detector, center=(true_u, -4.2))),
    )
    for factor in (1, 2):
        preview = scan.cropped(slice(1, 7), slice(2, 61)).binned(factor)
        expected = known.cropped(slice(1, 7), slice(2, 61)).binned(factor)
        result = _centered(preview)
        assert (
            abs(result.detector.center[0] - expected.detector.center[0])
            <= 0.4 * preview.detector.du
        )


def test_opposite_views_orders_wrapped_repeated_angles_by_direction():
    scan, true_u, _ = _scan()
    indices = np.repeat(np.arange(179, -1, -1), 2)
    angles = scan.angles[indices] % 360
    angles += 360 * np.random.default_rng(8).integers(-2, 3, len(indices))
    scan = replace(
        scan, projections=scan.projections[indices], geometry=replace(scan.geometry, angles=angles)
    )
    result = _centered(scan)
    assert abs(result.detector.center[0] - true_u) <= 0.3 * scan.detector.du


@pytest.mark.parametrize("kind", ["short_arc", "cone", "sparse_views"])
def test_opposite_views_rejects_scans_without_usable_axial_pairs(kind):
    scan, _, _ = _scan()
    if kind == "short_arc":
        scan = scan.selected(slice(0, 100))
    elif kind == "sparse_views":
        scan, _, _ = _scan(views=125, span=360)
    else:
        geometry = tj.ConeGeometry(scan.grid, scan.detector, scan.angles, tj.ConeBeam(100, 200))
        scan = replace(scan, geometry=geometry)
    message = "angular neighbors" if kind == "sparse_views" else "opposite-views"
    with pytest.raises(ValueError, match=message):
        _centered(scan)


def test_loading_keeps_an_unrecorded_center_at_the_middle(tmp_path, monkeypatch):
    # A file with pixel pitches and no center loads with the center at the middle and says the
    # file recorded none; nothing estimates it until asked.
    import h5py

    from tomojax.alignment import api as alignment

    scan, true_u, _ = _scan()
    path = tmp_path / "external.data"
    counts = 10000 * np.exp(-0.1 * scan.projections)
    with h5py.File(path, "w") as file:
        file["exchange/data"] = counts
        file["exchange/data_white"] = np.full((1, 8, 64), 10000, np.float32)
        file["exchange/data_dark"] = np.zeros((1, 8, 64), np.float32)
        file["exchange/theta"] = scan.angles
        for name, pitch in (("x", scan.detector.du), ("y", scan.detector.dv)):
            data = file.create_dataset(
                "measurement/instrument/detector/actual_pixel_size_" + name, data=pitch
            )
            data.attrs["units"] = "mm"
    estimate = alignment.estimate_center_report

    def no_estimate(*_args, **_kwargs):
        raise AssertionError("loading estimated a center")

    monkeypatch.setattr(alignment, "estimate_center_report", no_estimate)
    frames = tj.load_frames(path)
    loaded = tj.load(path)
    for item in (frames.geometry.detector, loaded.detector):
        assert item.center == (0.0, 0.0) and item.du == scan.detector.du
    assert loaded.source is not None
    assert loaded.source.geometry_metadata["detector_center_status"] == "not_recorded"
    result = frames.cropped(slice(2, 4), slice(None)).corrected()
    expected = -np.log(counts[:, 2:4].astype(np.float64) / 10000)
    np.testing.assert_allclose(result.held().projections, expected, atol=2e-7)
    saved = tmp_path / "saved.nxs"
    tj.save(saved, loaded)
    again = tj.load(saved)
    assert again.detector == loaded.detector
    assert again.source is not None
    assert again.source.geometry_metadata["detector_center_status"] == "not_recorded"
    # Asked for, the center is estimated.
    monkeypatch.setattr(alignment, "estimate_center_report", estimate)
    declared = tj.load(path, geometry=loaded.geometry)
    assert abs(_centered(declared).detector.center[0] - true_u) <= 0.3 * scan.detector.du


def test_recon_says_when_the_file_recorded_no_center(tmp_path, caplog):
    from tomojax.cli.main import main
    from tomojax.io import ProjectionDataset

    scan, _, _ = _scan()
    meta: dict[str, object] = {"detector_center_status": "not_recorded"}
    record = ProjectionDataset(scan.projections, scan.angles, geometry_metadata=meta)
    path, out = tmp_path / "scan.nxs", tmp_path / "recon.nxs"
    tj.save(path, replace(scan, source=record))
    for method in ("auto", "fbp"):
        caplog.clear()
        assert main(["reconstruct", str(path), "-o", str(out), "--method", method, "--force"]) == 0
        assert "records no rotation center" in caplog.text


def test_opposite_views_retains_signed_phase_contrast_across_rows():
    from scipy.ndimage import gaussian_filter1d

    scan, true_u, _ = _scan(views=181)
    # Signed edge contrast can cancel across rows; its matched correlations cannot.
    phase = gaussian_filter1d(scan.projections, 1, axis=-1, order=2)
    phase *= np.asarray([1, -1] * 4)[None, :, None]
    phase += np.random.default_rng(17).normal(0, 0.015, phase.shape)
    phase += np.sin(np.deg2rad(scan.angles))[:, None, None]
    result = _centered(replace(scan, projections=phase))
    assert abs(result.detector.center[0] - true_u) < 0.15 * scan.detector.du


def test_center_resolves_subpixel_peaks_of_sharp_analytic_projections():
    from tomojax.alignment.api import estimate_center

    detector = Detector(128, 1, 1, 1)
    geometry = ParallelGeometry(Grid(128, 128, 1, 1, 1, 1), detector, [0, 180])
    for center in np.linspace(-5.4, 5.4, 21):
        u = np.arange(128) - 63.5 + center
        data = np.asarray(
            [
                sum(
                    a * np.exp(-0.5 * (u - sign * x) ** 2)
                    for x, a in [(-19, 1), (-3, 0.8), (27, 0.4)]
                )
                for sign in (1, -1)
            ]
        )[:, None]
        assert abs(estimate_center(geometry, data).detector.center[0] - center) < 0.001


def test_center_report_keeps_opposing_constraints_and_exposes_motion():
    from scipy.ndimage import shift

    from tomojax.alignment.api import estimate_center_report

    scan, truth, _ = _scan(views=360, span=360)
    data = scan.projections.copy()
    for i in range(len(data)):
        data[i] = shift(data[i], (0, 2 if i % 180 < 90 else -2), order=3)
    report = estimate_center_report(scan.geometry, data)
    assert len(report.pairs) == 16
    assert report.pair_scatter_px > 1.5
    assert required(report.consistency_pvalue) < 0.01
    assert abs(report.geometry.detector.center[0] - truth) < 0.1
    assert all(abs(sum(w for _, w in p.first) - 1) < 1e-10 for p in report.pairs)
    assert all(abs(sum(w for _, w in p.second) - 1) < 1e-10 for p in report.pairs)
    assert len(sequence(report.to_dict()["pairs"])) == 16
    diagnostics = report.to_dict()
    assert diagnostics["physical_center_status"] == "unresolved_without_motion_assumption"
    assert diagnostics["center_motion_gauge"] == "median_pair_mean_shift_zero"
    constraints = np.asarray(diagnostics["pair_mean_shift_constraints_px"])
    expected = [
        0.5 * sum(w * (2 if i % 180 < 90 else -2) for i, w in p.first + p.second)
        for p in report.pairs
    ]
    np.testing.assert_allclose(constraints, expected, atol=0.05)
    assert abs(np.median(constraints)) < 1e-12


def test_center_report_measures_row_trend_and_conditional_interval():
    from scipy.ndimage import shift

    from tomojax.alignment.api import estimate_center_report

    scan, truth, _ = _scan(views=360, span=360)
    data = scan.projections.copy()
    for row in range(data.shape[1]):
        data[:, row] = shift(data[:, row], (0, 0.03 * (row - 3.5)), order=3)
    data += np.random.default_rng(304).normal(0, 0.01, data.shape)
    report = estimate_center_report(scan.geometry, data)
    assert abs(required(report.row_slope_px_per_row) + 0.03) < 0.003
    assert abs(report.geometry.detector.center[0] - truth) < 0.03
    assert all(p.local_sigma_px > 0 for p in report.pairs)
    assert all(
        p.local_interval90_px[0] < p.offset_px < p.local_interval90_px[1] for p in report.pairs
    )


def test_single_pair_reports_uncalibrated_global_coverage_without_inconsistency():
    from tomojax.alignment.api import estimate_center_report

    scan, _, _ = _scan(views=2, span=360)
    diagnostics = estimate_center_report(scan.geometry, scan.projections).to_dict()
    assert diagnostics["consistency_pvalue"] is None
    assert diagnostics["global_coverage_calibrated"] is False
    assert diagnostics["uncertainty_status"] == "local_matching_only"
    assert diagnostics["physical_center_status"] == "unresolved_without_motion_assumption"
    assert diagnostics["pair_mean_shift_constraints_px"] == [0.0]
    assert "local_matching_interval90_px" in sequence(diagnostics["pairs"])[0]


@pytest.mark.parametrize("form", ["indices", "mask", "slice"])
def test_calibration_subset_excludes_every_interpolation_contributor(form):
    from tomojax.alignment.api import estimate_center, estimate_center_report

    scan, _, _ = _scan(views=360, span=360)
    angles = scan.angles.copy()
    angles[180:] += 0.2
    scan = replace(scan, geometry=replace(scan.geometry, angles=angles))
    chosen = slice(1, 358) if form == "slice" else np.arange(360) % 7 != 2
    kept = np.arange(360)[chosen]
    views = kept if form == "indices" else chosen
    expected = estimate_center_report(scan.selected(kept).geometry, scan.projections[kept])
    poisoned = scan.projections.copy()
    poisoned[np.setdiff1d(np.arange(360), kept)] = np.nan
    reads = []

    class Rows:
        shape = poisoned.shape

        def __getitem__(self, key):
            reads.extend(key[0].ravel())
            assert np.isin(key[0], kept).all()
            return poisoned[key]

    report = estimate_center_report(scan.geometry, Rows(), views=views)
    assert report.geometry.detector == expected.geometry.detector
    np.testing.assert_array_equal(report.geometry.angles, scan.angles)
    assert report.to_dict()["calibration_views"] == kept.tolist()
    assert 0 < len(reads) <= 64
    assert any(len(side) == 2 for pair in report.pairs for side in (pair.first, pair.second))
    for actual, local in zip(report.pairs, expected.pairs, strict=True):
        for side in ("first", "second"):
            assert getattr(actual, side) == tuple(
                (int(kept[i]), w) for i, w in getattr(local, side)
            )
    assert (
        estimate_center(scan.geometry, poisoned, views=views).detector == report.geometry.detector
    )


@pytest.mark.parametrize(("views", "method"), [(37, "joint"), (181, "direct")])
def test_center_finds_large_offset_with_a_defective_detector_column(views, method):
    # Analytic projections of two Gaussian absorbers, independent of the projector.
    angles = np.linspace(13, 193, views)
    detector = Detector(384, 4, 0.7, 1.2, center=(3.5, 0))
    grid = Grid(64, 64, 4, 0.7, 0.7, 1.2)
    center = -115.75
    u = np.arange(detector.nu) - (detector.nu - 1) / 2 + center
    phase = np.cos(np.deg2rad(angles - 13))[:, None]
    profile = 0.4 * np.exp(-0.5 * ((u - 12 * phase) / 10) ** 2)
    profile += 0.5 * np.exp(-0.5 * ((u + 16 * phase) / 4) ** 2)
    profile[:, 94] += 1.0
    noise = np.random.default_rng(75).normal(0, 0.006, (len(angles), detector.nv, detector.nu))
    scan = tj.Scan(
        (profile[:, None] + noise).astype(np.float32), ParallelGeometry(grid, detector, angles)
    )
    result = tj.align(scan, fit="center")
    assert abs(result.scan.detector.center[0] / detector.du - center) < 0.5
    assert result.info["method"] == method
    assert (result.image is not None) == (method == "joint")


def test_center_uses_interior_angles_when_both_endpoints_have_flat_shadows(tmp_path, capsys):
    scan, *_ = _scan(views=181, span=180)
    y = np.array(scan.projections, copy=True)
    u = np.arange(y.shape[-1])
    # Different objects in the opening and closing flat fields cast moving
    # apparent centers. The same columns are also defective throughout the turn.
    t = np.linspace(0, 1, len(y))[:, None, None]
    y += (1 - t) * 6 * np.exp(-0.5 * ((u - 14) / 2) ** 2)
    y += t * 6 * np.exp(-0.5 * ((u - 24) / 3) ** 2)
    y[:, :, 51] += 3
    fitted = tj.align(replace(scan, projections=y), fit="center")
    assert fitted.info["method"] == "direct"
    assert abs(fitted.scan.detector.center[0] / scan.detector.du + 5.25) < 1.0
    assert fitted.grid is None

    import json

    from tomojax.cli.main import main

    source = tmp_path / "scan.nxs"
    target = tmp_path / "calibrated.nxs"
    tj.save(source, replace(scan, projections=y))
    args = ["align", str(source), "--fit", "center", "--progress", "json"]
    assert main([*args, "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out.splitlines()[-1])["info"]["summary"]
    assert plan["type"] == "sinogram_focus_plan" and plan["method"] == "direct"
    assert main([*args, "-o", str(target)]) == 0
    np.testing.assert_allclose(
        tj.load(target).detector.center, fitted.scan.detector.center, atol=1e-5
    )


@pytest.mark.parametrize(("width", "center"), [(24, 6.3), (32, -7.7)])
def test_fractional_center_on_a_short_detector_with_an_exclusive_half_turn(width, center):
    detector = Detector(width, width, 1, 1)
    moved = tj.simulate(
        "shepp", size=width, n_views=2 * width, detector=replace(detector, center=(center, 0))
    ).scan
    assert isinstance(moved.geometry, tj.ParallelGeometry)
    nominal = replace(moved, geometry=replace(moved.geometry, detector=detector))
    fitted = tj.align(nominal, fit="center")
    assert fitted.info["method"] == "direct"
    assert fitted.scan.detector.center[0] == pytest.approx(center, abs=0.1)


def test_short_reversed_scan_with_stationary_stripes_and_a_drifting_flat():
    width, center = 32, -5.6
    angles = np.linspace(17, 197, 96, endpoint=False)
    theta = np.deg2rad(angles)
    u = np.arange(width) - (width - 1) / 2 + center
    # Two Gaussian absorbers have sinusoidal projected positions. Both detector
    # defects stay at fixed columns while the second grows over the acquisition.
    profile = np.exp(-0.5 * ((u - (3.84 * np.sin(theta))[:, None]) / 1.76) ** 2)
    profile += 0.7 * np.exp(-0.5 * ((u + (5.12 * np.cos(theta))[:, None]) / 2.24) ** 2)
    profile += 0.35 * np.cos(1.7 * u)
    profile += (
        0.65 * np.linspace(0, 1, len(angles))[:, None] * np.exp(-0.5 * ((u + 7.04) / 2.88) ** 2)
    )
    detector = Detector(width, 1, 0.8, 1.2)
    geometry = ParallelGeometry(Grid(width, width, 1, 0.8, 0.8, 1.2), detector, angles[::-1])
    fitted = tj.align(tj.Scan(profile[::-1, None].astype(np.float32), geometry), fit="center")
    assert fitted.scan.detector.center[0] / detector.du == pytest.approx(center, abs=0.1)


@pytest.mark.parametrize(("seed", "center"), [(0, -7.4), (2, 4.7)])
def test_half_turn_focus_on_broad_absorbers_extending_beyond_the_detector(seed, center):
    # Analytic projections of eight Gaussians. The finite detector cuts through
    # their tails at both ends, producing a different boundary value at every angle.
    rng = np.random.default_rng(seed)
    views, height, width = 384, 10, 64
    angles = np.linspace(0, 180, views, endpoint=False)
    theta = np.deg2rad(angles)
    u = np.arange(width) - (width - 1) / 2 + center
    v = np.arange(height) - (height - 1) / 2
    panels = np.zeros((views, height, width))
    for _ in range(8):
        x, y = rng.uniform(-0.6 * width, 0.6 * width, 2)
        z = rng.uniform(-height, height)
        sx, sy = rng.uniform(0.13 * width, 0.34 * width, 2)
        sz = rng.uniform(0.5 * height, 1.3 * height)
        radius = np.hypot(sx * np.cos(theta), sy * np.sin(theta))
        offset = (u - (x * np.cos(theta) - y * np.sin(theta))[:, None]) / radius[:, None]
        amplitude = rng.uniform(0.006, 0.02) * sx * sy / radius
        panels += amplitude[:, None, None] * np.exp(
            -0.5 * (offset[:, None, :] ** 2 + ((v - z) / sz)[None, :, None] ** 2)
        )
    panels += rng.normal(0, 0.002, panels.shape)
    geometry = ParallelGeometry(
        Grid(width, width, height, 1, 1, 1), Detector(width, height, 1, 1), angles
    )
    fitted = tj.align(tj.Scan(panels.astype(np.float32), geometry), fit="center")
    assert fitted.scan.detector.center[0] == pytest.approx(center, abs=0.5)


def test_full_turn_center_ignores_a_one_sided_detector_smear():
    """A smear along the rows mirrors between conjugate views; it must not move the axis."""
    n, views, axis = 256, 720, -23.4
    angles = np.linspace(0, 360, views, endpoint=False)
    u = np.arange(n) - (n - 1) / 2 + axis
    theta = np.deg2rad(angles)
    rng = np.random.default_rng(3)
    sino = np.zeros((views, n))
    for _ in range(30):
        radius, phase, size = (
            70 * np.sqrt(rng.random()),
            2 * np.pi * rng.random(),
            rng.uniform(1, 4),
        )
        track = radius * np.cos(theta + phase)
        sino += rng.uniform(0.2, 1) * size * np.exp(-0.5 * ((u - track[:, None]) / size) ** 2)
    # Half the signal trails to the right with a 6-pixel decay: a 3-pixel mean delay.
    tail = np.exp(-np.arange(1, 32) / 6.0)
    tail *= 0.5 / tail.sum()
    kernel = np.r_[np.zeros(31), 0.5, tail]
    smeared = np.stack([np.convolve(row, kernel, mode="same") for row in sino])
    data = np.broadcast_to(smeared[:, None], (views, 4, n)).astype(np.float32).copy()
    geometry = ParallelGeometry(Grid(n, n, 4, 1.0, 1.0, 1.0), Detector(n, 4, 1.0, 1.0), angles)
    fit = tj.align(tj.Scan(data, geometry), fit="center")
    assert mapping(fit.info["calibration"])["center"]["change"] == pytest.approx(axis, abs=0.3)


def test_center_fit_methods_are_replayable_and_settings_require_joint():
    scan, *_ = _scan(views=181, span=180)
    default = tj.align(scan, fit="center")
    method = default.info["method"]
    assert isinstance(method, str) and method == "direct"
    direct = tj.align(scan, method=method)
    assert direct.info["method"] == "direct" and direct.info["fit"] == ["center"]
    assert mapping(direct.info["diagnostics"])["estimator"] == "sinogram-focus"
    assert required(direct.diagnostics).estimator == "sinogram-focus"
    assert required(direct.diagnostics).focus_px == mapping(direct.info["diagnostics"])["focus_px"]
    assert direct.scan.detector.center == default.scan.detector.center
    assert len(repr(direct)) < 110 and "direct" in repr(direct)
    sparse = scan.selected(slice(None, None, 18))
    with pytest.raises(tj.InvalidParameter, match="well-sampled"):
        tj.align(sparse, method="direct")
    for source in (scan, sparse):
        for align in (
            lambda source=source: tj.align(source, fit="center", iterations=8),
            lambda source=source: tj.align(source, fit="center", region="cube"),
            lambda source=source: tj.align(source, fit="center", shape=(8, 8, 8)),
        ):
            with pytest.raises(tj.InvalidParameter, match='method="joint"'):
                align()
    with pytest.raises(tj.InvalidParameter, match="center"):
        tj.align(scan, method="direct", fit="tilt")


@pytest.mark.parametrize("method", ["direct", "opposite-views"])
def test_center_diagnostics_survive_reload(method, tmp_path):
    scan, *_ = _scan(views=180, span=360)
    result = tj.align(scan, method=method)
    diagnostics = required(result.diagnostics)
    record = mapping(result.info["diagnostics"])
    if method == "direct":
        assert diagnostics.estimator == "opposing-ray correlation"
        assert diagnostics.agreement == record["agreement"]
        assert diagnostics.overlap_px == record["overlap_px"]
        assert diagnostics.pair_scatter_px is None
    else:
        assert diagnostics.estimator is None
        assert diagnostics.pair_scatter_px == record["pair_scatter_px"]
        assert diagnostics.consistency_pvalue == record["consistency_pvalue"]
    path = tmp_path / "fit.nxs"
    tj.save(path, result)
    assert tj.load_alignment(path).diagnostics == diagnostics
    assert tj.Alignment(scan, {"method": "joint"}).diagnostics is None
