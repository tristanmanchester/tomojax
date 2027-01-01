"""Access to native rows, retained fits and actual eager/lazy reconstruction paths."""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
import pytest

import tomojax as tj
from tomojax.alignment import AlignConfig
from tomojax.core.projections import ProjectionSource
from tomojax.corrections import Rings, Step, Zingers, correct_frames


@dataclass(frozen=True, kw_only=True)
class LoggedFrames:
    data: np.ndarray
    requests: list

    first: int = 0

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def shape(self):
        return self.data.shape

    def window(self, rows, cols):
        return LoggedFrames(data=self.data[:, rows, cols], requests=self.requests, first=rows.start)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, views):
        indices = np.arange(len(self.data))[views]
        self.requests.append((indices.tolist(), self.first, self.first + self.shape[1]))
        return self.data[views]


def test_reads_native_halos_and_fits_each_requested_row_once(monkeypatch):
    geometry = tj.ParallelGeometry(
        tj.Grid(12, 12, 9, 1, 1, 1), tj.Detector(12, 9, 1, 1), np.arange(24) * 7.5
    )
    counts = np.random.default_rng(42).integers(50, 200, (24, 9, 12), dtype=np.uint16)
    raw = LoggedFrames(data=counts, requests=[])
    fits = []
    original = Rings.fit

    def fit(step, pixels):
        fits.append(pixels.shape)
        return original(step, pixels)

    monkeypatch.setattr(Rings, "fit", fit)
    source = tj.Frames(raw, geometry, white_level=200).corrected(Zingers(), Rings()).projections
    assert raw.requests == [] and fits == []
    with pytest.raises(TypeError, match=r"scan.held\(\)"):
        np.asarray(source)
    assert isinstance(source, ProjectionSource)
    first = source.views(np.array([7, 3, 7]), 2, 5)
    assert fits == [(24, 3, 12)]
    assert all(lo == 1 and hi == 6 for _, lo, hi in raw.requests)
    second = source.views(np.array([3, 7]), 4, 6)
    assert fits == [(24, 3, 12), (24, 1, 12)]
    np.testing.assert_array_equal(first[[1, 0], -1], second[:, 0])


@pytest.mark.parametrize("steps", [(), (Rings(),)])
def test_prefetched_raw_batches_match_selected_views_across_flat_intervals(steps):
    n, nv, nu = 11, 6, 8
    nominal = tj.ParallelGeometry(
        tj.Grid(nu, nu, nv, 1, 1, 1), tj.Detector(nu, nv, 1, 1), np.arange(n) * 15
    )
    counts = np.arange(n * nv * nu).reshape(n, nv, nu).astype(">u2")
    flats = np.stack([np.full((nv, nu), v, np.float32) for v in (510, 640, 800)])
    flats[:, :, 2] = 0
    frames = tj.Frames(
        LoggedFrames(data=counts, requests=[]),
        nominal,
        flats=flats,
        flat_positions=np.array([0, 5, 10]),
    )
    source = frames.corrected(*steps, views_per_batch=4).projections
    assert isinstance(source, ProjectionSource)
    with pytest.raises(ValueError, match="positive"):
        list(source.batches(0))
    assert list(source.batches(2, views=slice(5, 5))) == []
    with pytest.raises(ValueError, match="consecutive"):
        list(source.batches(2, views=slice(None, None, 2)))
    selected = list(source.batches(3, views=slice(2, 10)))
    assert [start for start, _ in selected] == [2, 5, 8]
    np.testing.assert_array_equal(
        np.concatenate([block for _, block in selected]), source.views(slice(2, 10))
    )
    batches = list(source.batches(3))
    assert [start for start, _ in batches] == [0, 3, 6, 9]
    np.testing.assert_array_equal(
        np.concatenate([block for _, block in batches]), source.views(slice(None))
    )


def test_binning_and_cropping_bound_each_native_read():
    from tomojax.corrections.source import binned_source

    data = np.arange(11 * 8 * 12, dtype=np.float32).reshape(11, 8, 12)

    def read(ids, first, stop):
        assert len(ids) * (stop - first) <= 2 * 8
        return data[ids, first:stop]

    source = ProjectionSource(data.shape, read, batch=2)
    crop = source.subset(slice(None), slice(1, 7), slice(2, 10))
    result = binned_source(crop, 2).rows(0, 3)
    expected = data[:, 1:7, 2:10].reshape(11, 3, 2, 4, 2).mean((2, 4))
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("rows_in_memory", [0, 2, 4])
def test_sparse_binned_ring_sample_groups_native_rows_within_host_memory(
    tmp_path, monkeypatch, rows_in_memory
):
    import h5py

    from tomojax.io.api import locate_frames

    n, height, width = 12, 16, 10
    values = np.random.default_rng(42).integers(50, 200, (n, height, width), dtype=np.uint16)
    path = tmp_path / "counts.h5"
    with h5py.File(path, "w") as file:
        file.create_dataset("data", data=values, chunks=(1, height, width))
    geometry = tj.ParallelGeometry(
        tj.Grid(width, width, height, 1, 1, 1), tj.Detector(width, height, 1, 1), np.arange(n) * 15
    )
    views = np.array([7, 1, 7])[:, None]
    rows = np.array([5, 1, 7, 0, 1])
    expected = tj.Frames(values, geometry, white_level=200).corrected(Rings(), binning=2)
    assert isinstance(expected.projections, ProjectionSource)
    panel = expected.projections.rows(0, height // 2)

    counts = locate_frames(str(path), data_path="/data").stack
    source = tj.Frames(counts, geometry, white_level=200).corrected(Rings(), binning=2)
    groups = []
    read = type(counts).sampled_rows

    def sampled(stack, ids, native):
        np.testing.assert_array_equal(ids, np.arange(n))
        groups.append(native.tolist())
        return read(stack, ids, native)

    row_bytes = n * 2 * width * values.itemsize
    monkeypatch.setattr(type(counts), "sampled_rows", sampled)
    monkeypatch.setattr(
        "tomojax.core.host_volume.host_available_memory_bytes",
        lambda: 8 * rows_in_memory * row_bytes,
    )
    np.testing.assert_array_equal(source.projections[views, rows, 1::2], panel[views, rows, 1::2])
    native = [0, 1, 2, 3, 10, 11, 14, 15]
    assert groups == {0: [], 2: [native[:4], native[4:]], 4: [native]}[rows_in_memory]


def test_holding_a_cropped_panel_reads_complete_rows_within_the_native_batch_budget():
    data = np.arange(20 * 40 * 3, dtype=np.float32).reshape(20, 40, 3)
    calls = []

    def read_rows(first, stop):
        calls.append((first, stop))
        return jnp.asarray(data[:, first:stop])

    source = ProjectionSource(data.shape, lambda *_: pytest.fail("unexpected view read"), batch=2)
    source.device_rows = read_rows
    cropped = source.subset(slice(None), slice(8, 18), slice(1, 3))
    np.testing.assert_array_equal(cropped.held(), data[:, 8:18, 1:3])
    assert calls == [(8, 12), (12, 16), (16, 18)]


def test_transmission_fit_and_overlapping_partial_counts_are_recorded_once():
    @dataclass(frozen=True)
    class RemoveMean(Step):
        domain = "transmission"
        whole_rows = True

        def fit(self, rows):
            return jnp.mean(rows, axis=0)

        def apply_fit(self, batch, fit):
            return batch - fit

    counts = np.arange(6 * 5 * 8, dtype=np.float32).reshape(6, 5, 8)
    geometry = tj.ParallelGeometry(
        tj.Grid(8, 8, 5, 1, 1, 1), tj.Detector(8, 5, 1, 1), np.arange(6) * 30
    )
    frames = tj.Frames(counts, geometry, white_level=256, linear_limit=(200, "camera"))
    scan = frames.corrected(RemoveMean())
    source = scan.projections
    assert isinstance(source, ProjectionSource)
    source.views(np.array([1, 1]), 1, 3)
    source.rows(0, 3)
    assert "nonpositive_transmission" not in scan.corrections[-1].found
    source.rows(2, 5)
    expected = correct_frames(
        counts,
        flats=None,
        darks=None,
        flat_positions=None,
        white_level=256,
        steps=(RemoveMean(),),
        epsilon=1e-6,
        linear_limit=(200, "camera"),
    )
    assert scan.corrections == expected.records
    np.testing.assert_allclose(scan.held().projections, expected.projections, atol=1e-6)
    assert scan.corrections == expected.records


@pytest.mark.parametrize("kind", ["parallel", "cone", "lamino"])
def test_direct_volume_and_joint_fit_match_eager_calibration(kind, monkeypatch, tmp_path):
    simulated = tj.simulate("cube", geometry=kind, size=16, n_views=36, translation_sigma=0.25)
    geometry = simulated.scan.geometry
    counts = 1024 * np.exp(-0.1 * np.asarray(simulated.scan.projections))
    frames = tj.Frames(counts, geometry, white_level=1024)
    scan = frames.corrected(Zingers(), Rings())
    reference = correct_frames(
        counts,
        flats=None,
        darks=None,
        flat_positions=None,
        white_level=1024,
        steps=(Zingers(), Rings(geometry)),
        epsilon=1e-6,
    )
    eager = tj.Scan(reference.projections, geometry)

    def unexpected_hold(*args, **kwargs):
        pytest.fail("one-pass consumer requested a held projection stack")

    monkeypatch.setattr(ProjectionSource, "held", unexpected_hold)
    tj.save(tmp_path / "corrected.nxs", scan)
    np.testing.assert_allclose(
        tj.load(tmp_path / "corrected.nxs").projections, eager.projections, atol=1e-6
    )
    # The worker also accepts the projections member as input to the matched transpose.
    adjoint = frames.corrected(Zingers(), Rings(), views_per_batch=7)
    np.testing.assert_allclose(
        tj.backproject(geometry, adjoint.projections),
        tj.backproject(geometry, eager.projections),
        rtol=2e-5,
        atol=2e-6,
    )
    for method in ("fbp", "fourier") if kind == "parallel" else ("fbp",):
        expected = np.asarray(tj.reconstruct(eager, method).volume)
        actual = np.asarray(tj.reconstruct(scan, method).volume)
        contrast = np.ptp(np.percentile(expected, [1, 99]))
        assert np.max(np.abs(actual - expected)) <= 0.001 * contrast
    config = AlignConfig(iterations=2, image_iterations=3, levels=(1,), refine_iterations=0)
    actual = tj.align(scan, config=config).poses
    expected = tj.align(eager, config=config).poses
    assert np.any(expected[:, 3:5])
    delta = (actual[:, 3:5] - expected[:, 3:5]) / (scan.detector.du, scan.detector.dv)
    assert np.sqrt(np.mean(np.sum(delta**2, axis=1))) <= 0.01


def test_checkpoint_binds_raw_samples_and_recipe_without_fitting_detector_rows(monkeypatch):
    from tomojax.core.checkpoint import identity

    geometry = tj.ParallelGeometry(
        tj.Grid(9, 9, 23, 1, 1, 1), tj.Detector(9, 23, 1, 1), np.arange(33) * 5
    )
    counts = np.full((33, 23, 9), 800.0, np.float32)

    def rejected(*args):
        pytest.fail("fingerprinting a scan fitted a detector row")

    monkeypatch.setattr(Rings, "fit", rejected)

    def fingerprint(white, groups, rows):
        scan = tj.Frames(counts, geometry, white_level=white).corrected(Rings(views=groups))
        return identity(input=scan.cropped(rows, slice(None)).projections)

    first = fingerprint(1000, 8, slice(1, 9))
    assert first == fingerprint(1000, 8, slice(1, 9))
    assert first != fingerprint(1100, 8, slice(1, 9))
    assert first != fingerprint(1000, 16, slice(1, 9))
    assert first != fingerprint(1000, 8, slice(2, 10))
    counts[10, 3, 7] += 1
    assert first != fingerprint(1000, 8, slice(1, 9))


@pytest.mark.parametrize(
    "views", [0, slice(None, None, -1), np.array([3, 0]), np.array([[3], [0]])]
)
@pytest.mark.parametrize("rows", [1, slice(1, 1), slice(None, None, -2), np.array([2, 0])])
@pytest.mark.parametrize("cols", [1, slice(None, None, 2), np.array([4, 1])])
def test_lazy_detector_indexing_matches_stored_pixels(views, rows, cols):
    pixels = np.arange(60, dtype=np.float32).reshape(4, 3, 5)
    source = ProjectionSource(pixels.shape, lambda ids, first, stop: pixels[ids, first:stop])
    np.testing.assert_array_equal(source[views, rows, cols], pixels[views, rows, cols])


def test_projection_source_rejects_an_extra_axis_and_keeps_reversed_subset():
    pixels = np.arange(60, dtype=np.float32).reshape(4, 3, 5)
    source = ProjectionSource(pixels.shape, lambda ids, first, stop: pixels[ids, first:stop])
    with pytest.raises(IndexError):
        source[:, :, :, 0]
    reversed_rows = slice(None, None, -1)
    np.testing.assert_array_equal(
        source.subset(slice(None), reversed_rows, slice(None)).rows(0, 3), pixels[:, ::-1]
    )
