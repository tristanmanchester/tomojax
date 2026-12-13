"""Streamed detector rows come from raw blocks sized for the file system and the host."""

from functools import partial

import numpy as np
import pytest

from tomojax.corrections import _row_slabs  # check-public-imports: allow-private
from tomojax.corrections.api import corrected_row_source

MiB, GiB = 1 << 20, 1 << 30


@pytest.mark.parametrize(
    ("views", "room", "rows"),
    [
        # Each view's read is a megabyte: 204 rows of 5,120 bytes.
        (8000, None, 204),
        (8000, 1000 * GiB, 204),
        # A host with 24 GiB to spare holds blocks of 1 GiB.
        (8000, 24 * GiB, GiB // (8000 * 5120)),
        (8000, 8 * GiB, (8 * GiB // 24) // (8000 * 5120)),
        (8000, 12 * MiB, 1),
        # Between the two: a twenty-fourth of the room.
        (8000, 96 * GiB, 4 * GiB // (8000 * 5120)),
        # Few views read a megabyte each within 1 GiB.
        (900, None, GiB // (900 * 5120)),
        # A block never has more rows than the detector.
        (50, None, 2160),
    ],
)
def test_blocks_read_a_megabyte_per_view_within_an_eighth_of_the_room(
    monkeypatch, views, room, rows
):
    monkeypatch.setattr(_row_slabs, "host_available_memory_bytes", lambda: room)
    assert _row_slabs.block_rows((views, 2160, 2560), 2) == rows


class Lazy:
    """Detector windows of a stack, read only as whole windows, counting the reads."""

    def __init__(self, data):
        self.data, self.shape, self.dtype = data, data.shape, data.dtype
        self.reads = []

    def window(self, rows, cols):
        parent = self

        class Window:
            def __getitem__(self, key):
                assert key == slice(None)
                parent.reads.append((rows.start, rows.stop))
                return parent.data[:, rows, cols].copy()

        return Window()


def test_rows_across_raw_blocks_match_the_stack_in_memory(monkeypatch):
    # Two-row blocks: a three-row request spans two of them.
    monkeypatch.setattr(_row_slabs, "BLOCK_BYTES", 2 * 6 * 5 * 2)
    monkeypatch.setattr(_row_slabs, "RUN_BYTES", 1)
    rng = np.random.default_rng(4)
    raw = rng.integers(300, 900, (6, 9, 5)).astype(">u2")
    corrected = partial(
        corrected_row_source,
        flats=None,
        flat_positions=None,
        darks=None,
        white_level=1000.0,
        steps=(),
        epsilon=1e-6,
    )
    lazy = Lazy(raw)
    requests = [(0, 2), (1, 4), (3, 4), (4, 7), (2, 3), (7, 9)]
    with (
        corrected(lazy) as streamed,  # ty: ignore[invalid-argument-type]
        corrected(raw) as resident,
    ):
        for first, stop in requests:
            got, want = streamed(first, stop), resident(first, stop)
            np.testing.assert_array_equal(got.projections, want.projections)
            np.testing.assert_allclose(
                got.projections, -np.log(raw[:, first:stop] / 1000.0), rtol=1e-6
            )
    assert set(lazy.reads) <= {(0, 2), (2, 4), (4, 6), (6, 8), (8, 9)}


@pytest.mark.parametrize("view_batch", [None, 3])
def test_raw_fbp_reads_row_blocks_across_filter_batches(tmp_path, monkeypatch, view_batch):
    import h5py

    import tomojax as tj
    from tomojax.recon import FBPConfig, FBPHostConfig, fbp_host

    n, nv, nu = 23, 9, 11
    counts = np.random.default_rng(38).integers(50, 900, size=(n, nv, nu), dtype=np.uint16)
    path = tmp_path / "counts.h5"
    with h5py.File(path, "w") as file:
        file["counts"] = counts
    geometry = tj.ParallelGeometry(
        tj.Grid(nu, nu, nv, 1, 1, 1), tj.Detector(nu, nv, 1, 1), np.arange(n) * 180 / n
    )
    frames = tj.load_frames(
        path, data_path="/counts", geometry=geometry, angles=geometry.angles, flats=1000, darks=0
    )
    scan = frames.corrected(views_per_batch=view_batch)
    # Three-row storage blocks, two-plane slabs, four-view filter batches.
    monkeypatch.setattr(_row_slabs, "BLOCK_BYTES", 3 * n * nu * counts.itemsize)
    monkeypatch.setattr(_row_slabs, "RUN_BYTES", 1)
    cfg = FBPHostConfig(slices_per_batch=2, views_per_batch=4, fbp=FBPConfig(exterior="zero"))
    expected = fbp_host(
        geometry,
        geometry.grid,
        geometry.detector,
        -np.log(counts.astype(np.float32) / 1000),
        config=cfg,
    )
    reader = type(frames.counts)
    read = reader.__getitem__
    reads = []

    def measured(stack, views):
        reads.append((stack.first_row, stack.rows, len(stack.frames[views])))
        return read(stack, views)

    monkeypatch.setattr(reader, "__getitem__", measured)
    actual = fbp_host(geometry, geometry.grid, geometry.detector, scan.projections, config=cfg)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
    assert reads == [(0, 3, n), (3, 3, n), (6, 3, n)]


@pytest.mark.parametrize("cone", [False, True])
def test_streamed_fbp_checks_samples_when_the_solver_reads_them(monkeypatch, cone):
    import tomojax as tj
    from tomojax import backends
    from tomojax._workflow.planning import resolve_reconstruction
    from tomojax.core.projections import ProjectionSource
    from tomojax.recon import FBPConfig

    grid = tj.Grid(5, 5, 3, 1, 1, 1)
    detector = tj.Detector(7, 5, 1, 1)
    angles = np.arange(0, 360, 30)
    geometry = (
        tj.ConeGeometry(grid, detector, angles, tj.ConeBeam(50, 80))
        if cone
        else tj.ParallelGeometry(grid, detector, angles)
    )
    pixels = np.ones((len(angles), 5, 7), np.float32)
    pixels[5, 2, 3] = np.nan
    reads = []

    def read(views, first, stop):
        reads.append((first, stop))
        return pixels[views, first:stop]

    monkeypatch.setattr(backends, "device_free_memory_bytes", lambda **kw: 1)
    scan = tj.Scan(ProjectionSource(pixels.shape, read), geometry)
    config = FBPConfig(exterior="zero")
    resolve_reconstruction(scan, "fbp", config=config)
    assert reads == []
    with pytest.raises(tj.InvalidParameter, match="finite") as failure:
        tj.reconstruct(scan, "fbp", config=config)
    assert failure.value.path == "source"
    assert reads
