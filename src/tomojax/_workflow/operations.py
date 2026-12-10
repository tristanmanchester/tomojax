"""TomoJAX's workflow API: scans, reconstructions and alignments.

A :class:`Scan` is projections together with the geometry that produced them;
every operation takes one and returns a result that carries its geometry, so
results can be reconstructed, aligned again or saved without restating it::

    import tomojax as tj

    scan = tj.load("scan.nxs")
    recon = tj.reconstruct(scan)  # Geometry-aware automatic reconstruction
    result = tj.align(scan)
    tj.save("recon.nxs", tj.reconstruct(result.scan, method="cgls"))
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
import logging
import os
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import numpy as np

from tomojax import _typed_arrays, progress
from tomojax._loading.loader import load
from tomojax._parameters import (
    AlignMethod,
    AnnotationModule,
    Filter,
    Fit,
    Method,
    RegionName,
    method_fit,
)
from tomojax._scan.model import (
    Alignment,
    Reconstruction,
    Scan,
    frame_output_grid,
    geometry_of,
    rebuild,
)
from tomojax._scan.simulation import Simulation
from tomojax._typed_arrays import Device
from tomojax.alignment import AlignConfig
from tomojax.core.input_files import check_output, reading
from tomojax.core.projections import ProjectionSource
from tomojax.core.registration import recorded_length_unit, registration
from tomojax.errors import explain_cuda_failure
from tomojax.geometry import Grid, ScanGeometry
from tomojax.progress import warn
from tomojax.recon.api import MethodConfig

if TYPE_CHECKING:
    from collections.abc import Callable

    import jax

    from tomojax import corrections
    from tomojax._typed_arrays import ProjectionSamples
    from tomojax._workflow import region as _region
    from tomojax._workflow.planning import ResolvedReconstruction
    from tomojax._workflow.smooth_alignment import CenterSelection, JointSelection
    from tomojax.core.host_volume import HostStack, WorkArray
    from tomojax.geometry import Detector
    from tomojax.io import ProjectionDataset
else:
    corrections = AnnotationModule("tomojax.corrections")
    _region = AnnotationModule("tomojax._workflow.region")

type Region = RegionName | _region.RegionEstimate
LOG = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- files


def load_reconstruction(path: str | PathLike[str]) -> Reconstruction:
    """Load a reconstruction or alignment image saved by :func:`save` or ``tomojax`` commands.

    The reconstruction has its scan when the file holds the projections (saved with
    ``include_scan=True``, or an alignment). When loading an alignment file, the
    returned reconstruction's :attr:`~Reconstruction.grid` is the working image's
    grid while ``scan.grid`` remains the scan's own grid; use
    :func:`load_alignment` to reload an :class:`Alignment` directly. A file saved
    without projections, as ``tomojax reconstruct`` writes by default, gives a
    reconstruction whose ``scan`` is None; ``info["source"]`` names the projections
    it came from. Nothing looks for them.

    Parameters
    ----------
    path : str or path-like
        Saved reconstruction dataset.

    Returns
    -------
    Reconstruction
        Volume, geometry, stored settings and, when saved with them, the scan.

    Raises
    ------
    ValueError
        If the dataset has no reconstructed volume.
    FileNotFoundError
        If the input does not exist.

    Examples
    --------
    >>> import tomojax as tj
    >>> recon = tj.load_reconstruction("recon.nxs")  # doctest: +SKIP
    """
    from tomojax.io import load_dataset

    with reading(Path(path), owner="result"):
        return reconstruction_from_record(path, load_dataset(os.fspath(path)), load)


def _scan_of_record(
    path: str | PathLike[str],
    record: ProjectionDataset,
    read_scan: Callable[[str | PathLike[str]], Scan],
) -> Scan:
    if record.source_format == "tomojax":
        from tomojax._loading.loader import scan_in_result
        from tomojax.io.api import replace_dataset

        return scan_in_result(Path(path), replace_dataset(record, volume=None))
    return read_scan(path)


def reconstruction_from_record(
    path: str | PathLike[str],
    record: ProjectionDataset,
    read_scan: Callable[[str | PathLike[str]], Scan],
) -> Reconstruction:
    from tomojax.io.api import replace_dataset, saved_volume_grid

    if record.volume is None:
        raise ValueError(f"{path} holds no reconstructed volume")
    meta = record.geometry_metadata
    if meta.get("volume_role") == "phantom":
        raise ValueError(
            f"{path} holds a simulation phantom, not a reconstruction; "
            "load it with tomojax.load_simulation"
        )
    scan = None if record.projections is None else _scan_of_record(path, record, read_scan)
    geometry = geometry_of(record, apply_poses=True) if scan is None else scan.geometry
    info = meta.get("reconstruction_info", meta.get("alignment_info"))
    aligned = "reconstruction_method" not in meta and "alignment_info" in meta
    volume_grid = saved_volume_grid(record.grid, meta)
    if volume_grid is not None and volume_grid != geometry.grid:
        geometry = rebuild(geometry, grid=volume_grid)
    return Reconstruction(
        volume=np.asarray(record.volume),
        geometry=geometry,
        method="align" if aligned else str(meta.get("reconstruction_method", "unknown")),
        info=dict(info) if isinstance(info, dict) else {},
        scan=scan,
        length_unit=recorded_length_unit(meta),
        source_path=str(Path(path).resolve()),
        source_record=replace_dataset(record, volume=None) if scan is None else None,
    )


def load_simulation(path: str | PathLike[str]) -> Simulation:
    """Load a :class:`Simulation` saved by :func:`save` or ``tomojax simulate``.

    Parameters
    ----------
    path : str or path-like
        Saved simulation dataset.

    Returns
    -------
    Simulation
        The simulated scan, ground-truth phantom ``(nz, ny, nx)``, and any true poses.

    Raises
    ------
    ValueError
        If the dataset holds no simulation phantom.
    FileNotFoundError
        If the input does not exist.

    Examples
    --------
    >>> import tomojax as tj
    >>> scan, phantom = tj.load_simulation("synthetic.nxs")  # doctest: +SKIP
    """
    from tomojax.io import load_dataset

    with reading(Path(path), owner="result"):
        return simulation_from_record(path, load_dataset(os.fspath(path)), load)


def simulation_from_record(
    path: str | PathLike[str],
    record: ProjectionDataset,
    read_scan: Callable[[str | PathLike[str]], Scan],
) -> Simulation:
    if record.volume is None or record.geometry_metadata.get("volume_role") != "phantom":
        raise ValueError(f"{path} holds no simulation phantom")
    return Simulation(_scan_of_record(path, record, read_scan), np.asarray(record.volume))


def load_alignment(path: str | PathLike[str]) -> Alignment:
    """Load an :class:`Alignment` saved by :func:`save` or ``tomojax align``.

    Preserves the scan's own grid on ``result.scan.grid`` separately from the
    working image's grid on ``result.grid``, and supports image-free center
    alignments such as axial ``fit="center"`` and ``method="opposite-views"``
    (leaving ``image`` and ``grid`` None).

    Parameters
    ----------
    path : str or path-like
        Saved alignment dataset.

    Returns
    -------
    Alignment
        Aligned scan, stored alignment record and optional working image and grid.

    Raises
    ------
    ValueError
        If the dataset holds no alignment record.
    FileNotFoundError
        If the input does not exist.

    Examples
    --------
    >>> import tomojax as tj
    >>> result = tj.load_alignment("aligned.nxs")  # doctest: +SKIP
    """
    from tomojax.io import load_dataset

    with reading(Path(path), owner="result"):
        return alignment_from_record(path, load_dataset(os.fspath(path)), load)


def alignment_from_record(
    path: str | PathLike[str],
    record: ProjectionDataset,
    read_scan: Callable[[str | PathLike[str]], Scan],
) -> Alignment:
    meta = record.geometry_metadata
    raw_info = meta.get("alignment_info")
    if not isinstance(raw_info, dict):
        raise ValueError(f"{path} holds no alignment record")
    scan = _scan_of_record(path, record, read_scan)
    info = dict(raw_info)
    raw_working_grid = info.pop("working_grid", None)
    image = None if record.volume is None else np.asarray(record.volume)
    if image is None:
        working_grid: Grid | None = None
    elif isinstance(raw_working_grid, dict):
        working_grid = Grid.from_dict(raw_working_grid)
    else:
        working_grid = scan.grid
    return Alignment(scan=scan, info=info, image=image, grid=working_grid)


def validate_save(
    path: Path, item: Scan | Reconstruction | Alignment | Simulation, *, include_scan: bool
) -> None:
    """Check the destination format and availability of the requested scan before writing."""
    from tomojax.errors import InvalidParameter
    from tomojax.io.dataset_paths import check_native_destination

    check_output(path)
    check_native_destination(path)
    if isinstance(item, Reconstruction) and item.scan is None and include_scan:
        raise InvalidParameter(
            "include_scan", "this reconstruction was loaded without its scan: there is none to save"
        )


def save(
    path: str | PathLike[str],
    item: Scan | Reconstruction | Alignment | Simulation,
    *,
    include_scan: bool = False,
) -> None:
    """Save a scan, reconstruction, alignment or simulation as a TomoJAX dataset.

    A reconstruction is saved with its volume, geometry and full record, and names
    the projections it came from (``info["source"]``: their path, shape, size and a
    hash of three views); ``include_scan=True`` saves the scan too, so the file also
    reloads with :func:`load`. An alignment is saved as its corrected scan with its
    poses and, for joint fits, its working image. A simulation is saved as its scan
    together with its ground-truth phantom as the stored volume.

    Parameters
    ----------
    path : str or path-like
        Output dataset path. Existing outputs can be replaced. Files used by live
        TomoJAX inputs in this process are protected, including linked storage and aliases.
    item : Scan, Reconstruction, Alignment or Simulation
        Scan or result to save with its geometry and metadata.
    include_scan : bool, optional
        Also save a reconstruction's scan. Default is False.

    Returns
    -------
    None
        Write the dataset to disk.

    Raises
    ------
    TypeError
        If item is not a scan, reconstruction, alignment or simulation.
    ValueError
        If the output format is unsupported, or ``include_scan`` is asked of a
        reconstruction loaded without its scan.

    Examples
    --------
    >>> import tomojax as tj
    >>> scan = tj.load("scan.nxs")  # doctest: +SKIP
    >>> tj.save("copy.nxs", scan)  # doctest: +SKIP
    """
    from tomojax._scan.records import result_dataset
    from tomojax.io import save_dataset

    with progress.task("save", Path(path).name, None, ""):
        validate_save(Path(path), item, include_scan=include_scan)
        save_dataset(path, result_dataset(item, include_scan=include_scan))


# ----------------------------------------------------------------------------- operations


def project(
    geometry: ScanGeometry,
    volume: np.ndarray | _typed_arrays.JaxArray,
    *,
    grid: Grid | None = None,
    devices: Device | Sequence[Device] | None = None,
) -> _typed_arrays.JaxArray:
    """Project a volume through the supplied geometry.

    Parameters
    ----------
    geometry : ScanGeometry
        Per-view geometry defining the matched projector.
    volume : numpy.ndarray or jax.Array
        Volume in (z, y, x) order.
    grid : Grid or None, optional
        Voxel grid; None uses the geometry's grid.
    devices : jax.Device or sequence of jax.Device or None, optional
        Devices sharing the views; None uses the current default device.

    Returns
    -------
    jax.Array
        Line-integral projections, shape (views, detector.nv, detector.nu);
        single-slice 2D input returns (views, detector.nu).

    Raises
    ------
    ValueError
        If dimensions or geometry metadata do not match the operation.

    Examples
    --------
    >>> import tomojax as tj
    >>> scan = tj.load("scan.nxs")  # doctest: +SKIP
    >>> recon = tj.reconstruct(scan)  # doctest: +SKIP
    >>> projections = tj.project(recon.geometry, recon.volume)  # doctest: +SKIP
    """
    from tomojax.recon.api import project as _project

    with progress.task("project", "project", None, ""):
        return _project(geometry, volume, grid=grid, devices=devices)


def backproject(
    geometry: ScanGeometry,
    projections: np.ndarray | _typed_arrays.JaxArray | ProjectionSource,
    *,
    grid: Grid | None = None,
    devices: Device | Sequence[Device] | None = None,
) -> _typed_arrays.JaxArray:
    """Apply the exact transpose of the forward projector.

    Parameters
    ----------
    geometry : ScanGeometry
        Per-view geometry defining the matched projector.
    projections : numpy.ndarray, jax.Array or corrected projection source
        Line integrals in (view, v, u) order, or (view, u) for a single slice.
    grid : Grid or None, optional
        Voxel grid; None uses the geometry's grid.
    devices : jax.Device or sequence of jax.Device or None, optional
        Devices sharing the views; None uses the current default device.

    Returns
    -------
    jax.Array
        Adjoint volume, shape (grid.nz, grid.ny, grid.nx), or (grid.ny, grid.nx)
        for a single-slice 2D input.

    Raises
    ------
    ValueError
        If dimensions or geometry metadata do not match the operation.

    Examples
    --------
    >>> import tomojax as tj
    >>> scan = tj.load("scan.nxs")  # doctest: +SKIP
    >>> volume = tj.backproject(scan.geometry, scan.projections)  # doctest: +SKIP
    """
    from tomojax.recon.api import backproject as _backproject

    with progress.task("backproject", "backproject", None, ""):
        if isinstance(projections, ProjectionSource):
            from tomojax._data import views_of
            from tomojax._scan.model import check_shape

            check_shape("backproject", projections.shape, geometry)
            ids = np.arange(len(projections))
            result = None
            for first in range(0, len(ids), projections.batch):
                batch = slice(first, first + projections.batch)
                volume = _backproject(
                    views_of(geometry, ids[batch]),
                    projections.views(batch),
                    grid=grid,
                    devices=devices,
                )
                result = volume if result is None else result + volume
                _ = result.block_until_ready()
            assert result is not None
            return result
        return _backproject(geometry, projections, grid=grid, devices=devices)


def reconstruct(
    scan: Scan,
    method: Method = "auto",
    *,
    grid: Grid | None = None,
    region: Region | None = None,
    slices: range | slice | int | None = None,
    out: np.ndarray | None = None,
    config: MethodConfig | None = None,
    filter: Filter | None = None,
    iterations: int | None = None,
    tv_weight: float | None = None,
    nonnegative: bool | None = None,
    warm_start: bool | None = None,
    seed: int | None = None,
    devices: Device | Sequence[Device] | None = None,
    checkpoint: str | PathLike[str] | None = None,
) -> Reconstruction:
    """Reconstruct ``scan`` with ``method``.

    ``auto`` (default) chooses Fourier inversion for well-sampled axial parallel
    scans with half-turn or full-turn coverage that are unposed or carry axial
    rotations about z alone, matched CGLS for multi-orbit segmented cone
    geometry, cone arcs shorter than 180 degrees plus the fan angle (from the
    effective source orbit), or full-turn offset-cone scans failing FDK
    coverage, and FBP/FDK otherwise (including single-orbit ``ConeSegments``
    with per-view detector offsets that pass FDK coverage, as well as
    laminography and tilted-axis scans; for laminography, nonnegative ``fista``
    estimates unmeasured missing-cone frequencies using bounds and TV). It
    reconstructs with the geometry and poses the scan carries, on its grid or
    the ``grid`` given; it fits no poses (use :func:`align`).
    It estimates nothing: a center comes from the file or from :func:`align`.
    ``info["automatic"]`` records those choices and limitations. Explicit
    methods bypass this policy.

    ``fbp``
        Filtered backprojection: parallel/laminography FBP and cone-beam FDK,
        with Parker weights for short cone scans and conjugate-ray overlap
        weights for offset-detector full turns. Rolled detectors filter along
        physical horizontal detector lines (quarter turns permute axes without
        interpolation; other rolls use cubic resampling). FDK derives angular
        weights, repeated-view grouping, and short-scan coverage from the
        effective source orbit, including pose-carried angles. ``filter`` is
        ``ramp`` (default), ``shepp-logan`` or ``hann``. Volumes too large for
        the device are reconstructed in slabs on the host.
    ``fourier``
        Fourier-slice inversion of axial parallel half-turn and full-turn scans,
        with nonuniform or repeated angles, offset-detector overlap weighting,
        rolled detectors (exact quarter-turn permutation, cubic resampling onto
        horizontal lines otherwise), axial pose rotations about z, and per-view
        translations; no cone beams or tilted axes. Omitting ``filter``
        (default) keeps the sharper, noisier native response; ``filter="ramp"``,
        ``"shepp-logan"`` or ``"hann"`` matches FBP's detector response at
        Fourier speed. Output stays on the host (host arrays and raw scans are
        read in slabs; device-resident JAX arrays on unrolled detectors stay on
        the device); :class:`~tomojax.recon.FourierConfig` selects NumPy or CuPy
        CUDA.
    ``cgls``
        Least squares by conjugate gradients. With at least two views,
        ``iterations=None``, ``tolerance=None``, and zero ``absolute_tolerance``,
        ``damping``, and ``gradient_damping``, solves the even and the odd views
        apart, stops each half before the update that would predict a held-out
        eighth of the other half worse, capped at 50 updates, and averages the
        halves (numerical convergence, roundoff, and breakdown checks also
        apply). ``info`` reports ``termination`` (``"held_out_prediction"``),
        ``early_stop``, ``effective_iterations`` and each half's record in
        ``halves``. A single view, or an explicit ``iterations``, relative
        ``tolerance``, or positive penalty/absolute tolerance, solves all views
        together with numerical stopping alone.
    ``fista``
        Least squares with physical total variation, ``iterations`` (default
        200), optionally ``nonnegative``. Default ``tv_weight=None`` calibrates
        TV from detector noise and linear interpolation error propagated through
        the backprojector, and stops when the proximal gradient mapping falls
        below the estimated noise level or reaches ``iterations``. An axial
        band can sample angles between full gradient evaluations. Its stopping
        score always uses all views. ``loss_full_view_interval``, when present,
        gives the interval between full measurements of the loss. ``info``
        reports ``resolved_tv_weight``, ``effective_tv_weight``,
        ``noise_score_rms``, ``effective_iterations``, ``early_stop``,
        ``termination`` (``"noise_score"`` when it stopped at the noise level),
        and ``slab_stopping`` on banded automatic axial solves. An
        explicit positive ``tv_weight`` bypasses calibration and runs to
        ``iterations``; zero disables TV.
    ``sirt``
        SIRT, OS-SART, bounds, and support via :class:`~tomojax.recon.SIRTConfig`.
        With ``iterations=None`` and ``subsets=1``, stops at the estimated
        projection discrepancy up to 50 sweeps and enables FISTA momentum unless
        ``relaxation`` is set above 1. Pass ``SIRTConfig(acceleration=False)`` for
        plain automatic SIRT, or an explicit ``iterations`` for that many plain
        sweeps (add ``acceleration=True`` for momentum). Plain full-data sweeps
        take a relaxation of 1.75 unless one is given. Ordered subsets
        (``subsets > 1``) use a fixed budget (default 50 sweeps, no momentum).
        ``info`` reports ``termination``, ``early_stop``,
        ``effective_iterations``, ``acceleration``, ``measurement_noise_rms``,
        ``projection_error_rms``, ``pre_update_residual_rms``, and
        ``slab_stopping`` for independent axial slabs. Replay a whole-volume
        automatic run with both ``iterations`` and ``acceleration`` from
        ``info`` (on multi-slab solves, ``effective_iterations`` is the maximum
        across slabs, so one global budget can advance slabs that stopped
        earlier).
    ``spdhg``
        The same objective as ``fista`` by stochastic primal-dual updates:
        one block of views per update, in an order drawn with ``seed``.
        The default runs ``ceil(600 * sqrt(B))`` updates for B blocks
        (``termination="iteration_limit"``, ``early_stop=False``) and uses the
        same isolated-voxel noise calibration as ``fista`` when
        ``tv_weight=None``.

    ``mlem`` is linear Poisson MLEM/OSEM (fixed sweep budget, default 50,
    ``termination="iteration_limit"``, ``early_stop=False``), not transmission
    counts (``MLEMConfig``). ``warm_start`` uses FBP/FDK for iterative methods;
    ``grid`` overrides the scan's output grid.

    ``slices`` selects axial planes on the resolved volume grid: pass a
    half-open ``range`` or ``slice``, a positive integer stride starting at
    plane zero, or ``None`` for the whole grid. The returned grid records the
    first selected voxel center and the spacing between planes. For ``fbp``
    (including FDK) and ``fourier``, only the contributing detector rows are
    read for axial parallel and cone-beam scans. For an unposed, unrolled axial
    parallel scan whose grid matches the detector rows one-to-one (same count,
    vertical spacing, and vertical origin), absolute-data FISTA calibrates whole
    volumes and trials from the same sample across the acquisition. The default
    TV weight uses groups of adjacent detector rows. Each requested plane comes
    from the same overlapping band and stopping update in both runs. With an
    explicit TV weight and fixed iterations, the solver holds the selected span
    plus the rows its TV updates can reach. On a full-turn laminography scan,
    default automatic FISTA fits a coarse background through the full depth and
    refines only the native-resolution bands containing the selected planes,
    extending each band sideways by the distance a ray travels across it (up to
    the edge of the coarse model) and writing only the requested field so fine
    structure just outside the output stays out of neighboring slice edges.
    Explicit weight with objective-tolerance stopping, per-view contrast, other
    coupled or nonmatching geometries, and other iterative methods solve on the
    full grid and return the selected planes.

    ``out`` is a writable float32 array or memmap of shape ``(grid.nz, grid.ny,
    grid.nx)`` (or the selected output shape when ``slices`` is given) for
    ``fbp``, ``fourier``, CUDA Joseph ``fista``, ``cgls`` with a supported
    host-slab projector, and ``sirt`` and ``mlem`` on cone beams (and for any
    method when ``slices`` is given): supported whole-volume paths write host
    slabs straight into ``out``, while non-slab iterative ``slices`` runs such
    as ``spdhg`` copy the selected planes into ``out`` after solving. Automatic-weight
    FISTA also writes whole volumes into ``out`` on its axial and full circular
    laminography band paths, including on CPU. Use a
    C-ordered memmap of a named file (for example from
    ``np.lib.format.open_memmap``): on Linux, FBP, FDK, Fourier, and host-slab
    iterative output bands write contiguous axial slabs straight to that file,
    with several GPUs writing disjoint slabs concurrently. For large FBP, FDK,
    or Fourier volumes on cluster filesystems such as GPFS, writing a NeXus
    file through the CLI (``-o``) or worker and opening it with
    :func:`load_reconstruction` is faster than passing a caller-opened memmap.
    It must not overlap the scan, and a later failure can leave
    it partly written. Cone CGLS, SIRT and MLEM also use host slabs on their
    own when their volumes would not fit on the device; with a memmapped
    ``out``, CGLS keeps its three work volumes in temporary files beside it.
    CUDA linear Joseph CGLS also supports parallel/laminography host slabs.
    Large CGLS host state automatically uses temporary files (``TMPDIR``);
    the returned array owns its file until released.

    ``config`` is from :mod:`tomojax.recon`; keywords replace its fields.
    Method-specific options (such as ``iterations``, ``tv_weight``, ``filter``,
    or ``config``) require an explicit ``method`` rather than ``method="auto"``.
    Mismatched config classes or inapplicable method options raise
    ``ValueError``; unknown keyword arguments raise ``TypeError``.

    Fourier, FBP and FDK assign independent volume bands to the visible devices
    (for oblique or rolled-detector FBP on host projections, each GPU filters a
    share of the views and their partial slabs are summed).
    Use ``devices=`` to select a subset. On CUDA with a raw scan or a
    device-resident JAX array on an unrolled detector, each GPU's Fourier worker
    keeps its forward and inverse FFT plans across slabs and reconstructions,
    compiles kernels on zeros while the first rows are read on first use, and
    reads its next slab's rows on the GPU while the previous slab computes and
    writes; the calling thread reports each finished slab, and an observer
    exception (including an out-of-memory exception) ends the run without a
    slab-depth retry. On a rolled detector, FBP reads each native view batch
    once per slab and fits each horizontal line's exterior cylinder once across
    all views. CGLS and FISTA can share views across
    the requested devices, each projecting its share against the full volume.
    FISTA also shares automatic TV calibration. For resident float32 CUDA volumes
    of at least 64 MiB it can distribute its gradient reduction and TV update
    in overlapping slabs. The returned volume matches a single-device result
    up to floating-point reduction order.

    :attr:`Reconstruction.info` holds ``config`` and solver records (iterations,
    termination, losses). Fourier's ``backend`` records the actual selected
    implementation separately from the requested configuration.

    An object wider than the detector leaves nonzero attenuation at the ends of
    detector rows. By default (``exterior="cylinder"``), ``fbp`` (including
    cone-beam FDK) and ``fourier`` continue each detector row past its outer
    edges before filtering, as the projection of a uniform cylinder about the
    rotation axis fitted to the row's edge values, removing the bright rim and
    bowl of a zero exterior. Rows ending at zero continue as zero, so contained
    objects reconstruct unchanged. Edges, contrast between neighboring regions,
    and fine detail inside the field of view do not depend on the continuation,
    while the absolute level is only as accurate as the cylinder model and
    non-cylindrical exteriors (such as a square bar) retain partial cupping and
    rim error. Outside the field of view the analytic volume holds the
    reconstruction of the continued scan (``region="cyl"`` masks it).

    For iterative methods (``cgls``, ``sirt``, ``fista``, ``spdhg``, ``mlem``),
    ``exterior="cylinder"`` estimates the part of each measured line integral
    formed outside the reconstruction grid from a coarse 20-iteration fit to
    those continued rows (skipped when the detector edges are zero or no
    extended rays miss the grid), scaled by one gain per fitted volume (one for
    a coupled cone-beam fit, and one per plane where axial planes are fitted
    independently, so a slice trial matches the whole volume). TomoJAX keeps
    that coarse fit in memory for the session and reuses it on later solves of
    the same pixels and geometry, refitting automatically if the pixels or
    geometry change. Before projecting
    that exterior onto the measured rays, TomoJAX
    averages the exterior attenuation in-plane at the angular resolution set by
    the fitted view spacing, preventing coarse-fit lattice artifacts on
    few-view scans. CGLS, SIRT, FISTA, and SPDHG subtract only that calibrated
    exterior estimate once before the fine solve, leaving interior material to
    the fine solver; MLEM adds its nonnegative estimate to the predicted counts
    in each update. The scan keeps its original measurements, and an FBP
    or FDK warm start uses the same ``exterior`` setting. Set
    ``exterior="zero"`` in any method's configuration class to assume zero
    beyond the detector and fit the original measurements directly.

    Every reconstruction records ``info["truncation"]`` regardless of
    ``exterior`` or method: ``edge_ratio`` (mean edge value over the rows' mean,
    zero for a contained object), ``outside_fraction`` (the share of the
    continued scan's attenuation beyond the detector), ``interior_shift`` (the
    estimated change on the rotation axis from using the cylinder exterior, in
    the volume's units: compare it with the contrast you measure), ``radius``
    (median fitted cylinder radius), and ``field_of_view_radius`` (distance from
    the axis to the nearer detector edge, or to the far edge on an offset axial
    parallel full turn; median over sampled horizontal chords on a rolled
    detector), in the scan's length unit. Iterative methods also record
    ``outside_grid`` (signed sum of the modeled exterior divided by the sum of
    the measurements), ``data_model`` (``"continued_exterior"``,
    ``"oblique_ray_background"`` or ``"measured"``), and ``background_treatment`` (``"subtracted"``,
    ``"additive_poisson"``, or ``"none"``).

    ``checkpoint`` names a directory where the run saves its state, so a run
    killed by a scheduler time limit, preemption, or a node failure resumes
    when called again with the same directory, scan, and settings, returning
    the volume an uninterrupted run returns. Checking a checkpoint on a raw scan
    fingerprints the input acquisition and correction recipe without fitting
    corrected detector rows first. Iterative solvers save their loop
    state at a boundary once both 10 minutes and 20 times the previous save
    duration have passed (capping periodic save overhead at 5% of the run);
    host-slab runs save each slab as it finishes (flushing and fingerprinting
    named ``out`` memmaps instead of copying their planes). On SIGTERM inside a
    checkpointed loop on the main thread, or when canceled through
    :meth:`tomojax.progress.Control.cancel`, the run finishes its current
    iteration or slab, saves, and raises :class:`tomojax.errors.Canceled` whose
    ``checkpoint`` attribute names the directory. Hard
    kills resume from the last completed save. The directory is deleted when
    the call returns. Another run's checkpoint, a directory of unrelated files,
    an incompatible format, or a directory locked by another process is refused
    with :class:`tomojax.errors.InvalidParameter`. Resuming on a different GPU
    model, device count, build, or slab partition can change the last bits.

    Parameters
    ----------
    scan : Scan
        Measured line integrals with their acquisition geometry.
    method : str, optional
        One of auto, fbp, fourier, cgls, fista, spdhg, sirt or mlem.
    grid : Grid or None, optional
        Output grid; None retains the scan's grid.
    region : {"auto", "bbox", "cube", "cyl"}, RegionEstimate or None, optional
        The part of the scan's grid to reconstruct, in place of ``grid``: the box
        every view sees ("auto" and "bbox"; "auto" keeps the scan's grid, with a
        warning, when there is none), its largest cube, or its largest cylinder
        about the axis ("cyl", which also zeros the volume outside it); a
        :class:`RegionEstimate` gives its own grid. None keeps the scan's grid.
    slices : range, slice, int or None, optional
        Axial output planes on the resolved grid. Supply a half-open interval, a
        positive stride starting at plane zero, or None for the whole volume.
    out : numpy.ndarray or None, optional
        Writable float32 output array or memmap. Whole-volume writes support
        FBP/FDK, Fourier, host-slab CGLS, cone SIRT/MLEM, CUDA Joseph FISTA
        and automatic-weight axial or full circular laminography FISTA bands.
        All methods accept output storage for selected planes. Its storage
        must not overlap the input.
    config : reconstruction config or None, optional
        Method-specific settings; explicit keywords replace its fields.
    filter : str or None, optional
        FBP detector response for fbp or fourier: ramp, shepp-logan or hann.
        None uses the configuration or method default (ramp for fbp; native
        response for fourier).
    iterations : int or None, optional
        Iteration count; None uses the method default or configuration.
    tv_weight : float or None, optional
        Dimensionless total-variation weight for fista or spdhg. None uses the
        configuration (automatic calibration by default); zero disables TV.
    nonnegative : bool or None, optional
        Nonnegative constraint where supported; None uses the configuration.
    warm_start : bool or None, optional
        Use FBP/FDK initialization for supported iterative methods.
    seed : int or None, optional
        Random seed for stochastic view ordering where supported.
    devices : jax.Device or sequence of jax.Device or None, optional
        Devices sharing output bands for direct methods or views for CGLS and FISTA.
        None selects visible devices for direct methods and the default device otherwise.
    checkpoint : str or path-like or None, optional
        Directory of the run's saved state, created if absent; None saves nothing.

    Returns
    -------
    Reconstruction
        Volume with the actual scan geometry, method and solver records.

    Raises
    ------
    ValueError
        If the method, configuration, or options are incompatible, if streamed
        or resident measurements are nonfinite in FP32 (checked as batches enter
        the solver for streamed FBP, FDK, and Fourier), or if ``checkpoint``
        holds another run's state, unrelated files, an incompatible format, or
        an active lock (``InvalidParameter``).
    tomojax.errors.Canceled
        If canceled through a :class:`tomojax.progress.Control`, or if SIGTERM
        stops a checkpointed run on the main thread; when ``checkpoint`` is set,
        ``Canceled.checkpoint`` names the directory after saving.

    Examples
    --------
    >>> import tomojax as tj
    >>> scan = tj.load("scan.nxs")  # doctest: +SKIP
    >>> recon = tj.reconstruct(scan, "cgls", iterations=50)  # doctest: +SKIP
    """
    from tomojax._workflow.planning import resolve_reconstruction

    progress.check_canceled()

    plan = resolve_reconstruction(
        scan,
        method,
        grid=grid,
        region=region,
        slices=slices,
        config=config,
        filter=filter,
        iterations=iterations,
        tv_weight=tv_weight,
        nonnegative=nonnegative,
        warm_start=warm_start,
        seed=seed,
        devices=devices,
    )
    return reconstruct_resolved(plan, out=out, checkpoint=checkpoint)


@dataclass(frozen=True)
class WrittenVolume:
    """The solver record for a file whose caller already owns all the pixels."""

    method: str
    info: dict[str, object]


@overload
def reconstruct_resolved(
    plan: ResolvedReconstruction,
    *,
    out: WorkArray,
    checkpoint: str | PathLike[str] | None = None,
) -> WrittenVolume: ...


@overload
def reconstruct_resolved(
    plan: ResolvedReconstruction,
    *,
    out: np.ndarray | None = None,
    checkpoint: str | PathLike[str] | None = None,
) -> Reconstruction: ...


@explain_cuda_failure()
def reconstruct_resolved(
    plan: ResolvedReconstruction,
    *,
    out: HostStack | None = None,
    checkpoint: str | PathLike[str] | None = None,
) -> Reconstruction | WrittenVolume:
    """Reconstruct on the selected grid. An owned file receives its solver record directly."""
    from tomojax.core.checkpoint import checkpointing
    from tomojax.recon.api import reconstruct_arrays
    from tomojax.recon.planning import projection_model

    scan, method = plan.scan, plan.method
    if method not in {"fbp", "fourier"}:
        _suggest_binning(scan, "iterative reconstruction")
    output_grid = plan.output_grid
    direct = method in {"fourier", "fbp"}
    working_grid = output_grid if direct else scan.grid
    selected = plan.planes
    radius = None if plan.cylinder is None else plan.cylinder.radius
    with (
        checkpointing(
            checkpoint,
            described={
                "method": method,
                "config": plan.config,
                "source": scan.source.source_path if scan.source else None,
            },
            operation="reconstruct",
            settings=(
                plan.config,
                plan.warm_start,
                plan.cylinder,
                scan.geometry,
                None if selected is None else (selected.start, selected.stop, selected.step),
            ),
            input=scan.projections,
            projection_model=projection_model(plan.config, scan.geometry) if checkpoint else None,
        ),
        registration(scan, cylinder_radius=radius),
        progress.runtime() as actual,
    ):
        volume, info = reconstruct_arrays(
            method,
            scan.geometry,
            working_grid,
            scan.detector,
            scan.projections,
            config=plan.config,
            warm_start=plan.warm_start,
            out=out,
            planes=selected,
            devices=plan.devices,
        )
    slabbed = bool(info.get("host_slabs"))
    info["placement"] = actual.record(slabbed=slabbed)
    from tomojax.core.host_volume import WorkArray, scratch_directory

    directory = None if out is not None else scratch_directory(volume)
    if directory is not None:  # more than half of host memory: an unlinked file in TMPDIR
        info = {**info, "temporary_file": str(directory)}
        LOG.info("The %.1f GiB volume is held in a temporary file in %s, as more than half of "
                 "host memory", volume.nbytes / 2**30, directory)  # fmt: skip
    record = {**info, **plan.info}
    if isinstance(volume, WorkArray):
        if plan.cylinder is not None:
            from tomojax._workflow.field_of_view import mask_file_cylinder

            mask_file_cylinder(volume, output_grid, plan.cylinder)
        return WrittenVolume(method, record)
    if plan.cylinder is not None:
        from tomojax._workflow.field_of_view import zero_outside_cylinder

        volume = zero_outside_cylinder(volume, output_grid, plan.cylinder, in_place=True)
    return Reconstruction(volume, rebuild(scan.geometry, grid=output_grid), method, record, scan)


def estimate_center(
    scan: Scan, selection: CenterSelection, projections: np.ndarray | jax.Array | ProjectionSamples
) -> tuple[Scan, dict[str, object]]:
    """Update the detector center and record the selected estimator's diagnostics."""
    if selection.focus is None:
        report = selection.measure(projections)
        geometry, diagnostics = report.geometry, report.to_dict()
        method = "opposite_view_correlation"
    else:
        from tomojax._typed_arrays import device_id
        from tomojax.core.devices import current_device

        # The half-turn focus score runs on JAX's default device, the rest on the CPU.
        progress.placed(tuple(dict.fromkeys(("cpu:0", device_id(current_device())))))
        value, diagnostics = selection.focused(projections, scan.view_positions)
        d = selection.geometry.detector
        geometry = replace(
            selection.geometry, detector=replace(d, center=(value * d.du, d.center[1]))
        )
        method = selection.method
    calibration: dict[str, object] = {
        "status": "estimated",
        "method": method,
        "diagnostics": diagnostics,
        "input": list(scan.detector.center),
        "output": list(geometry.detector.center),
        "unit": "geometry_length",
    }
    source = scan.source
    if source is not None:
        source = replace(
            source,
            geometry_metadata={
                **source.geometry_metadata,
                "detector_center_status": "inferred",
                "detector_center_calibration": calibration,
            },
        )
    return replace(scan, geometry=frame_output_grid(geometry, source), source=source), calibration


def align(
    scan: Scan,
    *,
    fit: Fit | tuple[Fit, ...] | None = None,
    grid: Grid | None = None,
    region: Region | None = None,
    method: AlignMethod | None = None,
    motion: Literal["independent", "smooth"] | None = None,
    iterations: int | None = None,
    image_iterations: int | None = None,
    tolerance: float | None = None,
    interpolation: Literal["linear", "cubic"] | None = None,
    resolution: int | None = None,
    config: AlignConfig | None = None,
    checkpoint: str | PathLike[str] | None = None,
) -> Alignment:
    """Estimate geometry errors and per-view motion for ``scan``.

    ``fit`` is one name or a tuple of names: ``center``, ``tilt``, ``roll``,
    ``translations`` and ``rotations``. Center, tilt and roll are shared by all
    views. Translations and rotations are per view; every unselected parameter
    is held at its declared value. Translations have two components for parallel
    rays and three for cone beams. Rotations are the per-view wobble of the
    rotation axis, two components; each view's angle about the axis is taken as
    recorded, since stage encoders give it and errors in it are rare. By
    default each view's corrections are free of its neighbors';
    ``motion="smooth"`` fits drift and slips instead. Per-view rotations have a
    prior on their physical size.

    On an unposed, unrolled axial parallel scan with a well-sampled half turn
    or full turn, ``fit="center"`` alone (with ``method=None`` and no ``grid``,
    ``region``, ``config`` or joint solver keywords) measures the rotation axis
    directly from the projections across the full detector width without
    reconstructing a working volume. On a half turn, over up to 401 views it
    scores Fourier-slice edge sharpness, half-turn Fourier parity, and the
    sinusoidal first projection moment, then refines the center to fractions of
    a native pixel with up to 16 opposing view pairs on their common
    illuminated support (including endpoint-exclusive half turns and narrow
    detectors), accounting for specimens extending beyond the detector,
    stationary detector structure, and linear flat-field drift. On a full turn
    (including offset-detector half-acquisition), it matches angular contrast
    across opposing view pairs on their shared detector strip (falling back to half-turn focus if no
    positive-margin peak is found), records how well rays half a turn apart
    agree at the fitted center as ``agreement`` (close to 1 on a parallel turn,
    warning below 0.5 that the center does not describe the scan, as when a
    laminography scan is declared parallel), and expands a detector-derived
    grid out to the far detector edge while keeping it centered on the axis.
    Both direct paths leave ``result.image`` and ``result.grid`` as None.

    Passing ``method="joint"``, ``grid``, ``region``, ``config``, any joint
    solver keyword, a multi-parameter ``fit`` or another geometry runs the
    joint solver, fitting an image and the selected parameters together across
    parallel, laminography and cone-beam scans. Axial parallel joint fits that
    include ``"center"`` initialize from the measured center. Existing poses
    are preserved and the fitted correction is composed with them. On full-turn
    laminography scans, the joint fit sizes its working grid from the
    specimen's depth measured from texture and from where opposite views line
    up, keeping wide meshes, plates, and smooth deep material such as bubble
    walls inside the fit. On densely
    sampled scans, the joint fit builds its working image from a subset of
    views spaced along each arc so projected motion stays within about one
    working detector pixel, measures neighbor shifts directly, accounts for
    attenuation outside the working grid on truncated scans, suppresses
    column-wide changes shared across distant detector rows (such as a rig
    crossing the beam), and updates every individual view's pose against the
    fitted image across visible GPUs. Alignment
    prepares all working resolutions and collects its noise samples in one pass:
    after a row-fitted correction such as ``Rings()``, it reads each corrected
    detector row once in detector order; on other raw scans, it prefetches raw
    view blocks, corrects and bins each batch on the device, and transfers only
    the smaller working levels and noise samples.
    CUDA parallel and laminography fits reuse the transposed working volume
    across view batches, and joint fits compile their linearization and
    pose-solve workspaces before placing resident stacks on the GPU; larger
    fits share image solves across visible GPUs
    (distributing cubic CUDA backprojections by voxel slab in acquisition order)
    and can use a second GPU during linearization, line search, and final pose
    refinement. The returned
    scan carries both calibrated global geometry and local poses, so
    reconstructing or saving it preserves the fitted ray geometry.

    ``method="opposite-views"`` runs the pair-only check without an image,
    matching up to 16 near-opposite view pairs (within two degrees) of an
    unposed axial parallel scan by row-wise gradient correlation. It can be
    ambiguous under strong defects or repetitive structure and records its pair
    diagnostics in ``info["diagnostics"]``.

    ``checkpoint`` names a directory where a joint fit saves its state, so a
    killed run resumes when called again with the same directory, scan, and
    settings, returning the alignment an uninterrupted run returns. Checking a
    checkpoint on a raw scan fingerprints the input acquisition and correction
    recipe without fitting corrected detector rows first. Each
    finished resolution level is saved, and within a level and refinement the
    volume, poses, damping, and step history are saved at step boundaries once
    both 10 minutes and 20 times the previous save duration have passed (at
    most 5% overhead). On SIGTERM inside a checkpointed loop on the main
    thread, or when canceled through :meth:`tomojax.progress.Control.cancel`,
    the fit saves after the current step and raises
    :class:`tomojax.errors.Canceled` whose ``checkpoint`` attribute names the
    directory. Hard kills resume from the last completed
    save. The directory is deleted when the call returns. Another run's
    checkpoint, unrelated files, an incompatible format, or a locked directory
    is refused with :class:`tomojax.errors.InvalidParameter`. Cone-beam pose
    derivatives accumulate with floating-point atomics, so two cone fits can
    differ in the last bits; resuming on a different GPU model or build can
    also change the last bits. Direct axial center fits have no iterative loop
    to checkpoint.

    Parameters
    ----------
    scan : Scan
        Measured line integrals with their declared acquisition geometry.
    fit : str or tuple of str, optional
        Parameters to fit. None fits the method's own: ``"translations"`` for
        "joint" and ``"center"`` for "opposite-views".
    grid : Grid or None, optional
        Reconstruction region and sampling. None uses a bounded working grid
        with the scan's physical field of view; an explicit grid is kept.
    region : {"auto", "bbox", "cube", "cyl"}, RegionEstimate or None, optional
        The part of the scan's grid to fit on, in place of ``grid``, as for
        :func:`reconstruct`.
    method : {"joint", "opposite-views"} or None, optional
        None measures ``fit="center"`` directly on unposed, unrolled, well-sampled
        axial parallel scans and runs the joint fit otherwise. "joint" fits the image
        with the geometry, on any geometry and for any combination of parameters.
    motion : {"independent", "smooth"} or None, optional
        Whether each view moves independently of its neighbors (the default) or the
        motion is smooth drift with occasional slips, for a steady stage (see
        :class:`tomojax.alignment.AlignConfig`); None keeps ``config``'s value.
    iterations, image_iterations, tolerance, interpolation, resolution : optional
        The everyday settings, replacing the fields of the same name in ``config``
        (see :class:`tomojax.alignment.AlignConfig`); None keeps its value.
    config : tomojax.alignment.AlignConfig or None, optional
        Every setting of the joint fit (imported from :mod:`tomojax.alignment`);
        None uses the defaults.
    checkpoint : str or path-like or None, optional
        Directory of the fit's saved state, created if absent; None saves nothing.

    Returns
    -------
    Alignment
        Corrected scan, its per-view poses, the record and (for joint fits) the
        working image on ``result.grid``. Direct axial center fits
        (``info["method"] == "sinogram-focus"``) and ``method="opposite-views"``
        leave ``image`` and ``grid`` as None and record their diagnostics in
        ``info["diagnostics"]`` (``focus_px``, ``binning``, ``views``, ``pairs``
        for half-turn focus, or ``estimator``, ``pairs``, ``rows``,
        ``overlap_px``, and ``agreement`` for full-turn opposing-ray
        correlation (warning when ``agreement`` is below 0.5);
        per-pair constraints and consistency statistics for
        ``opposite-views``). Joint fits record resolved settings in
        ``info["config"]``, convergence diagnostics in ``info["report"]``,
        the view count used in the image fit in ``info["image_view_count"]``,
        the per-view pose pass summary in ``info["measured_poses"]`` (None
        when every view enters the image fit directly), and
        cross-detector column disturbance screening in
        ``info["disturbed_views"]`` (``score``, ``ranges``, ``angles``, and
        ``message``; pass confirmed ranges to
        ``AlignConfig(exclude_views=...)``). When ``exclude_views`` omits views,
        ``info["fit_views"]`` lists the retained input indices and excluded views
        remain in ``result.scan`` with pose increments interpolated within each
        trajectory.
        Each fitted global appears under its name in ``info["calibration"]`` as
        ``{"value": ..., "change": ...}``: the final value, the center in geometry
        length units (u, or u/v for cone beams) and angles in degrees, and the
        fitted change, the center in detector pixels and angles in degrees. Tilt
        is the signed inclination ``atan2(axis_y, axis_z)``; positive roll turns
        detector u towards v (right-handed about the detector normal, which points
        back towards the source), so a point above the detector center projects
        towards +u. Cone segments with different calibrated values report them in
        segment order.

    Raises
    ------
    ValueError
        If the scan has fewer than two views, the fit selection is empty,
        repeated, or unknown, the method does not fit it, the geometry has not
        been declared, or ``checkpoint`` holds another run's state, unrelated
        files, an incompatible format, or an active lock (``InvalidParameter``).
    tomojax.errors.Canceled
        If canceled through a :class:`tomojax.progress.Control`, or if SIGTERM
        stops a checkpointed run on the main thread; when ``checkpoint`` is set,
        ``Canceled.checkpoint`` names the directory after saving.

    Examples
    --------
    >>> import tomojax as tj
    >>> from tomojax.alignment import AlignConfig
    >>> scan = tj.load("scan.nxs")  # doctest: +SKIP
    >>> centered = tj.align(scan, fit="center")  # doctest: +SKIP
    >>> result = tj.align(scan, fit=("translations", "roll"))  # doctest: +SKIP
    >>> result = tj.align(scan, config=AlignConfig(levels=(1,)))  # doctest: +SKIP
    >>> recon = tj.reconstruct(result.scan)  # doctest: +SKIP
    """
    from tomojax._workflow.smooth_alignment import resolve_alignment

    with alignment_task(method, fit):
        plan = resolve_alignment(
            scan,
            fit=fit,
            method=method,
            grid=grid,
            region=region,
            motion=motion,
            iterations=iterations,
            image_iterations=image_iterations,
            tolerance=tolerance,
            interpolation=interpolation,
            resolution=resolution,
            config=config,
        )
        return align_resolved(scan, plan, checkpoint=checkpoint)


def alignment_task(
    method: str | None, fit: str | tuple[str, ...] | None
) -> AbstractContextManager[None]:
    """The outer progress task of one alignment, around its resolution and its fit."""
    label = ", ".join(map(str, method_fit(method, fit)))
    return progress.task("align", label, None, "fit")


def align_resolved(
    scan: Scan,
    plan: CenterSelection | JointSelection,
    *,
    checkpoint: str | PathLike[str] | None = None,
) -> Alignment:
    """Execute the selected center or joint-image fit, in the checkpoint at ``checkpoint``."""
    from tomojax._workflow.smooth_alignment import CenterSelection, align_poses
    from tomojax.core.checkpoint import checkpointing

    settings = plan if isinstance(plan, CenterSelection) else replace(plan, info={})
    described: dict[str, object] = (
        {"method": plan.method}
        if isinstance(plan, CenterSelection)
        else {"method": "joint", "fit": plan.fit, "config": plan.config}
    )
    source = scan.source.source_path if scan.source else None
    with checkpointing(
        checkpoint,
        described={**described, "source": source},
        operation="align",
        settings=(settings, scan.geometry),
        input=(scan.projections, scan.view_positions),
    ):
        if isinstance(plan, CenterSelection):
            with registration(scan), progress.runtime() as actual:
                alignment = _align_center(scan, plan)
            return replace(
                alignment, info={**alignment.info, "placement": actual.record(slabbed=False)}
            )
        radius = None if plan.cylinder is None else plan.cylinder.radius
        with registration(scan, cylinder_radius=radius), progress.runtime() as actual:
            result = align_poses(scan, plan)
        slabbed = any(
            "host" in level["stacks"]["placement"].values()
            for level in cast("Sequence[dict[str, Any]]", result.info.get("levels", ()))
        )
        cylinder = plan.cylinder
        assert result.scan is not None  # the alignment's corrected scan
        image = result.volume
        if cylinder is not None and image is not None and result.grid is not None:
            from tomojax._workflow.field_of_view import zero_outside_cylinder

            image = zero_outside_cylinder(image, result.grid, cylinder, in_place=True)
        info = {**result.info, **plan.info, "placement": actual.record(slabbed=slabbed)}
        return Alignment(result.scan, info, image, result.grid)


def _align_center(scan: Scan, selection: CenterSelection) -> Alignment:
    """Return the calibrated scan and its center correction in native detector pixels."""
    centered, record = estimate_center(scan, selection, scan.projections)
    before, after = scan.detector.center[0], centered.detector.center[0]
    center = {"value": float(after), "change": float((after - before) / scan.detector.du)}
    info = {
        "method": selection.method,
        "fit": ["center"],
        "calibration": {"center": center},
        "diagnostics": record["diagnostics"],
    }
    return Alignment(centered, info)


def _oversampling(scan: Scan) -> float:
    """Voxel-to-detector pitch ratio, using the least magnified cone segment.

    Compare the lesser row/column ratio; tilted axes use the smallest voxel side.
    """
    from tomojax.geometry import ConeSegments, LaminographyGeometry, RotationAxisGeometry, beam_of

    detector, grid, geometry = scan.detector, scan.grid, scan.geometry
    # Only the physical base matters here, not serialized poses or file metadata.
    base: Any = geometry
    while hasattr(base, "base"):
        base = base.base
    parts = base.segments if isinstance(base, ConeSegments) else (base,)
    beams = [beam_of(part) for part in parts]
    magnification = min(1.0 if beam is None else float(beam.magnification) for beam in beams)
    if isinstance(base, LaminographyGeometry | RotationAxisGeometry):
        across = along = min(grid.vx, grid.vy, grid.vz)
    else:
        across, along = min(grid.vx, grid.vy), grid.vz
    du, dv = float(detector.du), float(detector.dv)
    return min(across * magnification / du, along * magnification / dv)


def _suggest_binning(scan: Scan, work: str) -> None:
    """Warn when binning the detector would cut ``work``'s cost for little detail."""
    ratio = _oversampling(scan)
    if ratio < 2:
        return
    factor = int(ratio)
    warn(
        f"the detector samples the rotation axis {ratio:.1f} times more finely than the "
        f"grid's voxels: scan.binned({factor}) makes {work} up to {factor * factor} times "
        "cheaper for little loss of detail",
        stacklevel=3,
    )


def _detector(value: object) -> Detector:
    from tomojax.geometry import Detector

    if isinstance(value, Detector):
        return value
    return Detector.from_dict(cast("dict[str, Any]", value))


__all__ = [
    "Alignment",
    "Reconstruction",
    "Scan",
    "align",
    "backproject",
    "load",
    "load_alignment",
    "load_reconstruction",
    "load_simulation",
    "project",
    "reconstruct",
    "save",
]
