"""Expert reconstruction helpers: method configuration, array and slab solvers.

The solvers and their configuration classes are exported by
:mod:`tomojax.recon`; :func:`tomojax.reconstruct` is the workflow entry point.
"""

from __future__ import annotations

from dataclasses import fields, replace
from functools import partial
from importlib import import_module
from typing import TYPE_CHECKING, assert_never

import numpy as np

from tomojax import recon
from tomojax.core.projections import ProjectionSource
from tomojax.errors import InvalidParameter
from tomojax.recon._fbp_storage import fdk_config

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Unpack

    import jax.numpy as jnp

    from tomojax._parameters import ReconMethod
    from tomojax._typed_arrays import Device
    from tomojax.core import checkpoint
    from tomojax.core.host_volume import HostStack
    from tomojax.geometry import Detector, Geometry, Grid, ParallelGeometry, ScanGeometry
    from tomojax.recon._operators import Projector, backproject, project
    from tomojax.recon.cgls import CGLSConfig
    from tomojax.recon.fbp import FBPConfig, default_fbp_scale
    from tomojax.recon.filters import clear_filter_caches
    from tomojax.recon.fista_tv import FISTAConfig
    from tomojax.recon.mlem import MLEMConfig
    from tomojax.recon.sirt import SIRTConfig
    from tomojax.recon.spdhg_tv import SPDHGConfig

    from ._fista_axial import PreparedFista
    from .sirt import SIRTCall
    from .types import MethodSettings, ReconstructionReport

type MethodConfig = (
    recon.FBPConfig
    | recon.FourierConfig
    | recon.CGLSConfig
    | recon.FISTAConfig
    | recon.SPDHGConfig
    | recon.SIRTConfig
    | recon.MLEMConfig
)

_CONFIGS = {
    "fbp": "FBPConfig",
    "fourier": "FourierConfig",
    "cgls": "CGLSConfig",
    "fista": "FISTAConfig",
    "spdhg": "SPDHGConfig",
    "sirt": "SIRTConfig",
    "mlem": "MLEMConfig",
}

_SOURCES = {
    "Projector": "_operators",
    "backproject": "_operators",
    "clear_filter_caches": "filters",
    "default_fbp_scale": "fbp",
    "project": "_operators",
}


def __getattr__(name: str) -> object:
    source = _SOURCES.get(name)
    if source is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"tomojax.recon.{source}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def method_config(
    method: ReconMethod,
    *,
    config: MethodConfig | None = None,
    warm_start: bool | None = None,
    **settings: Unpack[MethodSettings],
) -> MethodConfig:
    """Build a method configuration from defaults or named replacements.

    ``fbp`` (FDK for cone beams) takes an :class:`tomojax.recon.FBPConfig`,
    ``cgls`` a :class:`tomojax.recon.CGLSConfig`, ``fista`` a
    :class:`tomojax.recon.FISTAConfig` and ``spdhg`` an
    :class:`tomojax.recon.SPDHGConfig`; ``sirt`` takes
    :class:`tomojax.recon.SIRTConfig`, ``mlem``
    :class:`tomojax.recon.MLEMConfig` and ``fourier``
    :class:`tomojax.recon.FourierConfig`. Each setting
    replaces the field of its name, as :func:`dataclasses.replace` does (plus
    ``nonnegative`` on FISTA, SPDHG and SIRT, which raises the lower bound to
    at least zero when enabled). A config
    of another class, or a setting its class has no field for, raises
    :class:`ValueError` naming the valid ones; so does ``warm_start`` for the
    direct methods (fbp, fourier), which start from nothing.

    Parameters
    ----------
    method : str
        Reconstruction method: "fbp", "fourier", "cgls", "fista", "spdhg",
        "sirt" or "mlem".
    config : MethodConfig or None, optional
        Existing configuration of the method's type. None uses its defaults.
    warm_start : bool or None, optional
        Whether the caller asked for a warm start; only the iterative methods take one.
    **settings : object
        Named fields replacing the corresponding configuration values.

    Returns
    -------
    MethodConfig
        Configuration for the requested method with replacements applied.

    Raises
    ------
    ValueError
        If method is unknown, config has the wrong type or a setting is unknown.

    Examples
    --------
    >>> from tomojax.recon.api import method_config
    >>> method_config("cgls", iterations=20).iterations
    20
    """
    return configured_method(method, config, warm_start, settings)


def configured_method(
    method: ReconMethod,
    config: MethodConfig | None,
    warm_start: bool | None,
    settings: Mapping[str, object],
) -> MethodConfig:
    """Check a decoded settings mapping and construct the selected solver configuration."""
    name = _CONFIGS.get(method)
    if name is None:
        raise InvalidParameter(
            "method", f"method must be one of {', '.join(_CONFIGS)}; got {method!r}"
        )
    kind: type[MethodConfig] = getattr(recon, name)
    if warm_start and method in {"fbp", "fourier"}:
        raise InvalidParameter("warm_start", f"method {method!r} does not take warm_start")
    if config is not None and not isinstance(config, kind):
        raise InvalidParameter(
            "config", f"method {method!r} takes a {kind.__name__}, not a {type(config).__name__}"
        )
    resolved_settings = dict(settings)
    _apply_nonnegative(method, config, resolved_settings)
    names = sorted(item.name for item in fields(kind) if item.init)
    unknown = sorted(set(resolved_settings) - set(names))
    if unknown:
        raise InvalidParameter(
            unknown[0],
            f"method {method!r} does not take {', '.join(unknown)} "
            f"({kind.__name__} has {', '.join(names)})",
        )
    base = kind() if config is None else config
    return _replace_settings(base, resolved_settings) if resolved_settings else base


def _apply_nonnegative(
    method: ReconMethod, config: MethodConfig | None, resolved_settings: dict[str, object]
) -> None:
    if "nonnegative" in resolved_settings:
        nonnegative = resolved_settings.pop("nonnegative")
        if method not in {"fista", "spdhg", "sirt"}:
            detail = (
                "mlem is intrinsically nonnegative"
                if method == "mlem"
                else (
                    "cgls is unconstrained" if method == "cgls" else "direct methods take no bounds"
                )
            )
            raise InvalidParameter(
                "nonnegative", f"method {method!r} does not take nonnegative ({detail})"
            )
        if nonnegative is not None:
            current = resolved_settings.get("lower_bound", getattr(config, "lower_bound", None))
            if nonnegative:
                if current is not None and not isinstance(current, int | float | np.number):
                    raise InvalidParameter("lower_bound", "expected a number")
                resolved_settings["lower_bound"] = 0.0 if current is None else max(current, 0.0)
            elif "lower_bound" not in resolved_settings and current == 0.0:
                resolved_settings["lower_bound"] = None


def _replace_settings(base: MethodConfig, settings: dict[str, object]) -> MethodConfig:
    """Name an invalid field where its value came from in the operation."""
    try:
        return replace(base, **settings)
    except InvalidParameter as err:
        if err.path in settings:
            raise
        raise type(err)(f"config.{err.path}", str(err)) from err


def solver_name(method: ReconMethod, geometry: Geometry) -> str:
    """Name the numerical solver implementing a public reconstruction method.

    Parameters
    ----------
    method : str
        Reconstruction method, as :func:`method_config` takes it.
    geometry : Geometry
        Acquisition the method reconstructs.

    Returns
    -------
    str
        ``"fdk"`` for FBP of a cone-beam geometry, otherwise ``method``.
    """
    from tomojax.core.geometry.cone import is_cone_beam

    return "fdk" if method == "fbp" and is_cone_beam(geometry) else method


class AngularCoverageError(InvalidParameter):
    """The resolved cone acquisition does not cover the angles needed for FDK."""


def validate_reconstruction(
    geometry: ScanGeometry,
    grid: Grid,
    config: MethodConfig,
    *,
    warm_start: bool = False,
    axial_index: int | None = None,
    planes: range | None = None,
    projections: jnp.ndarray | np.ndarray | ProjectionSource | None = None,
    check_samples: bool = True,
) -> None:
    """Check resolved solver settings against the actual acquisition before dispatch.

    Parameters
    ----------
    geometry : ScanGeometry
        Calibrated views and detector.
    grid : Grid
        Working volume grid.
    config : MethodConfig
        Settings for the resolved method; its class names the method.
    warm_start : bool, optional
        Initialize an iterative solve with filtered backprojection.
    axial_index : int or None, optional
        Requested axial plane when validating a slice or sweep.
    planes : range or None, optional
        Selected axial planes for the iterative workspace estimate.
    projections : array-like or None, optional
        Projection array or layout for storage and device placement checks.
    check_samples : bool, optional
        Inspect values in supplied projection arrays. Streamed sources are
        checked as the solver reads each batch.

    Raises
    ------
    InvalidParameter
        If the method, support, view subsets or slab grid are incompatible.
    """
    from tomojax.core.geometry.cone import is_cone_beam
    from tomojax.core.validation import (
        validate_angles,
        validate_optional_broadcastable_shape,
        validate_optional_same_shape,
    )

    method = config.method
    validate_angles(geometry, method)
    # Streamed measurements are checked as their contributing rows enter the
    # solver. Reading them here would repeat the full I/O and correction pass.
    check_samples = check_samples and not isinstance(projections, ProjectionSource)
    _check_solver_inputs(geometry, config, projections, check_samples=check_samples)
    views = len(geometry.angles)
    if subsets := getattr(config, "subsets", None):
        from tomojax.errors import within
        from tomojax.recon._solver_validation import check_subset_count

        with within("config"):
            check_subset_count(method, subsets, views)
    try:
        check_support = (
            validate_optional_same_shape
            if config.method == "sirt"
            else validate_optional_broadcastable_shape
        )
        _ = check_support(
            getattr(config, "support", None),
            grid.shape,
            context=method,
            name="support",
            fix="use a support mask broadcastable to shape (grid.nz, grid.ny, grid.nx).",
        )
    except ValueError as err:
        raise InvalidParameter("config.support", str(err)) from err
    if (warm_start or config.method == "fbp") and is_cone_beam(geometry):
        from tomojax.recon.fdk import check_angular_coverage

        if config.method == "fbp":
            _ = fdk_config(config)
        try:
            check_angular_coverage(geometry, geometry.detector, views)
        except ValueError as err:
            raise AngularCoverageError("warm_start" if warm_start else "method", str(err)) from err
    if config.method == "fista" and projections is not None:
        from tomojax.recon._fista_host import check_fista_storage

        check_fista_storage(
            geometry, grid, projections, config, warm_start=warm_start, planes=planes
        )
    if config.method == "fbp" and projections is not None and check_samples:
        from tomojax.recon._fbp_storage import check_host_fbp_samples

        check_host_fbp_samples(
            geometry,
            grid,
            geometry.detector,
            projections,
            config,
            axial_index=axial_index,
        )
    if config.method == "fourier":
        from tomojax.recon.fourier import check_fourier_inputs

        check_fourier_inputs(geometry, grid, projections, check_samples=check_samples)


def _check_solver_inputs(
    geometry: ScanGeometry,
    config: MethodConfig,
    projections: jnp.ndarray | np.ndarray | ProjectionSource | None,
    *,
    check_samples: bool,
) -> None:
    """Check interpolation, accelerator placement and measured values for this inverse."""
    from tomojax.core.geometry.cone import is_cone_beam

    method = config.method
    if method != "fourier":
        from tomojax.core.geometry.views import host_view_poses, stack_view_poses
        from tomojax.core.validation import validate_physical_poses, validate_pose_stack

        views = len(geometry.angles)
        try:
            host = host_view_poses(geometry, views)
            poses = stack_view_poses(geometry, views) if host is None else host
            _ = validate_pose_stack(poses, views, context=method)
        except ValueError as err:
            raise InvalidParameter("source", str(err)) from err
        validate_physical_poses(poses, method, rigid=method != "fbp" and not is_cone_beam(geometry))
    if config.method == "cgls":
        from tomojax.recon.cgls import check_cgls_geometry

        check_cgls_geometry(geometry, config.interpolation)
    if config.backend == "cuda":
        import jax

        from tomojax.recon._backend import reconstruction_backend

        cone = is_cone_beam(geometry)
        _ = reconstruction_backend(
            config.backend,
            cone=cone,
            context=solver_name(method, geometry),
            devices=projections.devices()
            if method == "fbp" and isinstance(projections, jax.Array)
            else None,
        )
    if method not in {"fourier", "fbp"} and projections is not None and check_samples:
        from tomojax.recon._host_arrays import check_measurements

        check_measurements(projections, method)
    if config.backend == "cupy":
        from tomojax.recon._fourier_backend import resolve_fourier_backend

        _ = resolve_fourier_backend(config.backend)


def reconstruct_arrays(
    method: ReconMethod,
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    projections: jnp.ndarray | np.ndarray | ProjectionSource,
    *,
    config: MethodConfig | None = None,
    warm_start: bool = False,
    out: HostStack | None = None,
    planes: range | None = None,
    devices: tuple[Device, ...] | None = None,
) -> tuple[jnp.ndarray | HostStack, ReconstructionReport]:
    """Reconstruct projection arrays and return their solver record.

    ``config`` is the method's configuration (see :func:`method_config`).
    ``warm_start`` starts the iterative methods from the FBP
    reconstruction, with calibrated per-view cone arrangements retained. The
    whole cone scan must cover an FDK-compatible arc. Returns the volume and its
    record: the ``config`` used,
    ``warm_start`` for the iterative methods and the solver's own record. FDK
    and FBP volumes too large for the device come back as host NumPy arrays,
    made in slabs (``host_slabs``). Independent axial SIRT/MLEM planes and their
    warm starts also use host slabs when needed. Coupled cone MLEM uses host-owned
    volume slabs when its device workspace does not fit. Fourier always returns
    host arrays in slabs; on CUDA with a raw projection source or a
    device-resident JAX array on an unrolled detector, each GPU's worker keeps
    its FFT plans across slabs and reconstructions and reads its own slabs'
    rows on the GPU. Fixed-iteration
    axial FISTA (unposed, unrolled parallel geometry matching detector rows
    one-to-one, explicit ``tv_weight``, ``data_term="absolute"``, and no
    objective-tolerance stopping) calibrates whole volumes and ``planes`` trials
    from the same acquisition-wide sample and holds only the selected span plus
    ``iterations * tv_prox_iterations`` TV neighbor rows per side (``0`` when
    ``tv_weight == 0``). With automatic weight the same axial geometry uses
    acquisition-wide noise calibration and solves the overlapping bands
    containing the selected planes, with one stopping test per band. Default
    FISTA-TV on a full circular tilted orbit fits a coarse volume over the ray
    footprint, then refines only the overlapping depth bands that contain the
    selected planes. Each native band extends sideways by the distance a ray
    travels across it (up to the edge of the coarse model) and writes only the
    requested field, keeping fine structure just outside the output out of
    neighboring slice edges. It reads all detector rows for the coarse
    background.
    ``out`` supplies writable float32 host storage for whole-volume FBP/FDK,
    Fourier, CUDA Joseph FISTA, host-slab CGLS, and cone-beam SIRT and MLEM
    (forcing host slabs on those whole-volume paths), or for any iterative
    method when ``planes`` is given (matching ``(len(planes), ny, nx)``;
    methods without host slabs such as SPDHG copy the selected planes into
    ``out`` after solving). Use a C-ordered memmap of a named file so Linux
    writes contiguous axial slabs straight to the file. Automatic-weight FISTA
    also accepts whole-volume output on its independent axial and full circular
    laminography band paths, including on CPU.

    Parameters
    ----------
    method : str
        Reconstruction method accepted by method_config.
    geometry : ScanGeometry
        Scan geometry, including angles and per-view poses.
    grid : Grid
        Reconstruction grid, with physical spacing in ``(x, y, z)`` order.
    detector : Detector
        Detector shape and placement in the same length unit as the grid.
    projections : array-like or ProjectionSource
        Line integrals of shape ``(views, nv, nu)``. For MLEM these represent
        nonnegative linear Poisson measurements, not raw transmission counts.
    config : MethodConfig or None, optional
        Method-specific configuration. None uses that method's defaults.
    warm_start : bool, optional
        Start iterative reconstruction from FBP or FDK. Default is False.
    out : numpy.ndarray or None, optional
        Writable float32 host storage of shape ``(nz, ny, nx)`` for whole-volume
        output on the supported paths described above, or of shape
        ``(len(planes), ny, nx)`` when selecting iterative ``planes``
        (including SPDHG, which copies the selected planes into
        ``out`` after solving without forcing host slabs). Use a C-ordered
        memmap of a named file for direct slab writes on Linux. None selects
        storage; other whole-volume methods do not accept out.

    planes : range or None, optional
        Original output indices when selecting axial planes (direct ``fbp`` and
        ``fourier`` expect ``grid`` to already be sliced to those planes;
        iterative methods select ``planes`` from the full ``grid``).
    devices : tuple of devices or None, optional
        Devices assigned to independent direct reconstruction bands.

    Returns
    -------
    volume : jax.Array or numpy.ndarray
        Reconstruction of shape ``(nz, ny, nx)`` (or ``(len(planes), ny, nx)``
        for iterative methods when ``planes`` is given); uses out itself if
        supplied.
    record : dict
        Configuration used, solver diagnostics and any host-slab or warm-start flags.

    Raises
    ------
    ValueError
        If method, configuration, shapes or geometry are incompatible, warm_start
        is requested for a noniterative method, or out is unsupported.
    """
    from tomojax.core.validation import validate_projection_stack

    requested = method_config(method, config=config, warm_start=warm_start or None)
    _ = validate_projection_stack(
        projections,
        detector,
        geometry=geometry,
        context="warm_start projections" if warm_start else method,
    )
    match requested.method:
        case "fbp" | "fourier":
            from tomojax.recon._direct_bands import direct_volume

            return direct_volume(
                geometry,
                grid,
                detector,
                projections,
                requested,
                out,
                planes=planes,
                devices=devices,
            )
        case "cgls" | "fista" | "spdhg" | "sirt" | "mlem":
            cfg = requested
        case _:
            assert_never(requested.method)
    from tomojax.core.host_volume import WorkArray

    assert not isinstance(out, WorkArray)
    from ._host_arrays import iterative_outputs

    out, selected_out = iterative_outputs(projections, geometry, grid, method, out, planes)
    prepared = None
    section = slice(0, grid.nz)
    if cfg.method == "fista":
        from ._fista_axial import automatic_bands, prepare, uses_automatic_bands
        from ._lamino_orbit import circular_oblique

        if circular_oblique(geometry, cfg):
            from ._fista_oblique import oblique_bands

            return oblique_bands(
                geometry,
                grid,
                detector,
                projections,
                cfg,
                planes,
                out if selected_out is None else selected_out,
                warm_start=warm_start,
            )

        if uses_automatic_bands(geometry, grid, detector, cfg):
            return automatic_bands(
                replace(geometry, grid=grid, detector=detector),
                projections,
                cfg,
                planes,
                warm_start=warm_start,
                out=out if selected_out is None else selected_out,
                solve=_solve_band,
            )

        geometry, grid, detector, projections, cfg, prepared, section = prepare(
            geometry, grid, detector, projections, cfg, planes
        )
    volume, record = _solve_band(
        geometry,
        grid,
        detector,
        projections,
        cfg,
        warm_start=warm_start,
        out=out,
        prepared=prepared,
    )
    if planes is not None and (cfg.method != "fista" or "solved_planes" not in record):
        if cfg.method == "fista":
            record["solved_planes"] = [section.start, section.stop]
        volume = volume[planes.start - section.start : planes.stop - section.start : planes.step]
    record["config"] = requested
    if selected_out is not None:
        from tomojax.core.host_volume import fill

        volume = fill(selected_out, volume)
    return volume, record


def _solve_band(
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    projections: jnp.ndarray | np.ndarray | ProjectionSource,
    cfg: CGLSConfig | FISTAConfig | SPDHGConfig | SIRTConfig | MLEMConfig,
    *,
    warm_start: bool,
    out: np.ndarray | None,
    prepared: PreparedFista | None,
    reported: slice | None = None,
) -> tuple[jnp.ndarray | np.ndarray, ReconstructionReport]:
    """Read, correct the exterior and solve one iterative domain."""
    from ._truncation import truncation_record
    from .planning import hold_measurements

    method = cfg.method
    projections = hold_measurements(
        projections, cfg, grid, host_output=out is not None, automatic_band=reported is not None
    )
    truncation = {} if reported is not None else truncation_record(geometry, detector, projections)
    from tomojax import progress
    from tomojax.recon.exterior import Treatment, outside_data, subtract_background

    det_grid = _detector_grid(geometry, detector)
    with progress.task(
        "reconstruct", method, 50 if cfg.iterations is None else cfg.iterations, "iterations"
    ):
        background, share = None, 0.0
        totals: dict[str, float | None] = {}
        if reported is not None:
            import jax

            with jax.enable_x64(True):
                totals = {
                    "measured_sum": float(projections[:, reported].sum(dtype="float64")),
                    "outside_sum": None,
                }
        warm_data = None
        if cfg.exterior == "cylinder":
            with progress.preparing("estimate_exterior_projection"):
                background, share = outside_data(geometry, grid, detector, projections, cfg)
                if background is not None and cfg.method != "mlem":
                    if reported is not None:
                        import jax

                        with jax.enable_x64(True):
                            totals["outside_sum"] = float(
                                background[:, reported].sum(dtype="float64")
                            )
                    warm_data = projections if warm_start else None
                    projections = subtract_background(projections, background)
        treatment = Treatment.record(cfg.method, share, applied=background is not None)
        if cfg.method != "mlem":
            background = None
        volume, record = _iterative_result(
            geometry,
            grid,
            detector,
            projections,
            cfg,
            det_grid,
            warm_start=warm_start,
            warm_data=warm_data,
            out=out,
            background=background,
            prepared=prepared,
        )
        return volume, {**record, **totals, "truncation": {**truncation, **treatment._asdict()}}


def _restore_slab(
    config: SIRTConfig | MLEMConfig, finished: checkpoint.Slabs
) -> ReconstructionReport:
    import msgspec

    from ._discrepancy import restored_sirt
    from .types import MLEMReport

    if config.method == "sirt":
        report = restored_sirt(finished)
        return {} if report is None else {**report}
    if not finished.reports:
        return {}
    record = finished.reports[max(finished.reports)]
    return {**msgspec.convert(record, type=MLEMReport)}


def _iterative_result(
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    projections: jnp.ndarray | np.ndarray,
    cfg: CGLSConfig | FISTAConfig | SPDHGConfig | SIRTConfig | MLEMConfig,
    det_grid: tuple[jnp.ndarray, jnp.ndarray] | None,
    *,
    warm_start: bool,
    background: np.ndarray | jnp.ndarray | None = None,
    warm_data: np.ndarray | jnp.ndarray | None = None,
    out: np.ndarray | None = None,
    prepared: PreparedFista | None = None,
) -> tuple[jnp.ndarray | np.ndarray, ReconstructionReport]:
    """Plan independent axial slabs before allocating a full warm initializer."""
    from ._axial_slabs import axial_slabs, independent_planes

    # Resolving the solver classes here would import JAX for CuPy-only CGLS.
    match cfg.method:
        case "sirt" | "mlem" if det_grid is None and independent_planes(geometry, grid, detector):
            algebraic = cfg
            support = algebraic.support
            if support is not None:
                if algebraic.method == "sirt":
                    from tomojax.core.validation import validate_volume

                    _ = validate_volume(support, grid, context="sirt", name="support")
                # A host broadcast view: each slab uploads only its own rows.
                support = np.broadcast_to(np.asarray(support, bool), (grid.nz, grid.ny, grid.nx))

            sirt_call = summary = None
            if algebraic.method == "sirt":
                from tomojax.recon._discrepancy import sirt_slab_report
                from tomojax.recon.sirt import SIRTCall

                sirt_call = SIRTCall()
                if algebraic.iterations is None and algebraic.subsets == 1:

                    def summary(finished: checkpoint.Slabs) -> ReconstructionReport:
                        return {**sirt_slab_report(finished)}

            def solve(
                local: ParallelGeometry,
                data: jnp.ndarray | np.ndarray,
                _initial: jnp.ndarray | np.ndarray | None,
                local_support: jnp.ndarray | np.ndarray | None,
                section: slice,
            ) -> tuple[jnp.ndarray | np.ndarray, ReconstructionReport]:
                return _iterative_incore(
                    local, local.grid, local.detector, data,
                    replace(algebraic, support=local_support), None,
                    warm_start=warm_start, sirt_call=sirt_call,
                    background=None if background is None else background[:, section],
                    warm_data=None if warm_data is None else warm_data[:, section],
                )  # fmt: skip

            result = axial_slabs(
                geometry, grid, detector, projections, initial=None, support=support,
                config=algebraic,
                solve=solve, restore=partial(_restore_slab, algebraic),
                summarize=summary, additive=background is not None,
            )  # fmt: skip
            if result is not None:
                volume, record = result
                return volume, {**record, "config": cfg, "warm_start": warm_start}
    return _iterative_incore(
        geometry,
        grid,
        detector,
        projections,
        cfg,
        det_grid,
        warm_start=warm_start,
        out=out,
        background=background,
        warm_data=warm_data,
        prepared=prepared,
    )


def _iterative_incore(
    geometry: ScanGeometry,
    grid: Grid,
    detector: Detector,
    projections: jnp.ndarray | np.ndarray,
    cfg: CGLSConfig | FISTAConfig | SPDHGConfig | SIRTConfig | MLEMConfig,
    det_grid: tuple[jnp.ndarray, jnp.ndarray] | None,
    *,
    warm_start: bool,
    background: np.ndarray | jnp.ndarray | None = None,
    warm_data: np.ndarray | jnp.ndarray | None = None,
    prepared: PreparedFista | None = None,
    sirt_call: SIRTCall | None = None,
    out: np.ndarray | None = None,
) -> tuple[jnp.ndarray | np.ndarray, ReconstructionReport]:
    """Initialize and dispatch an iterative solve with its method's data model."""
    if cfg.method == "mlem":
        from .mlem import run_mlem

        volume, record = run_mlem(
            geometry, projections, grid=grid, detector=detector, config=cfg,
            det_grid=det_grid, warm_start=warm_start, out=out, background=background,
        )  # fmt: skip
        return volume, {"config": cfg, "warm_start": warm_start, **record}
    start = None
    if warm_start:
        from tomojax.recon._warm_start import fbp_start

        devices = getattr(cfg, "devices", None) if det_grid is None else None
        start = fbp_start(
            geometry, grid, detector, projections if warm_data is None else warm_data,
            config=recon.FBPConfig(devices=devices, exterior=cfg.exterior),
            det_grid=det_grid, out=out,
        )  # fmt: skip
        lower = getattr(cfg, "lower_bound", None)
        if lower is not None:
            import jax.numpy as jnp

            start = jnp.maximum(start, float(lower))
    args = (geometry, grid, detector, projections)
    match cfg.method:
        case "cgls":
            volume, record = recon.cgls(*args, init_x=start, config=cfg, det_grid=det_grid, out=out)
            return volume, {"config": cfg, "warm_start": warm_start, **record}
        case "sirt":
            solve = recon.sirt if sirt_call is None else sirt_call.solve
            volume, record = solve(*args, init_x=start, config=cfg, det_grid=det_grid, out=out)
            return volume, {"config": cfg, "warm_start": warm_start, **record}
        case "spdhg":
            volume, record = recon.spdhg(*args, init_x=start, config=cfg, det_grid=det_grid)
            return volume, {"config": cfg, "warm_start": warm_start, **record}
        case "fista":
            from .fista_tv import calibrated_fista, fista_planes

            if isinstance(prepared, range):
                volume, record = fista_planes(
                    *args, planes=prepared, init_x=start, config=cfg, det_grid=det_grid
                )
            elif prepared is not None:
                volume, record = calibrated_fista(
                    *args,
                    metric=prepared.metric,
                    init_x=start,
                    config=cfg,
                    det_grid=det_grid,
                    out=out,
                )
            else:
                volume, record = recon.fista(
                    *args, init_x=start, config=cfg, det_grid=det_grid, out=out
                )
            return volume, {"config": cfg, "warm_start": warm_start, **record}
        case _:
            assert_never(cfg.method)


def axial_fbp_plane(
    geometry: Geometry,
    grid: Grid,
    detector: Detector,
    projections: np.ndarray | jnp.ndarray | ProjectionSource,
    cfg: FBPConfig,
    index: int,
) -> jnp.ndarray | np.ndarray | None:
    """Use the full solver's view batches when a voxel plane takes one detector row.

    Parameters
    ----------
    geometry : Geometry
        Calibrated acquisition.
    grid : Grid
        Full output voxel grid.
    detector : Detector
        Original measured detector.
    projections : numpy.ndarray or jax.Array
        Input stack in view, row and column order.
    cfg : FBPConfig
        Full reconstruction's algorithm and device settings.
    index : int
        Requested axial plane on the output grid.

    Returns
    -------
    array or None
        Requested attenuation plane, or None when other rows can contribute.
    """
    from tomojax.geometry import grid_volume_origin

    from ._axial_slabs import independent_planes
    from ._fbp_storage import too_large_for_the_device
    from .fbp import parallel_fbp

    if not independent_planes(geometry, grid, detector):
        return None
    if too_large_for_the_device(grid, cfg):
        from ._fbp_storage import first_device, selected_slab
        from .fbp_host import FBPHostConfig, fbp_host

        slab, first = selected_slab(grid, index)
        with first_device(cfg):
            volume = fbp_host(
                geometry,
                slab,
                detector,
                projections,
                config=FBPHostConfig(fbp=cfg, slices_per_batch=slab.nz),
            )
        return volume[index - first].copy()
    # Compilers can fuse the z multiply-add and replace division by a reciprocal.
    # Prove each operation exact in FP32 before removing interpolation neighbors.
    pitch = float(np.float32(detector.dv))
    z = index * pitch + float(np.float32(grid_volume_origin(grid)[2]))
    centered = z - float(np.float32(detector.center[1]))
    if (
        np.frexp(pitch)[0] != 0.5
        or float(np.float32(z)) != z
        or float(np.float32(centered)) != centered
        or centered / pitch != index - (detector.nv - 1) / 2
    ):
        return None
    return parallel_fbp(geometry, grid, detector, projections, cfg, None, row=index)[0]


def predict_projections(
    geometry: ScanGeometry, volume: np.ndarray | jnp.ndarray, *, grid: Grid, config: MethodConfig
) -> jnp.ndarray:
    """Project a reconstruction with the fitted method's detector lattice and interpolation.

    Parameters
    ----------
    geometry : ScanGeometry
        Acquisition geometry of the views to predict.
    volume : array
        Reconstructed attenuation in (z, y, x) order.
    grid : Grid
        Physical sampling of the reconstruction.
    config : MethodConfig
        Resolved reconstruction settings, including CGLS interpolation.

    Returns
    -------
    jax.Array
        Predicted line integrals in (view, v, u) order.
    """
    import jax.numpy as jnp

    from tomojax.recon._fbp_storage import first_device
    from tomojax.recon._operators import matched_operators
    from tomojax.recon._prediction import host_prediction

    analytic = isinstance(config, recon.FBPConfig | recon.FourierConfig)
    if isinstance(volume, np.ndarray):
        with first_device(config):
            return host_prediction(
                geometry,
                volume,
                grid,
                backend="auto" if analytic else config.backend,
                interpolation=getattr(config, "interpolation", "linear"),
            )
    _, split, build, _ = matched_operators(
        geometry,
        grid,
        "evaluate",
        None if analytic else getattr(config, "devices", None),
        interpolation=getattr(config, "interpolation", "linear"),
        backend="auto" if analytic else config.backend,
    )
    forward, _ = build()
    if split is None:
        return forward(jnp.asarray(volume))
    return split.take(forward(split.everywhere(jnp.asarray(volume))))


def _detector_grid(
    geometry: Geometry, detector: Detector
) -> tuple[jnp.ndarray, jnp.ndarray] | None:
    from tomojax.geometry.detector_grid import detector_grid_from_geometry_inputs

    return detector_grid_from_geometry_inputs(detector, geometry)


__all__ = [
    "MethodConfig",
    "Projector",
    "axial_fbp_plane",
    "backproject",
    "clear_filter_caches",
    "default_fbp_scale",
    "method_config",
    "predict_projections",
    "project",
    "reconstruct_arrays",
    "solver_name",
    "validate_reconstruction",
]
