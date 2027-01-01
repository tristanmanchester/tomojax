"""Shared reconstruction types."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NotRequired

from typing_extensions import TypedDict

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy as np

    from tomojax._parameters import Exterior, Filter, ProjectorBackend
    from tomojax._typed_arrays import Device, JaxArray
    from tomojax.core.geometry.base import DetectorDict, GridDict

    from .api import MethodConfig

DataTerm = Literal["absolute", "per_view_contrast"]
Regularizer = Literal["tv", "huber_tv"]


type Backend = Literal["cuda", "jax"]
type Interpolation = Literal["linear", "cubic"]
type CGLSTermination = Literal[
    "numerical_breakdown", "iteration_limit", "roundoff_limit", "converged", "held_out_prediction"
]


class CGLSStopping(TypedDict):
    """Diagnostics shared by every CGLS execution path."""

    effective_iterations: int
    converged: bool
    termination: CGLSTermination
    early_stop: bool
    normal_residual_norm: float
    normal_residual_is_recomputed: bool
    residual_recomputations: int
    initial_normal_residual_norm: float
    normal_residual_tolerance: float


class CGLSReport(CGLSStopping):
    """One solve, with additional fields for native, slabbed and held-out execution."""

    projector_backend: Backend
    interpolation: Interpolation | None
    views_per_batch: int
    formulation: Literal["cgls", "streamed_normal_equations", "host_normal_equations"]
    data_term: DataTerm
    background_unresolved: bool
    damping: float
    gradient_damping: float
    execution_backend: NotRequired[Literal["cupy"]]
    host_slabs: NotRequired[Literal[True]]
    slices_per_batch: NotRequired[int]
    bytes_to_device: NotRequired[int]
    bytes_to_host: NotRequired[int]
    halves: NotRequired[tuple[CGLSReport, CGLSReport]]


class MultiresLevel(CGLSReport):
    """CGLS work at one resolution."""

    factor: int
    requested_iterations: int
    grid: GridDict
    detector: DetectorDict


class MultiresReport(CGLSReport):
    """Fine-grid diagnostics with the work and budgets of all resolutions."""

    factors: list[int]
    requested_iterations: int
    fine_effective_iterations: int
    levels: list[MultiresLevel]


class SolverFields(TypedDict, total=False):
    """Named overrides for the method configs, checked for applicability by method_config."""

    filter: Filter | None
    scale: float | None
    backend: ProjectorBackend | Literal["numpy", "cupy"]
    devices: Device | Sequence[Device] | None
    exterior: Exterior
    data_term: DataTerm
    iterations: int | None
    tolerance: float | None
    absolute_tolerance: float
    damping: float
    views_per_batch: int | None
    interpolation: Interpolation
    gradient_damping: float
    stream: bool | None
    tv_weight: float | None
    regularizer: Regularizer
    huber_delta: float
    lipschitz: float | None
    tv_prox_iterations: int
    patience: int
    power_iterations: int
    support: JaxArray | np.ndarray | None
    lower_bound: float | None
    upper_bound: float | None
    nonnegative: bool | None
    theta: float
    views_per_block: int
    seed: int | None
    tau: float | None
    sigma_data: float | None
    sigma_tv: float | None
    log_every: int
    subsets: int
    relaxation: float | None
    acceleration: bool | None
    slices_per_batch: int | None


class MethodSettings(SolverFields, closed=True):
    """Only solver fields are valid keyword arguments to method_config."""


class FISTAIterations(TypedDict):
    """Iteration history from a resident or host FISTA solve."""

    loss: list[float]
    lipschitz: float
    effective_iterations: int
    early_stop: bool
    regularizer: Regularizer
    host_slabs: NotRequired[Literal[True]]
    loss_full_view_interval: NotRequired[int]


class FISTAReport(FISTAIterations):
    """FISTA diagnostics after converting weights into physical units."""

    termination: Literal["iteration_limit", "noise_score", "objective_tolerance"]
    data_term: DataTerm
    background_profiled: bool
    tv_weight: float | None
    effective_tv_weight: float
    resolved_tv_weight: float
    noise_score_rms: float | None
    huber_delta: float | None
    contrast_scale: float | None
    length_scale: float | None
    solved_planes: NotRequired[list[int]]


class SlabStorage(TypedDict, total=False):
    """Storage fields present when a solver runs in slabs."""

    host_slabs: bool
    slices_per_batch: int


class MLEMReport(SlabStorage):
    """Work and projector used by the Poisson solver."""

    effective_iterations: int
    subset_updates: int
    termination: Literal["iteration_limit"]
    early_stop: Literal[False]
    projector_backend: Backend


class SIRTStopping(TypedDict):
    """Last complete sweep, before the next projection update."""

    effective_iterations: int
    termination: Literal["projection_discrepancy", "iteration_limit"]
    early_stop: bool
    projection_error_rms: float | None
    pre_update_residual_rms: float | None


class SIRTSweep(SIRTStopping, SlabStorage):
    """Work and storage for a single SIRT solve before slab aggregation."""

    acceleration: bool | None
    subset_updates: int
    projector_backend: Backend
    stream: NotRequired[bool]
    bytes_to_device: NotRequired[int]
    bytes_to_host: NotRequired[int]


class CalibratedSweep(SIRTSweep):
    """A completed SIRT sweep with its measured noise floor."""

    measurement_noise_rms: float | None


class SIRTSlab(CalibratedSweep):
    """Stopping diagnostics of one range of independently solved planes."""

    start: int
    stop: int


class SIRTReport(CalibratedSweep):
    """Noise calibration and stopping of a complete SIRT reconstruction."""

    slab_stopping: NotRequired[list[SIRTSlab]]


class SPDHGReport(TypedDict):
    """Work, objective and step sizes reported by SPDHG."""

    loss: list[float]
    effective_iterations: int
    termination: Literal["iteration_limit"]
    early_stop: Literal[False]
    tau: float
    sigma_data: float
    sigma_tv: float
    tv_weight: float | None
    resolved_tv_weight: float
    effective_tv_weight: float
    views_per_batch: int
    num_blocks: int
    A_norm: float | None
    grad_norm: float
    selection_prob: float
    regularizer: Regularizer
    huber_delta: float


type Termination = (
    CGLSTermination | Literal["projection_discrepancy", "noise_score", "objective_tolerance"]
)


class BandReport(TypedDict):
    """Iterations and support of an automatic FISTA band."""

    start: int
    stop: int
    context: list[int]
    effective_iterations: int
    termination: Termination
    effective_tv_weight: NotRequired[float]
    resolved_tv_weight: NotRequired[float]
    noise_score_rms: NotRequired[float | None]
    lipschitz: NotRequired[float]


class ReconstructionReport(SlabStorage, total=False):
    """Fields shared across reconstruction dispatch, band aggregation and result storage.

    Method-specific reports require their own solver fields. The dispatcher
    combines them with configuration, truncation and placement when available.
    """

    config: MethodConfig
    warm_start: bool
    backend: Literal["auto", "numpy", "cupy"]
    truncation: Mapping[str, float | str]
    placement: Mapping[str, object]
    temporary_file: str
    measured_sum: float
    outside_sum: float | None
    solved_planes: list[int]
    background_grid: GridDict
    slab_stopping: list[BandReport] | list[SIRTSlab]
    termination: Termination
    effective_iterations: int
    early_stop: bool
    measurement_noise_rms: float | None
    projection_error_rms: float | None
    pre_update_residual_rms: float | None
    subset_updates: int
    acceleration: bool | None
    stream: bool
    bytes_to_device: int
    bytes_to_host: int
    projector_backend: Backend
    interpolation: Interpolation | None
    views_per_batch: int
    data_term: DataTerm
    loss: list[float]
    lipschitz: float
    regularizer: Regularizer
    loss_full_view_interval: int
    background_profiled: bool
    tv_weight: float | None
    effective_tv_weight: float
    resolved_tv_weight: float
    noise_score_rms: float | None
    huber_delta: float | None
    contrast_scale: float | None
    length_scale: float | None
    tau: float
    sigma_data: float
    sigma_tv: float
    num_blocks: int
    A_norm: float | None
    grad_norm: float
    selection_prob: float
    converged: bool
    normal_residual_norm: float
    normal_residual_is_recomputed: bool
    residual_recomputations: int
    initial_normal_residual_norm: float
    normal_residual_tolerance: float
    formulation: Literal["cgls", "streamed_normal_equations", "host_normal_equations"]
    background_unresolved: bool
    damping: float
    gradient_damping: float
    execution_backend: Literal["cupy"]
    halves: tuple[CGLSReport, CGLSReport]


__all__ = ["CGLSReport", "DataTerm", "FISTAReport", "MLEMReport", "Regularizer", "SPDHGReport"]
