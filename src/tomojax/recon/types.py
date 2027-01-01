"""Shared reconstruction types."""

from typing import Literal, NotRequired, TypedDict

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
    halves: NotRequired[tuple["CGLSReport", "CGLSReport"]]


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


__all__ = ["CGLSReport", "DataTerm", "FISTAReport", "MLEMReport", "Regularizer", "SPDHGReport"]
