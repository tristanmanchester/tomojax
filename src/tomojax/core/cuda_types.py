"""Array and callback types for the optional CUDA backend."""

from typing import TYPE_CHECKING, NotRequired, Protocol, TypedDict

if TYPE_CHECKING:
    import cupy
    import numpy as np

# CuPy does not ship type stubs for its arrays, kernels, or CUDA handles.
type CuPyValue = cupy.ndarray
type SlabArray = np.ndarray | CuPyValue


class CudaInterface(TypedDict):
    """Storage address and optional layout of a CUDA array or pointer offset."""

    data: tuple[int, bool]
    shape: NotRequired[tuple[int, ...]]
    typestr: NotRequired[str]


class CallbackBuffer(Protocol):
    """A device buffer JAX passes to a CUDA callback; JAX's class has no stub."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Buffer shape."""
        ...

    __cuda_array_interface__: CudaInterface

    def __dlpack_device__(self) -> tuple[int, int]:
        """DLPack device kind and ordinal for this buffer."""
        ...


class CallbackContext(Protocol):
    """The execution context JAX passes to a CUDA callback."""

    @property
    def stream(self) -> int:
        """CUDA stream handle the callback runs on."""
        ...
