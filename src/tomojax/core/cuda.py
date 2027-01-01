"""Allocator-free CUDA kernels on JAX-owned buffers and execution streams.

The CUDA driver owns _loaded modules until process exit; JAX owns every array.
NVRTC compiles only on a cache miss, without importing an array library.
Compiled binaries live beside the TomoJAX JAX cache and follow its
``TOMOJAX_JAX_CACHE`` opt-out.
"""

from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes as C
from functools import cache
import hashlib
from importlib.util import find_spec
import math
import os
from pathlib import Path
import tempfile
import threading
from typing import Protocol

import numpy as np

from tomojax import progress
from tomojax.core.cuda_types import CudaInterface

_OPTIONS = ("--std=c++17",)


class _Buffer(Protocol):
    __cuda_array_interface__: CudaInterface


@cache
def _libraries() -> tuple[C.CDLL, C.CDLL]:
    try:
        driver = C.CDLL("libcuda.so.1")
    except OSError as exc:
        raise RuntimeError(
            "TomoJAX CUDA kernels cannot load libcuda.so.1. Install a compatible NVIDIA "
            "driver and expose it to this process (including inside containers); "
            "Python CUDA wheels do not provide the driver."
        ) from exc
    try:
        spec = find_spec("nvidia.cuda_nvrtc")
    except ModuleNotFoundError:
        spec = None
    path = "libnvrtc.so.12"
    if spec is not None:
        locations = spec.submodule_search_locations
        assert locations is not None
        path = str(Path(locations[0]) / "lib/libnvrtc.so.12")
    try:
        nvrtc = C.CDLL(path)
    except OSError as exc:
        raise RuntimeError(
            f"TomoJAX CUDA kernels cannot load CUDA 12 NVRTC ({path}). "
            "Install the CUDA dependencies in this Python environment with "
            "python -m pip install 'tomojax[cuda12]' (including the NVIDIA "
            "nvidia-cuda-runtime-cu12 and nvidia-cuda-nvrtc-cu12 wheels), "
            "or provide a working CUDA 12 toolkit on the library search path."
        ) from exc
    # ctypes defaults correctly return the integer CUDA status, but pointers need
    # explicit declarations so handles cannot be silently narrowed to 32 bits.
    signatures = {
        "cuStreamGetCtx": (C.c_void_p, C.POINTER(C.c_void_p)),
        "cuCtxPushCurrent_v2": (C.c_void_p,),
        "cuCtxPopCurrent_v2": (C.POINTER(C.c_void_p),),
        "cuCtxGetDevice": (C.POINTER(C.c_int),),
        "cuDeviceGetAttribute": (C.POINTER(C.c_int), C.c_int, C.c_int),
        "cuModuleLoadData": (C.POINTER(C.c_void_p), C.c_void_p),
        "cuModuleGetFunction": (C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p),
        "cuLaunchKernel": (
            C.c_void_p,
            *(C.c_uint,) * 7,
            C.c_void_p,
            C.POINTER(C.c_void_p),
            C.c_void_p,
        ),
        "cuGetErrorString": (C.c_int, C.POINTER(C.c_char_p)),
        "cuMemsetD8Async": (C.c_void_p, C.c_ubyte, C.c_size_t, C.c_void_p),
        "cuMemcpyDtoDAsync_v2": (C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p),
    }
    for name, args in signatures.items():
        getattr(driver, name).argtypes = args
    signatures = {
        "nvrtcCreateProgram": (
            C.POINTER(C.c_void_p),
            C.c_char_p,
            C.c_char_p,
            C.c_int,
            C.c_void_p,
            C.c_void_p,
        ),
        "nvrtcCompileProgram": (C.c_void_p, C.c_int, C.POINTER(C.c_char_p)),
        "nvrtcGetCUBINSize": (C.c_void_p, C.POINTER(C.c_size_t)),
        "nvrtcGetCUBIN": (C.c_void_p, C.c_void_p),
        "nvrtcGetProgramLogSize": (C.c_void_p, C.POINTER(C.c_size_t)),
        "nvrtcGetProgramLog": (C.c_void_p, C.c_void_p),
        "nvrtcDestroyProgram": (C.POINTER(C.c_void_p),),
        "nvrtcGetErrorString": (C.c_int,),
        "nvrtcVersion": (C.POINTER(C.c_int), C.POINTER(C.c_int)),
    }
    for name, args in signatures.items():
        getattr(nvrtc, name).argtypes = args
    nvrtc.nvrtcGetErrorString.restype = C.c_char_p
    return driver, nvrtc


@cache
def open_devices() -> None:
    """Start the CUDA driver and the contexts of JAX's GPUs on a background thread, once.

    JAX starts them itself on its first device operation, one GPU after another and
    holding Python's lock: 2.3 s with eight Blackwell GPUs. The driver and the eight
    contexts take 1.2 to 1.7 s here, and the driver calls release Python's lock,
    so reading and correcting a scan go on meanwhile and JAX then finds its contexts
    (the GPUs' primary contexts, which CuPy shares too) already open. Only the GPUs
    JAX uses (``jax_cuda_visible_devices``) are opened. Without CUDA in JAX's
    platforms or without a driver, nothing starts; JAX reports any fault when it
    starts.
    """
    import jax

    platforms = jax.config.jax_platforms
    if platforms and not {"cuda", "gpu"} & set(platforms.split(",")):
        return
    visible = jax.config.read("jax_cuda_visible_devices")
    ordinals = None if visible == "all" else [int(ordinal) for ordinal in visible.split(",")]
    threading.Thread(
        target=_open_devices, args=(ordinals,), name="tomojax-cuda-start", daemon=True
    ).start()


def _open_devices(ordinals: list[int] | None) -> None:
    """Start the driver and the primary contexts of ``ordinals`` (None: every GPU)."""
    try:
        driver = C.CDLL("libcuda.so.1")
    except OSError:
        return
    count = C.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(C.byref(count)):
        return

    def retain(ordinal: int) -> None:
        device, context = C.c_int(), C.c_void_p()
        if not driver.cuDeviceGet(C.byref(device), ordinal):
            driver.cuDevicePrimaryCtxRetain(C.byref(context), device)

    ordinals = list(range(count.value)) if ordinals is None else ordinals
    with ThreadPoolExecutor(max(1, len(ordinals))) as pool:
        _ = list(pool.map(retain, ordinals))


def _check(code: int) -> None:
    if code:
        msg = C.c_char_p()
        _libraries()[0].cuGetErrorString(code, C.byref(msg))
        raise RuntimeError(f"CUDA {code}: {(msg.value or b'unknown driver error').decode()}")


def _check_nvrtc(code: int) -> None:
    if code:
        raise RuntimeError(_libraries()[1].nvrtcGetErrorString(code).decode())


@contextmanager
def _current(stream: int) -> Generator[int]:
    driver, _ = _libraries()
    context = C.c_void_p()
    _check(driver.cuStreamGetCtx(int(stream), C.byref(context)))
    _check(driver.cuCtxPushCurrent_v2(context))
    try:
        address = context.value
        assert address is not None
        yield address
    finally:
        popped = C.c_void_p()
        _check(driver.cuCtxPopCurrent_v2(C.byref(popped)))


@cache
def _architecture(_context: int) -> str:
    driver, _ = _libraries()
    dev = C.c_int()
    _check(driver.cuCtxGetDevice(C.byref(dev)))
    major, minor = C.c_int(), C.c_int()
    _check(driver.cuDeviceGetAttribute(C.byref(major), 75, dev))
    _check(driver.cuDeviceGetAttribute(C.byref(minor), 76, dev))
    return f"sm_{major.value}{minor.value}"


def _cache_file(source: str, options: tuple[str, ...], architecture: str) -> Path | None:
    from .compilation_cache import default_cache_dir

    if os.environ.get("TOMOJAX_JAX_CACHE", "").strip().lower() in {"0", "off", "false", "no"}:
        return None
    _, nvrtc = _libraries()
    major, minor = C.c_int(), C.c_int()
    _check_nvrtc(nvrtc.nvrtcVersion(C.byref(major), C.byref(minor)))
    key = repr((source, _OPTIONS, options, architecture, major.value, minor.value)).encode()
    return default_cache_dir().parent / "cuda_cache" / (hashlib.sha256(key).hexdigest() + ".cubin")


@cache
@progress.task("compile_cuda_kernel", "compile cuda kernel", None, "")
def _compiled_binary(source: str, options: tuple[str, ...], architecture: str) -> bytes:
    path = _cache_file(source, options, architecture)
    if path is not None:
        try:
            return path.read_bytes()
        except OSError:
            pass
    binary = _compile_source(source, options, architecture)
    if path is not None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                temporary = Path(tmp.name)
                try:
                    _ = tmp.write(binary)
                    tmp.close()
                    _ = temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
        except OSError:
            pass
    return binary


def _compile_source(source: str, options: tuple[str, ...], architecture: str) -> bytes:
    _, nvrtc = _libraries()
    prog = C.c_void_p()
    _check_nvrtc(
        nvrtc.nvrtcCreateProgram(C.byref(prog), source.encode(), b"tomojax.cu", 0, None, None)
    )
    try:
        opts = (*_OPTIONS, f"--gpu-architecture={architecture}", *options)
        status = nvrtc.nvrtcCompileProgram(
            prog, len(opts), (C.c_char_p * len(opts))(*(o.encode() for o in opts))
        )
        if status:
            n = C.c_size_t()
            _check_nvrtc(nvrtc.nvrtcGetProgramLogSize(prog, C.byref(n)))
            log = C.create_string_buffer(n.value)
            _check_nvrtc(nvrtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.value.decode())
        n = C.c_size_t()
        _check_nvrtc(nvrtc.nvrtcGetCUBINSize(prog, C.byref(n)))
        binary = C.create_string_buffer(n.value)
        _check_nvrtc(nvrtc.nvrtcGetCUBIN(prog, binary))
        return binary.raw
    finally:
        _check_nvrtc(nvrtc.nvrtcDestroyProgram(C.byref(prog)))


@cache
def _loaded(
    source: str, name: str, options: tuple[str, ...], context: int
) -> tuple[C.c_void_p, C.c_void_p]:
    driver, _ = _libraries()
    binary = _compiled_binary(source, options, _architecture(context))
    module, func = C.c_void_p(), C.c_void_p()
    _check(driver.cuModuleLoadData(C.byref(module), binary))
    _check(driver.cuModuleGetFunction(C.byref(func), module, name.encode()))
    return module, func


def broadcast_offset(shape: tuple[int, ...], prefix: tuple[int, ...], *, item_size: int) -> str:
    """Describe an input offset for a flattened CUDA callback batch.

    Parameters
    ----------
    shape : tuple of int
        Broadcast output batch shape.
    prefix : tuple of int
        Input batch shape, with singleton dimensions where it is broadcast.
    item_size : int
        Number of array elements in one unbatched input.

    Returns
    -------
    str
        CUDA C expression using the kernel's flattened ``batch`` index.
    """
    terms = [
        f"((batch/{math.prod(shape[i + 1 :])})%{size})*{math.prod(prefix[i + 1 :]) * item_size}L"
        for i, (actual, size) in enumerate(zip(prefix, shape, strict=True))
        if actual != 1
    ]
    return "+".join(terms) or "0"


def launch_kernel(
    source: str,
    name: str,
    *,
    options: tuple[str, ...] = (),
    stream: int,
    grid: tuple[int, ...],
    block: tuple[int, ...],
    arguments: tuple[_Buffer | np.int32 | np.float32, ...],
    shared: int = 0,
) -> None:
    """Launch CUDA C on the context owning an XLA execution stream.

    Parameters
    ----------
    source : str
        Complete CUDA source, including any private headers' contents.
    name : str
        Name of an ``extern "C"`` kernel.
    options : tuple of str, optional
        Additional NVRTC compiler options.
    stream : int
        CUDA stream handle from a JAX buffer callback's context.
    grid, block : tuple of int
        One to three launch dimensions.
    arguments : tuple
        JAX callback buffers, or explicit NumPy float32/int32 scalars.
    shared : int, optional
        Bytes of dynamic shared memory per block, beyond 48 KiB where the device allows.

    Notes
    -----
    The callback must keep input/output buffers alive through execution. The
    launcher allocates no array storage and restores the calling thread's context.
    """
    args = arguments
    with _current(stream) as context:
        _, func = _loaded(source, name, options, context)
        if shared > 48 * 1024:
            # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            _check(_libraries()[0].cuFuncSetAttribute(func, 8, shared))
        values: list[C.c_int32 | C.c_float | C.c_void_p] = []
        for a in args:
            if isinstance(a, np.signedinteger):
                values.append(C.c_int32(int(a)))
            elif isinstance(a, np.floating):
                values.append(C.c_float(float(a)))
            else:
                values.append(C.c_void_p(a.__cuda_array_interface__["data"][0]))
        params = (C.c_void_p * len(values))(*(C.addressof(v) for v in values))
        grid = (*grid, 1, 1)[:3]
        block = (*block, 1, 1)[:3]
        _check(
            _libraries()[0].cuLaunchKernel(func, *grid, *block, shared, int(stream), params, None)
        )


class Offset:
    """A float32 callback buffer's storage from element ``elements`` on, without a copy."""

    def __init__(self, buffer: _Buffer, elements: int) -> None:
        address = buffer.__cuda_array_interface__["data"][0] + 4 * elements
        self.__cuda_array_interface__: CudaInterface = {"data": (address, False)}


def initialize_buffer(buffer: _Buffer, *, stream: int, source: _Buffer | None = None) -> None:
    """Initialize contiguous JAX-owned output storage on its execution stream.

    Parameters
    ----------
    buffer : callback buffer
        Output storage to initialize; no storage is allocated by this operation.
    stream : int
        CUDA stream handle from the callback context.
    source : callback buffer or None, optional
        Same-sized initializer to copy, unless JAX aliased its storage with the
        output. None fills the output with zeros. The caller owns both buffers.
    """
    target = buffer.__cuda_array_interface__
    address = target["data"][0]
    size = math.prod(target["shape"]) * np.dtype(target["typestr"]).itemsize
    with _current(stream):
        driver, _ = _libraries()
        if source is None:
            _check(driver.cuMemsetD8Async(address, 0, size, int(stream)))
        else:
            initial = source.__cuda_array_interface__["data"][0]
            if address != initial:
                _check(driver.cuMemcpyDtoDAsync_v2(address, initial, size, int(stream)))
