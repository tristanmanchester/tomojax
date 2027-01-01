"""Host/device copy ownership and nonuniform storage layouts."""

from contextlib import nullcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tomojax.core.host_transfer import copy_to_host, upload_host

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize(
    "dtype", [np.bool_, np.uint8, np.int32, np.float32, np.float64, np.complex64]
)
def test_upload_outputs_are_independent_and_use_jax_dtype(dtype):
    source = (np.arange(48).reshape(4, 4, 3) / 7).astype(dtype)
    expected = source.astype(jax.dtypes.canonicalize_dtype(source.dtype), copy=True)
    value = upload_host(source, jax.devices()[0])
    other = upload_host(np.zeros_like(source), jax.devices()[0])
    assert value.unsafe_buffer_pointer() != other.unsafe_buffer_pointer()
    source.fill(0)
    assert value.dtype == expected.dtype
    np.testing.assert_array_equal(value, expected)
    np.testing.assert_array_equal(other, np.zeros_like(expected))


def test_upload_preserves_float32_bits():
    bits = np.array([0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC1ABCD], np.uint32)
    value = upload_host(bits.view(np.float32), jax.devices()[0])
    np.testing.assert_array_equal(np.asarray(value).view(np.uint32), bits)


@pytest.mark.parametrize("source_order", ["C", "F", "strided"])
@pytest.mark.parametrize("target_order", ["C", "F", "strided"])
def test_host_transfers_preserve_owned_views(source_order, target_order):
    device = jax.devices()[0]
    base = np.arange(11 * 13 * 9, dtype=np.float32).reshape(11, 13, 9) / 100
    source = base[::2, 1::2, ::2] if source_order == "strided" else base.copy(order=source_order)
    source.setflags(write=False)
    storage = np.full(tuple(2 * n for n in source.shape), -17, np.float32)
    target = (
        storage[::2, ::2, ::2]
        if target_order == "strided"
        else np.empty_like(source, order=target_order)
    )
    scope = nullcontext()
    if device.platform == "gpu":
        import cupy as cp

        scope = cp.cuda.Stream(non_blocking=True)
    with scope:
        value = upload_host(source, device)
        result = jax.jit(lambda x: x * jnp.float32(1.000001))(value)
        copy_to_host(result, target)
    np.testing.assert_array_equal(target, source * np.float32(1.000001))
    np.testing.assert_array_equal(np.asarray(value), source)
    np.testing.assert_array_equal(storage[1::2], np.full_like(storage[1::2], -17))
    expected = np.asarray(value).copy()
    source.setflags(write=True)
    source[:] = -5
    np.testing.assert_array_equal(value, expected)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_host_transfers_copy_pitched_windows_without_touching_padding(axis):
    base = np.arange(7 * 9 * 13, dtype=np.float32).reshape(7, 9, 13) / 100
    window = tuple(slice(2, -2) if k == axis else slice(None) for k in range(3))
    target = np.full_like(base, -19)
    value = upload_host(base[window], jax.devices()[0])
    copy_to_host(value * jnp.float32(1.000001), target[window])
    expected = np.full_like(base, -19)
    expected[window] = base[window] * np.float32(1.000001)
    np.testing.assert_array_equal(target, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("pinned", [True, False])
def test_upload_pitched_rows_across_tiles_before_host_reuse(pinned, monkeypatch):
    import cupy as cp

    if not pinned:

        def unavailable(_size):
            raise cp.cuda.runtime.CUDARuntimeError(2)

        monkeypatch.setattr(cp.cuda, "alloc_pinned_memory", unavailable)
    # Seven rows per view do not divide the transfer tile. The last tile is partial.
    bits = np.arange(4001 * 9 * 512, dtype=np.uint32).reshape(4001, 9, 512)
    window = bits[:, 1:8].view(np.float32)
    expected = bits[:, 1:8].copy()
    with cp.cuda.Stream(non_blocking=True):
        uploaded = upload_host(window, jax.devices()[0])
    bits.fill(0)
    np.testing.assert_array_equal(np.asarray(uploaded).view(np.uint32), expected)


@pytest.mark.parametrize("shape", [(), (0, 3), (7, 5, 3), (2, 3, 4, 5)])
@pytest.mark.parametrize("layout", ["C", "F", "reversed"])
def test_download_casting_and_transposed_device_layout(shape, layout):
    source = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    value = jax.jit(lambda x: x.T)(jnp.asarray(source))
    expected = source.T
    target = np.empty(expected.shape, dtype=np.float64, order="F" if layout == "F" else "C")
    if layout == "reversed" and shape:
        target = target[::-1]
    copy_to_host(value, target, casting="safe")
    np.testing.assert_array_equal(target, expected)
    with pytest.raises(TypeError):
        copy_to_host(value, target)
    np.testing.assert_array_equal(np.asarray(value), expected)


@pytest.mark.gpu
def test_download_layout_conversion_crosses_scratch_tile_boundary():
    source = np.broadcast_to(np.arange(257, dtype=np.float32), (257, 257, 257))
    value = jax.jit(lambda x: x.transpose(2, 0, 1))(jnp.asarray(source))
    target = np.empty(source.shape, np.float32, order="F")[::-1]
    copy_to_host(value, target)
    np.testing.assert_array_equal(target, source.transpose(2, 0, 1))


def test_download_broadcasts_without_modifying_host_padding():
    source = jnp.arange(5, dtype=jnp.float32)
    target = np.full((3, 2, 5), -1, dtype=np.float32)
    copy_to_host(source, target[:, 0])
    np.testing.assert_array_equal(target[:, 0], np.broadcast_to(np.arange(5), (3, 5)))
    np.testing.assert_array_equal(target[:, 1], -1)


def test_download_to_a_cropped_numpy_file(tmp_path):
    path = tmp_path / "out.npy"
    target = np.lib.format.open_memmap(path, "w+", dtype=np.float64, shape=(5, 6, 7))
    target[:] = -1
    values = np.arange(2 * 6 * 7, dtype=np.float32).reshape(2, 6, 7)
    copy_to_host(jnp.asarray(values), np.asarray(target)[2:4], casting="safe")
    expected = np.full(target.shape, -1.0)
    expected[2:4] = values
    np.testing.assert_array_equal(target, expected)
    np.testing.assert_array_equal(np.load(path), expected)
