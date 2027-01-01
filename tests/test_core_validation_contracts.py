from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

# check-public-imports: allow-private
from tomojax.cli._runtime import transfer_guard_context

# check-public-imports: allow-private
from tomojax.core.backend_policy import cuda_backend

# check-public-imports: allow-private
from tomojax.core.validation import (
    validate_detector_grid,
    validate_projection_shape,
    validate_volume,
)
from tomojax.geometry import Detector, Grid, ParallelGeometry


@pytest.mark.cuda
@pytest.mark.parametrize("device", ["cpu", jax.devices("cpu")[0]])
def test_backend_policy_respects_selected_cpu_without_changing_capability(device):
    capability = cuda_backend(jax.default_backend())
    with jax.default_device(device):
        assert not cuda_backend()
        assert cuda_backend(jax.default_backend()) == capability


def test_core_validation_errors_include_context_expected_shape_and_fix() -> None:
    grid = Grid(nx=2, ny=3, nz=4, vx=1.0, vy=1.0, vz=1.0)

    with pytest.raises(ValueError) as excinfo:
        validate_volume(jnp.zeros((2, 3, 5), dtype=jnp.float32), grid, context="ctx")

    message = str(excinfo.value)
    assert "ctx: volume has incompatible shape" in message
    assert "expected (nz, ny, nx)=(4, 3, 2) from grid" in message
    assert "Likely fix:" in message


def test_projection_shape_validation_uses_geometry_view_count() -> None:
    detector = Detector(nu=4, nv=3, du=1.0, dv=1.0)
    geometry = ParallelGeometry(
        grid=Grid(nx=2, ny=2, nz=2, vx=1.0, vy=1.0, vz=1.0),
        detector=detector,
        angles=[0.0, 90.0],
    )

    with pytest.raises(ValueError, match=r"expected .*\(2, 3, 4\).*geometry/detector"):
        validate_projection_shape((1, 3, 4), detector, geometry=geometry, context="ctx")


def test_detector_grid_validation_requires_pair_of_flattened_vectors() -> None:
    detector = Detector(nu=2, nv=2, du=1.0, dv=1.0)

    with pytest.raises(ValueError, match="expected a pair of detector-grid vectors"):
        validate_detector_grid(
            jnp.zeros((4,), dtype=jnp.float32),  # ty: ignore[invalid-argument-type]
            detector,
            context="ctx",
        )

    with pytest.raises(ValueError, match=r"det_grid\[1\].*expected .*\(4,\)"):
        validate_detector_grid(
            (
                jnp.zeros((4,), dtype=jnp.float32),
                jnp.zeros((3,), dtype=jnp.float32),
            ),
            detector,
            context="ctx",
        )


@pytest.mark.parametrize(
    ("width", "height", "pitch"),
    [
        (np.uint8(200), np.int64(3), np.float32(0.5)),
        (np.uint16(200), np.int32(3), np.float64(0.5)),
    ],
)
def test_grid_and_detector_hold_plain_numbers_from_numpy_metadata(width, height, pitch) -> None:
    grid = Grid(nx=width, ny=height, nz=2, vx=pitch, vy=1, vz=1.0)
    detector = Detector(nu=width, nv=height, du=pitch, dv=1)
    assert detector == Detector(nu=200, nv=3, du=0.5, dv=1.0)
    assert grid == Grid(nx=200, ny=3, nz=2, vx=0.5, vy=1.0, vz=1.0)
    assert hash(grid) == hash(Grid(nx=200, ny=3, nz=2, vx=0.5, vy=1.0, vz=1.0))
    assert grid.nx * grid.nx == 40_000  # an 8-bit count would wrap
    assert type(detector.nu) is int and type(detector.du) is float
    with pytest.raises(TypeError):
        Grid(nx=64.5, ny=1, nz=1, vx=1.0, vy=1.0, vz=1.0)  # ty: ignore[invalid-argument-type]


def test_transfer_guard_context_blocks_implicit_transfers_unless_off() -> None:
    with transfer_guard_context("off"):
        _ = jnp.asarray(np.ones(2)) + 1
    with (
        transfer_guard_context("disallow"),
        pytest.raises(jax.errors.JaxRuntimeError, match="Disallowed"),
    ):
        _ = jnp.asarray(np.ones(2)) + 1
