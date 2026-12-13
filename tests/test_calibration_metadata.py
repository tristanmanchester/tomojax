from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from tests._checks import mapping, required, sequence
from tomojax.geometry.api import (
    CalibrationState,
    CalibrationVariable,
    build_calibrated_geometry_metadata_patch,
)


def test_calibration_variable_normalizes_numpy_scalars() -> None:
    variable = CalibrationVariable(
        name="det_u_px",
        value=np.int64(42),
        unit="px",
        status="estimated",
        frame="detector",
    )

    payload = variable.to_dict()
    restored = CalibrationVariable.from_dict(payload)

    assert payload["value"] == 42
    assert isinstance(payload["value"], int)
    assert restored.value == 42
    assert isinstance(restored.value, int)


def test_calibration_state_normalizes_numpy_arrays() -> None:
    state = CalibrationState(
        detector=(
            CalibrationVariable(
                name="axis_unit_lab",
                value=np.asarray([0.0, 0.0, 1.0], dtype=np.float32),
                unit="unit",
                status="estimated",
                frame="detector",
            ),
        )
    )

    payload = state.to_dict()

    assert mapping(sequence(payload["detector"])[0])["value"] == [0.0, 0.0, 1.0]


def test_calibration_state_normalizes_jax_arrays() -> None:
    state = CalibrationState(
        detector=(
            CalibrationVariable(
                name="det_u_px",
                value=jnp.asarray(2.5, dtype=jnp.float32),
                unit="px",
                status="estimated",
                frame="detector",
            ),
            CalibrationVariable(
                name="axis_unit_lab",
                value=jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float32),
                unit="unit",
                status="estimated",
                frame="detector",
            ),
        )
    )

    payload = state.to_dict()
    restored = CalibrationState.from_dict(payload)

    assert mapping(sequence(payload["detector"])[0])["value"] == pytest.approx(2.5)
    assert isinstance(mapping(sequence(payload["detector"])[0])["value"], float)
    assert mapping(sequence(payload["detector"])[1])["value"] == [0.0, 0.0, 1.0]
    assert restored.detector[0].value == pytest.approx(2.5)
    assert restored.detector[1].value == [0.0, 0.0, 1.0]


def test_calibrated_geometry_patch_requires_detector_pixel_spacing() -> None:
    state = CalibrationState(
        detector=(
            CalibrationVariable(
                name="det_u_px",
                value=2.0,
                unit="px",
                status="estimated",
                frame="detector",
            ),
        )
    )

    with pytest.raises(ValueError, match="requires du, dv"):
        build_calibrated_geometry_metadata_patch(
            calibration_state=state,
            detector={"nu": 4, "nv": 4},
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("status", "learned", "Unknown calibration variable status"),
        ("frame", "gantry", "Unknown calibration variable frame"),
    ],
)
def test_calibration_variable_from_dict_rejects_unknown_literals(
    field: str,
    value: str,
    message: str,
) -> None:
    payload = {
        "name": "det_u_px",
        "value": 1.0,
        "unit": "px",
        "status": "estimated",
        "frame": "detector",
    }
    payload[field] = value

    with pytest.raises(ValueError, match=message):
        CalibrationVariable.from_dict(payload)


@pytest.mark.parametrize("segmented", [False, True])
def test_cone_roll_calibration_rolls_the_beam_like_the_parallel_lattice(segmented) -> None:
    from tomojax.geometry import ConeBeam, Detector

    beam = ConeBeam(20.0, 40.0).to_dict()
    meta = (
        {"cone_segments": [{"views": 1, "cone_beam": beam}] * 2}
        if segmented
        else {"cone_beam": beam}
    )
    state = CalibrationState(
        detector=(
            CalibrationVariable(
                name="detector_roll",
                value=5.0,
                unit="deg",
                status="estimated",
                frame="detector",
            ),
        )
    )
    patch = build_calibrated_geometry_metadata_patch(
        calibration_state=state,
        detector={"nu": 4, "nv": 4, "du": 1.0, "dv": 1.0},
        geometry_meta=meta,
    )["geometry_meta"]
    # The parallel-only replay field would leave the cone rays unrolled.
    assert "detector_roll" not in patch
    beams = (
        [required(e)["cone_beam"] for e in sequence(patch["cone_segments"])]
        if segmented
        else [patch["cone_beam"]]
    )
    for rolled in beams:
        _, u_dir, _ = ConeBeam.from_dict(rolled).detector_frame(Detector(4, 4, 1.0, 1.0))
        # The parallel lattice puts u at (cos r, sin r) in lab (x, z).
        np.testing.assert_allclose(
            u_dir[[0, 2]],
            np.cos(np.deg2rad(5.0)) * np.array([1, np.tan(np.deg2rad(5.0))]),
            atol=1e-12,
        )
