"""Shared acquisition-axis validation before metadata conversions lose information."""

from __future__ import annotations

import numpy as np

from ._frame_stack import FrameStack

ROTATION_ANGLE_PATHS = (
    "/entry/sample/rotation_angle",  # NXtomo
    "/entry/sample/transformations/rotation_angle",  # TomoJAX transformation metadata
)


def calibration_issues(
    flats: object | None, darks: object | None, white_level: float | None, *, counts: object = None
) -> list[str]:
    """Required intensity references, shared by inspection and raw-frame loading."""
    issues = []
    if flats is None and white_level is None:
        issues.append("No flat fields: pass flats=... (frames or one level)")
    if darks is None:
        issues.append(
            "No dark fields: pass darks=... (zero only for counts already dark-corrected)"
        )
    if isinstance(counts, FrameStack) and counts.groups is not None:
        required = counts.groups[counts.frames]
        for name, stack in (("flats", flats), ("darks", darks)):
            if isinstance(stack, FrameStack) and stack.groups is not None:
                missing = np.setdiff1d(required, stack.groups[stack.frames])
                if missing.size:
                    numbers = ", ".join(str(group + 1) for group in missing)
                    issues.append(f"No {name} for acquisition {numbers}: pass {name}=...")
    return issues


def angle_scale_degrees(units: str, *, path: str) -> float:
    """The degree scale of supported acquisition-angle units."""
    unit = units.strip().lower()
    if unit in {"rad", "radian", "radians"}:
        return 180.0 / np.pi
    if unit in {"", "deg", "degree", "degrees"}:
        return 1.0
    raise ValueError(f"{path}: unsupported angle units {units!r}; expected degrees or radians")


def checked_image_key(values: np.ndarray, *, frames: int, path: str) -> np.ndarray:
    """Return validated integer labels without truncating or overflowing their values."""
    if values.shape != (frames,):
        raise ValueError(f"{path}: image_key must have shape ({frames},), not {values.shape}")
    if values.dtype.kind not in "iuf":
        raise ValueError(f"{path}: image_key must use real numeric dtype, not {values.dtype}")
    if not np.isin(values, (0, 1, 2, 3)).all():
        raise ValueError(f"{path}: image_key values must be in {{0, 1, 2, 3}}")
    return values.astype(np.int32)


def angles_in_degrees(
    values: np.ndarray,
    units: str,
    *,
    frames: int,
    path: str,
    image_key: np.ndarray | None = None,
) -> np.ndarray:
    """Return angles in degrees; only sample frames need finite physical angles."""
    if values.shape != (frames,):
        raise ValueError(f"{path}: angles must have shape ({frames},), not {values.shape}")
    sample_angles = values if image_key is None else values[image_key == 0]
    if values.dtype.kind not in "iuf" or not np.isfinite(sample_angles).all():
        raise ValueError(f"{path}: sample angles must contain only finite real numbers")
    scale = angle_scale_degrees(units, path=path)
    degrees = values if scale == 1.0 else values.astype(np.float64) * scale
    sample_degrees = degrees if image_key is None else degrees[image_key == 0]
    if not np.isfinite(sample_degrees).all() or np.any(
        np.abs(sample_degrees) > np.finfo(np.float32).max
    ):
        raise ValueError(
            f"{path}: sample angles in degrees must be finite and representable in float32"
        )
    return degrees
