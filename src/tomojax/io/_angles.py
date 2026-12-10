"""Read acquisition angles consistently for TIFF import and preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_angles(path: str | Path) -> np.ndarray:
    """Load a nonempty, finite FP32 angle vector in degrees without reordering.

    Accept a one-dimensional ``.npy`` array or text/CSV with one angle per line.
    Blank lines, ``#`` comments, and leading header lines are skipped. Once
    numeric data starts, a malformed row or a row of several values (such as
    an index before the angle) raises ``ValueError`` with its line number. The
    caller must check the number of projection views.

    Parameters
    ----------
    path : str or pathlib.Path
        NPY, text or CSV sidecar with one angle per line.

    Returns
    -------
    numpy.ndarray
        Finite nonempty float32 angles in degrees, in acquisition order.

    Raises
    ------
    ValueError
        If angles are empty, nonfinite, not a vector, or a data row is malformed or
        holds more than one value.
    OSError
        If the file cannot be read.
    """
    sidecar = Path(path)
    if sidecar.suffix.lower() == ".npy":
        values = np.asarray(np.load(sidecar, allow_pickle=False), dtype=np.float32)
    else:
        rows: list[float] = []
        for number, line in enumerate(sidecar.read_text(encoding="utf-8").splitlines(), 1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            fields = text.replace(",", " ").split()
            if not fields:
                raise ValueError(f"missing angle in {sidecar} at line {number}: {text!r}")
            try:
                angle = float(fields[0])
            except ValueError as exc:
                if not rows:
                    continue
                raise ValueError(
                    f"invalid angle in {sidecar} at line {number}: {fields[0]!r}"
                ) from exc
            if len(fields) > 1:
                raise ValueError(
                    f"{sidecar} line {number} holds {len(fields)} values ({text!r}): "
                    "an angle file holds one column, the angle in degrees"
                )
            rows.append(angle)
        values = np.asarray(rows, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError("angle sidecar must be one-dimensional")
    if not values.size or not np.isfinite(values).all():
        raise ValueError("angle sidecar must contain at least one angle and only finite values")
    return values
