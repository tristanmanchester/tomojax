"""Select and bin original FleX-ray orbits for the CPU import and alignment examples."""

from __future__ import annotations

from typing import TYPE_CHECKING

import tomojax as tj

if TYPE_CHECKING:
    from pathlib import Path


def load_scan(
    walnut: Path, *, orbits: tuple[int, ...], every: int, binning: int, size: int
) -> tj.Scan:
    """Build a scan on the authors' 50.1 mm cubic field of view."""
    pitch = 50.1 / size
    grid = tj.Grid(size, size, size, pitch, pitch, pitch)
    scans = []
    for orbit in orbits:
        path = walnut / "Projections" / f"tubeV{orbit}" / "scan_geom_original.geom"
        scan = tj.load(path, grid=grid).selected(slice(None, None, every)).binned(binning)
        scans.append(scan)
    return scans[0] if len(scans) == 1 else tj.Scan.combine(scans, name=walnut.name)
