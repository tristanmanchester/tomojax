"""Bring a real three-orbit lab CT scan into register with ``tomojax.align``.

The FIPS walnut collection (Der Sarkissian et al., Scientific Data 6, 215,
2019; CC BY 4.0; Zenodo record 2686726) scans each walnut on a FleX-ray
scanner in three circular orbits with the source at three heights. The
scanner's recorded geometry (``scan_geom_original.geom``) places orbits 2 and
3 a fraction of a millimeter off, so a reconstruction from all three blurs
and doubles edges. This loads that uncorrected record, lets ``tj.align``
find each orbit's true height, and reconstructs with the result.

    python examples/align_walnut_orbits.py ~/data/walnuts/Walnut1 -o walnut.nxs

It needs a CUDA GPU (8 GB is enough) and about six minutes.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from _walnut import load_scan
import tomojax as tj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("walnut", type=Path, help="A WalnutN directory of the collection")
    parser.add_argument("-o", "--output", type=Path, help="Save the reconstruction (.nxs)")
    parser.add_argument("--every", type=int, default=4, help="Use every Nth view")
    args = parser.parse_args()
    logging.getLogger("tifffile").setLevel(logging.CRITICAL)  # malformed optional tag, skipped

    # The reference volume is a 50.1 mm cube of 0.1 mm voxels; detector
    # pixels sample the axis twice as finely as the voxels, so bin them 2 x 2.
    scan = load_scan(args.walnut, orbits=(1, 2, 3), every=args.every, binning=2, size=501)
    print(f"{len(scan.angles)} views of {scan.detector.nv} x {scan.detector.nu} pixels")

    # Per-view translations of all three orbits together, fitted jointly with
    # one image on a bounded working grid.
    result = tj.align(scan)

    # For translation fits, object motion is opposite to the source displacement.
    from tomojax.geometry.api import view_frames

    shift = (view_frames(scan.geometry) - view_frames(result.scan.geometry))[:, 2]
    shift = shift.reshape(3, -1).mean(axis=1)
    relative = shift - shift[0]
    print("orbit heights relative to orbit 1 (mm):", [round(float(h), 3) for h in relative])

    # The data fix the orbits' heights relative to one another, but not the
    # walnut's absolute height: moving the whole object, and every view with it,
    # predicts the same projections. tj.align reports the estimate that moves
    # the views least, so the volume can sit a fraction of a millimeter from
    # where the scanner's record would place it.
    reconstruction = tj.reconstruct(
        result.scan, "fista", iterations=20, tv_weight=0.0, nonnegative=True
    )
    if args.output is not None:
        tj.save(args.output, reconstruction)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
