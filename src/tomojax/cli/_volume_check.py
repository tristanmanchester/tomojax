"""Compare a volume to its measured projections in acquisition order."""

import math

import msgspec
import numpy as np

import tomojax as tj
from tomojax._loading.registration import unit_of
from tomojax._scan.model import source_of
from tomojax._typed_arrays import numpy_float64_array, object_mapping, sum_float64
from tomojax._workflow.evaluation import held_out_scan, project_views
from tomojax.cli import execution as ex, operations as op
from tomojax.cli._handles import stage_array
from tomojax.cli.products import OmittedScore, VolumeCheck
from tomojax.core.registration import scan_axes
from tomojax.errors import InvalidParameter
from tomojax.wire.arrays import Array, Axis, Coordinates, Uniform


def volume_check(
    volume: tj.Reconstruction, scan: tj.Scan | None, context: ex.ExecutionContext
) -> VolumeCheck:
    """Score native detector pixels and store sampled detector images in seekable files."""
    if scan is None:
        raise InvalidParameter("source", "This volume has no saved measurements to check.")
    recorded = object_mapping(volume.info.get("source")).get("views_sha256")
    if volume.scan is None and recorded and source_of(scan).get("views_sha256") != recorded:
        raise InvalidParameter(
            "acquisition",
            "The linked scan differs from the measurements recorded for this volume.",
        )
    count, rows, cols = scan.projections.shape
    if (
        (rows, cols)
        != (
            volume.geometry.detector.nv,
            volume.geometry.detector.nu,
        )
        or count != len(volume.geometry.angles)
        or (not recorded and not np.array_equal(scan.angles, volume.geometry.angles))
    ):
        raise InvalidParameter(
            "acquisition", "These measurements do not match the saved detector and view angles."
        )
    edge = min(384, max(1, math.isqrt((128 << 20) // (count * 4))))
    stride = math.ceil(max(rows, cols) / edge)
    shape = (count, math.ceil(rows / stride), math.ceil(cols / stride))
    stages = [context.staging.array() for _ in range(3)]
    images = [
        np.lib.format.open_memmap(stage.path, mode="w+", dtype=np.float32, shape=shape)
        for stage in stages
    ]
    batch = max(1, (16 << 20) // (rows * cols * 4))
    rms: list[float] = []
    for start in range(0, count, batch):
        context.control.boundary()
        views = slice(start, min(start + batch, count))
        measured = np.asarray(scan.projections[views])
        predicted = project_views(volume.geometry, volume, start, views.stop).reshape(
            measured.shape
        )
        difference = measured - predicted
        for i in range(len(difference)):
            residual = numpy_float64_array(difference[i : i + 1])
            rms.append(math.sqrt(sum_float64(residual * residual) / residual.size))
        for image, data in zip(images, (measured, predicted, difference), strict=True):
            image[views] = data[:, ::stride, ::stride]
    view = Axis(
        "view", "acquisition", "degree", Coordinates(stage_array(context, volume.geometry.angles))
    )
    axes: list[Axis] = []
    for native_axis in scan_axes(volume.geometry.detector, view, unit_of(scan)):
        axis = native_axis
        coordinates = axis.coordinates
        if isinstance(coordinates, Uniform):
            axis = msgspec.structs.replace(
                axis, coordinates=Uniform(coordinates.origin, coordinates.spacing * stride)
            )
        axes.append(axis)
    measured_image, prediction, residual = (
        Array(stage.reference, shape, image.dtype.str, tuple(axes), "1", domain)
        for stage, image, domain in zip(
            stages, images, ("line_integrals", "line_integrals", "difference"), strict=True
        )
    )
    return VolumeCheck(
        measured_image, prediction, residual, tuple(map(float, volume.geometry.angles)), tuple(rms)
    )


def score_omitted(
    operation: op.ScoreOmitted, scan: tj.Scan, context: ex.ExecutionContext, *, local: bool
) -> OmittedScore:
    """Transfer a frozen fit to unseen views and project the saved volume onto them."""
    from tomojax.core.validation import view_indices

    volume = tj.load_reconstruction(operation.volume.path)
    kept = view_indices(operation.kept, len(scan.angles))
    fitted = volume.scan
    if fitted is None:
        from tomojax._scan.model import scan_from_record
        from tomojax.io.api import replace_dataset

        if volume.source_record is None:
            raise InvalidParameter("volume", "The volume has no training geometry.")
        training = scan.selected(kept)
        fitted = scan_from_record(
            replace_dataset(volume.source_record, projections=training.projections),
            apply_poses=True,
        )
        recorded = object_mapping(volume.info.get("source")).get("views_sha256")
        if recorded and source_of(training).get("views_sha256") != recorded:
            raise InvalidParameter(
                "source", "The training measurements differ from the saved volume."
            )

    selection = next(
        (
            step.settings.get("views")
            for step in reversed(fitted.corrections)
            if step.name == "selected"
        ),
        None,
    )
    if selection != list(operation.kept):
        raise InvalidParameter("kept", "This selection differs from the one saved with the volume.")
    omitted = np.setdiff1d(np.arange(len(scan.angles)), kept)
    if not len(omitted):
        raise InvalidParameter("kept", "This volume used every view.")
    held = scan.selected(omitted)
    if operation.alignment is not None:
        info = object_mapping(
            fitted.source.geometry_metadata.get("alignment_info") if fitted.source else None
        )
        if not info and not local:
            # Centre-only fits store the calibrated detector on the reconstruction.
            fit = operation.alignment.fit
            if fit not in ("center", ("center",)):
                raise InvalidParameter(
                    "alignment", "The saved scan has no calibration record for this fit."
                )
            shift = (fitted.detector.center[0] - scan.detector.center[0]) / scan.detector.du
            info = {"calibration": {"center": {"change": shift}}}
        held = held_out_scan(scan, fitted, kept, omitted, info, local=local)
    count, rows, cols = held.projections.shape
    batch = max(1, (16 << 20) // (rows * cols * 4))
    error = energy = 0.0
    for start in range(0, count, batch):
        context.control.boundary()
        stop = min(start + batch, count)
        measured = numpy_float64_array(held.projections[start:stop])
        predicted = project_views(held.geometry, volume, start, stop)
        difference = measured - predicted.reshape(measured.shape)
        error += sum_float64(difference * difference)
        energy += sum_float64(measured * measured)
    return OmittedScore(
        count,
        math.sqrt(error / (count * rows * cols)),
        math.sqrt(error / energy) if energy else None,
    )
