"""Owner facade for private persistence, preprocessing, phantom, and simulation helpers."""

from __future__ import annotations

from tomojax._data._format2 import (
    nxdata,
    open_record,
    read_format_2,
    registered_members,
    saved_volume_grid,
)
from tomojax._data._frame_stack import FramePixels, FrameStack
from tomojax._data._io_acquisition import (
    ROTATION_ANGLE_PATHS,
    angle_scale_degrees,
    calibration_issues,
)
from tomojax._data._io_frames import (
    NXTOMO_FRAME_PATHS,
    Hdf5Frames,
    LocatedFrames,
    PinnedFrames,
    hdf5_text,
    locate_frames,
    projection_layout,
)
from tomojax._data._io_helpers import child_dataset, native_file
from tomojax._data._io_nxtomo import (
    load_nxtomo,
    native_payload,
    read_nxtomo,
    read_projections,
    save_mask,
    save_nxtomo,
    saved_without_frames,
    slab_volume,
    validate_nxtomo,
    volume_entry,
)
from tomojax._data._io_types import LoadedNXTomo, NXTomoMetadata, copied_object
from tomojax._data._record import array_record, feature_record, metadata_record, provenance
from tomojax._data.geometry_meta import (
    LoadedGeometryMeta,
    build_geometry_from_meta,
    loaded_geometry,
    views_of,
)

__all__ = [
    "NXTOMO_FRAME_PATHS",
    "ROTATION_ANGLE_PATHS",
    "FramePixels",
    "FrameStack",
    "Hdf5Frames",
    "LoadedGeometryMeta",
    "LoadedNXTomo",
    "LocatedFrames",
    "NXTomoMetadata",
    "PinnedFrames",
    "angle_scale_degrees",
    "array_record",
    "build_geometry_from_meta",
    "calibration_issues",
    "child_dataset",
    "copied_object",
    "feature_record",
    "hdf5_text",
    "load_nxtomo",
    "loaded_geometry",
    "locate_frames",
    "metadata_record",
    "native_file",
    "native_payload",
    "nxdata",
    "open_record",
    "projection_layout",
    "provenance",
    "read_format_2",
    "read_nxtomo",
    "read_projections",
    "registered_members",
    "save_mask",
    "save_nxtomo",
    "saved_volume_grid",
    "saved_without_frames",
    "slab_volume",
    "validate_nxtomo",
    "views_of",
    "volume_entry",
]
