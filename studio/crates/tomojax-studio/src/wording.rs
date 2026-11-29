//! What Studio calls each setting. The worker's schema names and describes fields for
//! the Python API; people in Studio read these labels, help lines and choice names.
//! Every field an operation shows has an entry here (a test checks this), so a new
//! schema field gets plain wording before it reaches the form.

/// The label and help line a setting shows.
pub struct Field {
    pub label: &'static str,
    pub help: &'static str,
}

const fn f(label: &'static str, help: &'static str) -> Option<Field> {
    Some(Field { label, help })
}

/// `definition` is the schema definition ("Open", "Reconstruct", "Export", …).
pub fn field(definition: &str, name: &str) -> Option<Field> {
    // Fields whose meaning depends on the operation.
    let specific = match (definition, name) {
        ("Simulate", "geometry") => f("Beam", "The beam shape of the simulated scan."),
        ("Simulate", "grid") => f(
            "Volume grid",
            "Size, spacing and position of the simulated volume.",
        ),
        ("Simulate", "detector") => f(
            "Detector",
            "Size, pixel size and center offset of the simulated detector.",
        ),
        ("Simulate", "seed") => f(
            "Random seed",
            "Change it to get a different random object, motion and noise.",
        ),
        ("Open", "geometry") => f(
            "Scan geometry",
            "Replaces the whole geometry recorded in the file. The recorded view positions are kept.",
        ),
        ("Open", "grid") => f(
            "Reconstruction grid",
            "Replaces the volume size and spacing recorded in the file.",
        ),
        ("Open", "detector") => f(
            "Detector",
            "Replaces the detector size, pixel size and center recorded in the file.",
        ),
        ("Align", "grid") => f(
            "Working grid",
            "Volume the fit reconstructs while it works. Leave blank to fit the scan's field of view.",
        ),
        ("Align", "method") => f(
            "Method",
            "Leave blank to find the center from opposite views when the scan allows it, and to use joint alignment otherwise.",
        ),
        ("Align", "iterations") => f(
            "Iterations",
            "Rounds of the fit at the working resolution. Leave blank for 8.",
        ),
        ("Align", "config") => f(
            "All alignment settings",
            "Every setting of the joint fit. Leave blank for the defaults.",
        ),
        ("Align", "checkpoint") | ("Reconstruct", "checkpoint") => f(
            "Checkpoint folder",
            "Progress is saved here so the job can resume after a stop. Leave blank to save none.",
        ),
        ("ReconstructSlabs", "checkpoint") => f(
            "Checkpoint folder",
            "Finished slabs are recorded here so the job can resume after a stop. Leave blank to record none.",
        ),
        ("ReconstructSlabs", "method") => f(
            "Method",
            "Slab reconstruction works with FBP, Fourier, SIRT and MLEM.",
        ),
        ("ReconstructSlabs", "corrections") => f(
            "Corrections",
            "Row corrections applied before reconstruction, in order.",
        ),
        ("ReconstructSlabs", "warm_start") => f(
            "Start from FBP",
            "SIRT and MLEM start from an FBP reconstruction. Leave blank for the method's default.",
        ),
        ("ReconstructSlabs", "grid") => f(
            "Output grid",
            "Size and spacing of the reconstructed volume. Leave blank to use the scan's grid.",
        ),
        ("Project", "grid") | ("Backproject", "grid") => f(
            "Voxel grid",
            "Leave blank to use the scan's grid.",
        ),
        ("Project", "devices") | ("Backproject", "devices") => f(
            "GPUs",
            "Which GPUs share the views, for example [0, 1]. Leave blank to use one.",
        ),
        ("Bin", "binning") => f(
            "Bin size",
            "Average square blocks of this many detector pixels per side.",
        ),
        ("Correct", "binning") | ("CorrectionPreview", "binning") => f(
            "Binning after correction",
            "Average square blocks of this many detector pixels per side. 1 keeps full resolution.",
        ),
        ("Export", "binning") => f(
            "Binning",
            "Average blocks of this many pixels after cropping. 1 keeps full resolution.",
        ),
        ("Export", "axis") => f(
            "Stack along",
            "Write the planes along this axis. Leave blank to keep the stored order.",
        ),
        ("Export", "crop") => f(
            "Crop",
            "A [start, end] pair for each axis, in the stored order; the end is not included. Use null for an axis you keep whole.",
        ),
        ("CorrectionPreview", "rows") => f(
            "Rows to preview",
            "First and last detector row, as [start, end]; the end row is not included.",
        ),
        ("Crop", "rows") => f(
            "Rows to keep",
            "First and last detector row, as [start, end]; the end row is not included.",
        ),
        ("Crop", "cols") => f(
            "Columns to keep",
            "First and last detector column, as [start, end]; the end column is not included.",
        ),
        ("CenterSweep", "axis") | ("Slice", "axis") => f(
            "Slice direction",
            "The plane to reconstruct.",
        ),
        _ => None,
    };
    specific.or_else(|| common(name))
}

fn common(name: &str) -> Option<Field> {
    match name {
        // Open & calibrate
        "kind" => f(
            "File contains",
            "What the file holds. Studio fills this in when it reads the file.",
        ),
        "flats" => f(
            "Flat frames",
            "Leave blank to use the flat frames in the file. To replace them, enter another scan's file to take its flat frames, or a single open-beam level.",
        ),
        "darks" => f(
            "Dark frames",
            "Leave blank to use the dark frames in the file. To replace them, enter another scan's file to take its dark frames, or a single dark level.",
        ),
        "angles" => f(
            "Rotation angles",
            "Leave blank to use the angles in the file, or enter one angle per view, in degrees, to replace them.",
        ),
        "pixel_size" => f(
            "Detector pixel size",
            "Enter it when the file doesn't record it, in the scan's length unit: one number, or [horizontal, vertical].",
        ),
        "exposure_times" => f(
            "Exposure times",
            "One exposure per sample frame, in seconds, replacing the file's. Needs flat frames.",
        ),
        "flat_exposure_times" => f(
            "Flat exposure times",
            "One exposure per flat frame, in seconds, replacing the file's. Needs flat frames.",
        ),
        "data_path" => f(
            "Frames location in the HDF5 file",
            "Leave blank and TomoJAX finds the frames.",
        ),
        "image_key_path" => f(
            "Frame types location in the HDF5 file",
            "Where the file records which frames are sample, flat and dark. Leave blank and TomoJAX finds it.",
        ),
        "angles_path" => f(
            "Angles location in the HDF5 file",
            "Leave blank and TomoJAX finds the rotation angles.",
        ),
        "apply_poses" => f(
            "Apply motion corrections",
            "Use the per-view position corrections saved with the scan. Turn off to see the scan as recorded; on a Zeiss scan this also leaves out the scanner's own shift and center corrections.",
        ),
        // Inspection
        "previews" => f("Show the first frame", "Also show the file's first detector frame."),
        // Simulation
        "phantom" => f("Object", "The test object to simulate."),
        "size" => f(
            "Size",
            "Edge length of the volume in voxels. The detector gets the same size.",
        ),
        "n_views" => f(
            "Number of views",
            "Leave blank for twice the volume's longest edge.",
        ),
        "rotation" => f(
            "Rotation range",
            "In degrees. Leave blank for 180° with a parallel beam and 360° otherwise.",
        ),
        "tilt" => f(
            "Axis tilt",
            "In degrees. Leave blank for 30° with laminography and 0° otherwise.",
        ),
        "source_to_axis" => f(
            "Source to axis distance",
            "Cone beam only. Leave blank for three times the object's size.",
        ),
        "source_to_detector" => f(
            "Source to detector distance",
            "Cone beam only. Leave blank for 1.5 times the source to axis distance.",
        ),
        "poisson_scale" => f(
            "Photon noise",
            "Photon counts per unit of signal: higher values give less noise. 0 adds no noise.",
        ),
        "translation_sigma" => f(
            "Random shift per view",
            "Typical random shift of the object in each view, in the scan's length unit. 0 adds no motion.",
        ),
        "artifacts" => f(
            "Detector defects",
            "Dead and hot pixels, zingers, stripes and noise to add to the frames.",
        ),
        // Combined scans
        "name" => f(
            "Name",
            "Name of the combined scan. Leave blank to keep the first scan's name.",
        ),
        // Corrections
        "corrections" => f("Corrections", "Applied in order."),
        "epsilon" => f(
            "Lowest flat field value",
            "Flat field and transmission values below this are raised to it, so no value divides by zero.",
        ),
        "flat_weights" => f(
            "Blend flats",
            "How a view taken between two sets of flat frames mixes them.",
        ),
        "views_per_batch" => f(
            "Views per batch",
            "How many views are corrected at once. Leave blank to choose a size that fits in memory.",
        ),
        // Detector and views
        "views" => f(
            "Views to keep",
            "View numbers in increasing order, for example [0, 2, 4].",
        ),
        "poses" => f(
            "Pose table",
            "Six columns per view: three angles in degrees (alpha, beta, phi), then the x, z and y shifts in the scan's length unit. Leave blank to clear the poses.",
        ),
        // Alignment
        "fit" => f(
            "What to fit",
            "Leave blank to fit what the method fits by default: per-view shifts for joint alignment, the rotation center for opposite views.",
        ),
        "motion" => f(
            "Motion between views",
            "Independent lets every view move freely. Smooth expects a steady stage: views drift gradually and jump only where the data show a slip.",
        ),
        "image_iterations" => f(
            "Image iterations",
            "Image updates inside each round of the fit. Leave blank for 16.",
        ),
        "tolerance" => f(
            "Stop below",
            "The fit stops when a round moves the views by less than this, in working pixels. 0 runs every round. Leave blank for 0.01.",
        ),
        "interpolation" => f(
            "Interpolation",
            "How the fit samples the detector. Leave blank to choose automatically.",
        ),
        "resolution" => f(
            "Working resolution",
            "Longest detector side the fit works at, in pixels. Leave blank for 320.",
        ),
        // Reconstruction
        "method" => f(
            "Method",
            "Automatic picks one for the scan. FBP is fastest; the iterative methods cope better with noise and missing views.",
        ),
        "grid" => f(
            "Output grid",
            "Size and spacing of the reconstructed volume. Leave blank to keep the scan's grid.",
        ),
        "region" => f(
            "Region",
            "The part of the volume to work on: the box every view sees, the largest cube inside it, or the largest cylinder about the axis (zero outside). Leave blank to keep the scan's grid.",
        ),
        "config" => f(
            "Method settings",
            "Advanced settings for the chosen method.",
        ),
        "filter" => f(
            "Filter",
            "For FBP and Fourier. Leave blank for Ramp with FBP.",
        ),
        "iterations" => f(
            "Iterations",
            "Leave blank for the method's default.",
        ),
        "tv_weight" => f(
            "Smoothing (TV weight)",
            "For FISTA and SPDHG. Higher values smooth more; 0 turns smoothing off. Leave blank to set it automatically.",
        ),
        "nonnegative" => f(
            "No negative values",
            "Keep every voxel at zero or above, for methods that support it.",
        ),
        "warm_start" => f(
            "Start from FBP",
            "Iterative methods start from an FBP reconstruction instead of from zero.",
        ),
        "seed" => f(
            "Random seed",
            "Sets the random view order for methods that use one.",
        ),
        "devices" => f(
            "GPUs",
            "Which GPUs share the work, for example [0, 1]. Leave blank to use one.",
        ),
        "index" => f("Slice", "Slice number in that direction, from 0."),
        "centers" => f(
            "Center offsets",
            "Offsets from the current rotation center to try, in detector pixels, for example [-2, -1, 0, 1, 2].",
        ),
        // Projection
        "volume" => f("Volume", "The volume to project, from the selected inputs."),
        "projections" => f(
            "Projections",
            "The projections to backproject, from the selected inputs.",
        ),
        // Export and save
        "dtype" => f(
            "Number format",
            "float32 writes 32-bit decimals; uint16 and uint8 write 16- and 8-bit integers. Leave blank for float32, or uint8 for a mask.",
        ),
        "range" => f(
            "Value range",
            "The values written as 0 and as the largest integer, as [low, high]. Leave blank to use the 0.1% and 99.9% percentiles.",
        ),
        "compress" => f(
            "Compress",
            "Use the format's lossless compression. OME-Zarr volumes and masks are compressed unless you turn this off.",
        ),
        "include_scan" => f(
            "Include the scan",
            "Also save the scan a reconstruction was made from.",
        ),
        _ => None,
    }
}

/// The name a schema choice shows, when it isn't its own value in sentence case.
pub fn choice(field: &str, value: &str) -> Option<&'static str> {
    Some(match (field, value) {
        ("kind", "alignment") => "Alignment result",
        ("kind", "feature") => "Feature mask",
        ("kind", "frames") => "Raw detector frames",
        ("kind", "reconstruction") => "Reconstructed volume",
        ("kind", "scan") => "Projections",
        ("kind", "simulation") => "Simulation",
        ("phantom", "shepp") => "Shepp–Logan head",
        ("phantom", "cube") => "Cube",
        ("phantom", "sphere") => "Sphere",
        ("phantom", "blobs") => "Blobs",
        ("phantom", "random_shapes") => "Random shapes",
        ("phantom", "lamino_disk") => "Flat disk (laminography)",
        ("geometry", "parallel") => "Parallel beam",
        ("geometry", "lamino") => "Laminography",
        ("geometry", "cone") => "Cone beam",
        ("flat_weights", "views") => "By what the views show",
        ("flat_weights", "position") => "By position in the scan",
        ("fit", "center") => "Rotation center",
        ("fit", "tilt") => "Axis tilt",
        ("fit", "roll") => "Axis roll",
        ("fit", "translations") => "Per-view shifts",
        ("fit", "rotations") => "Per-view rotations",
        ("region", "auto") => "Automatic",
        ("region", "bbox") => "Box every view sees",
        ("region", "cube") => "Largest cube",
        ("region", "cyl") => "Largest cylinder",
        ("motion", "independent") => "Independent",
        ("motion", "smooth") => "Smooth",
        ("interpolation", "linear") => "Linear",
        ("interpolation", "cubic") => "Cubic",
        ("method", "auto") => "Automatic",
        ("method", "fbp") => "FBP (filtered backprojection)",
        ("method", "fourier") => "Fourier",
        ("method", "cgls") => "CGLS",
        ("method", "fista") => "FISTA (smoothed)",
        ("method", "spdhg") => "SPDHG",
        ("method", "sirt") => "SIRT",
        ("method", "mlem") => "MLEM",
        ("method", "joint") => "Joint alignment",
        ("method", "opposite-views") => "Opposite views",
        ("filter", "ramp") => "Ramp",
        ("filter", "hann") => "Hann",
        ("filter", "shepp-logan") => "Shepp–Logan",
        ("axis", "z") => "Axial (z)",
        ("axis", "y") => "Coronal (y)",
        ("axis", "x") => "Sagittal (x)",
        ("dtype", "float32") => "32-bit decimal",
        ("dtype", "uint16") => "16-bit integer",
        ("dtype", "uint8") => "8-bit integer",
        _ => return None,
    })
}

/// The message a required setting shows while it is empty.
pub fn missing(definition: &str, name: &str) -> String {
    match name {
        "kind" => "Choose what the file contains.".into(),
        "rows" | "cols" | "views" | "centers" | "binning" | "index" => {
            format!("Enter the {}.", label(definition, name).to_lowercase())
        }
        "volume" => "Select a volume to project.".into(),
        "projections" => "Select projections to backproject.".into(),
        _ => format!("Choose the {}.", label(definition, name).to_lowercase()),
    }
}

/// A setting's label, falling back to its schema name in sentence case.
pub fn label(definition: &str, name: &str) -> String {
    field(definition, name).map_or_else(
        || {
            let text = name.replace('_', " ");
            let mut chars = text.chars();
            chars
                .next()
                .map(|c| c.to_uppercase().to_string() + chars.as_str())
                .unwrap_or_default()
        },
        |field| field.label.to_owned(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::SchemaCatalog;
    use serde_json::Value;

    /// Every setting Studio shows reads in Studio's words, not the API's: a new schema
    /// field or choice fails here until it has a label, a help line and choice names.
    #[test]
    fn every_shown_setting_has_plain_wording() {
        let catalog = SchemaCatalog::new(
            serde_json::from_str(include_str!("../../../../src/tomojax/cli/parameters.json"))
                .unwrap(),
        )
        .unwrap();
        let operations = studio_core::operations::GROUPS
            .iter()
            .flat_map(|group| group.operations.iter().map(|op| op.id))
            .chain(["export", "save"]);
        let mut gaps = Vec::new();
        for operation in operations {
            let definition = crate::forms::definition(operation);
            let parameters = catalog.parameters(&definition);
            assert!(!parameters.is_empty(), "{operation} has no schema definition");
            for p in parameters {
                if ["source", "sources", "path", "force", "member", "format"]
                    .contains(&p.name.as_str())
                {
                    continue;
                }
                if field(&definition, &p.name).is_none() {
                    gaps.push(format!("{definition}.{} has no label", p.name));
                }
                let enumerated = p.schema.get("enum").or_else(|| {
                    p.schema["anyOf"]
                        .as_array()
                        .and_then(|a| a.iter().find_map(|v| v.get("enum")))
                });
                for value in p
                    .choices
                    .iter()
                    .chain(enumerated.and_then(Value::as_array).into_iter().flatten())
                    .filter_map(Value::as_str)
                {
                    if choice(&p.name, value).is_none() {
                        gaps.push(format!("{definition}.{} choice {value:?} has no name", p.name));
                    }
                }
            }
        }
        assert!(gaps.is_empty(), "{}", gaps.join("\n"));
    }

    #[test]
    fn an_empty_required_setting_says_what_to_do() {
        assert_eq!(missing("Open", "kind"), "Choose what the file contains.");
        assert_eq!(missing("Crop", "rows"), "Enter the rows to keep.");
        assert_eq!(missing("Slice", "axis"), "Choose the slice direction.");
    }
}
