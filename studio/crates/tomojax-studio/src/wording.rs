//! What Studio calls each setting. The worker's schema names and describes fields for
//! the Python API; people in Studio read these labels, help lines and choice names.
//! Every field an operation shows has an entry here (a test checks this), so a new
//! schema field gets plain wording before it reaches the form.

/// The label and help line a setting shows.
pub struct Field {
    pub label: &'static str,
    pub help: &'static str,
}

/// Settings whose meaning depends on the operation: schema definition ("Open",
/// "Reconstruct", "Export", …), field, label, help.
const SPECIFIC: &[(&str, &str, &str, &str)] = &[
    (
        "Rings",
        "views",
        "Angle groups for the fit",
        "The fit averages neighbouring views into about this many groups by angle. Every view is still corrected and kept. Leave blank to fit each view on its own, which is several times slower.",
    ),
    (
        "Open",
        "fit_directory",
        "Saved fits folder",
        "Folder on the computer that reads the scan where later runs can reuse its fitted corrections and alignment.",
    ),
    (
        "Reconstruct",
        "slices",
        "Slices to reconstruct",
        "Choose the middle slices, a range, or every few slices along the height of the volume. Leave blank for the whole volume.",
    ),
    (
        "Save",
        "slices",
        "Detector rows to save",
        "Choose the middle rows, a range, or every few rows of the corrected scan. Leave blank for all rows.",
    ),
    (
        "CorrectionPreview",
        "view",
        "Sample frame",
        "Count sample frames from 0. Leave blank to preview the selected rows across all views. A single frame skips ring removal and view rejection.",
    ),
    (
        "CorrectionPreview",
        "reconstruct_slice",
        "Reconstruct a slice",
        "Compare the middle slice before and after correction.",
    ),
    (
        "CorrectionPreview",
        "paired",
        "Match corrected pixels",
        "Show the input on the same detector grid and retained views as the corrected image.",
    ),
    (
        "Simulate",
        "geometry",
        "Beam",
        "The beam shape of the simulated scan.",
    ),
    (
        "Simulate",
        "grid",
        "Volume grid",
        "Size, spacing and position of the simulated volume.",
    ),
    (
        "Simulate",
        "detector",
        "Detector",
        "Size, pixel size and centre offset of the simulated detector.",
    ),
    (
        "Simulate",
        "seed",
        "Random seed",
        "Change it to get a different random object, motion and noise.",
    ),
    (
        "Open",
        "geometry",
        "Scan geometry",
        "Replaces the whole geometry recorded in the file. The recorded view positions are kept.",
    ),
    (
        "Open",
        "grid",
        "Reconstruction grid",
        "Replaces the volume size and spacing recorded in the file.",
    ),
    (
        "Open",
        "detector",
        "Detector",
        "Replaces the detector size, pixel size and centre recorded in the file.",
    ),
    (
        "Align",
        "grid",
        "Working grid",
        "Volume the fit reconstructs while it works. Leave blank to fit the scan's field of view.",
    ),
    (
        "Align",
        "method",
        "Method",
        "For the centre alone, leave blank to measure it directly when possible. Choose joint alignment to set solver options.",
    ),
    (
        "Align",
        "iterations",
        "Iterations",
        "Rounds of the fit at the working resolution. Leave blank for 8.",
    ),
    (
        "Align",
        "config",
        "All alignment settings",
        "Every setting of the joint fit. Leave blank for the defaults.",
    ),
    (
        "Align",
        "checkpoint",
        "Checkpoint folder",
        "Progress is saved here so the job can resume after a stop. Leave blank to save none.",
    ),
    (
        "Reconstruct",
        "checkpoint",
        "Checkpoint folder",
        "Progress is saved here so the job can resume after a stop. Leave blank to save none.",
    ),
    (
        "Project",
        "grid",
        "Voxel grid",
        "Leave blank to use the scan's grid.",
    ),
    (
        "Backproject",
        "grid",
        "Voxel grid",
        "Leave blank to use the scan's grid.",
    ),
    (
        "Project",
        "devices",
        "GPUs",
        "Which GPUs share the views, for example [0, 1]. Leave blank to use one.",
    ),
    (
        "Backproject",
        "devices",
        "GPUs",
        "Which GPUs share the views, for example [0, 1]. Leave blank to use one.",
    ),
    (
        "Bin",
        "binning",
        "Bin size",
        "Average square blocks of this many detector pixels per side.",
    ),
    (
        "Correct",
        "binning",
        "Binning after correction",
        "Average square blocks of this many detector pixels per side. 1 keeps full resolution.",
    ),
    (
        "CorrectionPreview",
        "binning",
        "Binning after correction",
        "Average square blocks of this many detector pixels per side. 1 keeps full resolution.",
    ),
    (
        "Export",
        "binning",
        "Binning",
        "Average blocks of this many pixels after cropping. 1 keeps full resolution.",
    ),
    (
        "Export",
        "axis",
        "Stack along",
        "Write the planes along this axis. Leave blank to keep the stored order.",
    ),
    (
        "Export",
        "crop",
        "Crop",
        "What to keep of each axis: from the first index up to, not including, the second. Leave both blank to keep an axis whole.",
    ),
    (
        "CorrectionPreview",
        "rows",
        "Rows to preview",
        "First and last detector row, as [start, end]; the end row is not included.",
    ),
    (
        "Crop",
        "rows",
        "Rows to keep",
        "First and last detector row, as [start, end]; the end row is not included.",
    ),
    (
        "Crop",
        "cols",
        "Columns to keep",
        "First and last detector column, as [start, end]; the end column is not included.",
    ),
    (
        "CenterSweep",
        "axis",
        "Slice direction",
        "The plane to reconstruct.",
    ),
    (
        "Slice",
        "axis",
        "Slice direction",
        "The plane to reconstruct.",
    ),
];

/// Settings that read the same in every operation: field, label, help.
const COMMON: &[(&str, &str, &str)] = &[
    (
        "result",
        "Run record",
        "The run identifier and ordered recipe steps to include with the saved data.",
    ),
    // Open & calibrate
    (
        "kind",
        "File contains",
        "What the file holds. Studio fills this in when it reads the file.",
    ),
    (
        "flats",
        "Flat frames",
        "Leave blank to use the flat frames in the file. To replace them, enter another scan's file to take its flat frames, or a single open-beam level.",
    ),
    (
        "darks",
        "Dark frames",
        "Leave blank to use the dark frames in the file. To replace them, enter another scan's file to take its dark frames, or a single dark level.",
    ),
    (
        "angles",
        "Rotation angles",
        "Leave blank to use the angles in the file, or enter one angle per view, in degrees, to replace them.",
    ),
    (
        "pixel_size",
        "Detector pixel size",
        "Enter it when the file doesn't record it, in the scan's unit of length, such as mm: one number, or [horizontal, vertical].",
    ),
    (
        "exposure_times",
        "Exposure times",
        "One exposure per sample frame, in seconds, replacing the file's. Needs flat frames.",
    ),
    (
        "flat_exposure_times",
        "Flat exposure times",
        "One exposure per flat frame, in seconds, replacing the file's. Needs flat frames.",
    ),
    (
        "data_path",
        "Frames location in the HDF5 file",
        "Leave blank and TomoJAX finds the frames.",
    ),
    (
        "image_key_path",
        "Frame types location in the HDF5 file",
        "Where the file records which frames are sample, flat and dark. Leave blank and TomoJAX finds it.",
    ),
    (
        "angles_path",
        "Angles location in the HDF5 file",
        "Leave blank and TomoJAX finds the rotation angles.",
    ),
    (
        "apply_poses",
        "Apply motion corrections",
        "Use the per-view position corrections saved with the scan. Turn off to see the scan as recorded; on a Zeiss scan this also leaves out the scanner's own shift and centre corrections.",
    ),
    // Inspection
    (
        "previews",
        "Show the first frame",
        "Also show the file's first detector frame.",
    ),
    // Simulation
    ("phantom", "Object", "The test object to simulate."),
    (
        "size",
        "Size",
        "Edge length of the volume in voxels. The detector gets the same size.",
    ),
    (
        "n_views",
        "Number of views",
        "Leave blank for twice the volume's longest edge.",
    ),
    (
        "rotation",
        "Rotation range",
        "In degrees. Leave blank for 180° with a parallel beam and 360° otherwise.",
    ),
    (
        "tilt",
        "Axis tilt",
        "In degrees. Leave blank for 30° with laminography and 0° otherwise.",
    ),
    (
        "source_to_axis",
        "Source to axis distance",
        "Cone beam only. Leave blank for three times the object's size.",
    ),
    (
        "source_to_detector",
        "Source to detector distance",
        "Cone beam only. Leave blank for 1.5 times the source to axis distance.",
    ),
    (
        "poisson_scale",
        "Photon noise",
        "Photon counts per unit of signal: higher values give less noise. 0 adds no noise.",
    ),
    (
        "translation_sigma",
        "Random shift per view",
        "Typical random shift of the object in each view, in the scan's unit of length, such as mm. 0 adds no motion.",
    ),
    (
        "artifacts",
        "Detector defects",
        "Dead and hot pixels, zingers, stripes and noise to add to the frames.",
    ),
    // Combined scans
    (
        "name",
        "Name",
        "Name of the combined scan. Leave blank to keep the first scan's name.",
    ),
    // Corrections
    ("corrections", "Corrections", "Applied in order."),
    (
        "epsilon",
        "Lowest flat field value",
        "Flat field and transmission values below this are raised to it, so no value divides by zero.",
    ),
    (
        "flat_weights",
        "Blend flats",
        "How a view taken between two sets of flat frames mixes them.",
    ),
    (
        "views_per_batch",
        "Views per batch",
        "How many views are corrected at once. Leave blank to choose a size that fits in memory.",
    ),
    // Detector and views
    (
        "views",
        "Views to keep",
        "View numbers in increasing order, for example [0, 2, 4].",
    ),
    (
        "poses",
        "Pose table",
        "Six columns per view: three angles in degrees (alpha, beta, phi), then the x, z and y shifts in the scan's unit of length. Leave blank to clear the poses.",
    ),
    // Alignment
    (
        "fit",
        "What to fit",
        "Leave blank to fit what the method fits by default: per-view shifts for joint alignment, the rotation centre for direct or opposite views.",
    ),
    (
        "motion",
        "Motion between views",
        "Independent lets every view move freely. Smooth expects a steady stage: views drift gradually and jump only where the data show a slip.",
    ),
    (
        "image_iterations",
        "Image iterations",
        "Image updates inside each round of the fit. Leave blank for 16.",
    ),
    (
        "tolerance",
        "Stop below",
        "The fit stops when a round moves the views by less than this many pixels at the working resolution. 0 runs every round. Leave blank for 0.01.",
    ),
    (
        "interpolation",
        "Interpolation",
        "How the fit samples the detector. Leave blank to choose automatically.",
    ),
    (
        "resolution",
        "Working resolution",
        "Longest detector side the fit works at, in pixels. Leave blank for 320.",
    ),
    // Reconstruction
    (
        "method",
        "Method",
        "Automatic picks one for the scan. FBP is fastest; the iterative methods cope better with noise and missing views.",
    ),
    (
        "grid",
        "Output grid",
        "Size and spacing of the reconstructed volume. Leave blank to keep the scan's grid.",
    ),
    (
        "region",
        "Region",
        "The part of the volume to work on: the box every view sees, the largest cube inside it, or the largest cylinder about the axis (zero outside). Leave blank to keep the scan's grid.",
    ),
    (
        "config",
        "Method settings",
        "Advanced settings for the chosen method.",
    ),
    (
        "filter",
        "Filter",
        "For FBP and Fourier. Leave blank for Ramp with FBP.",
    ),
    (
        "iterations",
        "Iterations",
        "Leave blank for the method's default.",
    ),
    (
        "tv_weight",
        "Smoothing (TV weight)",
        "For FISTA and SPDHG. Higher values smooth more; 0 turns smoothing off. Leave blank to set it automatically.",
    ),
    (
        "nonnegative",
        "No negative values",
        "Keep every voxel at zero or above, for methods that support it.",
    ),
    (
        "warm_start",
        "Start from FBP",
        "Iterative methods start from an FBP reconstruction instead of from zero.",
    ),
    (
        "seed",
        "Random seed",
        "Sets the random view order for methods that use one.",
    ),
    (
        "devices",
        "GPUs",
        "Which GPUs share the work, for example [0, 1]. Leave blank to use one.",
    ),
    ("index", "Slice", "Slice number in that direction, from 0."),
    (
        "centers",
        "Centre offsets",
        "Offsets from the current rotation centre to try, in detector pixels, for example [-2, -1, 0, 1, 2].",
    ),
    // Projection
    (
        "volume",
        "Volume",
        "The volume to project, from the selected inputs.",
    ),
    (
        "projections",
        "Projections",
        "The projections to backproject, from the selected inputs.",
    ),
    // Export and save
    (
        "dtype",
        "Number format",
        "float32 writes 32-bit decimals; uint16 and uint8 write 16- and 8-bit integers. Leave blank for float32, or uint8 for a mask.",
    ),
    (
        "range",
        "Value range",
        "The values written as 0 and as the largest integer. Leave both blank to use the 0.1% and 99.9% percentiles.",
    ),
    (
        "compress",
        "Compress",
        "Use the format's lossless compression. OME-Zarr volumes and masks are compressed unless you turn this off.",
    ),
    (
        "include_scan",
        "Include the scan",
        "Also save the scan a reconstruction was made from.",
    ),
];

/// The names schema choices show, when a value isn't its own name in sentence case:
/// field, value, name.
const CHOICES: &[(&str, &str, &str)] = &[
    ("kind", "alignment", "Alignment result"),
    ("kind", "feature", "Feature mask"),
    ("kind", "frames", "Raw detector frames"),
    ("kind", "reconstruction", "Reconstructed volume"),
    ("kind", "scan", "Projections"),
    ("kind", "simulation", "Simulation"),
    ("phantom", "shepp", "Shepp–Logan head"),
    ("phantom", "cube", "Cube"),
    ("phantom", "sphere", "Sphere"),
    ("phantom", "blobs", "Blobs"),
    ("phantom", "random_shapes", "Random shapes"),
    ("phantom", "lamino_disk", "Flat disk (laminography)"),
    ("geometry", "parallel", "Parallel beam"),
    ("geometry", "lamino", "Laminography"),
    ("geometry", "cone", "Cone beam"),
    ("flat_weights", "views", "By what the views show"),
    ("flat_weights", "position", "By position in the scan"),
    ("fit", "center", "Rotation centre"),
    ("fit", "tilt", "Axis tilt"),
    ("fit", "roll", "Axis roll"),
    ("fit", "translations", "Per-view shifts"),
    ("fit", "rotations", "Per-view rotations"),
    ("region", "auto", "Automatic"),
    ("region", "bbox", "Box every view sees"),
    ("region", "cube", "Largest cube"),
    ("region", "cyl", "Largest cylinder"),
    ("motion", "independent", "Independent"),
    ("motion", "smooth", "Smooth"),
    ("interpolation", "linear", "Linear"),
    ("interpolation", "cubic", "Cubic"),
    ("method", "auto", "Automatic"),
    ("method", "fbp", "FBP"),
    ("method", "fourier", "Fourier"),
    ("method", "cgls", "CGLS"),
    ("method", "fista", "FISTA"),
    ("method", "spdhg", "SPDHG"),
    ("method", "sirt", "SIRT"),
    ("method", "mlem", "MLEM"),
    ("method", "joint", "Joint alignment"),
    ("method", "direct", "Direct centre fit"),
    ("method", "opposite-views", "Opposite views"),
    ("filter", "ramp", "Ramp"),
    ("filter", "hann", "Hann"),
    ("filter", "shepp-logan", "Shepp–Logan"),
    ("axis", "z", "Axial (z)"),
    ("axis", "y", "Coronal (y)"),
    ("axis", "x", "Sagittal (x)"),
    ("axis", "view", "Views"),
    ("axis", "v", "Detector rows (v)"),
    ("axis", "u", "Detector columns (u)"),
    ("dtype", "float32", "32-bit decimal"),
    ("dtype", "uint16", "16-bit integer"),
    ("dtype", "uint8", "8-bit integer"),
];

/// What each method does, in a line, shown under the chosen one: (field, value, meaning).
const CHOICE_MEANINGS: &[(&str, &str, &str)] = &[
    (
        "method",
        "auto",
        "TomoJAX picks the method that suits the scan's geometry.",
    ),
    (
        "method",
        "fbp",
        "Filtered backprojection: direct and fast, best with many clean views.",
    ),
    (
        "method",
        "fourier",
        "Direct Fourier inversion: the fastest for parallel-beam scans with many views.",
    ),
    (
        "method",
        "cgls",
        "Conjugate gradient least squares: an iterative fit that copes with few or uneven views.",
    ),
    (
        "method",
        "fista",
        "An iterative fit with a smoothing penalty: less noise and fewer streaks, more time.",
    ),
    (
        "method",
        "spdhg",
        "Stochastic primal–dual with a smoothing penalty: works through a block of views at a time.",
    ),
    (
        "method",
        "sirt",
        "Simultaneous iterative reconstruction: a steady iterative fit that converges slowly.",
    ),
    (
        "method",
        "mlem",
        "Maximum-likelihood fit for photon counts: the volume stays non-negative.",
    ),
    (
        "method",
        "joint",
        "Fits the geometry and a working volume together; works on any scan.",
    ),
    (
        "method",
        "direct",
        "Measures the centre from a well-sampled axial parallel half or full turn.",
    ),
    (
        "method",
        "opposite-views",
        "Finds the centre quickly from pairs of views half a turn apart.",
    ),
];

/// What a choice does, in a line, when Studio explains it.
pub fn choice_meaning(field: &str, value: &str) -> Option<&'static str> {
    CHOICE_MEANINGS
        .iter()
        .find(|(f, v, _)| *f == field && *v == value)
        .map(|&(.., meaning)| meaning)
}

/// What a required setting says while it is empty. Each is written whole, so none
/// splices a label into a sentence.
const MISSING: &[(&str, &str)] = &[
    ("kind", "Choose what the file contains."),
    ("method", "Choose a reconstruction method."),
    ("axis", "Choose a slice direction."),
    ("index", "Enter a slice number."),
    (
        "centers",
        "Enter the centre offsets to try, for example [-2, -1, 0, 1, 2].",
    ),
    ("binning", "Enter a bin size."),
    (
        "rows",
        "Enter the first and last detector row, as [start, end].",
    ),
    (
        "cols",
        "Enter the first and last detector column, as [start, end].",
    ),
    (
        "views",
        "Enter the view numbers to keep, for example [0, 2, 4].",
    ),
    ("poses", "Enter a pose table."),
    ("volume", "Select a volume to project."),
    ("projections", "Select projections to backproject."),
];

/// `definition` is the schema definition ("Open", "Reconstruct", "Export", …).
pub fn field(definition: &str, name: &str) -> Option<Field> {
    SPECIFIC
        .iter()
        .find(|(d, n, ..)| *d == definition && *n == name)
        .map(|&(_, _, label, help)| Field { label, help })
        .or_else(|| {
            COMMON
                .iter()
                .find(|(n, ..)| *n == name)
                .map(|&(_, label, help)| Field { label, help })
        })
}

/// The number a blank setting stands for, as its help line says it ("Leave blank for 16."),
/// for settings whose default TomoJAX decides rather than the schema.
pub fn blank_number(definition: &str, name: &str) -> Option<&'static str> {
    let help = field(definition, name)?.help;
    let value = help.split("Leave blank for ").nth(1)?.strip_suffix('.')?;
    value.parse::<f64>().is_ok().then_some(value)
}

/// The name a schema choice shows, when it isn't its own value in sentence case.
pub fn choice(field: &str, value: &str) -> Option<&'static str> {
    CHOICES
        .iter()
        .find(|(f, v, _)| *f == field && *v == value)
        .map(|&(.., name)| name)
}

/// Every named choice of a field, as (value, name).
pub fn choices(field: &str) -> impl Iterator<Item = (&'static str, &'static str)> + '_ {
    CHOICES
        .iter()
        .filter(move |(f, ..)| *f == field)
        .map(|&(_, value, name)| (value, name))
}

/// The message a required setting shows while it is empty.
pub fn missing(name: &str) -> Option<&'static str> {
    MISSING
        .iter()
        .find(|(n, _)| *n == name)
        .map(|&(_, message)| message)
}

/// A count and its noun: "1 scan", "3 scans".
pub fn plural<N: std::fmt::Display + PartialEq + From<u8>>(n: N, word: &str) -> String {
    format!("{n} {word}{}", if n == N::from(1) { "" } else { "s" })
}

/// A setting's label, falling back to its schema name in sentence case.
pub fn label(definition: &str, name: &str) -> String {
    field(definition, name).map_or_else(
        || studio_core::capitalized(&name.replace('_', " ")),
        |field| field.label.to_owned(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_blank_setting_names_the_number_it_stands_for() {
        assert_eq!(blank_number("Align", "iterations"), Some("8"));
        assert_eq!(blank_number("Align", "tolerance"), Some("0.01"));
        assert_eq!(blank_number("Align", "resolution"), Some("320"));
        // Words are not a number: those settings keep "Default" and their help line.
        assert_eq!(blank_number("Reconstruct", "filter"), None);
        assert_eq!(blank_number("Align", "checkpoint"), None);
    }

    #[test]
    fn every_method_choice_says_what_it_does() {
        for (value, _) in choices("method") {
            assert!(choice_meaning("method", value).is_some(), "{value}");
        }
    }

    /// The ring fit's grouping of views is not a choice of which views to keep.
    #[test]
    fn the_ring_fits_view_groups_do_not_read_as_dropping_views() {
        assert_eq!(label("Rings", "views"), "Angle groups for the fit");
        assert_eq!(label("Select", "views"), "Views to keep");
    }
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
            assert!(
                !parameters.is_empty(),
                "{operation} has no schema definition"
            );
            for p in parameters {
                if ["source", "sources", "path", "force", "member", "format"]
                    .contains(&p.name.as_str())
                {
                    continue;
                }
                if field(&definition, &p.name).is_none() {
                    gaps.push(format!("{definition}.{} has no label", p.name));
                }
                if p.required && missing(&p.name).is_none() {
                    gaps.push(format!(
                        "{definition}.{} has no message for when it is empty",
                        p.name
                    ));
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
                        gaps.push(format!(
                            "{definition}.{} choice {value:?} has no name",
                            p.name
                        ));
                    }
                }
            }
        }
        assert!(gaps.is_empty(), "{}", gaps.join("\n"));
    }
}
