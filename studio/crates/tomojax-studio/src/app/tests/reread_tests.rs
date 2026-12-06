use super::*;

/// A raw acquisition laid out as DIAD's GDA writes one (k11-67208): an NXtomo entry at
/// /entry/tomo_entry, sample frames interleaved with flats and darks by an image key, and
/// pixel sizes in micrometres whose units are fixed-length, null-padded ASCII.
fn diad_scan(path: &Path) {
    use hdf5::types::{FixedAscii, VarLenUnicode};
    let file = hdf5::File::with_options()
        .with_fapl(|p| p.file_locking(false))
        .create(path)
        .unwrap();
    let entry = file.create_group("entry/tomo_entry").unwrap();
    entry
        .new_dataset_builder()
        .with_data(&ndarray::arr0("NXtomo".parse::<VarLenUnicode>().unwrap()))
        .create("definition")
        .unwrap();
    let detector = entry.create_group("instrument/detector").unwrap();
    detector
        .new_dataset::<u16>()
        .shape((6, 3, 5))
        .create("data")
        .unwrap();
    entry.create_group("data").unwrap();
    file.link_hard(
        "entry/tomo_entry/instrument/detector/data",
        "entry/tomo_entry/data/data",
    )
    .unwrap();
    detector
        .new_dataset_builder()
        .with_data(&[2i32, 1, 0, 0, 0, 0])
        .create("image_key")
        .unwrap();
    for name in ["x_pixel_size", "y_pixel_size"] {
        detector
            .new_dataset_builder()
            .with_data(&ndarray::arr0(0.54f64))
            .create(name)
            .unwrap()
            .new_attr::<FixedAscii<2>>()
            .create("units")
            .unwrap()
            .write_scalar(&FixedAscii::<2>::from_ascii(b"um").unwrap())
            .unwrap();
    }
}

fn reopen(root: &Path) -> AppState {
    let mut state = AppState::init();
    state.open_project(root, false).unwrap();
    drive(&mut state, |s| s.metadata_pending == 0);
    state
}

fn pixel_pitch(state: &AppState) -> (String, f64) {
    let scan = &state.project.as_ref().unwrap().document.assets[0];
    let axis = scan.projections().unwrap().axes.last().unwrap();
    let crate::protocol::Coordinates::Uniform { spacing, .. } = axis.coordinates else {
        panic!("detector columns without a uniform pitch")
    };
    (axis.unit.clone(), spacing)
}

/// A scan added by an older Studio keeps that Studio's header read in its project. Reopening
/// reads the file again, so the pixel size the file records shows, and a read that finds what
/// the project holds leaves the person's measurements alone.
#[test]
fn reopening_a_project_reads_its_scans_again() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("k11-67208_binned.nxs");
    diad_scan(&path);
    let root = directory.path().join("project");
    let mut project = Project::open(&root, true).unwrap();
    // What the header reader stored before it read pixel sizes.
    let (kind, mut arrays, mut report) = tomojax_io::metadata::quick_metadata(&path)
        .unwrap()
        .unwrap();
    for axis in &mut arrays.get_mut("counts").unwrap().axes[1..] {
        axis.unit = "pixel".into();
        axis.coordinates = crate::protocol::Coordinates::Uniform {
            origin: 0.,
            spacing: 1.,
        };
    }
    report["detector_metadata"] = json!({"found": false});
    report["loading"] = json!({"geometry": "not_recorded"});
    let mut scan = Asset::input(path.clone(), false);
    scan.kind = kind;
    scan.arrays = arrays;
    scan.inspection = report;
    project.document.assets.push(scan);
    project.changed().unwrap();
    project.flush().unwrap();
    drop(project);

    let state = reopen(&root);
    let (unit, spacing) = pixel_pitch(&state);
    assert_eq!(unit, "mm");
    assert!((spacing - 0.00054).abs() < 1e-12, "{spacing}");
    let id = state.project.as_ref().unwrap().document.assets[0]
        .id
        .clone();
    drop(state);

    let mut project = Project::open(&root, false).unwrap();
    project.document.workspace.measurements = vec![json!({
        "id": "m1", "name": "Wire", "asset": id, "index": 2, "plane": "Projection",
        "tool": "Distance", "points": [[0.1, 0.1], [0.9, 0.9]],
        "value": "0.002 mm", "detail": "",
    })];
    project.changed().unwrap();
    project.flush().unwrap();
    drop(project);
    let state = reopen(&root);
    assert_eq!(state.model.measurements.len(), 1);
}
