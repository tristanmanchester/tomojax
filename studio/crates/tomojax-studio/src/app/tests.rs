use super::*;

/// Freeze an observed application state with the same renderer as the window.
/// Only tests opt in to evidence capture; ordinary --snap still opens a saved
/// project without starting a numerical worker.
pub(crate) fn capture_native(state: AppState, path: &Path) {
    capture_native_viewport(state, path, "1440x900", "1");
}

pub(crate) fn capture_native_viewport(mut state: AppState, path: &Path, size: &str, scale: &str) {
    // Match the ordinary actions a reviewer would take before inspecting the
    // result. Numerical values and observed worker state remain untouched.
    state.ui.activity.close();
    render_native_viewport(state, path, size, scale);
}

pub(crate) fn render_native_viewport(state: AppState, path: &Path, size: &str, scale: &str) {
    // The app draws on its main thread (8 MiB). A test thread has 2 MiB, which a debug
    // build's shader validation, compiled here when the background warm-up has not
    // finished, can exhaust below a deep scene exercise.
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(8 << 20)
            .spawn_scoped(scope, || draw_native_viewport(state, path, size, scale))
            .unwrap()
            .join()
            .unwrap()
    });
}

fn draw_native_viewport(mut state: AppState, path: &Path, size: &str, scale: &str) {
    if let Some(control) = state
        .model
        .validation
        .issues
        .first()
        .and_then(|issue| issue.control.as_ref())
    {
        state.ui.advanced_open = true;
        if control == "corrections-json" {
            crate::ui::corrections::reveal_json(&mut state.ui);
        }
    }
    let mut spec = crate::app_spec();
    spec.setup = None;
    spec.poll = Some(|state, _, tx| {
        if let Some(prompt) = &state.files.prompt {
            files::login::focus_question(prompt, tx);
        }
        if let Some(control) = state
            .model
            .validation
            .issues
            .first()
            .and_then(|issue| issue.control.as_ref())
        {
            tx.focus(control.clone(), true);
            tx.scroll_into_view(format!("validation-field-{control}"));
        }
        false
    });
    spec.on_key = None;
    let app = rune::App::new(spec).init(move || state).compositor(
        crate::volume::ScientificCompositor::new(AppState::render_panes),
    );
    let tree = path.with_extension("tree.json");
    let args = rune::tooling::Args::parse_from(vec![
        "--snap".into(),
        path.display().to_string(),
        "--tree".into(),
        tree.display().to_string(),
        "--size".into(),
        size.into(),
        "--scale".into(),
        scale.into(),
        "--theme".into(),
        "light".into(),
        "--at".into(),
        "1".into(),
    ]);
    rune::tooling::headless(app, args);
    assert!(path.is_file(), "native evidence was not rendered");
}
use crate::project::JobStatus;

fn registered_projection_fixture() -> (tempfile::TempDir, AppState) {
    use std::io::Write;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("projections.npy");
    let mut file = std::fs::File::create(&path).unwrap();
    let mut header = "{'descr': '<f4', 'fortran_order': False, 'shape': (4, 5, 8), }".to_owned();
    while !(10 + header.len() + 1).is_multiple_of(64) {
        header.push(' ');
    }
    header.push('\n');
    file.write_all(b"\x93NUMPY\x01\x00").unwrap();
    file.write_all(&(header.len() as u16).to_le_bytes())
        .unwrap();
    file.write_all(header.as_bytes()).unwrap();
    for _ in 0..4 {
        for row in 0..5 {
            for column in 0..8 {
                let value: f32 = if row == 2 { column as f32 + 1. } else { 0. };
                file.write_all(&value.to_le_bytes()).unwrap();
            }
        }
    }
    drop(file);
    let descriptor = serde_json::from_value(json!({
        "shape":[4,5,8], "dtype":"<f4", "unit":"1", "domain":"line_integral",
        "storage":{"type":"npy","path":path},
        "axes":[
            {"name":"view","frame":"acquisition","unit":"degree","coordinates":{"type":"uniform","origin":0.,"spacing":45.}},
            {"name":"v","frame":"detector","unit":"mm","coordinates":{"type":"uniform","origin":-2.,"spacing":1.}},
            {"name":"u","frame":"detector","unit":"mm","coordinates":{"type":"uniform","origin":-3.5,"spacing":1.}}
        ],"fixed":[],"columns":[]
    })).unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(directory.path(), true).unwrap());
    let mut asset = Asset::input(path, false);
    asset.arrays.insert("projections".into(), descriptor);
    state.model.active_asset = Some(asset.id.clone());
    state.project.as_mut().unwrap().document.assets.push(asset);
    state.ui.main_view = PlaneKind::Projection;
    state.refresh_images();
    drive(&mut state, |state| {
        state.imaging.plane(4).is_some_and(|p| p.lossless)
            && state.imaging.plane(5).is_some_and(|p| p.lossless)
    });
    (directory, state)
}

#[test]
fn mixed_detector_counts_start_on_a_sample_and_restore_a_chosen_flat() {
    let (_directory, mut state) = registered_projection_fixture();
    let asset = &mut state.project.as_mut().unwrap().document.assets[0];
    let mut counts = asset.arrays.remove("projections").unwrap();
    counts.axes[0].name = "frame".into();
    counts.domain = "counts".into();
    asset.arrays.insert("counts".into(), counts);
    asset.inspection = json!({"flats_darks":{"first_sample":2}});
    state.center_sinogram = true;
    state.refresh_images();
    drive(&mut state, |state| {
        state
            .imaging
            .plane(4)
            .is_some_and(|plane| plane.lossless && plane.index == 2)
    });
    assert_eq!(state.ui.display.projection_index, 2);
    state.ui.display.projection_index = 1;
    let saved = state.capture_workspace();
    state.restore_workspace(&saved);
    state.refresh_images();
    drive(&mut state, |state| {
        state
            .imaging
            .plane(4)
            .is_some_and(|plane| plane.lossless && plane.index == 1)
    });
}

#[test]
fn default_sinogram_uses_the_central_row_and_preserves_an_explicit_row() {
    let (_directory, mut state) = registered_projection_fixture();
    assert_eq!(state.ui.display.sinogram_row, 2);
    assert_eq!(state.imaging.plane(5).unwrap().index, 2);
    assert!(state.imaging.plane(5).unwrap().statistics.max > 0.);
    state.ui.display.sinogram_row = 0;
    state.refresh_images();
    drive(&mut state, |state| {
        state
            .imaging
            .plane(5)
            .is_some_and(|plane| plane.index == 0 && plane.lossless)
    });
    assert_eq!(state.imaging.plane(5).unwrap().statistics.max, 0.);
    let context = state.capture_workspace();
    state.restore_workspace(&context);
    state.refresh_images();
    assert_eq!(state.ui.display.sinogram_row, 0);
}

#[test]
fn a_stopped_executor_leaves_the_stored_planes_on_screen_and_readable() {
    let (_directory, mut state) = registered_projection_fixture();
    let shown = state.imaging.plane(4).unwrap().index;
    state.worker_response(
        Response::Executor(crate::protocol::ExecutorState::Gone(json!(
            "executor output ended"
        ))),
        false,
    );
    assert!(matches!(
        state.executor_run(),
        session::ExecutorRun::Stopped(_) | session::ExecutorRun::Failed(_)
    ));
    let plane = state
        .imaging
        .plane(4)
        .expect("the projection stays on screen");
    assert_eq!(plane.index, shown);
    assert!(state.model.planes[&PlaneKind::Projection].count > 0);
    // The worker reads stored planes without the executor, so navigation continues.
    state.ui.display.projection_index = shown + 1;
    state.refresh_images();
    drive(&mut state, |state| {
        state
            .imaging
            .plane(4)
            .is_some_and(|plane| plane.index == shown + 1 && plane.lossless)
    });
}

#[test]
fn a_session_that_stops_before_it_is_ready_says_why_and_waits_to_be_asked() {
    use crate::protocol::ExecutorState;
    let mut state = AppState::init();
    let event =
        |state: &mut AppState, executor| state.worker_response(Response::Executor(executor), false);
    // A session that ran before, as the local one does on the start page, does not count.
    let ready = || {
        serde_json::from_value(json!({"type":"ready","protocol":1,"progress":2,"versions":{"tomojax":"t","jax":"j"},"capabilities":[],"devices":[]})).unwrap()
    };
    event(&mut state, ExecutorState::Ready(ready()));
    // As at Diamond, where the program's own line comes before srun's report of its end.
    let missing = "/usr/bin/env: '/gone/bin/python': No such file or directory";
    event(&mut state, ExecutorState::Starting(serde_json::Value::Null));
    for line in [
        "srun: job 808 has been allocated resources",
        missing,
        "srun: error: node: task 0: Exited with exit code 127",
    ] {
        event(&mut state, ExecutorState::Starting(json!(line)));
    }
    event(
        &mut state,
        ExecutorState::Gone(json!("executor output ended")),
    );
    assert_eq!(state.session_failed(), Some(missing));
    // Starting it again clears the cause while the new attempt runs.
    event(&mut state, ExecutorState::Starting(serde_json::Value::Null));
    assert!(state.session_failed().is_none());
    // A session that was ready and then ended is started again by the worker.
    event(&mut state, ExecutorState::Ready(ready()));
    event(
        &mut state,
        ExecutorState::Gone(json!("executor output ended")),
    );
    assert!(state.session_failed().is_none());
    assert_eq!(
        state.executor_run(),
        &session::ExecutorRun::Stopped("executor output ended".into())
    );
    // Canceling a start is the person's choice: it offers Start session, and is no failure.
    event(&mut state, ExecutorState::Starting(serde_json::Value::Null));
    event(
        &mut state,
        ExecutorState::Gone(json!("Session startup canceled")),
    );
    assert_eq!(state.executor_run(), &session::ExecutorRun::Canceled);
    assert!(state.session_failed().is_none());
    // A cancel after a failure keeps the failure's reason.
    event(&mut state, ExecutorState::Starting(json!(missing)));
    event(
        &mut state,
        ExecutorState::Gone(json!("executor output ended")),
    );
    event(
        &mut state,
        ExecutorState::Gone(json!("Session startup canceled")),
    );
    assert_eq!(state.session_failed(), Some(missing));
    // A worker with no session running is idle, whatever came before.
    event(&mut state, ExecutorState::Idle(serde_json::Value::Null));
    assert_eq!(state.executor_run(), &session::ExecutorRun::Idle);
}

#[test]
fn window_fields_show_the_rendered_range_without_overwriting_unfinished_edits() {
    let (_directory, mut state) = registered_projection_fixture();
    let current = state.imaging.plane(4).unwrap().statistics.window;
    assert_eq!(
        state.window.field(0).text,
        crate::ui::compact_number(f64::from(current[0]))
    );
    assert_eq!(
        state.window.field(1).text,
        crate::ui::compact_number(f64::from(current[1]))
    );
    state.window.field_mut(0).replace_text("-");
    state.window.field_mut(1).replace_text("2.5");
    state.refresh_plane_model();
    assert_eq!(state.window.field(0).text, "-");
    assert_eq!(state.window.field(1).text, "2.5");
    assert!(state.window.applied().is_none());
}

/// A z-ramp float32 volume of `depth` × 4 × 4 samples, registered as a result.
fn ramp_volume(directory: &Path, name: &str, depth: usize) -> Asset {
    use std::io::Write;
    let path = directory.join(format!("{name}.npy"));
    let mut file = std::fs::File::create(&path).unwrap();
    let mut header =
        format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({depth}, 4, 4), }}");
    while !(10 + header.len() + 1).is_multiple_of(64) {
        header.push(' ');
    }
    header.push('\n');
    file.write_all(b"\x93NUMPY\x01\x00").unwrap();
    file.write_all(&(header.len() as u16).to_le_bytes())
        .unwrap();
    file.write_all(header.as_bytes()).unwrap();
    for z in 0..depth {
        for _ in 0..16 {
            file.write_all(&(z as f32).to_le_bytes()).unwrap();
        }
    }
    drop(file);
    let axis = |name: &str| json!({"name":name,"frame":"sample","unit":"mm","coordinates":{"type":"uniform","origin":0.,"spacing":1.}});
    let descriptor = serde_json::from_value(json!({
        "shape":[depth,4,4], "dtype":"<f4", "unit":"1", "domain":"attenuation",
        "storage":{"type":"npy","path":path},
        "axes":[axis("z"), axis("y"), axis("x")],"fixed":[],"columns":[]
    }))
    .unwrap();
    let mut asset = Asset::input(path, false);
    asset.arrays.insert("volume".into(), descriptor);
    asset
}

#[test]
fn a_chosen_volume_opens_on_its_middle_slices() {
    let directory = tempfile::tempdir().unwrap();
    let volume = ramp_volume(directory.path(), "result", 6);
    let id = volume.id.clone();
    let mut state = AppState::init();
    state.project = Some(Project::open(directory.path(), true).unwrap());
    state.project.as_mut().unwrap().document.assets = vec![volume];
    state.activate(id);
    assert_eq!(state.ui.display.indices, [3, 2, 2]);
}

#[test]
fn a_trial_beside_a_whole_volume_shows_the_same_place_in_the_scan() {
    let directory = tempfile::tempdir().unwrap();
    let whole = ramp_volume(directory.path(), "whole", 6);
    let mut trial = ramp_volume(directory.path(), "trial", 3);
    // The trial holds slices 2 to 4 of the scan.
    trial.arrays.get_mut("volume").unwrap().axes[0].coordinates =
        crate::protocol::Coordinates::Uniform {
            origin: 2.,
            spacing: 1.,
        };
    let mut state = AppState::init();
    state.project = Some(Project::open(directory.path(), true).unwrap());
    state.model.compared = vec![whole.id.clone(), trial.id.clone()];
    state.project.as_mut().unwrap().document.assets = vec![whole, trial];
    state.ui.workspace = Workspace::Compare;
    // The slider steps through the first volume's slices, known before any image loads.
    assert_eq!(state.compared_count(0), Some(6));
    assert_eq!(state.compared_slices(0, 3), [Some(3), Some(1)]);
    assert_eq!(state.compared_slices(0, 0), [Some(0), None]);
    state.ui.display.indices[0] = 3;
    state.refresh_images();
    let [whole, trial] = [0, 1].map(AppState::compare_slot);
    drive(&mut state, |state| {
        state.imaging.plane(whole).is_some_and(|p| p.lossless)
            && state.imaging.plane(trial).is_some_and(|p| p.lossless)
    });
    assert_eq!(state.imaging.plane(whole).unwrap().index, 3);
    assert_eq!(state.imaging.plane(trial).unwrap().index, 1);
    // Away from the trial's slices its pane has nothing to show.
    state.ui.display.indices[0] = 0;
    state.refresh_images();
    assert!(state.compared_slice_missing(1));
    assert!(state.imaging.plane(trial).is_none());
}

#[test]
fn multi_input_jobs_take_inputs_in_project_order_not_id_order() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(directory.path(), true).unwrap());
    let mut first = ramp_volume(directory.path(), "imported", 2);
    first.id = "scan-z".into();
    let mut second = ramp_volume(directory.path(), "simulated", 2);
    second.id = "result-a".into();
    state.project.as_mut().unwrap().document.assets = vec![first, second];
    state.model.selected_assets = ["result-a".to_owned(), "scan-z".to_owned()].into();
    assert_eq!(state.selected_inputs(), ["scan-z", "result-a"]);
}

#[test]
fn region_statistics_use_only_samples_whose_centers_are_inside_the_box() {
    let directory = tempfile::tempdir().unwrap();
    let volume = ramp_volume(directory.path(), "volume", 3);
    let mut state = AppState::init();
    state.project = Some(Project::open(directory.path(), true).unwrap());
    state.model.active_asset = Some(volume.id.clone());
    state.project.as_mut().unwrap().document.assets = vec![volume];
    state.ui.main_view = PlaneKind::Axial;
    state.refresh_images();
    drive(&mut state, |state| {
        state.imaging.plane(1).is_some_and(|p| p.lossless)
    });
    state.ui.inspect_tool = InspectTool::Region;
    // Samples 0.2–1.8 on a 4 × 4 slice hold one sample center, (1, 1).
    let uv = |pixel: f32| (pixel + 0.5) / 4.;
    state
        .measure(PlaneKind::Axial, [uv(0.2); 2], [uv(1.8); 2], true)
        .unwrap();
    let region = state.model.measurements.last().unwrap();
    assert!(region.detail.starts_with("1 pixel ·"), "{}", region.detail);
    assert!(
        state
            .measure(PlaneKind::Axial, [uv(0.2); 2], [uv(0.8); 2], true)
            .is_err()
    );
    // A box in the outer half of the first sample holds no sample center.
    assert!(
        state
            .measure(PlaneKind::Axial, [uv(-0.45); 2], [uv(-0.1); 2], true)
            .is_err()
    );
}

#[test]
fn switching_projects_saves_the_latest_workspace_or_stays() {
    let directory = tempfile::tempdir().unwrap();
    let first = directory.path().join("first");
    let second = directory.path().join("second");
    let mut state = AppState::init();
    state.open_project(&first, true).unwrap();
    state.ui.display.indices = [7, 8, 9];
    state.open_project(&second, true).unwrap();
    let saved = Project::open(&first, false).unwrap();
    assert_eq!(saved.document.workspace.indices, [7, 8, 9]);
    drop(saved);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let read_only = std::fs::Permissions::from_mode(0o555);
        std::fs::set_permissions(&second, read_only).unwrap();
        let error = state.open_project(&first, false).unwrap_err();
        std::fs::set_permissions(&second, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(error.contains("stays open"), "{error}");
        assert_eq!(
            state.project.as_ref().unwrap().root,
            std::fs::canonicalize(&second).unwrap()
        );
    }
}

#[test]
fn header_metadata_keeps_worker_registered_arrays() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(&directory.path().join("project"), true).unwrap());
    // A corrections result, registered by the worker.
    let mut result = ramp_volume(directory.path(), "corrected", 2);
    result.parent = Some("source-scan".into());
    let mut authoritative = result.arrays["volume"].clone();
    authoritative.domain = "line_integrals".into();
    result
        .arrays
        .insert("projections".into(), authoritative.clone());
    let id = result.id.clone();
    state.project.as_mut().unwrap().document.assets.push(result);
    let mut header = authoritative.clone();
    header.domain = "stored_measurements".into();
    let mut arrays = std::collections::BTreeMap::new();
    arrays.insert("projections".to_owned(), header);
    state.local_event(LocalEvent::Metadata {
        inspect: true,
        intent: 0,
        asset: id.clone(),
        result: Ok(Some(("scan".into(), arrays, json!({})))),
    });
    let asset = state.project.as_ref().unwrap().document.asset(&id).unwrap();
    assert_eq!(asset.arrays["projections"].domain, "line_integrals");

    // A worker result keeps the kind the worker gave it.
    let project = state.project.as_mut().unwrap();
    let asset = project.document.asset_mut(&id).unwrap();
    asset.kind = "scan".into();
    state.local_event(LocalEvent::Metadata {
        inspect: true,
        intent: 0,
        asset: id.clone(),
        result: Ok(Some((
            "reconstruction".into(),
            Default::default(),
            json!({}),
        ))),
    });
    let asset = state.project.as_ref().unwrap().document.asset(&id).unwrap();
    assert_eq!(asset.kind, "scan");
    // The worker registered the result; TomoJAX does not read it again.
    assert!(state.imports.is_empty());
}

#[test]
fn a_new_scan_is_read_by_tomojax_after_its_header() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(&directory.path().join("project"), true).unwrap());
    let scan = Asset::input(directory.path().join("k11-67208.nxs"), false);
    let id = scan.id.clone();
    state.project.as_mut().unwrap().document.assets.push(scan);
    let read = |inspect| LocalEvent::Metadata {
        inspect,
        intent: 0,
        asset: id.clone(),
        result: Ok(Some(("scan".into(), Default::default(), json!({})))),
    };
    // Reopening a project shows what its scans held; nothing is read again.
    state.local_event(read(false));
    assert!(state.imports.is_empty());
    // A scan just added is shown from its header, then read by TomoJAX, which knows
    // angles and geometry the header does not.
    state.local_event(read(true));
    assert_eq!(state.imports.iter().collect::<Vec<_>>(), [&(id.clone(), 0)]);
}

#[test]
fn exporting_a_standalone_reconstruction_leaves_out_the_scan_it_lacks() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(&directory.path().join("project"), true).unwrap());
    let mut volume = ramp_volume(directory.path(), "recon", 2);
    volume.kind = "reconstruction".into();
    volume.inspection = json!({"projection": {"found": false}});
    let id = volume.id.clone();
    let project = state.project.as_mut().unwrap();
    project.document.assets.push(volume);
    let input = project.capture(&id).unwrap();
    state
        .queue_export(input, directory.path().join("export.nxs"), "nxs")
        .unwrap();
    let job = state
        .project
        .as_ref()
        .unwrap()
        .document
        .jobs
        .last()
        .unwrap();
    assert_eq!(job.parameters["include_scan"], false);
}

#[test]
fn export_chooses_its_folder_in_studios_own_browser() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(&directory.path().join("project"), true).unwrap());
    let mut volume = ramp_volume(directory.path(), "recon", 2);
    volume.kind = "reconstruction".into();
    let id = volume.id.clone();
    state.project.as_mut().unwrap().document.assets.push(volume);
    state.model.active_asset = Some(id.clone());
    let mut tx = rune::Tx::default();
    state.dispatch(UiAction::Export("nxs".into()), &mut tx);
    assert_eq!(state.model.error, None);
    match &state.files.panel {
        files::Panel::Browser(files::Purpose::Export { name, asset, .. }) => {
            assert_eq!((name.as_str(), asset), ("recon.nxs", &id));
        }
        _ => panic!("Export opened no browser"),
    }
}

#[test]
fn corrections_edited_as_json_survive_reopening() {
    let mut state = AppState::init();
    state.set_operation("correct", None);
    let edit = |state: &mut AppState, text: &str| {
        state
            .ui
            .parameter_edits
            .get_mut("corrections")
            .unwrap()
            .replace_text(text);
    };
    edit(&mut state, r#"[{"type":"Zingers","threshold":0.1}]"#);
    crate::ui::corrections::reset(&mut state.ui, &state.catalog);
    state.ui.corrections.json_mode = true;
    edit(&mut state, r#"[{"type":"Zingers","threshold":0.3}]"#);
    let context = state.capture_workspace();
    state.restore_workspace(&context);
    assert!(state.ui.corrections.json_mode);
    let parameters = crate::ui::corrections::parameters_detailed(&state.ui).unwrap();
    assert_eq!(parameters[0]["threshold"], 0.3);
}

#[test]
fn a_back_projection_belongs_to_the_projections_it_used() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(&directory.path().join("project"), true).unwrap());
    let mut scan = ramp_volume(directory.path(), "scan", 2);
    let mut projected = ramp_volume(directory.path(), "projections", 2);
    scan.kind = "scan".into();
    projected.kind = "projections".into();
    projected
        .arrays
        .insert("projections".into(), scan.arrays["volume"].clone());
    let project = state.project.as_mut().unwrap();
    project.document.assets = vec![scan.clone(), projected.clone()];
    let mut job = project::Job::new(
        "backproject",
        json!({}),
        vec![
            project.capture(&scan.id).unwrap(),
            project.capture(&projected.id).unwrap(),
        ],
    );
    job.script = Some(project::script::Script::build(&job, String::new()).unwrap());
    let id = job.id.clone();
    project.document.jobs.push(job);
    let row=serde_json::from_value(json!({"directory":project.job_directory(&id),"state":"completed","launcher":"process","detail":"","cancel_requested":false,"receipt":{
        "type":"arrays","product":"volume","arrays":{"volume":scan.arrays["volume"]},"manifest":{"operation":"backproject","parameters":{},"inputs":[]}}})).unwrap();
    let asset = project
        .apply_job(&id, 0, &row, None)
        .unwrap()
        .asset
        .unwrap();
    assert_eq!(
        project.document.asset(&asset).unwrap().parent.as_ref(),
        Some(&projected.id)
    );
}

#[test]
fn export_offers_what_each_kind_of_result_can_be_written_as() {
    let mut state = AppState::init();
    state.model.active_asset = Some("a".into());
    for (kind, selected, expected) in [
        (Export::Dataset, "ImageJ TIFF", "ImageJ TIFF"),
        (Export::Dataset, "OME-Zarr 0.5", "nxs"),
        (Export::Volume, "OME-Zarr 0.5", "OME-Zarr 0.5"),
        (Export::Volume, "array", "nxs"),
        (Export::Array, "ImageJ TIFF", "array"),
        (Export::Unavailable, "nxs", ""),
    ] {
        state.model.assets = vec![AssetView {
            id: "a".into(),
            export: kind,
            ..Default::default()
        }];
        state.ui.export_format = selected.into();
        assert_eq!(state.active_export_format(), expected);
    }
}

#[test]
fn importing_a_scan_clears_the_previous_scans_pixels() {
    let directory = tempfile::tempdir().unwrap();
    let volume = ramp_volume(directory.path(), "volume", 3);
    let mut state = AppState::init();
    state.project = Some(Project::open(&directory.path().join("project"), true).unwrap());
    state.model.active_asset = Some(volume.id.clone());
    state.project.as_mut().unwrap().document.assets = vec![volume];
    state.ui.main_view = PlaneKind::Axial;
    state.refresh_images();
    drive(&mut state, |state| {
        state.imaging.plane(1).is_some_and(|p| p.lossless)
    });
    let tiffs = directory.path().join("tiffs");
    std::fs::create_dir(&tiffs).unwrap();
    std::fs::write(tiffs.join("view_0001.tif"), b"not yet inspected").unwrap();
    state.import_paths(vec![tiffs]);
    assert!(state.imaging.plane(1).is_none());
}

#[test]
fn a_copied_import_opens_with_its_own_kind_and_a_fresh_window() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(&directory.path().join("project"), true).unwrap());
    // The previous asset: a reconstruction viewed through a narrow window.
    let mut previous = ramp_volume(directory.path(), "previous", 2);
    previous.kind = "reconstruction".into();
    let previous_id = previous.id.clone();
    state
        .project
        .as_mut()
        .unwrap()
        .document
        .assets
        .push(previous);
    state.model.active_asset = Some(previous_id);
    state.set_operation("open", None);
    assert_eq!(state.ui.parameter_choices["kind"], "reconstruction");
    state.window.restore(Some([0., 0.01]));
    let copy = directory.path().join("copied.nxs");
    std::fs::write(&copy, b"copied scan").unwrap();
    let mut scan = Asset::input(copy.clone(), true);
    scan.kind = "scan".into();
    let id = scan.id.clone();
    let selection = state.selected_inputs();
    state.local_event(LocalEvent::Copied {
        asset: Box::new(scan),
        result: Ok(copy),
        selection,
    });
    assert_eq!(state.model.active_asset.as_deref(), Some(id.as_str()));
    assert_eq!(state.window.applied(), None);
    assert_eq!(state.ui.parameter_choices["kind"], "scan");

    // A copy that finishes after the user moved on is added, not opened.
    let started = state.selected_inputs();
    let other = directory.path().join("other.nxs");
    std::fs::write(&other, b"another scan").unwrap();
    state.model.selected_assets.clear();
    state.model.active_asset = None;
    state.local_event(LocalEvent::Copied {
        asset: Box::new(Asset::input(other.clone(), true)),
        result: Ok(other),
        selection: started,
    });
    assert_eq!(state.model.active_asset, None);
    assert_eq!(state.project.as_ref().unwrap().document.assets.len(), 3);
}

#[test]
fn a_read_updates_the_calibration_kind_and_opens_a_volume_on_its_slices() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(&directory.path().join("project"), true).unwrap());
    let volume = ramp_volume(directory.path(), "volume", 4);
    let arrays = volume.arrays.clone();
    let mut imported = Asset::at(volume.path.clone(), false, false);
    imported.kind = "scan".into();
    let id = imported.id.clone();
    state
        .project
        .as_mut()
        .unwrap()
        .document
        .assets
        .push(imported);
    state.model.selected_assets = [id.clone()].into();
    state.activate(id.clone());
    state.set_operation("open", None);
    assert_eq!(state.ui.parameter_choices["kind"], "scan");
    // The read finds a reconstruction holding only a volume.
    state.record_read(&id, Ok(("reconstruction".into(), arrays)), json!({}));
    assert_eq!(state.ui.parameter_choices["kind"], "reconstruction");
    assert_ne!(state.ui.main_view, PlaneKind::Projection);
    assert_eq!(state.ui.display.indices[0], 2);
}

#[test]
fn compare_reopens_on_its_plane_and_mode() {
    let mut state = AppState::init();
    state.ui.compare_plane = PlaneKind::Coronal;
    state.ui.compare_mode = CompareMode::Difference;
    let context = state.capture_workspace();
    state.ui.compare_plane = PlaneKind::Axial;
    state.ui.compare_mode = CompareMode::SideBySide;
    state.restore_workspace(&context);
    assert_eq!(state.ui.compare_plane, PlaneKind::Coronal);
    assert_eq!(state.ui.compare_mode, CompareMode::Difference);
}

#[test]
fn a_reconnected_result_keeps_its_registration_on_the_new_file() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().join("project");
    let mut result = ramp_volume(directory.path(), "result", 2);
    result.parent = Some("source".into());
    // A companion coordinate file beside the result.
    let axis = directory.path().join("result-axis0.npy");
    result.arrays.get_mut("volume").unwrap().axes[0].coordinates =
        crate::protocol::Coordinates::Coordinates {
            values: crate::protocol::Storage::Npy {
                path: axis.to_string_lossy().into(),
                artifact: None,
            },
        };
    let elsewhere = directory.path().join("elsewhere");
    let moved = elsewhere.join("result.npy");
    result.relink(moved.clone(), &root);
    let npy = |path: std::path::PathBuf| crate::protocol::Storage::Npy {
        path: path.to_string_lossy().into(),
        artifact: None,
    };
    let volume = &result.arrays["volume"];
    assert_eq!(volume.storage, npy(moved.clone()));
    // Reconnected inside the project, its paths stay relative so the project can move.
    let mut inside = result.clone();
    inside.relink(root.join("derived/result.npy"), &root);
    assert_eq!(
        inside.arrays["volume"].storage,
        npy("derived/result.npy".into())
    );
    // Whether a source is a folder is recorded at import, whatever its name.
    let folder = directory.path().join("sample.raw");
    std::fs::create_dir(&folder).unwrap();
    assert!(Asset::input(folder, false).folder);
    assert!(matches!(
        &volume.axes[0].coordinates,
        crate::protocol::Coordinates::Coordinates { values } if *values == npy(elsewhere.join("result-axis0.npy"))
    ));
    // An import's registration is read again from the new file.
    let mut import = ramp_volume(directory.path(), "import", 2);
    import.relink(moved, &root);
    assert!(import.arrays.is_empty());
}

#[test]
fn activating_the_active_asset_keeps_its_calibration_draft() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(&directory.path().join("project"), true).unwrap());
    let scan = ramp_volume(directory.path(), "scan", 2);
    let id = scan.id.clone();
    state.project.as_mut().unwrap().document.assets.push(scan);
    state.activate(id.clone());
    state.set_operation("open", None);
    state
        .ui
        .parameter_edits
        .get_mut("pixel_size")
        .unwrap()
        .replace_text("0.65");
    state.activate(id);
    assert_eq!(state.ui.parameter_edits["pixel_size"].text, "0.65");
}

#[test]
fn slice_shortcuts_step_the_plane_on_screen() {
    let mut state = AppState::init();
    state.ui.main_view = PlaneKind::Axial;
    assert_eq!(state.shown_view(), PlaneKind::Axial);
    state.ui.workspace = Workspace::Compare;
    state.ui.compare_plane = PlaneKind::Coronal;
    assert_eq!(state.shown_view(), PlaneKind::Coronal);
}

#[test]
fn the_zoom_readout_is_the_zoom_the_3d_camera_shows() {
    let mut state = AppState::init();
    state.ui.main_view = PlaneKind::Volume;
    state.ui.display.zoom = 10.;
    assert_eq!(state.shown_zoom(), crate::volume::ZOOM[1]);
    state.ui.main_view = PlaneKind::Axial;
    assert_eq!(state.shown_zoom(), 10.);
}

#[test]
fn view_undo_stays_with_its_project() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state
        .open_project(&directory.path().join("first"), true)
        .unwrap();
    let context = state.capture_workspace();
    state.view_history.push(context);
    state
        .open_project(&directory.path().join("second"), true)
        .unwrap();
    assert!(state.view_history.is_empty());
}

#[test]
fn projection_roles_name_the_geometry_scan_and_the_array_input() {
    use project::script::ProjectionRoles;
    let directory = tempfile::tempdir().unwrap();
    let saved = ramp_volume(directory.path(), "forward", 2).arrays["volume"].clone();
    let input = |kind: &str, keys: &[&str]| {
        let mut asset = Asset::input("input.nxs".into(), false);
        asset.kind = kind.into();
        for key in keys {
            asset.arrays.insert((*key).into(), saved.clone());
        }
        project::CapturedInput::from_asset(&asset, directory.path())
    };
    let selected = input("projections", &["projections"]);
    let first = input("scan", &["projections"]);
    let second = first.clone();
    let reconstruction = input("reconstruction", &["volume", "projections"]);
    let simulation = input("simulation", &["projections", "phantom"]);
    let roles = |op: &str, products: &[&project::CapturedInput]| {
        let inputs: Vec<_> = products.iter().map(|i| (*i).clone()).collect();
        let r = ProjectionRoles::choose(op, &inputs, &json!({})).unwrap();
        (r.geometry, r.array)
    };
    // Back projection: a selected projection result wherever it sits, else the
    // projections of the scan that supplies the geometry.
    assert_eq!(roles("backproject", &[&selected, &first]), (1, Some(0)));
    assert_eq!(roles("backproject", &[&first, &selected]), (0, Some(1)));
    assert_eq!(roles("backproject", &[&first, &second]), (0, Some(0)));
    // Forward projection: a reconstruction into another selected scan, in either
    // order; into its own scan when it is alone; a reconstruction before a
    // simulation's ground-truth phantom.
    assert_eq!(roles("project", &[&reconstruction, &second]), (1, Some(0)));
    assert_eq!(roles("project", &[&second, &reconstruction]), (0, Some(1)));
    assert_eq!(roles("project", &[&reconstruction]), (0, Some(0)));
    assert_eq!(
        roles("project", &[&simulation, &reconstruction]),
        (0, Some(1))
    );
    // An array given by reference is used as given and belongs to no input.
    let referenced = ProjectionRoles::choose(
        "backproject",
        std::slice::from_ref(&first),
        &json!({"projections": {"type": "npy", "path": "/residuals.npy"}}),
    )
    .unwrap();
    assert_eq!(
        (referenced.geometry, referenced.array, referenced.parent()),
        (0, None, None)
    );

    // Forward projection keeps the volume's own registered grid.
    let mut volume = saved.clone();
    for (axis, origin) in volume.axes.iter_mut().zip([-1.5, 2., 0.25]) {
        axis.coordinates = crate::protocol::Coordinates::Uniform {
            origin,
            spacing: 0.5,
        };
    }
    let mut v = input("volume", &[]);
    v.arrays.insert("volume".into(), volume);
    let mut operation = json!({});
    ProjectionRoles::choose("project", &[first, v], &json!({"grid":null}))
        .unwrap()
        .apply(&mut operation, |_| unreachable!());
    assert_eq!(
        operation["volume"],
        serde_json::to_value(&saved.storage).unwrap()
    );
    assert_eq!(
        operation["grid"],
        json!({"nx":4,"ny":4,"nz":2,"vx":0.5,"vy":0.5,"vz":0.5,"vol_origin":[0.25,2.,-1.5]})
    );
}

fn drive(state: &mut AppState, condition: impl Fn(&AppState) -> bool) {
    let limit = Instant::now() + Duration::from_secs(45);
    while !condition(state) {
        assert!(
            Instant::now() < limit,
            "workflow timed out: {:?}; jobs={:?}",
            state.model.error,
            state.model.jobs
        );
        state.poll();
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
#[ignore = "requires the installed TomoJAX environment; exercised by the real workflow gate"]
fn real_application_submits_captured_jobs_persists_results_and_reopens_context() {
    let python = std::env::var_os("TOMOJAX_TEST_PYTHON")
        .expect("set TOMOJAX_TEST_PYTHON to the installed Python");
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(directory.path(), true).unwrap());
    state.startup_input = None;
    state.demo = crate::app::Demo::Off;
    state.engine = crate::app::session::Session::local(
        Engine::spawn_through(PathBuf::from(python), &[], std::sync::Arc::new(|| {})).unwrap(),
    );
    drive(&mut state, |s| s.model.backend.ready);
    state.set_operation("simulate", Some(&json!({"size":16,"n_views":24,"seed":3})));
    state.queue_operation("simulate").unwrap();
    drive(&mut state, |s| {
        s.project
            .as_ref()
            .unwrap()
            .document
            .jobs
            .iter()
            .all(|j| !j.status.active())
            && s.metadata_pending == 0
    });
    let project = state.project.as_ref().unwrap();
    assert_eq!(
        project.document.jobs[0].status,
        JobStatus::Completed,
        "{:?}",
        project.document.jobs[0].error
    );
    assert_eq!(project.document.assets.len(), 1);
    assert_eq!(project.document.assets[0].name, "Shepp phantom");
    assert!(project.document.assets[0].volume().is_some());
    assert!(project.document.assets[0].projections().is_some());
    assert!(
        project
            .resolve(&project.document.assets[0].path)
            .lexical()
            .is_file()
    );

    state.set_operation("reconstruct", Some(&json!({"method":"fourier"})));
    state.queue_operation("reconstruct").unwrap();
    // A later edit must have no effect on the queued command or resulting solver.
    state.set_operation(
        "reconstruct",
        Some(&json!({"method":"cgls","iterations":7})),
    );
    assert_eq!(
        state.project.as_ref().unwrap().document.jobs[1].parameters["method"],
        "fourier"
    );
    drive(&mut state, |s| {
        s.project
            .as_ref()
            .unwrap()
            .document
            .jobs
            .iter()
            .all(|j| !j.status.active())
            && s.metadata_pending == 0
    });
    let project = state.project.as_ref().unwrap();
    assert_eq!(
        project.document.jobs[1].status,
        JobStatus::Completed,
        "{:?}",
        project.document.jobs[1].error
    );
    assert_eq!(
        project.document.assets[1].method.as_deref(),
        Some("fourier")
    );
    assert_eq!(project.document.assets[1].name, "Shepp phantom · Fourier");
    assert_eq!(state.ui.main_view, PlaneKind::Axial);
    let volume = project.document.assets[1].volume().unwrap();
    assert_eq!(volume.shape, [16, 16, 16]);
    assert!(
        matches!(&volume.storage,crate::protocol::Storage::Hdf5{path,..} if !Path::new(path).is_absolute())
    );
    let volume_id = project.document.assets[1].id.clone();
    state.model.active_asset = Some(volume_id.clone());
    state.model.selected_assets = [volume_id].into_iter().collect();
    state.set_operation(
        "reconstruct",
        Some(&json!({"method":"cgls","iterations":7})),
    );
    state.ui.display.indices = [3, 4, 5];
    state.window.field_mut(0).replace_text("0.05");
    state.window.field_mut(1).replace_text("1.2");
    state
        .ui
        .parameter_edits
        .get_mut("iterations")
        .unwrap()
        .replace_text("unfinished draft");
    state.shutdown();
    drop(state);
    let reopened = Project::open(directory.path(), false).unwrap();
    assert_eq!(reopened.document.workspace.indices, [3, 4, 5]);
    assert_eq!(
        reopened.document.workspace.draft_edits["iterations"],
        "unfinished draft"
    );
    assert_eq!(reopened.document.assets.len(), 2);
    assert!(
        reopened
            .document
            .jobs
            .iter()
            .all(|j| j.status == JobStatus::Completed)
    );
}

#[test]
fn copying_a_parameter_file_brings_its_frames_and_a_container_comes_alone() {
    let directory = tempfile::tempdir().unwrap();
    let nikon = directory.path().join("nikon-scan");
    let hdf5 = directory.path().join("beamline");
    for folder in [&nikon, &hdf5] {
        std::fs::create_dir(folder).unwrap();
    }
    std::fs::write(nikon.join("scan.xtekct"), b"[XTekCT]").unwrap();
    std::fs::write(nikon.join("scan_0001.tif"), b"pixels").unwrap();
    std::fs::write(hdf5.join("scan.nxs"), b"container").unwrap();
    std::fs::write(hdf5.join("unrelated.nxs"), b"other scan").unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(&directory.path().join("project"), true).unwrap());
    state.ui.import_copy = true;
    state.import_paths(vec![nikon.join("scan.xtekct"), hdf5.join("scan.nxs")]);
    drive(&mut state, |state| {
        state.copying == 0 && state.project.as_ref().unwrap().document.assets.len() == 2
    });
    let project = state.project.as_ref().unwrap();
    let copied: Vec<_> = project
        .document
        .assets
        .iter()
        .map(|asset| project.resolve(&asset.path).lexical().to_owned())
        .collect();
    let xtekct = copied.iter().find(|p| p.ends_with("scan.xtekct")).unwrap();
    assert!(xtekct.starts_with(&project.root));
    assert_eq!(
        std::fs::read(xtekct.with_file_name("scan_0001.tif")).unwrap(),
        b"pixels"
    );
    let nxs = copied.iter().find(|p| p.ends_with("scan.nxs")).unwrap();
    assert!(nxs.starts_with(&project.root));
    assert!(!nxs.with_file_name("unrelated.nxs").exists());
}

#[test]
fn hdf5_copies_only_files_that_hold_all_their_data() {
    let directory = tempfile::tempdir().unwrap();
    let raw = directory.path().join("raw");
    std::fs::create_dir_all(&raw).unwrap();
    let pixels = raw.join("pixels.h5");
    // Other tests start processes while these fixtures are written. One that inherits a
    // writer's HDF5 descriptor keeps its lock after the writer closes.
    let create = |path: &std::path::Path| {
        hdf5::File::with_options()
            .with_fapl(|p| p.file_locking(false))
            .create(path)
            .unwrap()
    };
    create(&pixels)
        .new_dataset_builder()
        .with_data(&[1.0f32, 2., 3.])
        .create("data")
        .unwrap();
    // An NXtomo master that reaches its pixels through an external link.
    create(&raw.join("linked.nxs"))
        .link_external("pixels.h5", "/data", "data")
        .unwrap();
    // A virtual dataset assembled from the detector file.
    create(&raw.join("virtual.nxs"))
        .new_dataset::<f32>()
        .shape(3)
        .with_dcpl(|plist| plist.virtual_map("pixels.h5", "/data", 3, .., 3, ..))
        .create("data")
        .unwrap();
    // Raw pixels kept in a sidecar file.
    std::fs::write(raw.join("pixels.raw"), [0u8; 12]).unwrap();
    create(&raw.join("external.h5"))
        .new_dataset::<f32>()
        .shape(3)
        .external("pixels.raw", 0, 12)
        .create("data")
        .unwrap();

    let mut state = AppState::init();
    state.project = Some(Project::open(&directory.path().join("project"), true).unwrap());
    state.ui.import_copy = true;
    state.import_paths(vec![pixels.clone()]);
    drive(&mut state, |state| {
        state.copying == 0 && !state.project.as_ref().unwrap().document.assets.is_empty()
    });
    let project = state.project.as_ref().unwrap();
    assert!(
        project
            .resolve(&project.document.assets[0].path)
            .lexical()
            .starts_with(&project.root)
    );

    for refused in ["linked.nxs", "virtual.nxs", "external.h5"] {
        state.model.error = None;
        state.import_paths(vec![raw.join(refused)]);
        drive(&mut state, |state| state.copying == 0);
        assert_eq!(state.project.as_ref().unwrap().document.assets.len(), 1);
        assert!(
            state
                .model
                .error
                .as_ref()
                .is_some_and(|e| e.contains("can't be copied")),
            "{refused}: {:?}",
            state.model.error
        );
    }
}

#[test]
fn reopening_uses_the_saved_view_or_centers_the_newest_result() {
    let (directory, mut original) = registered_projection_fixture();
    let document = &mut original.project.as_mut().unwrap().document;
    let scan = document.assets[0].clone();
    let mut result = scan.clone();
    result.id = "volume-result".into();
    result.parent = Some(scan.id.clone());
    let mut volume = result.arrays.remove("projections").unwrap();
    for (axis, name) in volume.axes.iter_mut().zip(["z", "y", "x"]) {
        axis.name = name.into();
        axis.frame = "volume".into();
        axis.unit = "mm".into();
    }
    result.arrays.insert("volume".into(), volume);
    document.assets.push(result.clone());
    document.assets[0].created = result.created + 1;
    document.assets[0].provenance = Some(crate::protocol::Provenance {
        operation: "open".into(),
        parameters: json!({}),
        inputs: vec![],
    });
    original.shutdown();
    drop(original);
    for active in [None, Some("removed"), Some(&scan.id)] {
        let mut project = Project::open(directory.path(), false).unwrap();
        project.document.workspace.active = active.map(str::to_owned);
        project.document.workspace.view = "Sinogram".into();
        project.document.workspace.sinogram = 1;
        project.changed().unwrap();
        project.flush().unwrap();
        drop(project);
        let mut reopened = AppState::init();
        reopened.open_project(directory.path(), false).unwrap();
        if active == Some(scan.id.as_str()) {
            assert_eq!(reopened.model.active_asset.as_ref(), Some(&scan.id));
            assert_eq!(reopened.ui.main_view, PlaneKind::Sinogram);
            assert_eq!(reopened.ui.display.sinogram_row, 1);
        } else {
            assert_eq!(reopened.model.active_asset.as_ref(), Some(&result.id));
            assert!(reopened.model.selected_assets.contains(&result.id));
            assert_eq!(reopened.ui.main_view, PlaneKind::Axial);
            assert_eq!(reopened.ui.display.indices, [2, 2, 4]);
        }
        reopened.shutdown();
    }
}

#[test]
fn the_palette_opens_every_operation_in_its_own_workspace() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state
        .open_project(&directory.path().join("project"), true)
        .unwrap();
    state.refresh_model();
    let align = state
        .model
        .commands
        .iter()
        .find(|command| command.id == "operation:align")
        .expect("Alignment is a command");
    assert_eq!((align.title.as_str(), align.enabled), ("Alignment", true));
    let mut runtime = rune::Runtime::new(
        state,
        crate::ui::view,
        (1440., 900.),
        rune::Env::new(false, 1.),
    );
    runtime.update(|state, tx| {
        state.dispatch(UiAction::RunCommand("operation:align".into()), tx);
    });
    assert_eq!(runtime.state.ui.workspace, Workspace::Reconstruct);
    assert_eq!(runtime.state.ui.operation, "align");
    runtime.update(|state, tx| {
        state.dispatch(UiAction::RunCommand("operation:slice".into()), tx);
    });
    assert_eq!(runtime.state.ui.workspace, Workspace::Reconstruct);
    assert_eq!(runtime.state.ui.operation, "slice");
    runtime.update(|state, tx| {
        state.dispatch(UiAction::RunCommand("operation:align".into()), tx);
    });

    runtime
        .state
        .ui
        .parameter_edits
        .get_mut("iterations")
        .expect("Alignment has an iteration limit")
        .replace_text("21");
    // Reopening it from the palette keeps the settings being edited, and shows them.
    runtime.update(|state, tx| state.dispatch(UiAction::SetWorkspace(Workspace::Explore), tx));
    runtime.state.ui.inspector_open = false;
    runtime.update(|state, tx| {
        state.dispatch(UiAction::RunCommand("operation:align".into()), tx);
    });
    assert_eq!(runtime.state.ui.parameter_edits["iterations"].text, "21");
    assert!(runtime.state.ui.inspector_open);

    // The simulation shortcut keeps a simulation draft too.
    runtime.update(|state, tx| {
        state.dispatch(UiAction::RunCommand("operation:simulate".into()), tx);
    });
    runtime
        .state
        .ui
        .parameter_edits
        .get_mut("size")
        .expect("Simulation has a size")
        .replace_text("37");
    runtime.update(|state, tx| state.dispatch(UiAction::SetWorkspace(Workspace::Explore), tx));
    runtime.update(|state, tx| state.dispatch(UiAction::RunCommand("simulate".into()), tx));
    assert_eq!(runtime.state.ui.operation, "simulate");
    assert_eq!(runtime.state.ui.parameter_edits["size"].text, "37");
}

#[test]
fn activity_closes_after_the_work_it_opened_for_succeeds_and_shows_a_failure() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("project");
    let open = |create: bool| {
        let mut state = AppState::init();
        state.open_project(&path, create).unwrap();
        state
    };
    // Queues a job, opens Activity for it, then ends the job with `status`.
    let run = |state: &mut AppState, status: JobStatus, close_early: bool| {
        let job = project::Job::new("simulate", serde_json::json!({}), vec![]);
        let id = job.id.clone();
        state.project.as_mut().unwrap().document.jobs.push(job);
        state.ui.activity.follow(vec![id.clone()]);
        state.refresh_model();
        assert!(
            state.ui.activity.is_open(),
            "Activity stays open while its job is queued"
        );
        if close_early {
            state.ui.activity.close();
        }
        let job = state
            .project
            .as_mut()
            .unwrap()
            .document
            .jobs
            .iter_mut()
            .find(|job| job.id == id)
            .unwrap();
        job.status = status;
        if status == JobStatus::Failed {
            job.error = Some("Reconstruction ran out of GPU memory.".into());
        }
        state.refresh_model();
        id
    };
    // Renders `state` and checks the failed job is listed with its error.
    let shows_failure = |state: AppState, failed: &str| {
        let mut runtime = rune::Runtime::new(
            state,
            crate::ui::view,
            (1440., 900.),
            rune::Env::new(false, 1.),
        );
        runtime.frame(0.);
        runtime.frame(1. / 60.);
        let elements = runtime.elements();
        elements
            .iter()
            .any(|element| element.key.as_deref() == Some(&format!("job-{failed}")))
            && elements.iter().any(|element| {
                element.text.as_deref() == Some("Reconstruction ran out of GPU memory.")
            })
    };

    let mut state = open(true);
    run(&mut state, JobStatus::Completed, false);
    assert!(!state.ui.activity.is_open(), "closes once its job succeeds");
    let failed = run(&mut state, JobStatus::Failed, false);
    assert!(state.ui.activity.is_open(), "a failure keeps Activity open");
    assert!(shows_failure(state, &failed));

    // Activity the user opened is theirs: success never closes it, a failure is listed.
    let mut state = open(false);
    state.ui.activity.show(Vec::new());
    run(&mut state, JobStatus::Completed, false);
    assert!(
        state.ui.activity.is_open(),
        "the user's Activity stays open"
    );
    let failed = run(&mut state, JobStatus::Failed, false);
    assert!(shows_failure(state, &failed));

    // A job already running when the user opens Activity stays listed when it fails,
    // even when the failure arrives before Activity refreshes.
    let mut state = open(false);
    let mut job = project::Job::new("simulate", serde_json::json!({}), vec![]);
    job.status = JobStatus::Running;
    let running = job.id.clone();
    state.project.as_mut().unwrap().document.jobs.push(job);
    state.refresh_model();
    let mut runtime = rune::Runtime::new(
        state,
        crate::ui::view,
        (1440., 900.),
        rune::Env::new(false, 1.),
    );
    runtime.frame(0.);
    runtime.frame(1. / 60.);
    let button = runtime
        .elements()
        .into_iter()
        .find(|element| element.key.as_deref() == Some("toggle-jobs"))
        .expect("Activity button");
    let (x, y) = (
        button.rect[0] + button.rect[2] / 2.,
        button.rect[1] + button.rect[3] / 2.,
    );
    runtime.pointer_move(x, y);
    runtime.pointer_down(x, y);
    runtime.pointer_up(x, y);
    runtime.frame(1. / 60.);
    assert!(runtime.state.ui.activity.is_open());
    runtime.update(|state, _| {
        let job = state
            .project
            .as_mut()
            .unwrap()
            .document
            .jobs
            .last_mut()
            .unwrap();
        job.status = JobStatus::Failed;
        job.error = Some("Reconstruction ran out of GPU memory.".into());
        state.refresh_model();
    });
    assert!(shows_failure(runtime.state, &running));

    // Closing Activity early leaves it closed when the job later fails.
    let mut state = open(false);
    run(&mut state, JobStatus::Failed, true);
    assert!(
        !state.ui.activity.is_open(),
        "stays closed after the user closed it"
    );
}

#[test]
fn activity_lists_every_failure_it_opened_for() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state
        .open_project(&directory.path().join("project"), true)
        .unwrap();
    let mut ids = Vec::new();
    for n in 0..6 {
        let mut job = project::Job::new("simulate", serde_json::json!({}), vec![]);
        job.status = JobStatus::Failed;
        job.error = Some(format!("Failure {n}"));
        ids.push(job.id.clone());
        state.project.as_mut().unwrap().document.jobs.push(job);
    }
    let mut completed = project::Job::new("simulate", serde_json::json!({}), vec![]);
    completed.status = JobStatus::Completed;
    let completed_key = format!("job-{}", completed.id);
    ids.push(completed.id.clone());
    state
        .project
        .as_mut()
        .unwrap()
        .document
        .jobs
        .push(completed);
    state.ui.activity.follow(ids);
    state.refresh_model();
    let mut runtime = rune::Runtime::new(
        state,
        crate::ui::view,
        (1440., 900.),
        rune::Env::new(false, 1.),
    );
    runtime.frame(0.);
    runtime.frame(1. / 60.);
    let elements = runtime.elements();
    let finished = elements
        .iter()
        .position(|e| e.text.as_deref() == Some("Finished"))
        .unwrap();
    assert!(
        elements[finished..]
            .iter()
            .any(|e| e.key.as_deref() == Some(&completed_key))
    );
    for n in 0..6 {
        let error = format!("Failure {n}");
        assert!(
            elements
                .iter()
                .any(|e| e.text.as_deref() == Some(error.as_str())),
            "{error} is listed"
        );
    }
}

#[test]
fn demo_projects_are_numbered_so_earlier_demos_are_kept() {
    let folder = crate::preferences::Preferences::data_dir().join("Demo projects");
    let _ = std::fs::remove_dir_all(&folder);
    let mut state = AppState::init();
    // A scan passed at launch waits for the user's own project.
    let scratch = tempfile::tempdir().unwrap();
    let scan = scratch.path().join("scan.nxs");
    std::fs::write(&scan, b"").unwrap();
    state.startup_input = Some(scan.clone());
    state.open_demo_project().unwrap();
    assert_eq!(
        state.project.as_ref().unwrap().root,
        std::fs::canonicalize(folder.join("Demo project")).unwrap()
    );
    assert!(state.project.as_ref().unwrap().document.assets.is_empty());
    assert_eq!(state.startup_input.as_ref(), Some(&scan));
    state.open_demo_project().unwrap();
    assert_eq!(
        state.project.as_ref().unwrap().root,
        std::fs::canonicalize(folder.join("Demo project 2")).unwrap()
    );
    state
        .open_project(&scratch.path().join("mine"), true)
        .unwrap();
    assert!(state.startup_input.is_none());
    assert_eq!(state.project.as_ref().unwrap().document.assets.len(), 1);
    drop(state);
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn window_fields_round_for_reading_but_keep_narrow_windows_applicable() {
    use super::window::window_text;
    assert_eq!(window_text(-0.020069934, 0.9726638), ["-0.0201", "0.9727"]);
    // Four decimals would read 1 and 1: an empty window the fields could not apply.
    assert_eq!(window_text(1.0, 1.00002), ["1", "1.00002"]);
    assert_eq!(window_text(2e-5, 9e-5), ["2.000e-5", "9.000e-5"]);
}

#[test]
fn applying_the_window_the_fields_show_keeps_it_exact() {
    let exact = [-0.020069934_f32, 0.9726638];
    let mut state = AppState::init();
    state.window.restore(Some(exact));
    state.window.follow(Some(exact));
    assert_eq!(state.window.field(0).text, "-0.0201");
    let mut runtime = rune::Runtime::new(
        state,
        crate::ui::view,
        (1440., 900.),
        rune::Env::new(false, 1.),
    );
    runtime.update(|state, tx| state.dispatch(UiAction::ApplyWindow, tx));
    assert_eq!(runtime.state.window.applied(), Some(exact));
    // An edited field applies what was typed.
    runtime.state.window.field_mut(1).replace_text("0.5");
    runtime.update(|state, tx| state.dispatch(UiAction::ApplyWindow, tx));
    assert_eq!(runtime.state.window.applied(), Some([-0.020069934, 0.5]));

    // Editing one limit keeps the other exact: 1.000051 reads as 1.0001, but an upper
    // limit of 1.00008 still lies above it.
    let committed = [1.000051, 1.5];
    let mut state = AppState::init();
    state.window.restore(Some(committed));
    state.window.follow(Some(committed));
    assert_eq!(state.window.field(0).text, "1.0001");
    state.window.field_mut(1).replace_text("1.00008");
    state.window.follow(Some(committed)); // a viewer refresh while the edit is pending
    assert_eq!(state.window.field(1).text, "1.00008");
    assert_eq!(state.window.parse(), Ok(Some([1.000051, 1.00008])));

    // Reopening the project restores the pending edit with the exact untouched limit.
    let saved = state.capture_workspace();
    let mut reopened = AppState::init();
    reopened.restore_workspace(&saved);
    assert_eq!(reopened.window.field(1).text, "1.00008");
    assert_eq!(reopened.window.parse(), Ok(Some([1.000051, 1.00008])));
}

#[test]
fn a_new_project_lives_in_the_folder_the_save_dialog_names() {
    let directory = tempfile::tempdir().unwrap();
    // A folder named like the manifest is still the new project's own folder.
    let named = directory.path().join(project::MANIFEST);
    let mut state = AppState::init();
    state.open_project(&named, true).unwrap();
    assert_eq!(
        state.project.as_ref().unwrap().root,
        std::fs::canonicalize(&named).unwrap()
    );
    assert!(named.join(project::MANIFEST).is_file());
    assert!(
        !directory.path().join(".tomojax.lock").exists(),
        "the parent is untouched"
    );

    drop(state);
    // It reopens as itself, and so does its manifest file.
    for path in [named.clone(), named.join(project::MANIFEST)] {
        let mut state = AppState::init();
        state.open_project(&path, false).unwrap();
        assert_eq!(
            state.project.as_ref().unwrap().root,
            std::fs::canonicalize(&named).unwrap(),
            "{}",
            path.display()
        );
    }
}

/// Scans and One operation as a user sees them once TomoJAX is ready: a simulated scan,
/// its run or the operation's form checked by the worker, and its frames on screen.
#[test]
#[ignore = "runs a real worker; tools/verify_studio.py captures each workspace"]
fn ready_workspace_capture() {
    let Some(settings) = std::env::var_os("TOMOJAX_READY_CAPTURE") else {
        return;
    };
    let (path, size, scale, scene): (PathBuf, String, String, String) =
        serde_json::from_str(settings.to_str().unwrap()).unwrap();
    let python = PathBuf::from(std::env::var_os("TOMOJAX_TEST_PYTHON").expect("installed Python"));
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let saved = std::process::Command::new(&python)
        .args([
            "-c",
            "import sys, tomojax as tj; tj.save(sys.argv[1], tj.simulate('shepp', size=64, n_views=90, seed=0).scan)",
        ])
        .arg(root.join("Shepp scan.nxs"))
        .env("JAX_PLATFORMS", "cpu")
        .status()
        .unwrap();
    assert!(saved.success());
    let mut state = AppState::init();
    state.open_project(&root.join("Ready forms"), true).unwrap();
    state.engine = session::Session::local(
        Engine::spawn_through(
            &python,
            state.relay.as_deref().unwrap_or_default(),
            std::sync::Arc::new(|| {}),
        )
        .unwrap(),
    );
    state.import_paths(vec![root.join("Shepp scan.nxs")]);
    drive(&mut state, |s| {
        s.model.backend.ready && s.metadata_pending == 0
    });
    let id = state.project.as_ref().unwrap().document.assets[0]
        .id
        .clone();
    state.model.active_asset = Some(id.clone());
    state.model.selected_assets.insert(id);
    let (workspace, operation) = match scene.as_str() {
        "scans" => (Workspace::Scans, "reconstruct"),
        "reconstruct" => (Workspace::Reconstruct, "reconstruct"),
        other => panic!("unknown scene {other}"),
    };
    state.set_workspace(workspace);
    state.set_operation(operation, None);
    state.refresh_images();
    // One operation's form is checked by the worker; the Scans page shows the frames read.
    let checked = workspace == Workspace::Reconstruct;
    let shown = if checked {
        state.ui.main_view
    } else {
        PlaneKind::Projection
    };
    drive(&mut state, |s| {
        (!checked || s.model.validation.phase == validation::Phase::Valid)
            && s.model.planes.get(&shown).is_some_and(|p| p.available)
            && s.run_preview().is_ok()
    });
    capture_native_viewport(state, &path, &size, &scale);
}

#[test]
fn without_tomojax_the_start_screen_says_why_and_offers_another_computer() {
    let mut state = AppState::init();
    for detail in [
        json!("Traceback (most recent call last):"),
        json!("ModuleNotFoundError: No module named 'tomojax'"),
    ] {
        state.worker_response(
            Response::Executor(crate::protocol::ExecutorState::Starting(detail)),
            false,
        );
    }
    state.worker_response(
        Response::Executor(crate::protocol::ExecutorState::Gone(json!(
            "executor output ended"
        ))),
        false,
    );
    assert_eq!(
        state.executor_run(),
        &session::ExecutorRun::Failed("ModuleNotFoundError: No module named 'tomojax'".into())
    );
    let mut runtime = rune::Runtime::new(
        state,
        crate::ui::view,
        (1440., 900.),
        rune::Env::new(false, 1.),
    );
    runtime.frame(0.);
    let elements = runtime.elements();
    let note = elements
        .iter()
        .find(|e| e.key.as_deref() == Some("without-tomojax"))
        .expect("the start screen explains the unavailable demo");
    assert!(note.visible[3] > 0.);
    assert!(
        elements
            .iter()
            .any(|e| e.key.as_deref() == Some("connect-elsewhere") && e.focusable)
    );
}

#[test]
fn a_view_saved_panned_off_the_image_reopens_showing_it() {
    let mut state = AppState::init();
    let mut saved = state.capture_workspace();
    saved.zoom = 2.;
    saved.pan = [40., -40.];
    state.restore_view(&saved);
    let [x, y] = state.ui.display.pan;
    // At 200% the image spans 0.5 + pan ± 1 of the square it fits at 100%; a quarter of
    // that square stays covered.
    assert!(
        (x - 1.25).abs() < 1e-6 && (y + 1.25).abs() < 1e-6,
        "{x} {y}"
    );
}

#[test]
fn each_image_opens_fitted_and_returns_to_its_own_zoom_and_pan() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(&directory.path().join("project"), true).unwrap());
    let first = ramp_volume(directory.path(), "first", 8);
    let second = ramp_volume(directory.path(), "second", 8);
    let ids = [first.id.clone(), second.id.clone()];
    state.project.as_mut().unwrap().document.assets = vec![first, second];
    let tx = &mut rune::Tx::default();
    let select = |state: &mut AppState, id: &str, tx: &mut rune::Tx| {
        state.dispatch(
            UiAction::SelectAsset {
                id: id.into(),
                extend: false,
            },
            tx,
        );
    };
    let view = |state: &AppState| (state.ui.display.zoom, state.ui.display.pan);
    select(&mut state, &ids[0], tx);
    state.dispatch(
        UiAction::Zoom {
            factor: 4.,
            at: [0.8, 0.3],
        },
        tx,
    );
    let first_view = view(&state);
    assert_ne!(first_view, (1., [0.; 2]));
    // The second image has not been looked at: it opens fitted.
    select(&mut state, &ids[1], tx);
    assert_eq!(view(&state), (1., [0.; 2]));
    state.dispatch(
        UiAction::Zoom {
            factor: 2.,
            at: [0.2, 0.6],
        },
        tx,
    );
    let second_view = view(&state);
    select(&mut state, &ids[0], tx);
    assert_eq!(view(&state), first_view);
    select(&mut state, &ids[1], tx);
    assert_eq!(view(&state), second_view);
    // Saved with the project, so reopening it returns each image to where it was.
    let saved = state.capture_workspace();
    let mut reopened = AppState::init();
    reopened.restore_workspace(&saved);
    assert_eq!(view(&reopened), second_view);
    reopened.project = state.project.take();
    select(&mut reopened, &ids[0], tx);
    assert_eq!(view(&reopened), first_view);
}

#[test]
fn a_message_about_a_missing_project_goes_once_one_is_open() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.import_selected(vec![(directory.path().join("scan.nxs"), false)]);
    assert!(
        state.model.error.is_some(),
        "no project, so the scan cannot go anywhere"
    );
    state.project = Some(Project::open(&directory.path().join("project"), true).unwrap());
    state.poll();
    assert_eq!(state.model.error, None);
    // A message about something that happened stays until it is dismissed.
    state.model.error = Some("Could not read scan.nxs".into());
    state.poll();
    assert_eq!(
        state.model.error.as_deref(),
        Some("Could not read scan.nxs")
    );
}

#[test]
fn an_operation_with_nothing_to_work_on_shows_no_errors() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(&directory.path().join("project"), true).unwrap());
    state.model.backend.ready = true;
    state.set_workspace(Workspace::Reconstruct);
    for _ in 0..5 {
        state.poll();
    }
    let validation = &state.model.validation;
    assert!(validation.issues.is_empty(), "{:?}", validation.issues);
    assert_ne!(
        validation.phase,
        validation::Phase::Invalid,
        "{}",
        validation.message
    );
}

mod compare_window_tests;
mod planes_tests;
mod reread_tests;

#[test]
fn ticks_compare_results_or_the_same_result_across_scans() {
    let directory = tempfile::tempdir().unwrap();
    let mut assets = vec![];
    for scan in ["k11-1", "k11-2"] {
        let mut asset = ramp_volume(directory.path(), scan, 2);
        asset.kind = "scan".into();
        asset.arrays.clear();
        asset.id = scan.into();
        asset.name = scan.into();
        assets.push(asset);
        for way in ["Centre only · FBP", "Drift · FBP"] {
            let mut result = ramp_volume(directory.path(), &format!("{scan}-{way}"), 4);
            result.kind = "volume".into();
            result.id = format!("{scan}/{way}");
            result.name = format!("{scan} · {way}");
            result.parent = Some(scan.into());
            assets.push(result);
        }
    }
    let mut state = AppState::init();
    state.project = Some(Project::open(directory.path(), true).unwrap());
    state.project.as_mut().unwrap().document.assets = assets;
    state.refresh_model();
    let mut tx = rune::Tx::default();
    let tick = |state: &mut AppState, id: &str, tx: &mut rune::Tx| {
        state.dispatch(
            UiAction::SelectAsset {
                id: id.into(),
                extend: true,
            },
            tx,
        )
    };
    // Two results of one scan, ticked, are compared.
    tick(&mut state, "k11-1/Centre only · FBP", &mut tx);
    assert_ne!(state.ui.workspace, Workspace::Compare);
    tick(&mut state, "k11-1/Drift · FBP", &mut tx);
    assert_eq!(state.ui.workspace, Workspace::Compare);
    assert_eq!(
        state.model.compared,
        ["k11-1/Centre only · FBP", "k11-1/Drift · FBP"]
    );
    // Ticking scans starts afresh and compares each scan's result of one name.
    tick(&mut state, "k11-1", &mut tx);
    assert_eq!(
        state.model.selected_assets.len(),
        1,
        "results leave the ticks"
    );
    tick(&mut state, "k11-2", &mut tx);
    assert_eq!(state.ui.compare_name.as_deref(), Some("Centre only · FBP"));
    assert_eq!(
        state.model.compared,
        ["k11-1/Centre only · FBP", "k11-2/Centre only · FBP"]
    );
    state.dispatch(UiAction::CompareName("Drift · FBP".into()), &mut tx);
    assert_eq!(
        state.model.compared,
        ["k11-1/Drift · FBP", "k11-2/Drift · FBP"]
    );
    // Clearing the ticks ends the comparison.
    state.dispatch(UiAction::ClearTicks, &mut tx);
    assert_ne!(state.ui.workspace, Workspace::Compare);
    assert!(state.model.compared.is_empty());
}

#[test]
fn after_clearing_the_ticks_the_next_two_ticks_are_the_comparison() {
    let directory = tempfile::tempdir().unwrap();
    let mut assets = vec![];
    for scan in ["k11-1", "k11-2"] {
        let mut asset = ramp_volume(directory.path(), scan, 2);
        asset.kind = "scan".into();
        asset.arrays.clear();
        asset.id = scan.into();
        asset.name = scan.into();
        assets.push(asset);
        for way in ["Centre only", "Centre and tilt"] {
            let mut result = ramp_volume(directory.path(), &format!("{scan}-{way}"), 4);
            result.kind = "volume".into();
            result.id = format!("{scan}/{way}");
            result.name = format!("{scan} · {way}");
            result.parent = Some(scan.into());
            assets.push(result);
        }
    }
    let mut state = AppState::init();
    state.project = Some(Project::open(directory.path(), true).unwrap());
    state.project.as_mut().unwrap().document.assets = assets;
    state.refresh_model();
    let mut tx = rune::Tx::default();
    let tick = |state: &mut AppState, id: &str, tx: &mut rune::Tx| {
        state.dispatch(
            UiAction::SelectAsset {
                id: id.into(),
                extend: true,
            },
            tx,
        )
    };
    tick(&mut state, "k11-1/Centre only", &mut tx);
    tick(&mut state, "k11-1/Centre and tilt", &mut tx);
    assert_eq!(state.model.compared.len(), 2);
    state.dispatch(UiAction::ClearTicks, &mut tx);
    assert!(
        state.model.selected_assets.is_empty(),
        "nothing stays ticked: {:?}",
        state.model.selected_assets
    );
    tick(&mut state, "k11-2/Centre only", &mut tx);
    tick(&mut state, "k11-2/Centre and tilt", &mut tx);
    assert_eq!(
        state.model.compared,
        ["k11-2/Centre only", "k11-2/Centre and tilt"],
        "only the two ticked since clearing"
    );
}

#[test]
fn overview_lists_every_scan_and_says_which_need_a_look() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(directory.path(), true).unwrap());
    let (_, scene) = crate::scenes::SCENES
        .iter()
        .find(|(name, _)| *name == "series")
        .unwrap();
    scene(&mut state);
    state.set_workspace(Workspace::Overview);
    let scans = state.overview_scans();
    assert_eq!(scans.len(), 7, "every scan, in the order taken");
    let looks = state.needs_a_look(&scans);
    // The fourth scan's centre is 11 columns off its neighbours'; the sixth stopped early.
    assert!(
        looks[&scans[3]].starts_with("Centre differs from nearby scans"),
        "{looks:?}"
    );
    assert_eq!(looks[&scans[5]], "Acquisition stopped early");
    assert_eq!(looks.len(), 2, "{looks:?}");
    let columns = state.overview_columns(&scans);
    assert!(!columns.is_empty(), "the recipe's results are its columns");
    let scan = state
        .project
        .as_ref()
        .unwrap()
        .document
        .asset(&scans[0])
        .unwrap()
        .clone();
    assert_eq!(
        state.overview_cell(&scan, &columns[0], &state.overview_keys(&scan)),
        crate::app::overview::Cell::NotMade
    );
    // Ticked scans narrow the table to them.
    let mut tx = rune::Tx::default();
    for id in &scans[..2] {
        state.dispatch(
            UiAction::SelectAsset {
                id: id.clone(),
                extend: true,
            },
            &mut tx,
        );
    }
    assert_eq!(state.overview_scans(), scans[..2]);
}

#[test]
fn a_binned_result_is_sized_on_its_binned_grid() {
    use studio_core::recipe::{expand::Planned, record::MadeStep, run::Extent};
    let axis = |name: &str| json!({"name":name,"frame":"detector","unit":"pixel","coordinates":{"type":"uniform","origin":0.,"spacing":1.}});
    let mut scan = Asset::input("/data/raw.nxs".into(), false);
    scan.arrays.insert(
        "projections".into(),
        serde_json::from_value(json!({
            "shape":[8000,2160,2560], "dtype":"<f4", "unit":"1", "domain":"counts",
            "storage":{"type":"npy","path":"/data/raw.npy"},
            "axes":[axis("view"), axis("v"), axis("u")],"fixed":[],"columns":[]
        }))
        .unwrap(),
    );
    let step = |operation: &str, settings| MadeStep {
        operation: operation.into(),
        way: String::new(),
        settings,
    };
    let planned = |steps, extent| Planned {
        line: "job.r".into(),
        key: "k".into(),
        name: "FISTA".into(),
        path: "/results/FISTA.nxs".into(),
        steps,
        extent,
        stopped_after: None,
        found_by: vec![],
        asset: None,
    };
    let binned = vec![
        step("flat_dark", json!({"binning": 8})),
        step("reconstruct", json!({"method": "fista"})),
    ];
    let size = |scan: &Asset, steps: &Vec<MadeStep>, extent, centre| {
        crate::app::scans::result_bytes(scan, &planned(steps.clone(), extent), centre)
            .map(|w| (w.bytes, w.at_least))
    };
    // 320 × 320 × 270 values of four bytes: about 111 MB, not the 57 GB of the full grid.
    assert_eq!(
        size(&scan, &binned, Extent::Whole, None),
        Some((4 * 270 * 320 * 320, false))
    );
    // A trial's slices count on the binned grid.
    assert_eq!(
        size(&scan, &binned, Extent::Middle { count: 5 }, None),
        Some((4 * 5 * 320 * 320, false))
    );
    let cropped = vec![
        step("crop", json!({"rows": [100, 300], "cols": [0, 1000]})),
        step("reconstruct", json!({})),
    ];
    assert_eq!(
        size(&scan, &cropped, Extent::Whole, None),
        Some((4 * 200 * 1000 * 1000, false))
    );

    // A full turn of a parallel scan holds the circle its axis sweeps: with the axis at
    // column 1000 of 2560, 279.5 columns left of the middle, slices are 2560 + 559 wide;
    // binned by 8, the axis sits 34.9375 columns from the middle of 320: 390 wide.
    let mut turn = scan.clone();
    turn.take_inspection(json!({"geometry": {"type": "parallel"},
        "angles": {"coverage": 359.955, "count": 8000, "units": "degree"}}));
    let plain = vec![step("reconstruct", json!({}))];
    let middle = Extent::Middle { count: 5 };
    assert_eq!(
        size(&turn, &plain, middle, Some(1000.)),
        Some((4 * 5 * 3119 * 3119, false))
    );
    assert_eq!(
        size(&turn, &binned, middle, Some(1000.)),
        Some((4 * 5 * 390 * 390, false))
    );
    // Before a run has found the axis, the detector's width is the least it writes.
    assert_eq!(
        size(&turn, &plain, middle, None),
        Some((4 * 5 * 2560 * 2560, true))
    );
    // Half a turn keeps the detector's width.
    let mut half = scan.clone();
    half.take_inspection(json!({"geometry": {"type": "parallel"},
        "angles": {"coverage": 179.98, "count": 8000, "units": "degree"}}));
    assert_eq!(
        size(&half, &plain, middle, Some(1000.)),
        Some((4 * 5 * 2560 * 2560, false))
    );
}

#[test]
fn a_problem_with_a_request_to_tomojax_reaches_the_banner() {
    let mut state = AppState::init();
    let problem = "Studio couldn't ask TomoJAX which settings each step takes (closed), so forms can't check their settings. Restart the session to try again.";
    state.engine_event(EngineEvent::Problem(problem.into()));
    assert_eq!(state.model.error.as_deref(), Some(problem));
}

#[test]
fn memory_tomojax_will_not_free_is_reported_instead_of_retried_forever() {
    let mut state = AppState::init();
    // A worker that predates handle closing refuses to close one.
    let ready = json!({"type":"ready","protocol":1,"progress":2,"versions":{"tomojax":"t","jax":"j"},"capabilities":["status"],"devices":[]});
    let (engine, _sent) =
        Engine::connected(Some(serde_json::from_value(ready).unwrap()), 4).unwrap();
    state.engine = session::Session::local(engine);
    state
        .opened
        .retire(Default::default(), Some("scan-1".into()));
    state.poll();
    let error = state.model.error.clone().unwrap();
    assert!(error.contains("Restart the session to free it"), "{error}");
    assert!(!state.opened.has_work());
}

#[test]
fn reopening_a_project_with_an_unreadable_conversation_keeps_it_and_says_so() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().join("project");
    let mut state = AppState::init();
    state.open_project(&root, true).unwrap();
    state.shutdown();
    drop(state);
    std::fs::create_dir_all(root.join("agent")).unwrap();
    std::fs::write(root.join("agent/conversation.json"), b"{").unwrap();
    let mut reopened = AppState::init();
    reopened.open_project(&root, false).unwrap();
    let [studio_core::agents::panel::Item::Note { text }] =
        reopened.agent_panel.conversation.items.as_slice()
    else {
        panic!("{:?}", reopened.agent_panel.conversation.items)
    };
    assert!(text.contains("conversation.unreadable.json"), "{text}");
    assert_eq!(
        std::fs::read(root.join("agent/conversation.unreadable.json")).unwrap(),
        b"{"
    );
    reopened.shutdown();
}

/// Connection settings Studio can't use are reported where the person acts on them. Run in
/// a child process, so its own settings folder holds the connections.
#[test]
fn connection_settings_studio_cannot_use_are_reported() {
    let Some(config) = std::env::var_os("TOMOJAX_TEST_CONFIG") else {
        let root = tempfile::tempdir().unwrap();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "app::tests::connection_settings_studio_cannot_use_are_reported",
            ])
            .env("TOMOJAX_TEST_CONFIG", root.path())
            .env("XDG_CONFIG_HOME", root.path())
            .env("XDG_RUNTIME_DIR", root.path())
            .status()
            .unwrap();
        assert!(status.success());
        return;
    };
    let catalog = Path::new(&config).join("tomojax/connections.toml");
    std::fs::create_dir_all(catalog.parent().unwrap()).unwrap();
    std::fs::write(
        &catalog,
        "[beamline]\nssh = [\"host\"]\nsbatch = \"-p 'k11\"\n",
    )
    .unwrap();
    let mut state = AppState::init();
    state
        .open_project(&Path::new(&config).join("project"), true)
        .unwrap();
    state.project.as_mut().unwrap().document.connection = Some("beamline".into());
    state.select_project_source();
    let error = state.model.error.take().unwrap_or_default();
    assert!(error.contains("quote that is never closed"), "{error}");

    std::fs::write(&catalog, "[beamline\n").unwrap();
    state.select_project_source();
    let error = state.model.error.take().unwrap_or_default();
    assert!(
        error.contains("couldn't read the settings of beamline"),
        "{error}"
    );
    assert!(error.contains("Fix the file"), "{error}");
    state.shutdown();
}

#[test]
fn a_canceled_start_offers_start_session_in_the_status_bar() {
    use crate::protocol::ExecutorState;
    let (_directory, mut state) = registered_projection_fixture();
    for executor in [
        ExecutorState::Starting(serde_json::Value::Null),
        ExecutorState::Gone(json!("Session startup canceled")),
    ] {
        state.worker_response(Response::Executor(executor), false);
    }
    let mut runtime = rune::Runtime::new(
        state,
        crate::ui::view,
        (1440., 900.),
        rune::Env::new(false, 1.),
    );
    runtime.frame(0.);
    assert!(
        runtime
            .elements()
            .iter()
            .any(|e| e.key.as_deref() == Some("start-session") && e.focusable)
    );
}
