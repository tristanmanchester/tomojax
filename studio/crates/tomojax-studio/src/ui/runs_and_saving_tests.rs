//! What Activity and the status line say about a run, and how a result is saved.
use super::model::{JobView, Workspace};
use super::tests::{project_state, runtime};
use crate::project::{Job, JobStatus, script::Script};
use crate::protocol::Progress;
use serde_json::json;

/// What Jobs and the status line say of a run whose `request` step runs a task `name` that
/// has made `parts` of 200 parts at a second a part. The run's script ends with the step
/// that reconstructs the result.
fn running(request: &str, name: &str, parts: u64) -> Vec<String> {
    let (_directory, mut state) = project_state();
    let mut job = Job::new("run", json!({}), vec![]);
    job.status = JobStatus::Running;
    job.script = Some(Script {
        lines: vec![
            json!({"id": "j.correct", "command": {"type": "run", "operation": {"type": "correct"}}}),
            json!({"id": "j.result", "command": {"type": "run", "operation": {"type": "reconstruct"}}}),
        ],
        ..Script::default()
    });
    job.telemetry.apply(
        request,
        &Progress::Started {
            schema: 2,
            task: 1,
            time: 0.,
            parent: None,
            name: name.into(),
            label: "fbp".into(),
            total: Some(200),
            unit: "slabs".into(),
        },
    );
    for done in 1..=parts {
        job.telemetry.apply(
            request,
            &Progress::Advanced {
                schema: 2,
                task: 1,
                time: 5. + done as f64,
                done,
                total: Some(200),
                eta: None,
                metrics: Default::default(),
            },
        );
    }
    state.model.jobs.push(JobView {
        id: job.id.clone(),
        name: "k11-52567".into(),
        operation: "run".into(),
        status: JobStatus::Running,
        stage: "Reconstructing".into(),
        ..Default::default()
    });
    state.ui.selected_job = Some(job.id.clone());
    state.project.as_mut().unwrap().document.jobs.push(job);
    state.ui.workspace = Workspace::Jobs;
    let runtime = runtime(state, (1440., 900.));
    runtime
        .elements()
        .iter()
        .filter_map(|element| element.text.clone())
        .collect()
}

/// The lines in Jobs and the status line that tell the time left.
fn lefts(texts: &[String]) -> Vec<&String> {
    let lefts: Vec<_> = texts.iter().filter(|t| t.contains(" left")).collect();
    assert!(lefts.len() >= 2, "the job and the status line: {texts:?}");
    lefts
}

/// 160 parts to go at a second each. Only the reconstruction that makes the result counts
/// down to the result, in Jobs and in the status line alike. A step before it, or a task
/// inside that step before the reconstruction (holding the corrected projections before
/// FISTA), leaves later work out of its time, and says so.
#[test]
fn time_left_says_whether_it_lasts_until_the_result() {
    let last = running("j.result", "reconstruct", 40);
    for line in lefts(&last) {
        assert!(
            line.contains("3 min left") && !line.contains("in this step"),
            "{line}"
        );
    }
    for (request, name) in [
        ("j.correct", "fit_flat_weights"),
        ("j.result", "hold_corrected_projections"),
    ] {
        for line in lefts(&running(request, name, 40)) {
            assert!(line.contains("3 min left in this step"), "{name}: {line}");
        }
    }
}

/// Ten parts in, the pace has not settled: both places say so instead of giving a number.
#[test]
fn time_left_waits_for_the_pace_to_settle() {
    let early = running("j.result", "reconstruct", 10);
    let estimating = early.iter().filter(|t| t.contains("Estimating time left…"));
    assert!(estimating.count() >= 2, "{early:?}");
    assert!(!early.iter().any(|t| t.contains("min left")), "{early:?}");
}

/// One run has finished with its last slices still shown, and the next has started. The
/// slices sit under the finished run's own name, below the run that is starting.
#[test]
fn last_slices_sit_under_the_run_they_came_from() {
    let (_directory, mut state) = project_state();
    let mut finished = Job::new("run", json!({}), vec![]);
    finished.status = JobStatus::Completed;
    let mut starting = Job::new("run", json!({}), vec![]);
    starting.status = JobStatus::Running;
    let (finished_id, starting_id) = (finished.id.clone(), starting.id.clone());
    let jobs = &mut state.project.as_mut().unwrap().document.jobs;
    jobs.extend([finished, starting]);
    state.refresh_model();
    state.ui.activity.show(vec![starting_id.clone()]);
    state.live.accept(
        &finished_id,
        "run",
        1,
        1.,
        None,
        std::collections::BTreeMap::new(),
    );
    let runtime = runtime(state, (1440., 900.));
    let elements = runtime.elements();
    let top = |found: Option<&rune::runtime::ElementInfo>| found.expect("shown").rect[1];
    let row = |id: &str| {
        top(elements
            .iter()
            .find(|e| e.key.as_deref() == Some(&format!("job-{id}"))))
    };
    let slices = top(elements
        .iter()
        .find(|e| e.text.as_deref() == Some("Loading the latest preview…")));
    assert!(
        row(&starting_id) < row(&finished_id),
        "the starting run leads"
    );
    assert!(
        row(&finished_id) < slices,
        "the slices follow their own run"
    );
}

/// Saving a volume: the format sits beside the save action at the foot of the inspector,
/// and its menu opens upward with every format in the window, each saying what it writes.
#[test]
fn every_export_format_is_in_view_from_the_save_action() {
    use super::tests::{click, find, viewing_state};
    let (_temp, mut state) = viewing_state();
    state.model.assets[0].export = super::model::Export::Volume;
    state.ui.workspace = Workspace::Explore;
    state.ui.inspector_open = true;
    let (width, height) = (1600., 1000.);
    let mut rt = runtime(state, (width, height));
    let inside = |rect: [f32; 4]| rect[1] >= 0. && rect[1] + rect[3] <= height;
    let format = find(&rt, "export-format");
    assert!(inside(format.rect), "{:?}", format.rect);
    let save = find(&rt, "export-result").rect;
    assert!(
        (0. ..80.).contains(&(save[1] - format.rect[1])),
        "beside the save action"
    );
    click(&mut rt, "export-format");
    for key in ["nxs", "OME-TIFF", "OME-Zarr 0.5"] {
        let item = find(&rt, &format!("export-format-{key}"));
        assert!(inside(item.rect), "{key} at {:?}", item.rect);
    }
    let text: Vec<String> = rt.elements().into_iter().filter_map(|e| e.text).collect();
    assert!(text.iter().any(|t| t == "One .ome.tif file"), "{text:?}");
    click(&mut rt, "export-format-OME-TIFF");
    assert_eq!(rt.state.ui.export_format, "OME-TIFF");
}

/// An export runs as a CPU job of its own: with no session running, Studio queues it at once
/// and says the job checks its settings, rather than starting a GPU session to plan it.
#[test]
fn an_export_queues_without_a_session() {
    use super::tests::{click, viewing_state};
    let (temp, mut state) = viewing_state();
    state.model.assets[0].export = super::model::Export::Volume;
    state.ui.workspace = Workspace::Explore;
    state.ui.inspector_open = true;
    state.ui.export_format = "OME-TIFF".into();
    state.choose_export_path(temp.path().join("specimen.ome.tif"));
    assert!(!state.model.backend.ready);
    state.poll();
    assert_eq!(
        state.model.validation.message,
        crate::app::validation::EXPORT_CHECKED_WHEN_IT_RUNS
    );
    assert_eq!(state.session_waiting(), None, "no session is started");
    let mut rt = runtime(state, (1600., 1000.));
    let text: Vec<String> = rt.elements().into_iter().filter_map(|e| e.text).collect();
    assert!(
        text.iter()
            .any(|t| t == crate::app::validation::EXPORT_CHECKED_WHEN_IT_RUNS),
        "{text:?}"
    );
    click(&mut rt, "export-result");
    let jobs = &rt.state.project.as_ref().unwrap().document.jobs;
    assert_eq!(
        jobs.iter()
            .map(|j| j.operation.as_str())
            .collect::<Vec<_>>(),
        ["export"]
    );
}

/// A destination chosen to export one result is not where a second result goes: choosing
/// the second asks for its own, named after it, rather than queueing it under the first
/// one's file name.
#[test]
fn each_result_exports_under_its_own_name() {
    use super::tests::{find, viewing_state};
    let (temp, mut state) = viewing_state();
    let first = state.model.active_asset.clone().unwrap();
    let mut second = state.model.assets[0].clone();
    second.id = "joint-fbp".into();
    second.name = "Joint FBP".into();
    state.model.assets.push(second);
    state.ui.workspace = Workspace::Explore;
    state.ui.inspector_open = true;
    state.ui.export_format = "OME-TIFF".into();
    state.choose_export_path(temp.path().join("FISTA five-slice trial.ome.tif"));
    state.model.active_asset = Some("joint-fbp".into());
    assert_eq!(state.export_path(), None);
    let rt = runtime(state, (1600., 1000.));
    let texts: Vec<String> = rt.elements().into_iter().filter_map(|e| e.text).collect();
    assert!(!texts.iter().any(|t| t.contains("FISTA")), "{texts:?}");
    find(&rt, "export-path");
    assert_eq!(rt.state.queue_action("export").0, "Choose destination…");
    let mut state = rt.state;
    state.model.active_asset = Some(first);
    assert!(
        state.export_path().is_some(),
        "the first result keeps its own"
    );
}
