//! What Activity and the status line say about a run, and how a result is saved.
use super::model::{JobView, Workspace};
use super::tests::{project_state, runtime};
use crate::project::{Job, JobStatus, script::Script};
use crate::protocol::Progress;
use serde_json::json;

/// A run whose `request` step has made 10 of 100 parts at a second a part, after a first
/// part that took its time; the run's script ends with the step that writes the result.
fn running(request: &str) -> String {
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
            name: "reconstruct".into(),
            label: "fbp".into(),
            total: Some(100),
            unit: "slabs".into(),
        },
    );
    for done in 1..=10 {
        job.telemetry.apply(
            request,
            &Progress::Advanced {
                schema: 2,
                task: 1,
                time: 5. + done as f64,
                done,
                total: Some(100),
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
        .collect::<Vec<_>>()
        .join("\n")
}

/// Ninety parts to go at a second each. Only the step that writes the result counts down to
/// the result; an earlier step's time leaves out the steps after it, and says so.
#[test]
fn time_left_says_whether_it_lasts_until_the_result() {
    let last = running("j.result");
    assert!(
        last.contains("2 min left") && !last.contains("left in this step"),
        "{last}"
    );
    let earlier = running("j.correct");
    assert!(earlier.contains("2 min left in this step"), "{earlier}");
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
    state.ui.export_path = Some(temp.path().join("specimen.ome.tif"));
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
