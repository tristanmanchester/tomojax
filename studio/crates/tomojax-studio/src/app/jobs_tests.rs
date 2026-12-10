use super::*;
use crate::project::CapturedInput;

fn source(state: &mut AppState, directory: &Path) -> CapturedInput {
    let input = directory.join("input.nxs");
    std::fs::write(&input, b"captured source metadata").unwrap();
    let asset = Asset::input(input, false);
    let id = asset.id.clone();
    state.project = Some(Project::open(&directory.join("project"), true).unwrap());
    state.project.as_mut().unwrap().document.assets.push(asset);
    state.project.as_ref().unwrap().capture(&id).unwrap()
}

#[test]
fn durable_commands_request_previews_only_where_a_preview_has_a_consumer() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    let input = source(&mut state, directory.path());
    let mut job = Job::new("reconstruct", json!({"method":"cgls"}), vec![input]);
    let command = |job: &Job| {
        project::script::Script::build(job, String::new())
            .unwrap()
            .lines
            .pop()
            .unwrap()["command"]
            .clone()
    };
    assert_eq!(command(&job)["previews"], true);
    job.operation = "align".into();
    assert_eq!(command(&job)["previews"], true);
    for operation in ["correct", "simulate", "crop"] {
        job.operation = operation.into();
        assert_eq!(
            command(&job)["previews"],
            false,
            "{operation} has no live preview consumer"
        );
    }
}

#[test]
#[ignore = "real alignment preview through AppState and the native Jobs UI"]
fn real_alignment_displays_registered_slices_pose_rows_and_metric_history() {
    let python = std::env::var_os("TOMOJAX_TEST_PYTHON").expect("set TOMOJAX_TEST_PYTHON");
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(directory.path(), true).unwrap());
    state.project.as_mut().unwrap().document.name = "Alignment preview verification".into();
    state.demo = crate::app::Demo::Off;
    state.startup_input = None;
    state.ui.workspace = Workspace::Jobs;
    state.engine = crate::app::session::Session::local(
        Engine::spawn_through(PathBuf::from(python), &[], std::sync::Arc::new(|| {})).unwrap(),
    );
    let drive = |state: &mut AppState, done: &dyn Fn(&AppState) -> bool| {
        let until = Instant::now() + Duration::from_secs(120);
        while !done(state) {
            state.poll();
            assert!(
                Instant::now() < until,
                "real app timed out: {:?}; {:?}",
                state.model.error,
                state.model.jobs
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    };
    drive(&mut state, &|state| state.model.backend.ready);
    state.set_operation(
        "simulate",
        Some(&json!({"phantom":"shepp","size":12,"n_views":24,"seed":3})),
    );
    state.queue_operation("simulate").unwrap();
    drive(&mut state, &|state| {
        state
            .project
            .as_ref()
            .unwrap()
            .document
            .jobs
            .iter()
            .all(|job| !job.status.active())
            && state.metadata_pending == 0
    });
    assert_eq!(
        state.project.as_ref().unwrap().document.jobs[0].status,
        JobStatus::Completed,
        "{:?}",
        state.project.as_ref().unwrap().document.jobs[0].error
    );
    state.set_operation(
        "align",
        Some(&json!({
            "method":"joint","fit":"translations",
            "grid":{"nx":12,"ny":12,"nz":12,"vx":1.,"vy":1.,"vz":1.},
            "config":{"type":"AlignConfig","levels":[1],"iterations":2,"initial_image_iterations":2,
                "image_iterations":2,"refine_iterations":1,"tolerance":0.,"min_iterations":1}
        })),
    );
    state.queue_operation("align").unwrap();
    let id = state
        .project
        .as_ref()
        .unwrap()
        .document
        .jobs
        .last()
        .unwrap()
        .id
        .clone();
    drive(&mut state, &|state| {
        state
            .project
            .as_ref()
            .unwrap()
            .document
            .jobs
            .iter()
            .all(|job| !job.status.active())
            && state.metadata_pending == 0
    });
    let job = state
        .project
        .as_ref()
        .unwrap()
        .document
        .jobs
        .iter()
        .find(|job| job.id == id)
        .unwrap();
    assert_eq!(job.status, JobStatus::Completed, "{:?}", job.error);
    drive(&mut state, &|state| {
        state
            .live
            .frame()
            .is_some_and(|frame| frame.info.job == id && frame.poses.is_some())
            && !state.live.loading()
    });
    drive(&mut state, &|state| {
        state
            .engine
            .as_ref()
            .is_some_and(|engine| engine.pending_count() == 0)
    });
    assert!(
        state.model.error.is_none(),
        "completed alignment cleanup failed: {:?}",
        state.model.error
    );
    let job = state
        .project
        .as_ref()
        .unwrap()
        .document
        .jobs
        .iter()
        .find(|job| job.id == id)
        .unwrap();
    for metric in ["objective", "pose_step_rms"] {
        assert!(
            job.telemetry.tasks.iter().any(|task| task
                .metrics
                .get(metric)
                .is_some_and(|history| !history.samples.is_empty())),
            "the real app lost {metric} history"
        );
    }
    state.ui.workspace = Workspace::Jobs;
    state.ui.activity.close();
    state.ui.selected_job = Some(id.clone());
    state.refresh_model();
    for mark in [40, 41, 42] {
        assert!(state.render_items().iter().any(|item|matches!(item,crate::volume::RenderItem::Plane {mark:actual,..} if *actual==mark)),
            "missing registered live scalar texture for mark {mark}");
    }
    let mut runtime = rune::Runtime::new(
        state,
        crate::ui::view,
        (1440., 900.),
        rune::Env::new(false, 1.),
    );
    runtime.frame(0.);
    runtime.frame(1. / 60.);
    let elements = runtime.elements();
    for key in [
        "live-slice-z",
        "live-slice-y",
        "live-slice-x",
        "live-window-z",
        "live-window-y",
        "live-window-x",
        "pose-table",
        "metric-plot-objective",
        "metric-plot-pose_step_rms",
    ] {
        assert!(
            elements
                .iter()
                .any(|element| element.key.as_deref() == Some(key)),
            "missing native live element {key}"
        );
    }
    // A finished job leads with its results; its internal steps open as the worker trace.
    let has_task_rows = |elements: &[rune::runtime::ElementInfo]| {
        elements.iter().any(|element| {
            element
                .key
                .as_deref()
                .is_some_and(|key| key.starts_with("task-"))
        })
    };
    assert!(!has_task_rows(&elements));
    runtime.state.ui.worker_trace = Some(id.clone());
    runtime.frame(1. / 60.);
    assert!(has_task_rows(&runtime.elements()));
    let poses = runtime.state.live.frame().unwrap().poses.as_ref().unwrap();
    assert_eq!(poses.shape, [24, 6]);
    assert_eq!(
        poses
            .columns
            .iter()
            .map(|column| column.name.as_str())
            .collect::<Vec<_>>(),
        ["alpha", "beta", "phi", "x", "z", "y"]
    );
    if let Some(evidence) = std::env::var_os("TOMOJAX_LIVE_UI_EVIDENCE") {
        let evidence = PathBuf::from(evidence);
        std::fs::create_dir_all(&evidence).unwrap();
        // The normal regression above proves a durable completed alignment.
        // Evidence additionally observes and pauses a real warm solve; no UI
        // status, scalar array, task or metric is manufactured for the capture.
        let source_id = runtime
            .state
            .project
            .as_ref()
            .unwrap()
            .document
            .jobs
            .iter()
            .find(|job| job.id == id)
            .unwrap()
            .inputs[0]
            .asset
            .clone();
        runtime.state.model.active_asset = Some(source_id.clone());
        runtime.state.model.selected_assets.clear();
        runtime.state.model.selected_assets.insert(source_id);
        runtime.state.set_operation("align",Some(&json!({
            "method":"joint","fit":"translations",
            "grid":{"nx":12,"ny":12,"nz":12,"vx":1.,"vy":1.,"vz":1.},
            "config":{"type":"AlignConfig","levels":[1],"iterations":100,"initial_image_iterations":2,
                "image_iterations":2,"refine_iterations":1,"tolerance":0.,"min_iterations":100}
        })));
        runtime.state.queue_operation("align").unwrap();
        let capture_id = runtime
            .state
            .project
            .as_ref()
            .unwrap()
            .document
            .jobs
            .last()
            .unwrap()
            .id
            .clone();
        runtime.state.ui.selected_job = None;
        let until = Instant::now() + Duration::from_secs(90);
        let mut previews = std::collections::BTreeSet::new();
        let mut pause_requested = false;
        loop {
            runtime.state.poll();
            let status = runtime
                .state
                .project
                .as_ref()
                .unwrap()
                .document
                .jobs
                .iter()
                .find(|job| job.id == capture_id)
                .unwrap()
                .status;
            if let Some(frame) = runtime.state.live.frame()
                && frame.info.job == capture_id
                && frame.poses.is_some()
            {
                previews.insert(frame.info.time.to_bits());
            }
            if previews.len() >= 2 && status == JobStatus::Running {
                runtime.state.control_job(&capture_id, "pause").unwrap();
                pause_requested = true;
                break;
            }
            if !status.active() {
                break;
            }
            assert!(
                Instant::now() < until,
                "warm live capture did not reach two pose previews"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        if pause_requested {
            drive(&mut runtime.state, &|state| {
                state
                    .project
                    .as_ref()
                    .unwrap()
                    .document
                    .jobs
                    .iter()
                    .find(|job| job.id == capture_id)
                    .is_some_and(|job| job.status == JobStatus::Paused || !job.status.active())
            });
        }
        drive(&mut runtime.state, &|state| {
            !state.live.loading()
                && state
                    .live
                    .frame()
                    .is_some_and(|frame| frame.info.job == capture_id && frame.poses.is_some())
        });
        assert!(
            runtime.state.model.error.is_none(),
            "starting another job released a live artifact twice: {:?}",
            runtime.state.model.error
        );
        runtime.update(|s, _| s.refresh_model());
        runtime.frame(1.);
        runtime.frame(2.);
        let job = runtime
            .state
            .project
            .as_ref()
            .unwrap()
            .document
            .jobs
            .iter()
            .find(|job| job.id == capture_id)
            .unwrap();
        assert!(
            matches!(job.status, JobStatus::Paused | JobStatus::Completed),
            "{:?}",
            job.error
        );
        if job.status == JobStatus::Paused {
            let elements = runtime.elements();
            for key in [
                format!("resume-job-{capture_id}"),
                format!("cancel-job-{capture_id}"),
                "metric-plot-objective".into(),
                "metric-plot-pose_step_rms".into(),
            ] {
                let element = elements
                    .iter()
                    .find(|element| element.key.as_deref() == Some(key.as_str()))
                    .unwrap_or_else(|| panic!("the paused native UI lost {key}"));
                assert!(
                    element.rect[1] >= 0.
                        && element.rect[1] + element.rect[3] <= 900.
                        && element.visible[2] > 0.
                        && element.visible[3] + 1. >= element.rect[3],
                    "the paused job's {key} is clipped below the usable viewport: {element:?}"
                );
            }
        }
        eprintln!(
            "Native live capture observed {:?}, {} registered pose previews, pause requested: {}",
            job.status,
            previews.len(),
            pause_requested
        );
        std::fs::write(evidence.join("live-capture-state.json"),serde_json::to_vec_pretty(&json!({
            "observed_status":job.status,"pose_previews":previews.len(),"pause_requested":pause_requested,
            "job":capture_id,"note":"Observed application state from a real worker; no replay or fabricated progress."
        })).unwrap()).unwrap();
        std::fs::write(
            evidence.join("observed-job.json"),
            serde_json::to_vec_pretty(job).unwrap(),
        )
        .unwrap();
        let planes = runtime.state.live.frame().unwrap().planes.iter().map(|(axis, plane)| {
            (axis, json!({
                "shape":plane.shape,"source_shape":plane.source_shape,
                "axes":plane.axes.iter().map(|axis| json!({"name":axis.name,"frame":axis.frame,
                    "unit":axis.unit,"origin":axis.origin,"spacing":axis.spacing})).collect::<Vec<_>>(),
                "fixed":plane.fixed,"window":plane.statistics.window,"values":plane.values.as_ref(),
            }))
        }).collect::<std::collections::BTreeMap<_,_>>();
        std::fs::write(
            evidence.join("observed-planes.json"),
            serde_json::to_vec_pretty(&planes).unwrap(),
        )
        .unwrap();
        crate::app::tests::capture_native(runtime.state, &evidence.join("live-progress.png"));
    } else {
        runtime.state.shutdown();
    }
}

#[test]
#[ignore = "a real run: the middle slices of a simulated scan, aligned two ways in one job"]
fn a_run_makes_one_result_per_way_in_one_job() {
    let python = std::env::var_os("TOMOJAX_TEST_PYTHON").expect("set TOMOJAX_TEST_PYTHON");
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(directory.path(), true).unwrap());
    state.demo = crate::app::Demo::Off;
    state.startup_input = None;
    state.engine = crate::app::session::Session::local(
        Engine::spawn_through(PathBuf::from(python), &[], std::sync::Arc::new(|| {})).unwrap(),
    );
    let drive = |state: &mut AppState, done: &dyn Fn(&AppState) -> bool| {
        let until = Instant::now() + Duration::from_secs(180);
        while !done(state) {
            state.poll();
            assert!(
                Instant::now() < until,
                "real app timed out: {:?}; {:?}",
                state.model.error,
                state.model.jobs
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    };
    let settled = |state: &AppState| {
        state
            .project
            .as_ref()
            .unwrap()
            .document
            .jobs
            .iter()
            .all(|job| !job.status.active())
            && state.metadata_pending == 0
    };
    drive(&mut state, &|state| state.model.backend.ready);
    state.set_operation(
        "simulate",
        Some(&json!({"phantom":"shepp","size":16,"n_views":32,"seed":3})),
    );
    state.queue_operation("simulate").unwrap();
    drive(&mut state, &settled);
    let scan = state.project.as_ref().unwrap().document.jobs[0]
        .result
        .clone()
        .expect("the simulation made a scan");
    state.model.selected_assets.clear();
    state.model.selected_assets.insert(scan.clone());
    state.model.active_asset = Some(scan.clone());
    state.set_workspace(Workspace::Scans);
    assert_eq!(state.page_scan().map(|s| s.id.clone()), Some(scan.clone()));
    // Align two ways: the centre only, and the centre with drift.
    let recipe = &mut state.project.as_mut().unwrap().document.recipes[0];
    let align = recipe
        .steps
        .iter_mut()
        .find(|s| s.operation == "align")
        .unwrap();
    align.ways.push(studio_core::recipe::Way::new(
        "Drift",
        studio_core::recipe::Doing::Settings(json!({"fit": ["center", "translations"]})),
    ));
    state.ui.run.first = rune::TextEdit::new("4");
    let preview = state.run_preview().unwrap();
    assert_eq!((preview.planned.len(), preview.existing), (2, 0));
    state.run_action(super::scans::RunAction::Start).unwrap();
    drive(&mut state, &settled);
    let project = state.project.as_ref().unwrap();
    let run = project.document.jobs.last().unwrap();
    assert_eq!(run.operation, studio_core::recipe::RUN);
    assert_eq!(run.status, JobStatus::Completed, "{:?}", run.error);
    let lines = &run.script.as_ref().unwrap().lines;
    let opened = lines
        .iter()
        .filter(|l| l["command"]["type"] == "open")
        .count();
    assert_eq!(opened, 1, "both ways share one reading of the scan");
    assert_eq!(project.document.runs.len(), 1);
    for planned in &run.planned {
        let asset = project
            .document
            .asset(planned.asset.as_deref().expect("each way made a result"))
            .unwrap();
        assert!(asset.volume().is_some(), "{} is a volume", asset.name);
        assert_eq!(asset.parent.as_deref(), Some(scan.as_str()));
        let made = asset.made.as_ref().expect("a result keeps its record");
        assert_eq!(
            made.extent,
            studio_core::recipe::run::Extent::Middle { count: 4 }
        );
        assert_eq!(made.key(), planned.key);
    }
    // The results join the scan's table; the page stays on the scan.
    assert_eq!(state.ui.workspace, Workspace::Scans);
    assert_eq!(state.model.active_asset.as_ref(), Some(&scan));
    assert_eq!(
        state
            .scan_results(project.document.asset(&scan).unwrap())
            .len(),
        2
    );
    assert_eq!(state.model.error, None);
    // Asking again makes nothing new.
    let again = state.run_preview().unwrap();
    assert_eq!((again.planned.len(), again.existing), (0, 2));
}

#[test]
#[ignore = "a pinned centre is where every run opens the scan, and Align stops fitting it"]
fn a_pinned_centre_opens_every_run_there_and_leaves_the_fit() {
    let python = std::env::var_os("TOMOJAX_TEST_PYTHON").expect("set TOMOJAX_TEST_PYTHON");
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(directory.path(), true).unwrap());
    state.demo = crate::app::Demo::Off;
    state.startup_input = None;
    state.engine = crate::app::session::Session::local(
        Engine::spawn_through(PathBuf::from(python), &[], std::sync::Arc::new(|| {})).unwrap(),
    );
    let drive = |state: &mut AppState, done: &dyn Fn(&AppState) -> bool| {
        let until = Instant::now() + Duration::from_secs(180);
        while !done(state) {
            state.poll();
            assert!(Instant::now() < until, "timed out: {:?}", state.model.error);
            std::thread::sleep(Duration::from_millis(2));
        }
    };
    let settled = |state: &AppState| {
        state
            .project
            .as_ref()
            .unwrap()
            .document
            .jobs
            .iter()
            .all(|job| !job.status.active())
            && state.metadata_pending == 0
    };
    drive(&mut state, &|state| state.model.backend.ready);
    state.set_operation(
        "simulate",
        Some(&json!({"phantom":"shepp","size":16,"n_views":32,"seed":3})),
    );
    state.queue_operation("simulate").unwrap();
    drive(&mut state, &settled);
    let scan = state.project.as_ref().unwrap().document.jobs[0]
        .result
        .clone()
        .unwrap();
    // A scan read from a file: the simulation's own file, opened as a scan.
    state
        .project
        .as_mut()
        .unwrap()
        .document
        .asset_mut(&scan)
        .unwrap()
        .kind = "scan".into();
    state.model.selected_assets = [scan.clone()].into();
    state.model.active_asset = Some(scan.clone());
    state.refresh_model();
    state.set_workspace(Workspace::Scans);
    state.ui.run.first = rune::TextEdit::new("4");
    let recon = state.project.as_mut().unwrap().document.recipes[0]
        .steps
        .iter_mut()
        .find(|step| step.operation == "reconstruct")
        .unwrap();
    recon.ways[0].doing = studio_core::recipe::Doing::Settings(json!({"method": "fbp"}));
    let (columns, _) = crate::app::scan_facts::detector_columns(state.active_scan().unwrap())
        .expect("the detector is known");
    let column = (columns as f64 - 1.) / 2. - 1.5;
    state.pin_centre(Some(column)).unwrap();
    // The run opens the scan with the pinned centre and reconstructs it without aligning.
    state.run_action(super::scans::RunAction::Start).unwrap();
    drive(&mut state, &settled);
    let project = state.project.as_ref().unwrap();
    let run = project.document.jobs.last().unwrap();
    assert_eq!(run.status, JobStatus::Completed, "{:?}", run.error);
    let opened = &run.inputs[0].open_parameters;
    assert!(opened["geometry"]["detector_center"][0].as_f64().unwrap() > 0.);
    let asset = project.document.asset(&scan).unwrap();
    let pinned = super::scan_facts::pinned_column(asset).expect("the scan keeps its centre");
    assert!((pinned - column).abs() < 1e-9, "{pinned} {column}");
    let lines = &run.script.as_ref().unwrap().lines;
    assert!(
        lines
            .iter()
            .all(|l| l["command"]["operation"]["type"] != "align"),
        "a pinned centre leaves Align nothing to fit"
    );
    let trial = run.planned[0].asset.clone().unwrap();
    let trial_open = opened.clone();
    state.pin_centre(Some(column + 2.)).unwrap();
    state
        .run_action(super::scans::RunAction::WholeLike(trial.clone()))
        .unwrap();
    drive(&mut state, &settled);
    let project = state.project.as_ref().unwrap();
    let whole = project.document.jobs.last().unwrap();
    assert_eq!(whole.status, JobStatus::Completed, "{:?}", whole.error);
    assert_eq!(whole.inputs[0].open_parameters, trial_open);
    let volume = |id: &str| {
        let asset = project.document.asset(id).unwrap();
        assert_eq!(asset.made.as_ref().unwrap().source.open, trial_open);
        hdf5::File::open(project.resolve(&asset.path).lexical())
            .unwrap()
            .dataset("/entry/volume/data")
            .unwrap()
    };
    let band = volume(&trial);
    let full = volume(whole.planned[0].asset.as_deref().unwrap());
    assert_eq!((band.shape()[0], full.shape()[0]), (4, 16));
    assert_eq!(&band.shape()[1..], &full.shape()[1..]);
    let plane = full.shape()[1] * full.shape()[2];
    let actual = full.read_raw::<f32>().unwrap();
    let expected = band.read_raw::<f32>().unwrap();
    assert!(expected.iter().any(|v| v.abs() > 0.1));
    for (a, b) in actual[6 * plane..10 * plane].iter().zip(expected) {
        assert!((a - b).abs() < 1e-5, "whole {a}, trial {b}");
    }
}

#[test]
fn a_running_job_that_will_outlast_its_time_limit_says_so() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    let input = source(&mut state, directory.path());
    let mut job = Job::new("reconstruct", json!({"method":"fbp"}), vec![input]);
    let mut script = project::script::Script::build(&job, String::new()).unwrap();
    script.resources = Some(studio_core::resources::Resources {
        time_minutes: Some(60),
        ..Default::default()
    });
    job.script = Some(script);
    job.status = JobStatus::Running;
    // Issue 33: six minutes in, the band pass takes a minute a row: about 36 hours left.
    // Too early for a settled count of time left, but sure to outlast the limit.
    for record in [
        json!({"event":"started","schema":2,"task":1,"time":0.,"parent":null,"name":"reconstruct","label":"Rows","total":2160,"unit":"rows"}),
        json!({"event":"advanced","schema":2,"task":1,"time":120.,"done":2,"total":2160,"metrics":{},"eta":null}),
        json!({"event":"advanced","schema":2,"task":1,"time":240.,"done":4,"total":2160,"metrics":{},"eta":null}),
        json!({"event":"advanced","schema":2,"task":1,"time":360.,"done":6,"total":2160,"metrics":{},"eta":null}),
    ] {
        job.telemetry
            .apply("run", &serde_json::from_value(record).unwrap());
    }
    let project = state.project.as_ref().unwrap();
    let said = JobView::from_record(project, &job, false, false)
        .over_time_limit
        .unwrap();
    assert!(
        said.contains("About 36 h left") && said.contains("1.0 h time limit in about 54 min"),
        "{said}"
    );
    // Seconds left with 53 minutes to go is fine; so is a job with no time limit.
    job.telemetry.apply(
        "run",
        &serde_json::from_value(json!({"event":"advanced","schema":2,"task":1,"time":420.,"done":2100,"total":2160,"metrics":{},"eta":null})).unwrap(),
    );
    assert_eq!(
        JobView::from_record(project, &job, false, false).over_time_limit,
        None
    );
}

/// A connection's job last seen running, in a project opened again before Studio has heard
/// of it, reads as last seen running: Slurm may have ended it meanwhile.
#[test]
fn a_job_not_heard_of_since_the_project_opened_reads_as_last_seen() {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    let input = source(&mut state, directory.path());
    let scan = input.asset.clone();
    let mut job = Job::new("reconstruct", json!({"method":"fbp"}), vec![input]);
    let mut script = project::script::Script::build(&job, String::new()).unwrap();
    script.seen = Some(1);
    job.script = Some(script);
    job.status = JobStatus::Running;
    let id = job.id.clone();
    let project = state.project.as_mut().unwrap();
    project.document.connection = Some("Diamond".into());
    project.document.jobs.push(job);
    state.refresh_model();
    let view = |state: &AppState| {
        state
            .model
            .jobs
            .iter()
            .find(|j| j.id == id)
            .cloned()
            .unwrap()
    };
    assert_eq!(view(&state).state_label, "Last seen running");
    assert_eq!(state.model.active_jobs(), 0);
    let row = |state: &AppState| {
        state
            .model
            .assets
            .iter()
            .find(|a| a.id == scan)
            .cloned()
            .unwrap()
    };
    assert_eq!(row(&state).activity, None);
    // The same job in a project on this computer is as Studio holds it.
    state.project.as_mut().unwrap().document.connection = None;
    state.refresh_model();
    assert_eq!(view(&state).state_label, "Running");
    assert_eq!(state.model.active_jobs(), 1);
    let running = ItemActivity {
        status: JobStatus::Running,
        progress: None,
        reading: false,
    };
    assert_eq!(row(&state).activity, Some(running));
    // A job that only reads the scan's file is said to be reading it.
    let job = state
        .project
        .as_mut()
        .unwrap()
        .document
        .jobs
        .last_mut()
        .unwrap();
    job.operation = "inspect".into();
    state.refresh_model();
    let reading = ItemActivity {
        reading: true,
        ..running
    };
    assert_eq!(row(&state).activity, Some(reading));
}
