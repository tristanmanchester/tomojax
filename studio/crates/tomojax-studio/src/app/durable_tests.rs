use super::*;
use crate::project::{Job, JobStatus};
use std::process::Command;

/// Fails at once, saying what is missing, when TomoJAX could not start for the test.
fn tomojax_running(state: &AppState) {
    let backend = &state.model.backend.status;
    assert!(
        !backend.starts_with("TomoJAX stopped")
            && (state.model.backend.ready || state.model.error.is_none()),
        "TomoJAX did not start ({backend}; {:?}). Set TOMOJAX_STUDIO_PYTHON and TOMOJAX_TEST_PYTHON to a Python with tomojax installed, and build tomojax-worker with the same CARGO_TARGET_DIR.",
        state.model.error
    );
}

fn finish(state: &mut AppState, id: &str) -> Job {
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        state.poll();
        tomojax_running(state);
        let job = state
            .project
            .as_ref()
            .unwrap()
            .document
            .jobs
            .iter()
            .find(|j| j.id == id)
            .unwrap();
        if !job.status.active() {
            assert_eq!(
                job.status,
                JobStatus::Completed,
                "{}: {:?}; {:?}",
                job.operation,
                job.error,
                state.model.error
            );
            return job.clone();
        }
        assert!(
            Instant::now() < deadline,
            "{}: {:?}; {:?}; {}",
            job.operation,
            job.stage,
            state.model.error,
            state.model.backend.status
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn run(state: &mut AppState, op: &str, params: Value, assets: &[&str]) -> Job {
    let inputs = assets
        .iter()
        .map(|id| state.project.as_ref().unwrap().capture(id).unwrap())
        .collect();
    let id = state
        .capture_jobs(vec![Job::new(op, params, inputs)])
        .unwrap()
        .pop()
        .unwrap();
    finish(state, &id)
}

#[test]
#[ignore = "runs every durable operation against a real CPU executor"]
fn script_products_and_projection_roles_survive_reopening() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let python = std::env::var_os("TOMOJAX_TEST_PYTHON").unwrap();
    let raw = root.join("raw.h5");
    let make=Command::new(&python).args(["-c","import sys,h5py,numpy as n; f=h5py.File(sys.argv[1],'w'); f['exchange/data']=n.random.default_rng(7).integers(430,980,(17,5,13),dtype=n.uint16); f['exchange/theta']=n.linspace(0,180,17,endpoint=False); f.close()"]).arg(&raw).status().unwrap();
    assert!(make.success());
    let mut state = AppState::init();
    state.open_project(&root.join("project"), true).unwrap();
    let asset = Asset::input(raw.clone(), false);
    let raw_id = asset.id.clone();
    state.project.as_mut().unwrap().document.assets.push(asset);
    let open = json!({"kind":"frames","flats":1000,"darks":10,"detector":{"nu":13,"nv":5,"du":1.,"dv":1.},"geometry":{"kind":"parallel"}});
    let inspected = run(&mut state, "inspect", json!({}), &[&raw_id]);
    assert!(inspected.result.is_none());
    assert!(
        state
            .project
            .as_ref()
            .unwrap()
            .document
            .asset(&raw_id)
            .unwrap()
            .inspection
            .is_object()
    );
    let frames = run(&mut state, "open", open.clone(), &[&raw_id]);
    assert_eq!(frames.result.as_ref(), Some(&raw_id));
    let capture = state.project.as_ref().unwrap().capture(&raw_id).unwrap();
    assert_eq!(capture.kind, "frames");
    assert_eq!(capture.open_parameters, open);
    let corrected = run(&mut state, "correct", json!({"epsilon":1e-6}), &[&raw_id])
        .result
        .unwrap();
    let reopened = run(&mut state, "open", json!({"kind":"scan"}), &[&corrected])
        .result
        .unwrap();
    assert_ne!(reopened, corrected);
    let plan = run(&mut state, "plan", json!({"method":"fbp"}), &[&corrected]);
    assert!(plan.stage.contains("reconstruction_plan"));
    for (op, params) in [
        ("crop", json!({"rows":[0,4],"cols":[1,12]})),
        ("bin", json!({"binning":2})),
        ("select", json!({"views":[0,1,2,3]})),
        ("poses", json!({"poses":null})),
    ] {
        let job = run(&mut state, op, params, &[&corrected]);
        assert_eq!(
            state
                .project
                .as_ref()
                .unwrap()
                .document
                .asset(job.result.as_ref().unwrap())
                .unwrap()
                .parent
                .as_ref(),
            Some(&corrected)
        );
    }
    let params = json!({"method":"fbp","config":{"type":"FBPConfig","backend":"jax","exterior":"zero"},"grid":{"nx":12,"ny":11,"nz":5,"vx":1.,"vy":1.,"vz":1.,"vol_origin":[-5.,-5.5,-2.]}});
    let slabs = run(&mut state, "reconstruct_slabs", params.clone(), &[&raw_id]);
    assert!(slabs.result.is_some());
    let _corrected_volume = run(&mut state, "reconstruct", params, &[&corrected])
        .result
        .unwrap();
    let align = run(
        &mut state,
        "align",
        json!({"method":"joint","fit":"translations","config":{"type":"AlignConfig","levels":[1],"iterations":2,"initial_image_iterations":2,"image_iterations":2,"refine_iterations":1,"tolerance":0.,"min_iterations":1}}),
        &[&corrected],
    );
    assert!(align.result.is_some());
    let geometry = run(
        &mut state,
        "simulate",
        json!({"phantom":"sphere","geometry":"cone","size":12,"n_views":19,"seed":9}),
        &[],
    )
    .result
    .unwrap();
    let second = run(&mut state, "open", json!({"kind":"scan"}), &[&geometry])
        .result
        .unwrap();
    let combined = run(&mut state, "combine", json!({}), &[&second, &geometry]);
    assert!(combined.result.is_some());
    let original = run(
        &mut state,
        "simulate",
        json!({"size":10,"n_views":17,"geometry":"cone","seed":2}),
        &[],
    )
    .result
    .unwrap();
    let volume = run(
        &mut state,
        "reconstruct",
        json!({"method":"fbp"}),
        &[&original],
    )
    .result
    .unwrap();
    let projected = run(&mut state, "project", json!({}), &[&volume, &geometry]);
    let projected_id = projected.result.unwrap();
    let p = state.project.as_ref().unwrap();
    let image = p.resolve(&p.document.asset(&volume).unwrap().path);
    let geom = p.resolve(&p.document.asset(&geometry).unwrap().path);
    let fwd = p.document.asset(&projected_id).unwrap();
    assert_eq!(fwd.parent.as_ref(), Some(&geometry));
    assert_eq!(fwd.provenance.as_ref().unwrap().operation, "project");
    assert!(p.document.asset(&geometry).unwrap().simulated);
    assert_eq!(
        fwd.provenance.as_ref().unwrap().parameters["grid"]["nx"],
        10
    );
    let fwd_path = p.resolve(&fwd.path);
    let projected_axes =
        serde_json::to_string(&p.capture(&projected_id).unwrap().arrays["projections"].axes)
            .unwrap();
    state.shutdown();
    drop(state);
    let mut state = AppState::init();
    state.open_project(&root.join("project"), false).unwrap();
    let back = run(
        &mut state,
        "backproject",
        json!({}),
        &[&geometry, &projected_id],
    )
    .result
    .unwrap();
    let p = state.project.as_ref().unwrap();
    let back = p.document.asset(&back).unwrap();
    assert_eq!(back.parent.as_ref(), Some(&projected_id));
    assert_eq!(back.provenance.as_ref().unwrap().operation, "backproject");
    let check = Command::new(&python)
        .args([
            "-c",
            r#"
import json,sys,numpy as np,tomojax as tj
from tomojax.core.registration import volume_axes
import msgspec
v=tj.load_reconstruction(sys.argv[1])
s=tj.load_simulation(sys.argv[2]).scan
p=np.load(sys.argv[3]); b=np.load(sys.argv[4])
np.testing.assert_array_equal(p,tj.project(s.geometry,v.volume,grid=v.grid))
np.testing.assert_array_equal(b,tj.backproject(s.geometry,p))
view,v_axis,u_axis=json.loads(sys.argv[5])
np.testing.assert_array_equal(np.load(view["coordinates"]["values"]["path"]),s.angles)
for axis,pitch,count,center in [(v_axis,s.detector.dv,s.detector.nv,s.detector.center[1]),(u_axis,s.detector.du,s.detector.nu,s.detector.center[0])]:
    assert axis["coordinates"]==dict(type="uniform",spacing=pitch,origin=center-(count-1)*pitch/2)
volume=json.loads(sys.argv[6]);assert volume["shape"]==list(b.shape)
assert volume["axes"]==msgspec.json.decode(msgspec.json.encode(volume_axes(s.grid,volume["axes"][0]["unit"])))
"#,
        ])
        .arg(image.lexical())
        .arg(geom.lexical())
        .arg(fwd_path.lexical())
        .arg(p.resolve(&back.path).lexical())
        .arg(projected_axes)
        .arg(serde_json::to_string(&back.arrays["volume"]).unwrap())
        .output()
        .unwrap();
    assert!(
        check.status.success(),
        "{}",
        String::from_utf8_lossy(&check.stderr)
    );
    let save = root.join("saved.nxs");
    let files = run(&mut state, "save", json!({"path":save}), &[&volume]);
    assert!(save.is_file());
    assert_eq!(files.outputs[0].lexical(), save);
    let tiff = root.join("volume.tif");
    let exported = run(
        &mut state,
        "export",
        json!({"path":tiff, "member":"volume"}),
        &[&volume],
    );
    assert!(tiff.is_file());
    assert!(exported.outputs.iter().any(|p| p.lexical() == tiff));
    state.shutdown();
}

#[test]
fn late_receipt_is_read_after_the_scheduler_reports_interruption() {
    let tmp = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(tmp.path(), true).unwrap());
    let id = state
        .capture_jobs(vec![Job::new("simulate", json!({}), vec![])])
        .unwrap()
        .pop()
        .unwrap();
    state.jobs = JobSession::default(); // A newly connected reader.
    state.fail_job(&id, "Submit reply lost", false);
    state.job_reply(Pending::List, ResultValue::Jobs { jobs: vec![] });
    assert!(state.jobs.reads.contains_key(&id));
    assert!(state.jobs.waiting.is_empty());
    let dir = state.project.as_ref().unwrap().job_directory(&id);
    let mut row = json!({"state":"interrupted","detail":"COMPLETED","cancel_requested":false,"launcher":"slurm","directory":dir,"offset":1024});
    let read = |state: &mut AppState, offset, row: &Value| {
        state.job_reply(
            Pending::Read(id.clone(), offset),
            ResultValue::Job(Box::new(serde_json::from_value(row.clone()).unwrap())),
        )
    };
    read(&mut state, 0, &row);
    assert!(state.jobs.reads.contains_key(&id));
    row["state"] = json!("completed");
    row["receipt"] = json!({"type":"dataset","product":"simulation","path":dir.join("result/result.nxs"),"arrays":{},"manifest":{"operation":"simulate","parameters":{},"inputs":[]}});
    read(&mut state, 1024, &row);
    read(&mut state, 1024, &row);
    let p = state.project.as_ref().unwrap();
    assert_eq!(p.document.jobs[0].status, JobStatus::Completed);
    assert_eq!(p.document.assets.len(), 1);
}

#[test]
#[ignore = "pauses a real inline solve, cancels it and resumes its checkpoint"]
fn resume_a_paused_job_and_a_canceled_checkpoint() {
    resume_inline_solve(false, None);
}

#[test]
#[ignore = "quits Studio during a real inline solve, reopens the project and resumes it"]
fn resume_an_inline_checkpoint_after_quit() {
    use crate::app::connection_tests::isolated_scene;
    if let Ok(scene) = std::env::var("TOMOJAX_CONNECTION_SCENE") {
        resume_inline_solve(true, (scene == "named").then_some("Beamline"));
    } else {
        for scene in ["local", "named"] {
            isolated_scene(
                "app::durable::tests::resume_an_inline_checkpoint_after_quit",
                scene,
            );
        }
    }
}

fn wait_job(s: &mut AppState, id: &str, why: &str, predicate: impl Fn(&Job) -> bool) {
    let until = Instant::now() + Duration::from_secs(120);
    loop {
        s.poll();
        tomojax_running(s);
        let job = s
            .project
            .as_ref()
            .unwrap()
            .document
            .jobs
            .iter()
            .find(|j| j.id == id)
            .unwrap();
        if predicate(job) {
            break;
        }
        assert!(
            Instant::now() < until && job.status.active(),
            "{why}: {:?}, {:?}, {:?}",
            job.status,
            job.error,
            s.model.error
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// The user closes the window while the solve runs: the window stays open and responsive,
/// says it is saving a checkpoint, and closes by itself once the worker has finished.
fn close_while_saving(state: &mut AppState) {
    let mut tx = rune::Tx::default();
    assert!(
        state.request_close(false, &mut tx),
        "the close waits for the solve"
    );
    assert!(
        state.request_close(false, &mut tx),
        "a second close does not stack"
    );
    let (mut slowest, mut saving) = (Duration::ZERO, false);
    let until = Instant::now() + Duration::from_secs(150);
    while state.model.closing.is_some() {
        let step = Instant::now();
        state.step_closing(&mut tx);
        slowest = slowest.max(step.elapsed());
        saving |= state.model.closing.as_ref().is_some_and(|c| c.saving);
        assert!(Instant::now() < until, "the save did not finish");
        std::thread::sleep(Duration::from_millis(16));
    }
    assert!(saving, "the window said a checkpoint was being saved");
    assert!(
        slowest < Duration::from_millis(100),
        "a frame waited {slowest:?} for the worker"
    );
    let closing = Instant::now();
    state.shutdown();
    assert!(
        closing.elapsed() < Duration::from_secs(1),
        "closing waited {:?} after the save",
        closing.elapsed()
    );
}

fn resume_inline_solve(quit: bool, connection: Option<&str>) {
    let tmp = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    let project = tmp.path().join("Study");
    if let Some(name) = connection {
        use studio_core::connection::Profile;
        let profile = serde_json::from_value(json!({
            "python":std::env::var("TOMOJAX_TEST_PYTHON").unwrap(),
            "results":tmp.path(),
        }))
        .unwrap();
        Profile::save(name, None, &profile).unwrap();
        state.files.new_connection = Some(name.into());
    }
    state.open_project(&project, true).unwrap();
    if connection.is_some() {
        use crate::app::connection_tests::wait;
        wait(&mut state, "results folder", |s| s.files.listing.is_some());
        state
            .file_action(files::Action::Accept, &mut rune::Tx::default())
            .unwrap();
        wait(&mut state, "verified results folder", |s| {
            s.engine.as_ref().is_some()
        });
    }
    let scan = run(
        &mut state,
        "simulate",
        json!({"size":20,"n_views":30,"seed":7}),
        &[],
    )
    .result
    .unwrap();
    let input = state.project.as_ref().unwrap().capture(&scan).unwrap();
    let checkpoint = tmp.path().join("solve-checkpoint");
    // A solve that holds until the test stops it, so no step the test takes races its end;
    // every wait below is on the event the next step needs.
    let settings = json!({"method":"sirt","iterations":1_000_000,"checkpoint":checkpoint});
    let id = state
        .capture_jobs(vec![Job::new("reconstruct", settings, vec![input])])
        .unwrap()
        .pop()
        .unwrap();
    wait_job(&mut state, &id, "solver began", |j| {
        j.telemetry
            .tasks
            .iter()
            .any(|t| t.unit == "iterations" && t.done > 0)
    });
    let stopped = if quit {
        close_while_saving(&mut state);
        drop(state);
        state = AppState::init();
        state.open_project(&project, false).unwrap();
        JobStatus::Interrupted
    } else {
        state.control_job(&id, "pause").unwrap();
        wait_job(&mut state, &id, "paused", |j| j.status == JobStatus::Paused);
        state.control_job(&id, "resume").unwrap();
        wait_job(&mut state, &id, "resumed", |j| {
            j.status == JobStatus::Running && j.script.as_ref().is_some_and(|s| !s.pause_requested)
        });
        state.control_job(&id, "cancel").unwrap();
        JobStatus::Canceled
    };
    wait_job(&mut state, &id, "checkpoint saved", |j| {
        j.status == stopped
            && j.script
                .as_ref()
                .and_then(|s| s.checkpoint.as_ref())
                .is_some_and(|c| c.usable)
    });
    state.control_job(&id, "resume").unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let resumed = loop {
        state.poll();
        let latest = state
            .project
            .as_ref()
            .unwrap()
            .document
            .jobs
            .last()
            .unwrap();
        if latest.id != id {
            break latest;
        }
        assert!(
            Instant::now() < deadline,
            "checkpoint confirmation: {:?}",
            state.model.error
        );
        std::thread::sleep(Duration::from_millis(5));
    };
    let lines = &resumed.script.as_ref().unwrap().lines;
    assert_eq!(
        lines[1]["command"]["operation"]["checkpoint"],
        json!(checkpoint)
    );
    let resumed_id = resumed.id.clone();
    wait_job(&mut state, &resumed_id, "resumed solve running", |j| {
        j.telemetry
            .tasks
            .iter()
            .any(|t| t.unit == "iterations" && t.done > 0)
    });
    state.control_job(&resumed_id, "cancel").unwrap();
    wait_job(&mut state, &resumed_id, "resumed solve stopped", |j| {
        j.status == JobStatus::Canceled
    });
    state.shutdown();
}

#[test]
fn the_status_line_reports_a_queued_job_ending_on_the_worker() {
    let tmp = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(tmp.path(), true).unwrap());
    let id = state
        .capture_jobs(vec![Job::new("simulate", json!({}), vec![])])
        .unwrap()
        .pop()
        .unwrap();
    state.model.status = "Job queued. Editing the settings now does not change it.".into();
    let dir = state.project.as_ref().unwrap().job_directory(&id);
    let mut row = json!({"state":"running","detail":"","cancel_requested":false,"launcher":"inline","directory":dir,"offset":0});
    let read = |state: &mut AppState, row: &Value| {
        state.job_reply(
            Pending::Read(id.clone(), 0),
            ResultValue::Job(Box::new(serde_json::from_value(row.clone()).unwrap())),
        )
    };
    read(&mut state, &row);
    assert!(
        state.model.status.starts_with("Job queued"),
        "still running"
    );
    row["state"] = json!("completed");
    row["receipt"] = json!({"type":"dataset","product":"simulation","path":dir.join("result/result.nxs"),"arrays":{},"manifest":{"operation":"simulate","parameters":{},"inputs":[]}});
    read(&mut state, &row);
    assert_eq!(state.model.status, "Simulation complete");
}

#[test]
#[ignore = "closes Studio during a real inline solve that has no checkpoint"]
fn closing_during_a_solve_without_a_checkpoint_stops_it_promptly() {
    let tmp = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.open_project(&tmp.path().join("Study"), true).unwrap();
    let scan = run(
        &mut state,
        "simulate",
        json!({"size":20,"n_views":30,"seed":7}),
        &[],
    )
    .result
    .unwrap();
    let input = state.project.as_ref().unwrap().capture(&scan).unwrap();
    // A solve that holds until it is stopped, with no checkpoint to save.
    let settings = json!({"method":"sirt","iterations":1_000_000});
    let id = state
        .capture_jobs(vec![Job::new("reconstruct", settings, vec![input])])
        .unwrap()
        .pop()
        .unwrap();
    wait_job(&mut state, &id, "solver began", |j| {
        j.telemetry
            .tasks
            .iter()
            .any(|t| t.unit == "iterations" && t.done > 0)
    });
    let mut tx = rune::Tx::default();
    assert!(state.request_close(false, &mut tx));
    let started = Instant::now();
    let mut slowest = Duration::ZERO;
    while state.model.closing.is_some() {
        let step = Instant::now();
        state.step_closing(&mut tx);
        slowest = slowest.max(step.elapsed());
        assert!(
            !state.model.closing.as_ref().is_some_and(|c| c.saving),
            "no checkpoint is being saved"
        );
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "stopping took too long"
        );
        std::thread::sleep(Duration::from_millis(16));
    }
    assert!(
        slowest < Duration::from_millis(100),
        "a frame waited {slowest:?}"
    );
    eprintln!("stopped in {:?}", started.elapsed());
    state.shutdown();
}
