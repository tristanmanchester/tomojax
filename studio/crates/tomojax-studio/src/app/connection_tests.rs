//! Drive the project owner, file dialogs and viewer against the real worker.
//! The child process has its own catalog, preferences and stdio relay.
use super::{
    files::{Action, Panel, Purpose},
    *,
};
use rune::Tx;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;
use studio_core::{
    connection::{Owner, Profile, State},
    engine::WorkerCommand,
    worker_path::WorkerPath,
};

fn executable(path: &Path, script: &str) {
    fs::write(path, script).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}
pub(super) fn wait(state: &mut AppState, why: &str, done: impl Fn(&AppState) -> bool) {
    let until = Instant::now() + Duration::from_secs(35);
    while !done(state) {
        state.poll();
        assert!(
            Instant::now() < until,
            "{why}: {} {:?} {:?} jobs {:?} live {:?} {:?}",
            state.connection_status(),
            state.model.error,
            state.executor_run(),
            state
                .model
                .jobs
                .iter()
                .map(|j| (j.status, j.stage.as_str()))
                .collect::<Vec<_>>(),
            (
                state.live.loading(),
                state.live.error(),
                state.live.frame().map(|f| &f.info.job)
            ),
            state.model.validation
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}
/// The person runs in the session, which asks for one once the connection can start it.
fn ask_session(state: &mut AppState) {
    let until = Instant::now() + Duration::from_secs(60);
    while state
        .session_waiting()
        .is_none_or(|w| w == session::SessionWait::Idle)
    {
        assert!(Instant::now() < until, "no session was asked for");
        state.poll();
        state.want_session();
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn snap(state: AppState, name: &str) {
    let (out, size, scale): (PathBuf, String, String) =
        serde_json::from_str(&std::env::var("TOMOJAX_CONNECTION_CAPTURES").unwrap()).unwrap();
    tests::capture_native_viewport(state, &out.join(format!("{name}.png")), &size, &scale);
}

fn scan(path: &Path, offset: f32) {
    let file = hdf5::File::create(path).unwrap();
    let group = file.create_group("entry").unwrap();
    let data = group
        .new_dataset::<f32>()
        .shape([8, 96, 128])
        .create("projections")
        .unwrap();
    let values: Vec<_> = (0..8 * 96 * 128).map(|i| offset + i as f32).collect();
    data.write_raw(&values).unwrap();
}

#[test]
#[ignore = "drives the native worker through tools/slowlink.py with an isolated profile"]
fn named_project_reads_and_reconnects() {
    if let Ok(root) = std::env::var("TOMOJAX_CONNECTION_FIXTURE") {
        exercise(
            Path::new(&root),
            &std::env::var("TOMOJAX_CONNECTION_SCENE").unwrap_or_default(),
        );
        return;
    }
    let scenes: Vec<&str> = if std::env::var_os("TOMOJAX_CONNECTION_CAPTURES").is_some() {
        vec![
            "connections",
            "editor",
            "connect",
            "prompt-trust",
            "prompt-password",
            "prompt-passphrase",
            "prompt-code",
            "prompt-retry",
            "prompt-changed",
            "ssh-login",
            "ssh-needs-login",
            "ssh-worker-version",
            "ssh-platform-error",
            "ssh-upload-error",
            "ssh-discover",
            "ssh-environment",
            "ssh-install",
            "ssh-install-error",
            "connecting",
            "closed",
            "reopen-needs-login",
            "login-needed",
            "logging-in",
            "blocked",
            "blocked-project",
            "results-unanswered",
            "results-checking",
            "results-unusable",
            "prepare-empty",
            "results",
            "browser",
            "copy-to",
            "copy-from",
            "starting",
            "connected",
            "resources-workstation",
            "executor-stopped",
            "not-live",
            "reconnected",
            "other-data",
        ]
    } else {
        vec![""]
    };
    capture_scenes(&scenes, |scene| {
        isolated_scene(
            "app::connection_tests::named_project_reads_and_reconnects",
            scene,
        );
    });
}

// Each child has its own worker, project, profile and screenshot. Leave CPU
// capacity for its Python executor and bound the number of live GPU renderers.
fn capture_scenes(scenes: &[&str], capture: impl Fn(&str) + Sync) {
    let workers =
        std::thread::available_parallelism().map_or(1, |cpus| cpus.get().div_ceil(4).min(4));
    for batch in scenes.chunks(workers) {
        std::thread::scope(|scope| {
            for scene in batch {
                scope.spawn(|| capture(scene));
            }
        });
    }
}

pub(super) fn isolated_scene(test: &str, scene: &str) {
    let root = tempfile::tempdir().unwrap();
    let project_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()
        .unwrap();
    let worker = WorkerCommand::binary().unwrap();
    assert!(
        worker.is_file(),
        "{} is missing: build it first with `cargo build --locked -p tomojax-worker` and the same CARGO_TARGET_DIR",
        worker.display()
    );
    let python = std::env::var_os("TOMOJAX_TEST_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| project_dir.join(".venv/bin/python"));
    let mut child = Command::new(std::env::current_exe().unwrap());
    if scene.starts_with("ssh-") {
        child.env("HOME", root.path());
    }
    let status = child
        .args(["--exact", test, "--include-ignored", "--nocapture"])
        .env(
            "PATH",
            format!(
                "{}:{}",
                root.path().display(),
                std::env::var("PATH").unwrap()
            ),
        )
        .env("XDG_RUNTIME_DIR", root.path())
        .env("TOMOJAX_CONNECTION_FIXTURE", root.path())
        .env("TOMOJAX_CONNECTION_SCENE", scene)
        .env("XDG_CONFIG_HOME", root.path().join("config"))
        .env("TOMOJAX_TEST_WORKER", worker)
        .env(
            "TOMOJAX_TEST_SLOWLINK",
            project_dir.join("tools/slowlink.py"),
        )
        // This computer's TomoJAX is the test interpreter too.
        .env("TOMOJAX_STUDIO_PYTHON", &python)
        .env("TOMOJAX_TEST_PYTHON", python)
        .env_remove("TOMOJAX_STUDIO_INPUT")
        .env("JAX_PLATFORMS", "cpu")
        .status()
        .unwrap();
    assert!(status.success(), "scene {scene}");
}

fn exercise(root: &Path, scene: &str) {
    if results::SCENES.contains(&scene) {
        return results::exercise(root, scene);
    }
    let data = root.join("Beamline scans");
    fs::create_dir(&data).unwrap();
    let source = data.join("rotation.nxs");
    scan(&source, 0.);
    let fallback = root.join("Processing");
    fs::create_dir(&fallback).unwrap();
    let python = std::env::var("TOMOJAX_TEST_PYTHON").unwrap();
    let launcher = root.join("allocation");
    executable(
        &launcher,
        "#!/bin/sh\necho $$ > \"$TOMOJAX_CONNECTION_FIXTURE/allocation.pid\"\nwhile test ! -f \"$TOMOJAX_CONNECTION_FIXTURE/allocated\"; do sleep .05; done\nexec \"$@\"\n",
    );
    let mut settings = json!({"python":python,"session":launcher,"results":fallback});
    if scene == "resources-workstation" {
        settings["jobs"] = json!("process");
        executable(
            &root.join("nvidia-smi"),
            "#!/bin/sh\necho 'GPU 0: Lab GPU (UUID: GPU-a)'\n",
        );
    }
    let profile: Profile = serde_json::from_value(settings).unwrap();
    Profile::save("Beamline", None, &profile).unwrap();
    let mut state = AppState::init();
    let mut tx = Tx::default();
    if scene.starts_with("prompt-") {
        return login::exercise(state, &mut tx, root, scene);
    }
    if scene.starts_with("ssh-") {
        exercise_connect(state, &mut tx, root, scene);
        return;
    }
    if matches!(scene, "connections" | "editor" | "connect") {
        state
            .file_action(Action::Connections(true), &mut tx)
            .unwrap();
        if scene == "connect" {
            state.file_action(Action::NewConnection, &mut tx).unwrap();
        }
        if scene == "editor" {
            // A saved connection can be removed, and only after a second press.
            Profile::save("Old cluster", None, &profile).unwrap();
            state
                .file_action(Action::Edit(Some("Old cluster".into())), &mut tx)
                .unwrap();
            state.file_action(Action::Remove(false), &mut tx).unwrap();
            assert!(Profile::catalog().unwrap().contains_key("Old cluster"));
            state.file_action(Action::Remove(true), &mut tx).unwrap();
            assert!(!Profile::catalog().unwrap().contains_key("Old cluster"));
            assert_eq!(state.files.names, ["Beamline"]);
            state
                .file_action(Action::Edit(Some("Beamline".into())), &mut tx)
                .unwrap();
            state.files.advanced = true;
            state.file_action(Action::Remove(false), &mut tx).unwrap();
        }
        return snap(state, scene);
    }
    let local = root.join("Mount review");
    state.files.new_connection = Some("Beamline".into());
    state.open_project(&local, true).unwrap();
    assert!(!local.join("inputs").exists());
    let relay = root.join("relay");
    executable(
        &relay,
        r#"#!/bin/sh
echo $$ > "$TOMOJAX_CONNECTION_FIXTURE/relay.pid"
case "$TOMOJAX_CONNECTION_SCENE" in
login-needed|logging-in|reopen-needs-login) if test "$3" = --login; then sleep 5; else exit 3; fi ;;
blocked|blocked-project) echo 'Studio couldn'"'"'t copy its helper program to Beamline: disk quota exceeded. Free space in ~/.cache/tomojax on Beamline, or make it writable, then try again.' >&2; exit 5 ;;
esac
exec "$TOMOJAX_TEST_PYTHON" "$TOMOJAX_TEST_SLOWLINK" -- "$TOMOJAX_TEST_WORKER" "$@"
"#,
    );
    state.engine = session::Session::Named {
        owner: Box::new(Owner::new(
            relay,
            "Beamline".into(),
            &["project_results", "list", "fetch"],
            state.wake.clone(),
        )),
        verified: false,
    };
    state.poll();
    match scene {
        "connecting" => return snap(state, scene),
        "closed" => {
            state.engine.owner_mut().unwrap().close();
            return snap(state, scene);
        }
        "blocked" | "blocked-project" | "login-needed" | "reopen-needs-login" | "logging-in" => {
            wait(&mut state, "transport state", |s| {
                matches!(
                    s.connection_state(),
                    Some(State::Blocked | State::LoginNeeded)
                )
            });
            if scene == "reopen-needs-login" {
                assert!(state.model.error.is_none() && state.connection_problem().is_none());
                // The bar across the project leads with logging in, not with adding scans. An
                // expired login is the next step, not a failure.
                let mut rt = rune::Runtime::new(
                    state,
                    crate::ui::view,
                    (1440., 900.),
                    rune::Env::new(false, 1.),
                );
                rt.frame(0.);
                let shown = |key: &str| rt.elements().iter().any(|e| e.key.as_deref() == Some(key));
                assert!(shown("connection-next") && shown("next-login"));
                assert!(!shown("connection-failure"));
                assert!(
                    rt.elements()
                        .iter()
                        .filter_map(|e| e.text.as_deref())
                        .any(|text| text == "Log in to Beamline to use this project's scans.")
                );
                return snap(rt.state, scene);
            }
            if scene == "blocked-project" {
                let mut rt = rune::Runtime::new(
                    state,
                    crate::ui::view,
                    (1440., 900.),
                    rune::Env::new(false, 1.),
                );
                rt.frame(0.);
                assert!(
                    rt.elements()
                        .iter()
                        .filter_map(|e| e.text.as_deref())
                        .any(|text| text.contains(
                            "couldn't copy its helper program to Beamline: disk quota exceeded"
                        ) && text.contains("Free space"))
                );
                // A refusal is a failure: an alert, unlike a login that only expired.
                assert!(
                    rt.elements().iter().any(
                        |e| e.key.as_deref() == Some("connection-failure") && e.role == "alert"
                    )
                );
                return snap(rt.state, scene);
            }
            if scene == "logging-in" {
                state.file_action(Action::Login, &mut tx).unwrap();
            }
            state
                .file_action(Action::Connections(false), &mut tx)
                .unwrap();
            return snap(state, scene);
        }
        _ => {}
    }
    wait(&mut state, "results question", |s| {
        s.files.listing.is_some()
    });
    assert_eq!(
        state.files.listing.as_ref().unwrap().path.lexical(),
        fallback
    );
    state.files.first_scan = Some((WorkerPath::from(source.as_path()), false));
    state.choose_results().unwrap();
    wait(&mut state, "writable suggestion", |s| {
        s.files.listing.is_some()
    });
    assert_eq!(state.files.listing.as_ref().unwrap().path.lexical(), data);
    if scene == "results" {
        return snap(state, scene);
    }
    fs::set_permissions(&data, fs::Permissions::from_mode(0o555)).unwrap();
    state.choose_results().unwrap();
    wait(&mut state, "read-only suggestion", |s| {
        s.files.listing.is_some()
    });
    assert_eq!(
        state.files.listing.as_ref().unwrap().path.lexical(),
        fallback
    );
    fs::set_permissions(&data, fs::Permissions::from_mode(0o755)).unwrap();
    let header = data.join("scan.xtekct");
    fs::write(&header, "[XTekCT]").unwrap();
    state.files.first_scan = Some((header.as_path().into(), false));
    state.ui.import_copy = true;
    state.choose_results().unwrap();
    wait(&mut state, "managed folder suggestion", |s| {
        s.files.listing.is_some()
    });
    assert_eq!(
        state.files.listing.as_ref().unwrap().path.lexical(),
        fallback
    );
    state.ui.import_copy = false;
    state.files.first_scan = Some((source.as_path().into(), false));
    state.file_action(Action::Accept, &mut tx).unwrap();
    wait(
        &mut state,
        "lossless projection during executor startup",
        |s| s.imaging.plane(4).is_some_and(|p| p.lossless),
    );
    assert!(!state.model.backend.ready);
    // The scan opens on its Scans page, with no session until something asks to compute.
    assert_eq!(state.ui.workspace, Workspace::Scans);
    assert!(state.run_preview().is_ok());
    assert!(!root.join("allocation.pid").exists());
    ask_session(&mut state);
    assert_eq!(state.imaging.plane(4).unwrap().values[1], 1.);
    assert!(local.join(project::MANIFEST).is_file());
    if scene == "starting" {
        return snap(state, scene);
    }
    state.files.panel = Panel::Browser(Purpose::Browse);
    state
        .file_action(Action::List(Some(data.as_path().into())), &mut tx)
        .unwrap();
    wait(&mut state, "file browser", |s| s.files.listing.is_some());
    let entries = &state.files.listing.as_ref().unwrap().entries;
    let size = entries
        .iter()
        .find(|e| e.name == "rotation.nxs" && e.hdf5)
        .unwrap()
        .size;
    if scene == "browser" {
        return snap(state, scene);
    }
    state
        .file_action(Action::Select(source.as_path().into(), size), &mut tx)
        .unwrap();
    let destination = root.join("Downloaded rotation.nxs");
    state = transfer(
        state,
        Action::Download,
        &destination,
        "Copy to this computer",
    );
    assert_eq!(fs::read(&source).unwrap(), fs::read(&destination).unwrap());
    // The copy's line offers to show the file it made on this computer.
    assert!(matches!(
        &state.files.transfer,
        Some(Ok((_, Some(local)))) if *local == destination
    ));
    if scene == "copy-to" {
        return snap(state, scene);
    }
    let duplicate = data.join(destination.file_name().unwrap());
    state = transfer(
        state,
        Action::Upload,
        &destination,
        "Copy from this computer",
    );
    assert_eq!(fs::read(&duplicate).unwrap(), fs::read(&source).unwrap());
    if scene == "copy-from" {
        return snap(state, scene);
    }
    let files = state.file_reads().unwrap();
    assert!(
        files
            .download(&source.as_path().into(), size, &destination)
            .is_err()
    );
    assert!(
        files
            .upload(&destination, &duplicate.as_path().into())
            .is_err()
    );
    state.files.close_browser();
    if scene == "executor-stopped" {
        let shown = |s: &AppState| {
            s.model
                .planes
                .get(&PlaneKind::Projection)
                .is_some_and(|p| p.available && p.count > 0)
        };
        wait(&mut state, "projection on screen", shown);
        let pid = fs::read_to_string(root.join("allocation.pid")).unwrap();
        assert!(
            Command::new("kill")
                .args(["-TERM", pid.trim()])
                .status()
                .unwrap()
                .success()
        );
        wait(&mut state, "executor stopped", |s| {
            matches!(
                s.executor_run(),
                session::ExecutorRun::Stopped(_) | session::ExecutorRun::Failed(_)
            )
        });
        assert!(
            shown(&state),
            "the projection stays on screen when TomoJAX stops"
        );
        return snap(state, scene);
    }
    fs::write(root.join("allocated"), []).unwrap();
    wait(&mut state, "executor ready", |s| s.model.backend.ready);
    if scene == "resources-workstation" {
        assert_eq!(state.launcher(), Some("process"));
        wait(&mut state, "workstation discovery", |s| {
            s.resources
                .site
                .as_ref()
                .is_some_and(|site| site.devices.len() == 1 && site.partitions.is_none())
        });
        state.set_workspace(Workspace::Reconstruct);
        assert!(state.job_resources("reconstruct").unwrap().is_none());
        return snap(state, scene);
    }
    if scene == "connected" {
        return snap(state, scene);
    }
    state.dispatch(UiAction::SetProjectionIndex(5), &mut tx);
    let previous = state.imaging.plane(4).map(|p| p.id);
    let pid = fs::read_to_string(root.join("relay.pid")).unwrap();
    assert!(
        Command::new("kill")
            .args(["-TERM", pid.trim()])
            .status()
            .unwrap()
            .success()
    );
    wait(&mut state, "relay drop", |s| {
        matches!(s.connection_state(), Some(State::Waiting(_)))
    });
    let lost = Instant::now();
    if scene == "not-live" {
        return snap(state, scene);
    }
    scan(&source, 1_000_000.);
    wait(&mut state, "new worker and requested projection", |s| {
        if s.data_offline() {
            return false;
        }
        s.imaging.plane(4).is_some_and(|p| {
            if p.lossless {
                assert!(
                    p.values[0] >= 1_000_000.,
                    "a previous connection's data appeared"
                );
            }
            p.lossless && p.index == 5
        })
    });
    let plane = state.imaging.plane(4).unwrap();
    assert_ne!(Some(plane.id), previous);
    assert_eq!(plane.values[0], 1_000_000. + 5. * 96. * 128.);
    eprintln!(
        "Reconnected to the requested lossless plane in {:.3} s",
        lost.elapsed().as_secs_f64()
    );
    if scene == "reconnected" {
        return snap(state, scene);
    }
    if scene.is_empty() {
        exercise_copied_scan(&mut state, root, &python);
    }
    let project = state.project.as_ref().unwrap();
    let results = project.document.results.clone().unwrap();
    let marker = results.join(&format!(".tomojax-project-{}", project.document.id));
    fs::remove_file(marker.lexical()).unwrap();
    state.shutdown();
    drop(state);
    let mut reopened = AppState::init();
    reopened.open_project(&local, false).unwrap();
    wait(&mut reopened, "wrong-machine refusal", |s| {
        s.model
            .error
            .as_ref()
            .is_some_and(|e| e.contains("no results folder for this project"))
    });
    assert!(reopened.engine.as_ref().is_none());
    assert!(reopened.imaging.plane(4).is_none());
    if scene == "other-data" {
        return snap(reopened, scene);
    }
    reopened.shutdown();
}

fn transfer(state: AppState, action: Action, answer: &Path, title: &str) -> AppState {
    let mut rt = rune::Runtime::new(
        state,
        crate::ui::view,
        (1440., 900.),
        rune::Env::new(false, 1.),
    );
    rt.update(|s, tx| s.file_action(action, tx).unwrap());
    rt.frame(0.);
    assert_eq!(rt.file_dialog().unwrap().1.title, title);
    rt.resolve_file_dialog(Some(answer.to_owned())).unwrap();
    rt.frame(0.1);
    wait(&mut rt.state, title, |s| {
        s.local_tasks.is_empty() && !s.files.loading
    });
    assert!(
        rt.state.files.transfer.is_some(),
        "{:?}",
        rt.state.model.error
    );
    rt.state
}

fn exercise_copied_scan(state: &mut AppState, root: &Path, python: &str) {
    let valid = root.join("synthetic.nxs");
    let output = Command::new(python).args(["-c", "import sys, tomojax as tj; tj.save(sys.argv[1], tj.simulate('shepp', size=16, n_views=24, seed=1).scan)"]).arg(&valid).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let tx = &mut Tx::default();
    state.ui.import_copy = true;
    state.files.panel = Panel::Browser(Purpose::Import);
    state
        .file_action(Action::List(Some(valid.as_path().into())), tx)
        .unwrap();
    wait(state, "choose scan to copy", |s| s.files.selected.is_some());
    state.file_action(Action::Accept, tx).unwrap();
    wait(state, "managed scan", |s| {
        s.model
            .active_asset
            .as_ref()
            .and_then(|id| s.project.as_ref()?.document.asset(id))
            .is_some_and(|a| a.managed && !a.arrays.is_empty())
    });
    let id = state.model.active_asset.clone().unwrap();
    let project = state.project.as_ref().unwrap();
    let stored = &project.document.asset(&id).unwrap().path;
    assert!(stored.lexical().starts_with("inputs"));
    assert_eq!(
        fs::read(&valid).unwrap(),
        fs::read(project.resolve(stored).lexical()).unwrap()
    );
    state.files.panel = Panel::Browser(Purpose::Relink(id.clone(), false));
    state
        .file_action(Action::List(Some(valid.as_path().into())), tx)
        .unwrap();
    wait(state, "choose replacement", |s| s.files.selected.is_some());
    state.file_action(Action::Accept, tx).unwrap();
    wait(state, "relinked scan", |s| s.metadata_pending == 0);
    assert_eq!(
        state
            .project
            .as_ref()
            .unwrap()
            .document
            .asset(&id)
            .unwrap()
            .path
            .lexical(),
        valid
    );
    state.set_operation("inspect", None);
    state.queue_operation("inspect").unwrap();
    wait(state, "inspection", |s| {
        s.project
            .as_ref()
            .unwrap()
            .document
            .jobs
            .last()
            .is_some_and(|j| !j.status.active())
    });
    let project = state.project.as_ref().unwrap();
    assert_eq!(
        project.document.jobs.last().unwrap().status,
        project::JobStatus::Completed
    );
    assert_eq!(
        project.document.asset(&id).unwrap().inspection["projection"]["found"],
        true
    );
}

#[test]
#[ignore = "real slow link with a held fake Slurm allocation; TOMOJAX_TEST_BATCH_GPU exercises CUDA"]
fn batch_jobs_reconnect_with_the_session_executor_queued() {
    if let Ok(root) = std::env::var("TOMOJAX_BATCH_FIXTURE") {
        return batch_reconnect(Path::new(&root));
    }
    if std::env::var_os("TOMOJAX_CONNECTION_CAPTURES").is_some() {
        capture_scenes(
            &[
                "resources-queue",
                "session-entry",
                "session-starting",
                "session-resources",
                "session-restarting",
                "session-restart",
                "session-gpu",
                "resources-cpu",
                "resources-gpu",
                "resources-refusal",
                "resources-many",
                "queued",
                "running",
                "finished",
                "failed",
                "interrupted",
                "unknown",
                "cancelled",
            ],
            batch_child,
        );
    } else {
        batch_child("");
    }
}

fn batch_child(scene: &str) {
    let root = tempfile::tempdir().unwrap();
    let tools = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tomojax-jobs/tests/slurm");
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()
        .unwrap();
    let status = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "app::connection_tests::batch_jobs_reconnect_with_the_session_executor_queued",
            "--ignored",
            "--nocapture",
        ])
        .env("JAX_PLATFORMS", "cpu")
        .env("TOMOJAX_BATCH_SCENE", scene)
        .env("TOMOJAX_BATCH_FIXTURE", root.path())
        .env("FAKE_SLURM", root.path().join("slurm"))
        .env(
            "PATH",
            std::env::join_paths(
                [tools]
                    .into_iter()
                    .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
            )
            .unwrap(),
        )
        .env("TOMOJAX_TEST_WORKER", WorkerCommand::binary().unwrap())
        .env("TOMOJAX_TEST_SLOWLINK", repo.join("tools/slowlink.py"))
        .env("TOMOJAX_TEST_PYTHON", repo.join(".venv/bin/python"))
        .env("XDG_CONFIG_HOME", root.path().join("config"))
        .env_remove("TOMOJAX_STUDIO_INPUT")
        .status()
        .unwrap();
    assert!(status.success());
}

fn batch_reconnect(root: &Path) {
    let python = std::env::var_os("TOMOJAX_TEST_PYTHON").unwrap();
    let gpu = std::env::var_os("TOMOJAX_TEST_BATCH_GPU").is_some();
    let batch = root.join("slurm");
    fs::create_dir(&batch).unwrap();
    fs::write(batch.join("hold"), "").unwrap();
    let scene = std::env::var("TOMOJAX_BATCH_SCENE").unwrap_or_default();
    fs::write(
        batch.join("partitions"),
        "compute*|up|(null)\ngpu|up|gpu:a100:4\n",
    )
    .unwrap();
    for name in ["allow-compute-cpu", "allow-gpu-cpu", "allow-gpu-gpu"] {
        fs::write(batch.join(name), "").unwrap();
    }
    if scene == "resources-many" {
        // A site with more partitions than the list shows at once, one of them with a
        // shorter time limit than the job asks for.
        let mut lines = String::from("compute*|up|(null)\ngpu|up|gpu:a100:4\n");
        for name in [
            "debug",
            "short",
            "long",
            "highmem",
            "interactive",
            "viz",
            "a100",
            "h100",
            "tomography",
            "bigmem",
            "preempt",
            "express",
            "test",
        ] {
            let gres = if matches!(name, "viz" | "a100" | "h100" | "tomography") {
                "gpu:a100:2"
            } else {
                "(null)"
            };
            let limit = if name == "tomography" {
                "02:00:00"
            } else {
                "1-00:00:00"
            };
            lines.push_str(&format!("{name}|up|{gres}|32|65536|{limit}|01:00:00\n"));
            fs::write(batch.join(format!("allow-{name}-cpu")), "").unwrap();
            fs::write(batch.join(format!("allow-{name}-gpu")), "").unwrap();
        }
        fs::write(batch.join("partitions"), lines).unwrap();
    }
    fs::write(batch.join("partition-details"),"PartitionName=compute DefMemPerCPU=2048 MaxMemPerNode=65536\nPartitionName=gpu DefMemPerNode=8192 MaxMemPerNode=65536\n").unwrap();
    let session = root.join("session");
    executable(
        &session,
        r#"#!/bin/sh
while test -f "$TOMOJAX_BATCH_FIXTURE/hold-session"; do sleep .05; done
export JAX_PLATFORMS=cpu
exec "$@"
"#,
    );
    let interpreter = root.join("python");
    executable(
        &interpreter,
        r#"#!/bin/sh
if test -n "$SLURM_JOB_ID" && test -n "$TOMOJAX_TEST_BATCH_GPU"; then export JAX_PLATFORMS=cuda,cpu; fi
exec "$TOMOJAX_TEST_PYTHON" "$@"
"#,
    );
    let relay = root.join("relay");
    executable(
        &relay,
        r#"#!/bin/sh
exec "$TOMOJAX_TEST_PYTHON" "$TOMOJAX_TEST_SLOWLINK" -- "$TOMOJAX_TEST_WORKER" "$@"
"#,
    );
    let data = root.join("worker");
    fs::create_dir(&data).unwrap();
    let profile = serde_json::from_value(
        json!({"jobs":"slurm","python":interpreter,"session":session,"results":data, "sbatch":"-p compute -c 4 --mem=16G --time=00:30:00 --account=beamtime"}),
    )
    .unwrap();
    Profile::save("Batch", None, &profile).unwrap();
    let raw = data.join("Sphere scan.nxs");
    assert!(Command::new(python).args(["-c","import sys,tomojax as tj; tj.save(sys.argv[1],tj.simulate('sphere',size=16,n_views=24,seed=2).scan)"]).arg(&raw).env("JAX_PLATFORMS","cpu").status().unwrap().success());
    let project = root.join("Reconstruction study");
    let open = |create| {
        let mut state = AppState::init();
        if create {
            state.files.new_connection = Some("Batch".into());
        }
        state.open_project(&project, create).unwrap();
        state.engine = session::Session::Named {
            owner: Box::new(Owner::new(
                relay.clone(),
                "Batch".into(),
                &["submit", "job", "jobs", "job_control"],
                state.wake.clone(),
            )),
            verified: false,
        };
        state
    };
    if scene == "session-starting" {
        // The session's launcher holds TomoJAX back; files work meanwhile.
        fs::write(root.join("hold-session"), "").unwrap();
    }
    let mut state = open(true);
    wait(&mut state, "results folder", |s| s.files.listing.is_some());
    state.files.first_scan = Some((raw.as_path().into(), false));
    state
        .file_action(Action::Accept, &mut Tx::default())
        .unwrap();
    ask_session(&mut state);
    if scene == "session-starting" {
        wait(&mut state, "session starting", |s| {
            s.session_waiting() == Some(session::SessionWait::Starting)
                && s.model.selection_count() > 0
        });
        return snap(state, &scene);
    }
    wait(&mut state, "session CPU and input", |s| {
        s.model.backend.ready && s.current_form_input().is_some_and(|i| !i.arrays.is_empty())
    });
    let config = if gpu { "cuda" } else { "jax" };
    state.set_workspace(Workspace::Reconstruct);
    state.set_operation(
        "reconstruct",
        Some(&json!({"method":"fbp","config":{"type":"FBPConfig","backend":config}})),
    );
    if gpu {
        wait(&mut state, "hardware checked on the job", |s| {
            s.model.validation.phase == validation::Phase::Unavailable
                && s.model.validation.message.contains("job starts")
        });
    }
    wait(&mut state, "site inventory", |s| s.resources.site.is_some());
    if scene == "resources-queue" {
        return snap(state, &scene);
    }
    if scene == "session-gpu" {
        // The fixture runs TomoJAX on the CPU; the name stands in for a GPU's to show how
        // the status line reads on one.
        state.model.backend.device = "NVIDIA A100-SXM4-80GB".into();
        return snap(state, &scene);
    }
    if scene == "session-entry" {
        state
            .file_action(Action::Connections(false), &mut Tx::default())
            .unwrap();
        return snap(state, &scene);
    }
    state.edit_job_resources("reconstruct");
    if gpu {
        state.choose_partition("gpu".into());
        state.resources.editor.fields[0] = rune::TextEdit::new("1");
    }
    state.resources.editor.fields[3] = rune::TextEdit::new("0.05");
    let queued = |s: &AppState, id: &str| {
        s.project.as_ref().unwrap().document.jobs.iter().any(|j| {
            j.id == id
                && j.status == project::JobStatus::Queued
                && j.script.as_ref().and_then(|s| s.launcher.as_deref()) == Some("slurm")
        })
    };
    if matches!(scene.as_str(), "session-restart" | "session-restarting") {
        // The new session waits in the Slurm queue; the status line says so.
        fs::write(batch.join("hold-session"), "").unwrap();
        state.edit_session_resources();
        state.choose_partition("gpu".into());
        state.resources.editor.fields[0] = rune::TextEdit::new("1");
        state.confirm_resources(&mut Tx::default());
        if scene == "session-restarting" {
            return snap(state, &scene);
        }
        wait(&mut state, "new session queued", |s| {
            matches!(s.session_waiting(), Some(session::SessionWait::Queued(_)))
                && s.resources.editor.target.is_none()
        });
        return snap(state, &scene);
    }
    if scene == "resources-many" {
        state.choose_partition("tomography".into());
        state.resources.editor.fields[3] = rune::TextEdit::new("4");
        return snap(state, &scene);
    }
    if scene == "session-resources" {
        state.edit_session_resources();
        state.choose_partition("gpu".into());
        state.resources.editor.fields[0] = rune::TextEdit::new("1");
        return snap(state, &scene);
    }
    if scene.starts_with("resources-") {
        if scene != "resources-cpu" {
            state.choose_partition("gpu".into());
            state.resources.editor.fields[0] =
                rune::TextEdit::new(if scene == "resources-refusal" {
                    "5"
                } else {
                    "2"
                });
        }
        if scene == "resources-refusal" {
            // Five GPUs on a four-GPU node: the GPU count is the field marked.
            let mut rt = rune::Runtime::new(
                state,
                crate::ui::view,
                (1440., 900.),
                rune::Env::new(false, 1.),
            );
            rt.frame(0.);
            let keys: Vec<_> = rt.elements().iter().filter_map(|e| e.key.clone()).collect();
            assert!(keys.iter().any(|k| k == "resource-0-refused"), "{keys:?}");
            assert!(!keys.iter().any(|k| k == "resource-3-refused"));
            return snap(rt.state, &scene);
        }
        return snap(state, &scene);
    }
    if scene.is_empty() {
        // The reconnect workflow below follows one operation's job.
        state.resources.editor.fields[2] = rune::TextEdit::new("7.5");
        state.confirm_resources(&mut Tx::default());
    } else {
        // What a person queues: a run of the scan's recipe over the whole scan, from its page.
        // Its one way is long enough, in the running scenes, to still run when its first
        // solver preview arrives; the capture cancels it afterwards.
        let reconstruct = if matches!(scene.as_str(), "running" | "interrupted") {
            ("SIRT", json!({"method":"sirt","iterations":360000}))
        } else {
            (
                "FBP",
                json!({"method":"fbp","config":{"type":"FBPConfig","backend":config}}),
            )
        };
        let recipe = studio_core::recipe::Recipe {
            id: project::new_id("recipe"),
            name: "Queued reconstruction".into(),
            steps: vec![studio_core::recipe::RecipeStep::new(
                "reconstruct",
                vec![studio_core::recipe::Way::new(
                    reconstruct.0,
                    studio_core::recipe::Doing::Settings(reconstruct.1),
                )],
            )],
            left_out: vec![],
        };
        let scan = state.model.active_asset.clone().unwrap();
        let doc = &mut state.project.as_mut().unwrap().document;
        doc.asset_mut(&scan).unwrap().recipe = Some(recipe.id.clone());
        doc.recipes.push(recipe);
        state.set_workspace(Workspace::Scans);
        state.ui.run.amount = super::scans::Amount::Whole;
        state.ui.run.place = studio_core::recipe::run::Where::Queue;
        // The resources chosen above are the run's.
        state.resources.editor.target = Some(super::resources::Target::Job(
            studio_core::recipe::RUN.into(),
        ));
        state.resources.editor.fields[2] = rune::TextEdit::new("7.5");
        state.confirm_resources(&mut Tx::default());
        assert_eq!(state.model.error, None);
    }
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
    wait(&mut state, "first allocation queued", |s| queued(s, &id));
    if !scene.is_empty() {
        return capture_batch_state(state, &batch, &raw, &scene, &id);
    }
    // Reallocate only the interactive executor. The worker's files and the batch allocation
    // stay available while the new srun waits, including after the SSH session reconnects.
    let connection_epoch = state.connection_epoch;
    fs::write(batch.join("hold-session"), "").unwrap();
    state.edit_session_resources();
    state.choose_partition("gpu".into());
    state.resources.editor.fields[0] = rune::TextEdit::new("2");
    state.confirm_resources(&mut Tx::default());
    wait(&mut state, "new interactive allocation queued", |s| {
        !s.resources.changing_session
            && s.session_waiting() == Some(session::SessionWait::Queued("808".into()))
    });
    assert_eq!(state.connection_epoch, connection_epoch);
    assert!(queued(&state, &id));
    let files = state.file_reads().unwrap();
    assert!(
        files
            .list(Some(&data.as_path().into()), None, 50)
            .unwrap()
            .entries
            .iter()
            .any(|f| f.name == "Sphere scan.nxs")
    );
    let arguments = fs::read_to_string(batch.join("session-args")).unwrap();
    assert!(arguments.lines().any(|line| line == "--gres=gpu:2"));
    let profile = serde_json::to_value(Profile::load("Batch").unwrap()).unwrap();
    assert!(
        profile["session"]
            .as_str()
            .unwrap()
            .contains("--gres=gpu:2")
    );
    assert!(profile["sbatch"].as_str().unwrap().contains("-p compute"));
    fs::remove_file(batch.join("hold-session")).unwrap();
    wait(&mut state, "replacement executor ready", |s| {
        s.model.backend.ready
    });
    let args = fs::read_to_string(batch.join("100/args")).unwrap();
    for family in [
        "--partition=",
        "--mem=",
        "--time=",
        "--cpus-per-task=",
        "--account=",
    ] {
        assert_eq!(
            args.lines().filter(|a| a.starts_with(family)).count(),
            1,
            "{args}"
        );
    }
    assert!(args.lines().any(|a| a == "--time=3"));
    assert!(args.lines().any(|a| a == "--mem=7680M"));
    assert_eq!(
        state.job_resources("align").unwrap().unwrap().time_minutes,
        Some(30)
    );
    state.queue_operation("reconstruct").unwrap();
    let cancel = state
        .project
        .as_ref()
        .unwrap()
        .document
        .jobs
        .last()
        .unwrap()
        .id
        .clone();
    wait(&mut state, "second allocation queued", |s| {
        queued(s, &cancel)
    });
    state.queue_operation("reconstruct").unwrap();
    let abandon = state
        .project
        .as_ref()
        .unwrap()
        .document
        .jobs
        .last()
        .unwrap()
        .id
        .clone();
    wait(&mut state, "third allocation queued", |s| {
        queued(s, &abandon)
    });
    state.shutdown();
    drop(state);
    fs::write(batch.join("hold-session"), "").unwrap();
    let time = Instant::now();
    let mut reopened = open(false);
    wait(&mut reopened, "project reconciled", |s| {
        s.launcher() == Some("slurm") && s.job_seen(&id) && s.job_seen(&cancel)
    });
    assert!(!reopened.model.backend.ready);
    reopened.control_job(&cancel, "cancel").unwrap();
    wait(&mut reopened, "cancel while Python is queued", |s| {
        s.project
            .as_ref()
            .unwrap()
            .document
            .jobs
            .iter()
            .any(|j| j.id == cancel && j.status == project::JobStatus::Canceled)
    });
    assert!(queued(&reopened, &id));
    fs::write(batch.join("offline"), "").unwrap();
    let has_status = |s: &AppState, id: &str, status| {
        s.model
            .jobs
            .iter()
            .any(|j| j.id == id && j.status == status)
    };
    wait(&mut reopened, "unknown allocation", |s| {
        has_status(s, &abandon, project::JobStatus::Unknown)
    });
    reopened.control_job(&abandon, "abandon").unwrap();
    wait(&mut reopened, "abandon recorded", |s| {
        has_status(s, &abandon, project::JobStatus::Canceled)
    });
    fs::remove_file(batch.join("offline")).unwrap();
    let dir = reopened.project.as_ref().unwrap().job_directory(&abandon);
    let submission: Value =
        serde_json::from_slice(&fs::read(dir.join("submission.json").lexical()).unwrap()).unwrap();
    let allocation = submission["accepted"].as_u64().unwrap();
    wait(
        &mut reopened,
        "standing cancel reached the rediscovered job",
        |_| batch.join(allocation.to_string()).join("cancel").exists(),
    );
    assert!(queued(&reopened, &id));
    fs::remove_file(batch.join("hold")).unwrap();
    wait(&mut reopened, "published volume", |s| {
        s.project
            .as_ref()
            .unwrap()
            .document
            .jobs
            .iter()
            .any(|j| j.id == id && j.status == project::JobStatus::Completed)
    });
    let p = reopened.project.as_ref().unwrap();
    let job = p.document.jobs.iter().find(|j| j.id == id).unwrap();
    let s = job.script.as_ref().unwrap();
    assert_eq!(s.resources.as_ref().unwrap().time_minutes, Some(3));
    if gpu {
        let activity = reopened.model.jobs.iter().find(|j| j.id == id).unwrap();
        assert!(activity.devices.contains("NVIDIA"), "{}", activity.devices);
        assert!(
            s.devices.iter().any(|d| d.contains("NVIDIA")),
            "{:?}",
            s.devices
        );
    }
    let asset = job.result.clone().unwrap();
    assert_eq!(
        p.document.assets.iter().filter(|a| a.id == asset).count(),
        1
    );
    let directory = p.job_directory(&id);
    let receipt: Value =
        serde_json::from_slice(&fs::read(directory.join("result/receipt.json").lexical()).unwrap())
            .unwrap();
    assert_eq!(receipt["resources"], json!(s.resources));
    assert_eq!(
        reopened
            .job_resources("reconstruct")
            .unwrap()
            .unwrap()
            .time_minutes,
        Some(3)
    );
    assert_eq!(
        fs::read_to_string(directory.join("replies.jsonl").lexical())
            .unwrap()
            .matches("\"type\":\"attempt\"")
            .count(),
        1
    );
    assert_eq!(
        fs::read_to_string(batch.join("next")).unwrap().trim(),
        "103"
    );
    reopened.activate(asset);
    wait(&mut reopened, "open the reconnected result", |s| {
        s.imaging.plane(1).is_some()
    });
    eprintln!(
        "Reconnect, cancel and abandon the two other allocations, run and open the volume: {:.3}s",
        time.elapsed().as_secs_f64()
    );
    reopened.shutdown();
}

fn capture_batch_state(mut state: AppState, batch: &Path, scan: &Path, scene: &str, id: &str) {
    use project::JobStatus;
    let dir = state.project.as_ref().unwrap().job_directory(id);
    let wanted = match scene {
        "queued" => JobStatus::Queued,
        "unknown" => {
            fs::write(batch.join("offline"), "").unwrap();
            JobStatus::Unknown
        }
        "cancelled" => {
            state.control_job(id, "cancel").unwrap();
            JobStatus::Canceled
        }
        "failed" => {
            fs::remove_file(scan).unwrap();
            fs::remove_file(batch.join("hold")).unwrap();
            JobStatus::Failed
        }
        "finished" => {
            fs::remove_file(batch.join("hold")).unwrap();
            JobStatus::Completed
        }
        "running" | "interrupted" => {
            fs::remove_file(batch.join("hold")).unwrap();
            wait(&mut state, "solver iterations", |s| {
                s.project.as_ref().unwrap().document.jobs.iter().any(|j| {
                    j.id == id
                        && j.telemetry
                            .tasks
                            .iter()
                            .any(|t| t.unit == "iterations" && t.done > 0)
                })
            });
            if scene == "interrupted" {
                fs::write(batch.join("fail-requeue"), "").unwrap();
                let runner: Value =
                    serde_json::from_slice(&fs::read(dir.join("runner.json").lexical()).unwrap())
                        .unwrap();
                assert!(
                    Command::new("kill")
                        .arg("-TERM")
                        .arg(runner["pid"].as_u64().unwrap().to_string())
                        .status()
                        .unwrap()
                        .success()
                );
                JobStatus::Interrupted
            } else {
                JobStatus::Running
            }
        }
        _ => unreachable!(),
    };
    wait(&mut state, scene, |s| {
        s.model.jobs.iter().any(|j| {
            j.id == id
                && j.status == wanted
                && match scene {
                    "interrupted" => j.can_resume,
                    "running" => s.live.frame().is_some_and(|frame| frame.info.job == id),

                    _ => true,
                }
        })
    });
    if scene == "finished" {
        // Opened from Activity, as a person would once the run is done.
        let made = state
            .project
            .as_ref()
            .unwrap()
            .document
            .jobs
            .iter()
            .find(|j| j.id == id)
            .and_then(|j| j.result.clone())
            .unwrap();
        state.activate(made);
        wait(&mut state, "the finished run's result", |s| {
            s.imaging.plane(1).is_some_and(|plane| plane.lossless)
        });
    }
    state.ui.activity.show(vec![id.into()]);
    state.refresh_model();
    // Freeze the observed UI. Close this fixture's live allocation before its temporary
    // scheduler directory goes away; the native capture runs without an application poll.
    if wanted.active() {
        if scene == "unknown" {
            fs::remove_file(batch.join("offline")).unwrap();
        }
        state
            .file_reads()
            .unwrap()
            .request(json!({"type":"job_control","directory":dir,"action":"cancel"}))
            .unwrap();
        let until = Instant::now() + Duration::from_secs(30);
        while fs::read_to_string(batch.join("100/state"))
            .unwrap_or_default()
            .trim()
            != "CANCELLED"
        {
            assert!(Instant::now() < until);
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    let (out, size, scale): (PathBuf, String, String) =
        serde_json::from_str(&std::env::var("TOMOJAX_CONNECTION_CAPTURES").unwrap()).unwrap();
    let path = out.join(format!("activity-{scene}.png"));
    tests::render_native_viewport(state, &path, &size, &scale);
    let tree = fs::read_to_string(path.with_extension("tree.json")).unwrap();
    let control = match wanted {
        JobStatus::Completed => "open-job-result",
        JobStatus::Interrupted => "resume-job",
        JobStatus::Unknown => "abandon-job",
        JobStatus::Failed | JobStatus::Canceled => "retry-job",
        _ => "cancel-job",
    };
    assert!(
        tree.contains("jobs-drawer")
            && tree.contains(&format!("{control}-{id}"))
            && tree.contains("Requested resources"),
        "{scene}: drawer, options or action missing"
    );
}

mod login;
mod results;
mod zoom;

fn import_named(
    state: &mut AppState,
    root: &Path,
    project: &Path,
    source: &Path,
    python: &str,
) -> Instant {
    let mut tx = Tx::default();
    Profile::save(
        "Lab",
        None,
        &serde_json::from_value(json!({"python":python,"results":root})).unwrap(),
    )
    .unwrap();
    state.files.new_connection = Some("Lab".into());
    state.open_project(project, true).unwrap();
    let relay = root.join("relay");
    executable(
        &relay,
        "#!/bin/sh\nexec \"$TOMOJAX_TEST_PYTHON\" \"$TOMOJAX_TEST_SLOWLINK\" -- \"$TOMOJAX_TEST_WORKER\" \"$@\"\n",
    );
    state.engine = session::Session::Named {
        owner: Box::new(Owner::new(
            relay,
            "Lab".into(),
            &["fetch", "project_results"],
            state.wake.clone(),
        )),
        verified: false,
    };
    wait(state, "choose results", |s| s.files.listing.is_some());
    state.files.first_scan = Some((source.into(), source.is_dir()));
    let chosen = Instant::now();
    state.file_action(Action::Accept, &mut tx).unwrap();
    chosen
}

mod inspection;

// Drive the same draft worker, config writer and project dialog as a first connection.
#[test]
fn connect_form_saves_only_after_login() {
    const TEST: &str = "app::connection_tests::connect_form_saves_only_after_login";
    if let Ok(root) = std::env::var("TOMOJAX_CONNECTION_FIXTURE") {
        exercise_connect(
            AppState::init(),
            &mut Tx::default(),
            Path::new(&root),
            &std::env::var("TOMOJAX_CONNECTION_SCENE").unwrap(),
        );
    } else {
        for scene in ["ssh-save", "ssh-alternate", "ssh-workstation"] {
            isolated_scene(TEST, scene);
        }
    }
}

fn exercise_connect(mut state: AppState, tx: &mut Tx, root: &Path, scene: &str) {
    use super::files::SetupAction;
    setup_data_host(root);
    if scene == "ssh-workstation" {
        // Lose the platform probe once, then let login expire during discovery.
        fs::write(root.join("lose-next-probe"), "").unwrap();
        fs::write(root.join("expire-at-discovery"), "").unwrap();
        for command in ["sinfo", "sbatch", "python3"] {
            fs::remove_file(root.join(command)).unwrap();
        }
        fs::copy(root.join("matching python"), root.join("python3")).unwrap();
    }
    if scene == "ssh-worker-version" {
        let worker = fs::read_dir(root.join(".cache/tomojax"))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        fs::remove_file(&worker).unwrap();
        executable(
            &worker,
            r#"#!/bin/sh
case "$1" in
discover) echo "expected worker mode: serve" >&2; exit 1;;
mcp) read -r request; printf '%s' "$request" | /usr/bin/grep -q '"method":"initialize"' || exit 1
     echo '{"jsonrpc":"2.0","id":1,"result":{"serverInfo":{"name":"tomojax","version":"1.0.0rc8"}}}';;
esac"#,
        );
    }
    if scene == "ssh-platform-error" {
        executable(&root.join("uname"), "#!/bin/sh\necho 'Darwin arm64'\n");
    }
    if scene == "ssh-upload-error" {
        for entry in fs::read_dir(root.join(".cache/tomojax")).unwrap() {
            fs::remove_file(entry.unwrap().path()).unwrap();
        }
        executable(
            &root.join("gzip"),
            "#!/bin/sh\necho 'Disk quota exceeded' >&2\nexit 1\n",
        );
    }
    state.file_action(Action::NewConnection, tx).unwrap();
    state.files.editor[1] = rune::TextEdit::new("scientist@beamline");
    state.files.gateway = rune::TextEdit::new("gateway");
    let finish = |s: &mut AppState, tx: &mut Tx| {
        // Only a guard against a hang: a loaded hosted Mac runner has taken over 10 s.
        let deadline = Instant::now() + Duration::from_secs(60);
        while s.files.setup.is_some() {
            s.poll_connection_form(tx);
            assert!(Instant::now() < deadline, "setup timed out");
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    fs::write(root.join("reject"), "").unwrap();
    state
        .file_action(Action::Setup(super::files::SetupAction::Connect), tx)
        .unwrap();
    if scene == "ssh-login" {
        return snap(state, scene);
    }
    finish(&mut state, tx);
    assert!(state.files.error.is_none());
    assert_eq!(state.files.login_needed.as_ref().unwrap().name, "beamline");
    assert!(!Profile::catalog().unwrap().contains_key("beamline"));
    if scene == "ssh-needs-login" {
        return snap(state, scene);
    }
    fs::remove_file(root.join("reject")).unwrap();
    state
        .file_action(Action::Setup(SetupAction::Login), tx)
        .unwrap();
    while state.files.setup.as_ref().unwrap().task.step == studio_core::connection::SetupStep::Login
    {
        state.poll_connection_form(tx);
        std::thread::sleep(Duration::from_millis(10));
    }
    if scene == "ssh-discover" {
        return snap(state, scene);
    }
    finish(&mut state, tx);
    if scene == "ssh-worker-version" {
        let problem = state.files.error.as_deref().unwrap();
        for expected in [
            "version 1.0.0rc8",
            "scientist@beamline",
            "older than this Studio",
            studio_core::TOMOJAX_VERSION,
            "then connect again",
        ] {
            assert!(problem.contains(expected), "{problem}");
        }
        assert!(!problem.contains("expected worker mode"));
        return snap(state, scene);
    }
    if matches!(scene, "ssh-platform-error" | "ssh-upload-error") {
        let problem = state.files.error.as_deref().unwrap();
        let expected = if scene == "ssh-platform-error" {
            "running Linux"
        } else {
            "copy its helper program to scientist@beamline: disk quota exceeded"
        };
        assert!(problem.contains(expected), "{problem}");
        return snap(state, scene);
    }
    if scene == "ssh-workstation" {
        assert!(!root.join("lose-next-probe").exists());
        assert_eq!(state.files.login_needed.as_ref().unwrap().name, "beamline");
        assert!(state.files.error.is_none());
        fs::remove_file(root.join("expire-at-discovery")).unwrap();
        state
            .file_action(Action::Setup(SetupAction::Login), tx)
            .unwrap();
        finish(&mut state, tx);
        assert!(
            matches!(state.files.panel, Panel::Connections),
            "{:?}",
            state.files.error
        );
        assert_eq!(state.files.new_connection.as_deref(), Some("beamline"));
        let saved = Profile::load("beamline").unwrap();
        assert_eq!(saved.results.as_deref(), root.to_str());
        assert!(saved.python().unwrap().ends_with("/python3"));
        assert!(serde_json::to_value(saved).unwrap()["jobs"].is_null());
        return;
    }
    let review = state.files.review.as_ref().unwrap();
    assert_eq!(
        review
            .report
            .environment
            .as_ref()
            .unwrap()
            .version
            .as_deref(),
        Some("0.0.1")
    );
    let parts = review.report.site.partitions.as_ref().unwrap();
    assert_eq!(
        parts
            .iter()
            .map(|p| (&*p.name, p.cpu, p.gpu))
            .collect::<Vec<_>>(),
        [("analysis", true, false), ("beamline", false, true)]
    );
    if scene == "ssh-environment" {
        return snap(state, scene);
    }
    fs::write(root.join("index-offline"), "").unwrap();
    state
        .file_action(Action::Setup(SetupAction::Install), tx)
        .unwrap();
    if scene == "ssh-install" {
        return snap(state, scene);
    }
    finish(&mut state, tx);
    assert!(
        state
            .files
            .error
            .as_deref()
            .unwrap()
            .contains("package index")
    );
    assert!(!Profile::catalog().unwrap().contains_key("beamline"));
    if scene == "ssh-install-error" {
        return snap(state, scene);
    }
    if scene == "ssh-alternate" {
        state.files.editor[2] = rune::TextEdit::new(root.join("matching python").to_string_lossy());
        state
            .file_action(Action::Setup(SetupAction::CheckPython), tx)
            .unwrap();
    } else {
        fs::remove_file(root.join("index-offline")).unwrap();
        state
            .file_action(Action::Setup(SetupAction::Install), tx)
            .unwrap();
    }
    finish(&mut state, tx);
    // Set up while making a project, the connection returns to the New project dialog,
    // chosen there.
    assert!(
        matches!(state.files.panel, Panel::Connections),
        "{:?}",
        state.files.error
    );
    assert_eq!(state.files.new_connection.as_deref(), Some("beamline"));
    let saved = serde_json::to_value(Profile::load("beamline").unwrap()).unwrap();
    assert_eq!(saved["jobs"], "slurm");
    assert!(saved["sbatch"].is_null());
    assert!(saved["session"].is_null());
    assert!(saved["site"]["checked_at"].as_u64().unwrap() > 0);
    assert_eq!(
        Profile::load("beamline").unwrap().hops(),
        ["gateway", "scientist@beamline"]
    );
}

fn setup_data_host(root: &Path) {
    use std::os::unix::fs::symlink;
    let worker = WorkerCommand::binary().unwrap();
    // Present the matching worker without uploading it again for every capture.
    use sha2::{Digest, Sha256};
    let mut checksum = Sha256::new();
    std::io::copy(&mut fs::File::open(&worker).unwrap(), &mut checksum).unwrap();
    // The local shell stands in for a Linux data host. A Mac client looks for
    // the foreign worker in its private cache; the stand-in runs on the Mac.
    #[cfg(target_os = "macos")]
    {
        executable(&root.join("uname"), "#!/bin/sh\necho 'Linux aarch64'\n");
        let local_cache = root
            .join("Library/Caches/tomojax/workers")
            .join(studio_core::TOMOJAX_VERSION);
        fs::create_dir_all(&local_cache).unwrap();
        symlink(&worker, local_cache.join("tomojax-worker-linux-aarch64")).unwrap();
    }
    let cache = root.join(".cache/tomojax");
    fs::create_dir_all(&cache).unwrap();
    symlink(
        &worker,
        cache.join(format!("worker-{:x}", checksum.finalize())),
    )
    .unwrap();
    #[cfg(target_os = "macos")]
    // The real installer runs on Linux. BSD mv uses -h for GNU mv -T on symlinks.
    executable(
        &root.join("mv"),
        "#!/bin/sh\nif test \"$1\" = -Tf; then shift; exec /bin/mv -fh \"$@\"; fi\nexec /bin/mv \"$@\"\n",
    );
    executable(
        &root.join("ssh"),
        r#"#!/bin/sh
case "$1" in -G) echo "hostname $3"; exit;; esac
case "$*" in *' -O check '*) exit;; esac
if test -f "$TOMOJAX_CONNECTION_FIXTURE/reject"; then echo "Permission denied (keyboard-interactive)." >&2; exit 255; fi
case "$*" in
*'uname -sm'*) if rm "$TOMOJAX_CONNECTION_FIXTURE/lose-next-probe" 2>/dev/null; then exit 255; fi ;;
*' discover'*) if test -f "$TOMOJAX_CONNECTION_FIXTURE/expire-at-discovery"; then
    echo 'Permission denied (publickey).' >&2; exit 255
fi ;;
esac
while test "$1" != --; do shift; done
shift 2
export HOME="$TOMOJAX_CONNECTION_FIXTURE" FAKE_SLURM="$TOMOJAX_CONNECTION_FIXTURE"
export PATH="$HOME:/usr/bin:/bin"
cd "$HOME" || exit 1
exec sh -c "$1"
"#,
    );
    for bin in ["sinfo", "sbatch"] {
        symlink(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../tomojax-jobs/tests/slurm/fake-slurm"),
            root.join(bin),
        )
        .unwrap();
    }
    fs::write(root.join("partitions"), "analysis*|up|(null)\nbeamline|up|gpu:a100:2(S:0-1)\nstaff|up|gpu:4\nmaintenance|down|(null)\n").unwrap();
    for allowed in ["allow-analysis-cpu", "allow-beamline-gpu"] {
        fs::write(root.join(allowed), "").unwrap();
    }
    let interpreter = r#"#!/bin/sh
if test "$1" = "-c"; then printf '{"python":"%s","version":"%s"}\n' "$0" "$VERSION"; else printf 'tomojax %s\n' "$VERSION"; fi
"#;
    let version = studio_core::TOMOJAX_VERSION;
    let wrong = interpreter.replace("$VERSION", "0.0.1");
    executable(&root.join("python3"), &wrong);
    executable(&root.join("python"), &wrong);
    executable(
        &root.join("matching python"),
        &interpreter.replace("$VERSION", version),
    );
    executable(
        &root.join("uv"),
        r#"#!/bin/sh
case "$1" in
venv) mkdir -p "$4/bin";;
pip) test ! -f "$HOME/index-offline" || { echo "Package index unreachable" >&2; exit 1; }
cp "$HOME/matching python" "$4";;
esac"#,
    );
}
