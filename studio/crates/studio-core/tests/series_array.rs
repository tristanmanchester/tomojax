//! Exercise the worker's scheduler boundary without a cluster or GPU.
#![cfg(unix)]
use serde_json::json;
use std::{
    fs, io,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
};
use tomojax_jobs::{
    executor::Executor,
    runner::InlineSession,
    script::Launcher,
    service::{Service, control, status},
};

struct Detached;
impl InlineSession for Detached {
    fn acquire(&self, _: &dyn Fn() -> bool) -> io::Result<Box<dyn Executor + '_>> {
        panic!("an array must run on Slurm")
    }
}

#[test]
fn series_array_submits_once_and_cancels_only_the_selected_task() {
    let flag = "TOMOJAX_TEST_ARRAY_ROOT";
    if let Some(root) = std::env::var_os(flag) {
        exercise(&PathBuf::from(root));
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let bin = root.path().join("bin");
    fs::create_dir(&bin).unwrap();
    let commands = [
        ("scontrol", "echo 'ClusterName = beamline'"),
        (
            "sbatch",
            r#"if [ "$1" = --test-only ]; then exit 0; fi
echo "$@" >> "$TOMOJAX_TEST_ARRAY_ROOT/submissions"
cat > "$TOMOJAX_TEST_ARRAY_ROOT/batch"
echo '324;beamline'"#,
        ),
        ("sacct", "exit 0"),
        (
            "squeue",
            r#"for opt do case "$opt" in --name=*) name=${opt#*=};; esac; done
echo "324_0|$name|RUNNING|None||node"
if [ ! -f "$TOMOJAX_TEST_ARRAY_ROOT/cancel" ]; then echo "324_1|$name|PENDING|Priority||"; fi"#,
        ),
        (
            "scancel",
            r#"echo "$@" > "$TOMOJAX_TEST_ARRAY_ROOT/cancel""#,
        ),
        ("srun", r#"shift; exec "$@""#),
        ("worker", r#"echo "$2" >> "$TOMOJAX_TEST_ARRAY_ROOT/ran""#),
    ];
    for (name, body) in commands {
        let path = bin.join(name);
        fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }
    let path = std::env::join_paths(
        [bin]
            .into_iter()
            .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
    )
    .unwrap();
    let out = Command::new(std::env::current_exe().unwrap())
        .arg("--exact")
        .arg("series_array_submits_once_and_cancels_only_the_selected_task")
        .arg("--nocapture")
        .env(flag, root.path())
        .env("PATH", path)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn a_scan_outside_a_series_stages_for_an_array() {
    // Overview runs each scan's recipe as one array; those scans belong to no series.
    let root = tempfile::tempdir().unwrap();
    let service = Service::new(
        Launcher::Slurm,
        "python".into(),
        root.path().join("worker"),
        &[],
        Arc::new(Detached),
        Arc::new(|_| panic!()),
    )
    .unwrap();
    let directory = root.path().join("jobs").join("scan");
    let script =
        [json!({"id":"scan.r","command":{"type":"run","operation":{"type":"reconstruct"}}})];
    let command: tomojax_jobs::commands::Command = serde_json::from_value(
        json!({"type":"stage_array_task","series":null,"directory":directory,"script":script}),
    )
    .unwrap();
    command.execute(&service, |p| Ok(p.to_owned())).unwrap();
    assert!(directory.join("script.jsonl").exists());
    assert!(!directory.join("series.json").exists());
}

fn exercise(root: &Path) {
    let service = Service::new(
        Launcher::Slurm,
        "python".into(),
        root.join("bin/worker"),
        &[],
        Arc::new(Detached),
        Arc::new(|_| panic!()),
    )
    .unwrap();
    let tasks:Vec<_>=["first","second"].map(|id|(root.join("with ' spaces").join(id),vec![json!({"id":format!("{id}.r"),"command":{"type":"run","operation":{"type":"reconstruct"}}})])).into();
    let send = |value| {
        let command: tomojax_jobs::commands::Command = serde_json::from_value(value).unwrap();
        command.execute(&service, |p| Ok(p.to_owned())).unwrap()
    };
    for (directory, script) in &tasks {
        send(
            json!({"type":"stage_array_task","series":"series-test","directory":directory,"script":script}),
        );
    }
    let dirs = tasks.iter().map(|(d, _)| d.clone()).collect::<Vec<_>>();
    send(json!({"type":"submit_array","directories":dirs,"resources":null,"concurrency":2}));
    let jobs = dirs[0].parent().unwrap();
    for paused in [true, false] {
        send(json!({"type":"series_control","series":"series-test","jobs":jobs,"paused":paused}));
        for dir in &dirs {
            assert_eq!(status(dir).unwrap()["pause_requested"], paused);
        }
    }
    let submissions = fs::read_to_string(root.join("submissions")).unwrap();
    assert_eq!(submissions.lines().count(), 1);
    assert!(submissions.contains("--array=0-1%2"));
    for (index, (directory, _)) in tasks.iter().enumerate() {
        assert!(
            Command::new("sh")
                .arg(root.join("batch"))
                .env("SLURM_ARRAY_TASK_ID", index.to_string())
                .status()
                .unwrap()
                .success()
        );
        assert_eq!(
            fs::read_to_string(root.join("ran")).unwrap().lines().last(),
            directory.to_str()
        );
    }
    assert_eq!(status(&tasks[0].0).unwrap()["state"], "running");
    assert_eq!(status(&tasks[1].0).unwrap()["state"], "queued");
    control(&tasks[1].0, "cancel").unwrap();
    assert!(
        fs::read_to_string(root.join("cancel"))
            .unwrap()
            .trim()
            .ends_with("324_1")
    );
    assert_eq!(status(&tasks[0].0).unwrap()["state"], "running");
}
