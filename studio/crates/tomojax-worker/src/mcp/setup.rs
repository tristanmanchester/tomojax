//! Tools for setting up or repairing a connection, each the same as a `tomojax-worker connect`
//! command: probe a host, try a profile, run a command on the far host, queue a tiny test
//! job, save a profile. None starts a login; an expired one comes back as `login_needed`.
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::AsyncWriteExt;

pub const TOOLS: [&str; 5] = [
    "connection_probe",
    "connection_try",
    "connection_run",
    "connection_test_job",
    "connection_save",
];

pub fn list() -> Vec<Value> {
    let name = json!({"type": "string", "description": "A saved connection's name; this server's own connection when left out."});
    let profile = json!({"type": "object", "description": "A connection not yet saved, as connections.toml holds one: ssh (hosts in order), python, session, jobs, sbatch, results, envs."});
    [
        (
            "connection_probe",
            "Look at a connection's hosts without starting TomoJAX: platform, GPUs, Slurm and the partitions the account may use, the Python environment and its TomoJAX version, and on the first host uv and how much room the home folder has.",
            json!({"connection": name, "profile": profile}),
            vec![],
        ),
        (
            "connection_try",
            "Start TomoJAX through a connection as Studio would and report its host, version and devices, or the stage that failed and why.",
            json!({"connection": name, "profile": profile}),
            vec![],
        ),
        (
            "connection_run",
            "Run a shell command on the connection's far host, as the user, through the login that is already open. Returns its exit code and output.",
            json!({"connection": name, "command": {"type": "string"}}),
            vec!["command"],
        ),
        (
            "connection_test_job",
            "Queue a tiny job (2 cores, 8 GB, 10 minutes, a GPU where the site has them) that imports TomoJAX on a compute node, wait for it, and report the node, version and devices it saw. Without Slurm it runs on the host.",
            json!({"connection": name}),
            vec![],
        ),
        (
            "connection_save",
            "Save a connection under a name, replacing the one saved there.",
            json!({"connection": {"type": "string"}, "profile": profile}),
            vec!["connection", "profile"],
        ),
    ]
    .into_iter()
    .map(|(name, description, properties, required)| {
        json!({
            "name": name,
            "description": description,
            "inputSchema": {"type": "object", "properties": properties, "required": required, "additionalProperties": false},
            "outputSchema": {"type": "object", "properties": {
                "ok": {"type": "boolean"},
                "login_needed": {"type": "boolean"},
                "message": {"type": "string"},
                "next": {"type": "string"},
            }},
            "annotations": {"readOnlyHint": name == "connection_probe", "destructiveHint": matches!(name, "connection_save" | "connection_run"), "openWorldHint": false},
        })
    })
    .collect()
}

pub async fn call(own: &str, tool: &str, args: &Value) -> Result<Value> {
    let name = args["connection"].as_str().unwrap_or(own).to_owned();
    let profile = args.get("profile").filter(|p| !p.is_null());
    let mut command: Vec<String> = match (tool, profile) {
        ("connection_probe", Some(_)) => vec!["--probe".into(), "--profile-stdin".into()],
        ("connection_probe", None) => vec![name, "--probe".into()],
        ("connection_try", Some(_)) => vec!["--check".into(), "--profile-stdin".into()],
        ("connection_try", None) => vec![name, "--check".into()],
        ("connection_run", _) => vec![
            name,
            "--run".into(),
            args["command"]
                .as_str()
                .context("Give the command to run")?
                .into(),
        ],
        ("connection_test_job", _) => vec![name, "--test-job".into()],
        ("connection_save", Some(_)) => vec![name, "--save".into()],
        ("connection_save", None) => anyhow::bail!("Give the profile to save"),
        _ => anyhow::bail!("There is no tool {tool}"),
    };
    command.insert(0, "connect".into());
    let mut child = tokio::process::Command::new(std::env::current_exe()?)
        .args(&command)
        .stdin(if profile.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()?;
    if let (Some(profile), Some(mut stdin)) = (profile, child.stdin.take()) {
        stdin.write_all(profile.to_string().as_bytes()).await?;
    }
    let output = tokio::time::timeout(Duration::from_secs(1200), child.wait_with_output())
        .await
        .context("The connection did not answer within 20 minutes")??;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let code = output.status.code();
    let reply = match code {
        Some(0) => stdout
            .lines()
            .rev()
            .find_map(|l| serde_json::from_str::<Value>(l).ok())
            .map(|mut found| {
                if found.is_object() && found.get("ok").is_none() {
                    found["ok"] = json!(true);
                }
                found
            })
            .unwrap_or(json!({"ok": true, "output": stdout})),
        _ => {
            let message = stderr
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("The command failed without saying why.")
                .trim_start_matches(studio_core::connection::FAILURE_MARK)
                .to_owned();
            let login = matches!(code, Some(3 | 6));
            json!({
                "ok": false,
                "login_needed": login,
                "message": message,
                "next": if login {
                    "The login has expired or was never made. Ask the person to log in from Studio (location chip, Log in again) or with `tomojax-worker connect NAME --login` in a terminal; no tool starts a login."
                } else if code == Some(4) {
                    "The connection dropped or did not answer; try again shortly."
                } else {
                    "Change the connection settings the message names, then try again."
                },
            })
        }
    };
    Ok(reply)
}
