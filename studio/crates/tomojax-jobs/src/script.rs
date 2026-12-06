use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    fs, io,
    path::{Path, PathBuf},
};

use crate::directory::{create_record, optional};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Launcher {
    Inline,
    Process,
    Slurm,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Claim {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub array_task: Option<usize>,
    pub resources: Option<crate::resources::Resources>,
    pub launcher: Launcher,
    pub name: String,
    pub host: String,
    pub user: String,
    pub cluster: Option<String>,
    pub submitted: String,
    pub python: PathBuf,
    pub worker: PathBuf,
}

pub fn read_claim(dir: &Path) -> io::Result<Claim> {
    let claim: Claim = serde_json::from_slice(&fs::read(dir.join("launch"))?)?;
    if claim.launcher == Launcher::Slurm && claim.cluster.as_deref().is_none_or(str::is_empty) {
        return Err(io::Error::other(
            "Slurm launch claim is missing its cluster",
        ));
    }
    Ok(claim)
}

pub fn job_id(dir: &Path) -> io::Result<&str> {
    dir.file_name()
        .and_then(|s| s.to_str())
        .filter(|s| {
            !s.is_empty()
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        })
        .ok_or_else(|| {
            io::Error::other(
                "job directory needs an alphanumeric ID (hyphens and underscores allowed)",
            )
        })
}

pub fn host() -> String {
    rustix::system::uname()
        .nodename()
        .to_string_lossy()
        .into_owned()
}

pub fn read_script(dir: &Path) -> io::Result<Vec<Value>> {
    fs::read_to_string(dir.join("script.jsonl"))?
        .lines()
        .map(|line| Ok(serde_json::from_str(line)?))
        .collect()
}

fn validate_inputs(value: &Value, previous: &HashSet<&str>) -> io::Result<()> {
    match value {
        Value::Object(_) if value["type"] == "member" => {
            if !value["handle"]
                .as_str()
                .is_some_and(|id| previous.contains(id))
            {
                return Err(io::Error::other(
                    "a script member must belong to an earlier line",
                ));
            }
            Ok(())
        }
        Value::Object(_) if value["type"] == "npy" && !value["artifact"].is_null() => {
            Err(io::Error::other("a job cannot borrow a session artifact"))
        }
        Value::Object(map) => map.values().try_for_each(|v| validate_inputs(v, previous)),
        Value::Array(items) => items.iter().try_for_each(|v| validate_inputs(v, previous)),
        _ => Ok(()),
    }
}

/// Persist the client's exact script before competing for the launch claim. Linux directory
/// rename refuses an existing, nonempty job directory even across submit hosts.
pub fn publish_script(dir: &Path, script: &[Value]) -> io::Result<()> {
    let id = job_id(dir)?;
    let parent = dir
        .parent()
        .ok_or_else(|| io::Error::other("job directory needs a parent"))?;
    fs::create_dir_all(parent)?;
    let mut ids = HashSet::new();
    let mut bytes = Vec::new();
    for line in script {
        let request = line["id"]
            .as_str()
            .filter(|s| {
                s.strip_prefix(id)
                    .is_some_and(|suffix| suffix.starts_with('.') && suffix.len() > 1)
            })
            .ok_or_else(|| {
                io::Error::other("script request ID must start with the job ID and a dot")
            })?;
        validate_inputs(&line["command"], &ids)?;
        if !ids.insert(request) {
            return Err(io::Error::other("duplicate script request ID"));
        }
        match line["command"]["type"].as_str() {
            Some("run" | "open" | "inspect" | "plan") => {}
            _ => {
                return Err(io::Error::other(
                    "a script line must open, inspect, plan or run",
                ));
            }
        }
        serde_json::to_writer(&mut bytes, line)?;
        bytes.push(b'\n');
    }
    if script.is_empty() {
        return Err(io::Error::other("job script is empty"));
    }
    let stage = tempfile::Builder::new()
        .prefix(".submit-")
        .tempdir_in(parent)?;
    fs::write(stage.path().join("script.jsonl"), &bytes)?;
    if !dir.try_exists()? {
        match fs::rename(stage.path(), dir) {
            Ok(()) => {}
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::DirectoryNotEmpty | io::ErrorKind::AlreadyExists
                ) => {}
            Err(e) => return Err(e),
        }
    }
    if read_script(dir)? != script {
        return Err(io::Error::other(
            "job directory contains a different script",
        ));
    }
    Ok(())
}

pub fn prepare(
    dir: &Path,
    launcher: Launcher,
    lines: &mut [Value],
) -> io::Result<Vec<(usize, PathBuf)>> {
    let mut checkpoints = Vec::new();
    let count = lines.len();
    for (index, line) in lines.iter_mut().enumerate() {
        if let Some(channel) = line["channel"].as_str() {
            line["channel"] = json!(format!("{}.{}", job_id(dir)?, channel));
        }
        let runs = line["command"]["type"] == "run";
        // A recipe's result is written where Studio named it, again on a requeue.
        let published = line["publish"] == true;
        let Some(operation) = line.pointer_mut("/command/operation") else {
            continue;
        };
        if runs
            && !published
            && operation["type"] == "reconstruct"
            && (index + 1 == count || !operation["path"].is_null())
        {
            let path = if index + 1 == count {
                dir.join("work/result/result.nxs")
            } else {
                dir.join("work").join(format!("volume-{index}.nxs"))
            };
            operation["path"] = json!(path);
            operation["force"] = json!(false);
        }
        if !published && matches!(operation["type"].as_str(), Some("save" | "export")) {
            operation["force"] = json!(false);
        }
        if runs && matches!(operation["type"].as_str(), Some("reconstruct" | "align")) {
            if operation["checkpoint"].is_null() && launcher != Launcher::Inline {
                let path = if checkpoints.is_empty() {
                    dir.join("checkpoint")
                } else {
                    // Requeue replays the script from its first line. Each solve needs
                    // a separate identity so earlier lines can finish again.
                    dir.join(format!("checkpoint-{index}"))
                };
                operation["checkpoint"] = json!(path);
            }
            if let Some(path) = operation["checkpoint"].as_str() {
                checkpoints.push((index, std::path::absolute(path)?));
            }
        }
    }
    Ok(checkpoints)
}

pub fn checkpoint_status(dir: &Path, launcher: Launcher) -> io::Result<Value> {
    let mut status = Value::Null;
    for (line, path) in prepare(dir, launcher, &mut read_script(dir)?)? {
        let usable = match optional(fs::read(path.join("checkpoint.json")))? {
            Some(bytes) => serde_json::from_slice::<Value>(&bytes)?["entries"]
                .as_object()
                .is_some_and(|entries| !entries.is_empty()),
            None => false,
        };
        status = json!({"path":path,"line":line,"usable":usable});
        if usable {
            break;
        }
    }
    Ok(status)
}

/// How many saves each of the job's checkpoints has made, so a runner can tell whether an
/// attempt advanced: every save takes the next number in its checkpoint's manifest.
pub fn checkpoint_saves(dir: &Path, launcher: Launcher) -> io::Result<Vec<u64>> {
    prepare(dir, launcher, &mut read_script(dir)?)?
        .into_iter()
        .map(|(_, path)| {
            let file = path.join("checkpoint.json");
            let Some(bytes) = optional(fs::read(&file))? else {
                return Ok(0);
            };
            serde_json::from_slice::<Value>(&bytes)
                .map_err(io::Error::other)
                .and_then(|manifest| {
                    manifest["next"]
                        .as_u64()
                        .ok_or_else(|| io::Error::other("it has no save count"))
                })
                .map_err(|e| {
                    io::Error::other(format!(
                        "The job's checkpoint record {} can't be read ({e}). Delete the folder \
                         {} to run the job from the start.",
                        file.display(),
                        path.display()
                    ))
                })
        })
        .collect()
}

pub fn mark(dir: &Path, name: &str) -> io::Result<()> {
    create_record(&dir.join(name), &true).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_result_line_keeps_its_file_and_a_single_operation_writes_into_the_job() {
        let dir = Path::new("/jobs/job-1");
        let reconstruct = |path: Value, publish: bool| {
            json!({"id": "job-1.1", "publish": publish, "command": {"type": "run",
                "operation": {"type": "reconstruct", "path": path, "force": true}}})
        };
        let mut lines = vec![
            json!({"id": "job-1.0", "command": {"type": "open", "path": "/data/scan.nxs"}}),
            reconstruct(json!("/results/scan/FBP · 20 slices.nxs"), true),
            reconstruct(Value::Null, false),
        ];
        prepare(dir, Launcher::Slurm, &mut lines).unwrap();
        let operation = |i: usize| &lines[i]["command"]["operation"];
        assert_eq!(operation(1)["path"], "/results/scan/FBP · 20 slices.nxs");
        assert_eq!(operation(1)["force"], true);
        assert_eq!(
            operation(2)["path"],
            json!(dir.join("work/result/result.nxs"))
        );
        assert_eq!(operation(2)["force"], false);
    }
}
