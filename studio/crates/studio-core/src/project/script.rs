//! Immutable requests captured from the project when the user queues an operation.
use super::{CapturedInput, Job};
use crate::protocol::{ArrayDescriptor, Coordinates, Storage};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Script {
    pub lines: Vec<Value>,
    pub roles: Option<ProjectionRoles>,
    pub options: String,
    pub resources: Option<crate::resources::Resources>,
    pub intent: Option<u64>,
    #[serde(default)]
    pub offset: u64,
    pub launcher: Option<String>,
    pub checkpoint: Option<Checkpoint>,
    pub seen: Option<u64>,
    #[serde(default)]
    pub pause_requested: bool,
    #[serde(default)]
    pub cancel_pending: bool,
    #[serde(default)]
    pub devices: Vec<String>,
    /// Runs in the open session, not as a queued job of its own.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub session: bool,
}

impl Script {
    /// The step a run of several steps is on, in words: the first whose request has not
    /// answered, which includes writing its result, or saving once every one has. One
    /// operation has no steps to name.
    pub fn running_step(&self, telemetry: &crate::progress::JobProgress) -> Option<&'static str> {
        if self.lines.len() < 2 {
            return None;
        }
        match self.lines.iter().find(|line| {
            !telemetry
                .answered
                .contains(line["id"].as_str().unwrap_or_default())
        }) {
            Some(line) => step_words(line),
            None => Some("Saving the result"),
        }
    }

    /// Whether a task's time left lasts until the job's result exists: the task is the
    /// operation of the line that writes the result, not a part of it (holding the
    /// corrected projections before FISTA) nor a line before it. Anything else leaves later
    /// work to come, whose time nobody knows yet.
    pub fn runs_to_the_result(&self, task: &crate::progress::TaskProgress) -> bool {
        self.lines.last().is_none_or(|line| {
            line["id"].as_str() == Some(task.request.as_str())
                && task.parent.is_none()
                && line["command"]["operation"]["type"].as_str() == Some(task.name.as_str())
        })
    }
}

/// What a run is doing while it runs one of its lines.
fn step_words(line: &Value) -> Option<&'static str> {
    let command = &line["command"];
    let operation = if command["type"] == "open" {
        "open"
    } else {
        command["operation"]["type"].as_str()?
    };
    Some(match operation {
        "open" => "Opening the scan",
        "correct" => "Correcting",
        "align" => "Aligning",
        "reconstruct" => "Reconstructing",
        "save" | "export" => "Saving",
        _ => return None,
    })
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Checkpoint {
    pub line: usize,
    pub path: String,
    pub usable: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProjectionRoles {
    pub geometry: usize,
    pub array: Option<usize>,
    key: String,
    member: Option<String>,
    storage: Option<Storage>,
    grid: Option<Value>,
}

impl ProjectionRoles {
    pub fn choose(op: &str, inputs: &[CapturedInput], parameters: &Value) -> Result<Self, String> {
        let forward = op == "project";
        let key = if forward { "volume" } else { "projections" };
        let mut candidates = inputs.iter().enumerate().filter_map(|(index, input)| {
            let (rank, member, registered) = match (forward, input.kind.as_str()) {
                (true, "volume") => (0, "volume", true),
                (true, "reconstruction") => (1, "volume", false),
                (true, "alignment")
                    if input.arrays.contains_key("image")
                        || input.arrays.contains_key("volume") =>
                {
                    (2, "image", false)
                }
                (true, "simulation") => (3, "phantom", false),
                (false, "projections") => (0, "projections", true),
                (false, "scan") => (1, "projections", false),
                (false, _) if input.has_scan() => (2, "projections", false),
                _ => return None,
            };
            Some((rank, index, member, registered))
        });
        let selected = if parameters[key].is_null() {
            Some(
                candidates
                    .by_ref()
                    .min()
                    .ok_or_else(|| format!("Select a result that has {key}"))?,
            )
        } else {
            None
        };
        let array = selected.map(|(_, index, _, _)| index);
        let scans = || {
            inputs
                .iter()
                .enumerate()
                .filter(|(_, i)| i.has_scan())
                .map(|(i, _)| i)
        };
        let geometry = match selected {
            Some((_, i, _, false)) if !forward => Some(i),
            Some((_, i, _, false)) => scans().find(|&j| j != i).or_else(|| scans().next()),
            _ => scans().next(),
        }
        .ok_or("Select a scan to supply the geometry")?;
        let mut storage = None;
        let mut member = None;
        let mut grid = None;
        if let Some((_, index, name, registered)) = selected {
            let arrays = &inputs[index].arrays;
            let descriptor = arrays.get(name).or_else(|| arrays.get(key));
            if registered {
                storage = Some(
                    descriptor
                        .ok_or("The selected result has no saved data")?
                        .storage
                        .clone(),
                );
            } else {
                member = Some(name.into());
            }
            if forward && parameters["grid"].is_null() {
                grid = descriptor.and_then(registered_grid);
            }
        }
        Ok(Self {
            geometry,
            array,
            key: key.into(),
            member,
            storage,
            grid,
        })
    }

    pub fn apply(&self, operation: &mut Value, handle: impl FnOnce(usize) -> String) {
        if let Some(storage) = &self.storage {
            operation[&self.key] = json!(storage);
        } else if let (Some(index), Some(member)) = (self.array, &self.member) {
            operation[&self.key] = json!({"type":"member","handle":handle(index),"member":member});
        }
        if let Some(grid) = &self.grid {
            operation["grid"] = grid.clone();
        }
    }

    pub fn parent(&self) -> Option<usize> {
        if self.key == "volume" {
            Some(self.geometry)
        } else {
            self.array
        }
    }

    pub fn describe(&self, inputs: &[CapturedInput]) -> String {
        let what = if self.key == "volume" {
            "Volume"
        } else {
            "Projections"
        };
        let array = self.array.map_or("given by reference", |i| &inputs[i].name);
        format!("{what}: {array} · geometry: {}", inputs[self.geometry].name)
    }
}

impl CapturedInput {
    pub fn dataset(&self) -> bool {
        matches!(
            self.kind.as_str(),
            "scan" | "frames" | "reconstruction" | "simulation" | "alignment" | "feature"
        )
    }
    fn has_scan(&self) -> bool {
        matches!(self.kind.as_str(), "scan" | "simulation" | "alignment")
            || (self.kind == "reconstruction" && self.arrays.contains_key("projections"))
    }
}

impl Script {
    pub fn build(job: &Job, options: String) -> Result<Self, String> {
        let mut lines = Vec::new();
        let mut roles = None;
        let id = |index: usize| format!("{}.open-{index}", job.id);
        let op = job.operation.as_str();
        let mut operation = job.parameters.clone();
        if !operation.is_object() {
            return Err("Job settings must be an object".into());
        }
        operation["type"] = json!(if op == "plan" { "reconstruct" } else { op });
        let first = || job.inputs.first().ok_or("Select a scan or result");
        let source = |index: usize| -> Result<Value, String> {
            let input = job.inputs.get(index).ok_or("Select a scan or result")?;
            let member = match input.kind.as_str() {
                "scan" | "frames" => "self",
                "reconstruction" | "simulation" | "alignment" => "scan",
                _ => return Err("Select a scan, or a result made from one".into()),
            };
            Ok(json!({"type":"member","member":member,"handle":id(index)}))
        };
        let command = match op {
            "open" => {
                let input = first()?;
                operation["path"] = json!(input.path);
                if operation["kind"].is_null() {
                    operation["kind"] = json!(input.kind);
                }
                operation
            }
            "inspect" => {
                operation["path"] = json!(first()?.path);
                operation
            }
            _ => {
                for (i, input) in job
                    .inputs
                    .iter()
                    .enumerate()
                    .filter(|(_, input)| input.dataset())
                {
                    let mut open = input.open_parameters.clone();
                    open["type"] = json!("open");
                    open["path"] = json!(input.path);
                    open["kind"] = json!(input.kind);
                    lines.push(json!({"id":id(i),"command":open}));
                }
                match op {
                    "simulate" => {}
                    "combine" => {
                        operation["sources"] = json!(
                            (0..job.inputs.len())
                                .map(source)
                                .collect::<Result<Vec<_>, _>>()?
                        )
                    }
                    "save" | "export" => {
                        first()?;
                        let member = operation
                            .as_object_mut()
                            .and_then(|map| map.remove("member"))
                            .unwrap_or(json!("self"));
                        operation["source"] =
                            json!({"type":"member","handle":id(0),"member":member});
                        operation["force"] = json!(false);
                    }
                    "project" | "backproject" => {
                        let chosen = ProjectionRoles::choose(op, &job.inputs, &operation)?;
                        operation["source"] = source(chosen.geometry)?;
                        chosen.apply(&mut operation, id);
                        roles = Some(chosen);
                    }
                    _ => operation["source"] = source(0)?,
                }
                let ran = operation["type"].as_str().unwrap_or(op);
                if op == "plan" {
                    json!({"type":"plan","operation":operation})
                } else {
                    json!({"type":"run","operation":operation,"previews":matches!(ran,"align"|"reconstruct")})
                }
            }
        };
        lines.push(json!({"id":format!("{}.result",job.id),"command":command}));
        Ok(Self {
            lines,
            roles,
            options,
            intent: None,
            ..Default::default()
        })
    }
}
/// The worker validates the proposed route against the opened geometry before running it.
fn registered_grid(volume: &ArrayDescriptor) -> Option<Value> {
    let names: Vec<_> = volume.axes.iter().map(|axis| axis.name.as_str()).collect();
    if names != ["z", "y", "x"] || volume.shape.len() != 3 {
        return None;
    }
    let mut uniform = volume.axes.iter().map(|axis| match axis.coordinates {
        Coordinates::Uniform { origin, spacing } => Some((origin, spacing)),
        Coordinates::Coordinates { .. } => None,
    });
    let (z, y, x) = (uniform.next()??, uniform.next()??, uniform.next()??);
    Some(json!({
        "nx": volume.shape[2], "ny": volume.shape[1], "nz": volume.shape[0],
        "vx": x.1, "vy": y.1, "vz": z.1,
        "vol_origin": [x.0, y.0, z.0],
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::{JobProgress, TaskProgress, TaskState};

    fn task(request: &str, state: TaskState) -> TaskProgress {
        TaskProgress {
            request: request.into(),
            id: 1,
            parent: None,
            name: "work".into(),
            label: String::new(),
            unit: String::new(),
            done: 0,
            total: None,
            started: 0.,
            time: 0.,
            finished: None,
            pace: Default::default(),
            state,
            devices: Vec::new(),
            metrics: Default::default(),
        }
    }

    #[test]
    fn a_run_says_which_of_its_steps_it_is_on() {
        let script = Script {
            lines: vec![
                json!({"id": "j.open-0", "command": {"type": "open"}}),
                json!({"id": "j.correct", "command": {"type": "run", "operation": {"type": "correct"}}}),
                json!({"id": "j.align", "command": {"type": "run", "operation": {"type": "align"}}}),
                json!({"id": "j.result", "command": {"type": "run", "operation": {"type": "reconstruct"}}}),
            ],
            ..Script::default()
        };
        let mut telemetry = JobProgress::default();
        assert_eq!(script.running_step(&telemetry), Some("Opening the scan"));
        let named = |request: &str, name: &str, parent: Option<u64>| TaskProgress {
            name: name.into(),
            parent,
            ..task(request, TaskState::Running)
        };
        assert!(!script.runs_to_the_result(&named("j.correct", "fit_flat_weights", None)));
        assert!(!script.runs_to_the_result(&named("j.result", "hold_corrected_projections", None)));
        assert!(!script.runs_to_the_result(&named("j.result", "reconstruct", Some(7))));
        assert!(script.runs_to_the_result(&named("j.result", "reconstruct", None)));
        telemetry.answered.insert("j.open-0".into());
        telemetry.tasks.push(task("j.correct", TaskState::Running));
        assert_eq!(script.running_step(&telemetry), Some("Correcting"));
        telemetry
            .answered
            .extend(["j.correct".into(), "j.align".into()]);
        // Between the alignment's answer and the reconstruction's first task.
        assert_eq!(script.running_step(&telemetry), Some("Reconstructing"));
        // A step whose tasks have all finished is still on until its request answers: it
        // may start another task, or write its result.
        telemetry.tasks.push(task("j.result", TaskState::Done));
        assert_eq!(script.running_step(&telemetry), Some("Reconstructing"));
        telemetry.answered.insert("j.result".into());
        assert_eq!(script.running_step(&telemetry), Some("Saving the result"));
        // A single operation keeps its own task titles.
        let single = Script {
            lines: script.lines[3..].to_vec(),
            ..Script::default()
        };
        assert_eq!(single.running_step(&telemetry), None);
    }
}
