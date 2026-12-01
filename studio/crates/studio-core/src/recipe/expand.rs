//! A run for one scan, as the job script the worker runs.
//!
//! Each combination of the recipe's ways is a branch: open the scan, correct it, align it,
//! reconstruct it, export it, as far as the run goes. Lines with the same operation,
//! settings and source are written once, so branches share the opened scan, the corrections
//! and the fits. A line that makes a result is marked `publish`; the job runner saves each
//! and lists them all in its receipt.
use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Value, json};

use super::list::{CORRECTION, Combination, Doing, FLAT_DARK, Group, Recipe};
use super::record::{self, MadeStep, Source};
use super::run::{Extent, Run};
use crate::project::CapturedInput;

/// A result a job will make.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Planned {
    /// The script line whose output it is.
    pub line: String,
    pub key: String,
    pub name: String,
    pub path: String,
    pub steps: Vec<MadeStep>,
    pub extent: Extent,
    /// The step it stops after, when that is not the recipe's last: "Stopped after Align".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopped_after: Option<String>,
    /// The alignment lines whose findings belong in its record.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub found_by: Vec<String>,
    /// The asset it became once the job finished.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset: Option<String>,
}

pub struct Expansion {
    pub lines: Vec<Value>,
    pub results: Vec<Planned>,
}

/// What an expansion needs besides the run: the job, the scan as captured, where results go,
/// and whether the executor keeps fits and records (protocol E4).
pub struct Target<'a> {
    pub job: &'a str,
    pub input: &'a CapturedInput,
    /// The project's results folder on the data machine.
    pub results: &'a Path,
    pub fit_store: bool,
    /// Whether a result path is already used by another result of the project.
    pub taken: &'a dyn Fn(&str) -> bool,
}

pub fn expand(run: &Run, target: &Target<'_>) -> Result<Expansion, String> {
    let recipe = &run.recipe;
    let stop = match &run.stop_after {
        Some(id) => Some(
            recipe
                .steps
                .iter()
                .position(|s| &s.id == id)
                .ok_or("The step this run stops after is no longer in the recipe")?,
        ),
        None => None,
    };
    let mut branches: Vec<Combination> = Vec::new();
    for combination in recipe.combinations() {
        let kept = Combination(
            combination
                .0
                .into_iter()
                .filter(|(step, _)| stop.is_none_or(|s| *step <= s))
                .collect(),
        );
        if !branches.contains(&kept) {
            branches.push(kept);
        }
    }
    if branches.is_empty() || branches.iter().all(|b| b.0.is_empty()) {
        return Err("This recipe makes nothing: switch on a step and one of its ways".into());
    }
    let mut script = Script::new(run, target);
    let open = script.open();
    for branch in &branches {
        script.branch(recipe, branch, open.clone())?;
    }
    Ok(Expansion {
        lines: script.lines,
        results: script.results,
    })
}

/// A line's place in the script: its id, and the key of its command, which names its source
/// by the source's key so identical work on identical input is the same line.
#[derive(Clone)]
struct Node {
    id: String,
    key: String,
}

struct Script<'a> {
    run: &'a Run,
    target: &'a Target<'a>,
    lines: Vec<Value>,
    keys: BTreeMap<String, Node>,
    results: Vec<Planned>,
    paths: Vec<String>,
}

impl<'a> Script<'a> {
    fn new(run: &'a Run, target: &'a Target<'a>) -> Self {
        Self {
            run,
            target,
            lines: vec![],
            keys: BTreeMap::new(),
            results: vec![],
            paths: vec![],
        }
    }

    fn source(&self) -> Source {
        let input = self.target.input;
        Source {
            path: input.path.to_string(),
            name: input.name.clone(),
            open: input.open_parameters.clone(),
        }
    }

    /// Add a line unless an identical one exists; `parent` and `member` name its source.
    fn line(&mut self, op: &str, mut command: Value, parent: Option<(&Node, &str)>) -> Node {
        let mut keyed = command.clone();
        if let Some((parent, member)) = parent {
            keyed["source"] = json!({"key": parent.key, "member": member});
            command["operation"]["source"] =
                json!({"type": "member", "handle": parent.id, "member": member});
        }
        let key = keyed.to_string();
        if let Some(node) = self.keys.get(&key) {
            return node.clone();
        }
        let id = format!("{}.{}-{op}", self.target.job, self.lines.len());
        self.lines.push(json!({"id": id, "command": command}));
        let node = Node {
            id,
            key: key.clone(),
        };
        self.keys.insert(key, node.clone());
        node
    }

    fn open(&mut self) -> Node {
        let input = self.target.input;
        let mut open = input.open_parameters.clone();
        if !open.is_object() {
            open = json!({});
        }
        open["type"] = json!("open");
        open["path"] = json!(input.path);
        open["kind"] = json!(input.kind);
        if self.target.fit_store {
            open["fit_directory"] = json!(self.fits());
        }
        let key = open.to_string();
        let id = format!("{}.open", self.target.job);
        self.lines.push(json!({"id": id, "command": open}));
        let node = Node {
            id,
            key: key.clone(),
        };
        self.keys.insert(key, node.clone());
        node
    }

    /// Where fits for this scan are kept: `<results>/fits/<scan>`.
    fn fits(&self) -> String {
        self.target
            .results
            .join("fits")
            .join(file_name(&self.target.input.name))
            .to_string_lossy()
            .into_owned()
    }

    fn run(op: &str, mut operation: Value) -> Value {
        if !operation.is_object() {
            operation = json!({});
        }
        operation["type"] = json!(op);
        json!({"type": "run", "operation": operation})
    }

    /// The lines of one branch, and the results it makes.
    fn branch(&mut self, recipe: &Recipe, branch: &Combination, open: Node) -> Result<(), String> {
        let frames = self.target.input.kind == "frames";
        let recipe_last = recipe
            .steps
            .iter()
            .rposition(|s| s.on && s.ways.iter().any(|w| w.on));
        // What each step of the branch does, with the record it leaves.
        let made: Vec<MadeStep> = branch
            .0
            .iter()
            .map(|&(step, way)| {
                let (step, way) = (&recipe.steps[step], &recipe.steps[step].ways[way]);
                MadeStep {
                    operation: step.operation.clone(),
                    way: way.name.clone(),
                    settings: match &way.doing {
                        Doing::Settings(settings) => settings.clone(),
                        Doing::Skip => Value::Null,
                    },
                }
            })
            .collect();
        let done = |place: usize| !made[place].settings.is_null();
        let group = |place: usize| recipe.steps[branch.0[place].0].group();
        // The branch's result is made by its last step that is not skipped.
        let end = (0..made.len())
            .rev()
            .find(|&p| done(p))
            .ok_or("This run makes nothing: every step it reaches is skipped")?;
        let stopped_after =
            (Some(branch.0[end].0) != recipe_last).then(|| operation_title(&made[end].operation));
        let mut found_by: Vec<String> = vec![];
        let mut current = (open, "self");

        // Corrections run together in one correct line, ended early where an output is kept.
        let mut flat_dark = json!({});
        let mut corrections: Vec<Value> = vec![];
        for place in (0..made.len()).filter(|&p| group(p).corrects() && done(p)) {
            let step = &made[place];
            if step.operation == FLAT_DARK {
                flat_dark = step.settings.clone();
            } else if let Some(kind) = step.operation.strip_prefix(CORRECTION) {
                let mut correction = if step.settings.is_object() {
                    step.settings.clone()
                } else {
                    json!({})
                };
                correction["type"] = json!(kind);
                corrections.push(correction);
            }
            if recipe.steps[branch.0[place].0].keep
                && place != end
                && let Some(node) = self.correct(&current, frames, &flat_dark, &corrections)
            {
                let name = format!(
                    "{} · {}",
                    recipe.name(&prefix(branch, place)),
                    operation_title(&step.operation)
                );
                self.save(
                    name,
                    &made[..=place],
                    &node,
                    "self",
                    true,
                    &found_by,
                    Some(operation_title(&step.operation)),
                )?;
            }
        }
        if let Some(node) = self.correct(&current, frames, &flat_dark, &corrections) {
            current = (node, "self");
        }
        if group(end).corrects() {
            if current.0.id.ends_with(".open") {
                return Err(
                    "This run makes nothing: a corrected scan with no corrections to apply".into(),
                );
            }
            let planned = self.plan(
                recipe.name(branch),
                &made,
                &found_by,
                ".nxs",
                true,
                stopped_after,
            );
            let mut operation = json!({"path": planned.path, "slices": self.run.extent.slices(), "include_scan": true, "force": true});
            self.record_field(&mut operation, &planned);
            let node = self.line(
                "save",
                Self::run("save", operation),
                Some((&current.0, current.1)),
            );
            self.publish(&node, planned);
            return Ok(());
        }

        for place in (0..made.len()).filter(|&p| !group(p).corrects() && done(p)) {
            let step = &made[place];
            let keep = recipe.steps[branch.0[place].0].keep && place != end;
            match group(place) {
                Group::Align => {
                    let node = self.line(
                        "align",
                        Self::run("align", step.settings.clone()),
                        Some((&current.0, current.1)),
                    );
                    found_by.push(node.id.clone());
                    if keep {
                        let name = format!("{} · Align", recipe.name(&prefix(branch, place)));
                        self.save(
                            name,
                            &made[..=place],
                            &node,
                            "self",
                            false,
                            &found_by,
                            Some("Align".into()),
                        )?;
                    }
                    current = (node, "scan");
                    if place == end {
                        // An alignment is looked at as the extent's slices, reconstructed directly.
                        let planned = self.plan(
                            recipe.name(branch),
                            &made,
                            &found_by,
                            ".nxs",
                            false,
                            stopped_after.clone(),
                        );
                        let mut operation = json!({"method": "fbp", "slices": self.run.extent.slices(), "path": planned.path, "force": true});
                        self.record_field(&mut operation, &planned);
                        let node = self.line(
                            "reconstruct",
                            Self::run("reconstruct", operation),
                            Some((&current.0, current.1)),
                        );
                        self.publish(&node, planned);
                    }
                }
                Group::Reconstruct => {
                    let mut operation = if step.settings.is_object() {
                        step.settings.clone()
                    } else {
                        json!({})
                    };
                    operation["slices"] = self.run.extent.slices();
                    if place == end {
                        // The reconstruction is the result, written straight into its file.
                        let planned = self.plan(
                            recipe.name(branch),
                            &made,
                            &found_by,
                            ".nxs",
                            false,
                            stopped_after.clone(),
                        );
                        operation["path"] = json!(planned.path);
                        operation["force"] = json!(true);
                        self.record_field(&mut operation, &planned);
                        let node = self.line(
                            "reconstruct",
                            Self::run("reconstruct", operation),
                            Some((&current.0, current.1)),
                        );
                        self.publish(&node, planned);
                    } else {
                        let node = self.line(
                            "reconstruct",
                            Self::run("reconstruct", operation),
                            Some((&current.0, current.1)),
                        );
                        if keep {
                            let name =
                                format!("{} · Reconstruct", recipe.name(&prefix(branch, place)));
                            self.save(
                                name,
                                &made[..=place],
                                &node,
                                "self",
                                false,
                                &found_by,
                                Some("Reconstruct".into()),
                            )?;
                        }
                        current = (node, "self");
                    }
                }
                Group::Export => {
                    if current.1 != "self" || !current.0.id.ends_with("-reconstruct") {
                        return Err("Saving as files needs a reconstruction before it".into());
                    }
                    let mut operation = if step.settings.is_object() {
                        step.settings.clone()
                    } else {
                        json!({})
                    };
                    let suffix = operation
                        .as_object_mut()
                        .and_then(|o| o.remove("suffix"))
                        .and_then(|s| s.as_str().map(str::to_owned))
                        .unwrap_or_else(|| ".tif".into());
                    let planned = self.plan(
                        recipe.name(branch),
                        &made,
                        &found_by,
                        &suffix,
                        false,
                        stopped_after.clone(),
                    );
                    operation["path"] = json!(planned.path);
                    operation["force"] = json!(true);
                    self.record_field(&mut operation, &planned);
                    let node = self.line(
                        "export",
                        Self::run("export", operation),
                        Some((&current.0, current.1)),
                    );
                    self.publish(&node, planned);
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// The correct line for the corrections so far, or none when a corrected scan asks for
    /// none.
    fn correct(
        &mut self,
        current: &(Node, &str),
        frames: bool,
        flat_dark: &Value,
        corrections: &[Value],
    ) -> Option<Node> {
        if !frames && corrections.is_empty() {
            return None;
        }
        let mut operation = if frames && flat_dark.is_object() {
            flat_dark.clone()
        } else {
            json!({})
        };
        operation["corrections"] = json!(corrections);
        Some(self.line(
            "correct",
            Self::run("correct", operation),
            Some((&current.0, current.1)),
        ))
    }

    /// Save a step's output that a later step also uses ("Keep output").
    #[allow(clippy::too_many_arguments)]
    fn save(
        &mut self,
        name: String,
        made: &[MadeStep],
        node: &Node,
        member: &str,
        rows: bool,
        found_by: &[String],
        after: Option<String>,
    ) -> Result<(), String> {
        let planned = self.plan(name, made, found_by, ".nxs", rows, after);
        let mut operation = json!({"path": planned.path, "include_scan": true, "force": true});
        if rows {
            operation["slices"] = self.run.extent.slices();
        }
        self.record_field(&mut operation, &planned);
        let saved = self.line("save", Self::run("save", operation), Some((node, member)));
        self.publish(&saved, planned);
        Ok(())
    }

    /// A result to make: its key, name and file. Skipped steps are part of its record but not
    /// of its key, which is the same as the result of a recipe without that step.
    fn plan(
        &mut self,
        name: String,
        made: &[MadeStep],
        found_by: &[String],
        suffix: &str,
        rows: bool,
        stopped_after: Option<String>,
    ) -> Planned {
        let done: Vec<MadeStep> = made
            .iter()
            .filter(|m| !m.settings.is_null())
            .cloned()
            .collect();
        let key = record::key(&self.source(), &done, self.run.extent);
        let path = self.path(&name, suffix, rows);
        Planned {
            line: String::new(),
            key,
            name,
            path,
            steps: made.to_vec(),
            extent: self.run.extent,
            stopped_after,
            found_by: found_by.to_vec(),
            asset: None,
        }
    }

    /// A free result path: `<results>/<scan>/<name> · <extent><suffix>`.
    fn path(&mut self, name: &str, suffix: &str, rows: bool) -> String {
        let folder = self.target.results.join(file_name(&self.target.input.name));
        let base = file_name(&format!("{name} · {}", self.run.extent.words(rows)));
        let mut n = 1;
        loop {
            let file = if n == 1 {
                format!("{base}{suffix}")
            } else {
                format!("{base} ({n}){suffix}")
            };
            let path = folder.join(file).to_string_lossy().into_owned();
            if !(self.target.taken)(&path) && !self.paths.contains(&path) {
                self.paths.push(path.clone());
                return path;
            }
            n += 1;
        }
    }

    /// The record the executor writes into the file, once it keeps records (protocol E4).
    fn record_field(&self, operation: &mut Value, planned: &Planned) {
        if self.target.fit_store {
            operation["result"] = json!({"run_id": self.run.id, "steps": planned.steps.iter().map(|s| json!({"operation": s.operation, "way": s.way, "settings": s.settings})).collect::<Vec<_>>()});
        }
    }

    fn publish(&mut self, node: &Node, mut planned: Planned) {
        planned.line.clone_from(&node.id);
        if let Some(line) = self.lines.iter_mut().find(|l| l["id"] == node.id.as_str()) {
            line["publish"] = json!(true);
        }
        if !self.results.iter().any(|r| r.line == planned.line) {
            self.results.push(planned);
        }
    }
}

/// The branch up to and including `place`, for naming an output kept there.
fn prefix(branch: &Combination, place: usize) -> Combination {
    Combination(branch.0[..=place].to_vec())
}

/// A step's operation in words, as the run sentence and results table say it.
pub fn operation_title(operation: &str) -> String {
    match operation {
        FLAT_DARK => "Flat and dark".into(),
        "align" => "Align".into(),
        "reconstruct" => "Reconstruct".into(),
        "export" => "Save as files".into(),
        other => match other.strip_prefix(CORRECTION) {
            Some("Zingers") => "Remove zingers".into(),
            Some("Rings") => "Suppress rings".into(),
            Some("Paganin") => "Retrieve phase".into(),
            Some("RejectViews") => "Reject views".into(),
            Some("BeamHardening") => "Correct beam hardening".into(),
            Some("RadialDistortion") => "Undo lens distortion".into(),
            Some(kind) => kind.into(),
            None => other.into(),
        },
    }
}

/// A name made safe as one file or folder name.
pub fn file_name(name: &str) -> String {
    name.chars()
        .map(|c| if c == '/' || c == '\0' { '-' } else { c })
        .collect::<String>()
        .trim()
        .trim_start_matches('.')
        .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe::list::{RecipeStep, Way, tests::usual_with_branches};
    use crate::recipe::run::Where;
    use std::path::PathBuf;

    fn scan(kind: &str) -> CapturedInput {
        CapturedInput {
            asset: "scan-1".into(),
            name: "k11-52567".into(),
            path: "/dls/k11/nexus/k11-52567.nxs".into(),
            kind: kind.into(),
            open_parameters: json!({"geometry": "parallel"}),
            arrays: Default::default(),
        }
    }

    fn expanded(run: &Run, kind: &str, fit_store: bool) -> Expansion {
        let input = scan(kind);
        let results = PathBuf::from("/dls/results/demo");
        let taken = |_: &str| false;
        expand(
            run,
            &Target {
                job: "job-1",
                input: &input,
                results: &results,
                fit_store,
                taken: &taken,
            },
        )
        .unwrap()
    }

    fn ops(e: &Expansion) -> Vec<String> {
        e.lines
            .iter()
            .map(|l| {
                let c = &l["command"];
                c["operation"]["type"]
                    .as_str()
                    .or(c["type"].as_str())
                    .unwrap()
                    .to_owned()
            })
            .collect()
    }

    /// Every field a script sends is one the protocol's operation schema defines.
    fn conforms(e: &Expansion) {
        let schema: Value = serde_json::from_str(
            &std::fs::read_to_string(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../../docs/protocol/operations.schema.json"
            ))
            .unwrap(),
        )
        .unwrap();
        for line in &e.lines {
            let command = &line["command"];
            let (kind, fields) = if command["type"] == "open" {
                ("Open", command)
            } else {
                (
                    match command["operation"]["type"].as_str().unwrap() {
                        "correct" => "Correct",
                        "align" => "Align",
                        "reconstruct" => "Reconstruct",
                        "save" => "Save",
                        "export" => "Export",
                        other => panic!("unexpected operation {other}"),
                    },
                    &command["operation"],
                )
            };
            let properties = schema["$defs"][kind]["properties"].as_object().unwrap();
            for name in fields.as_object().unwrap().keys() {
                assert!(
                    properties.contains_key(name),
                    "{kind} has no field {name}: {line}"
                );
            }
        }
    }

    #[test]
    fn branches_share_the_opened_scan_corrections_and_fits() {
        let recipe = usual_with_branches();
        let run = Run::new(
            &recipe,
            vec!["scan-1".into()],
            Extent::Middle { count: 20 },
            None,
            Where::Session,
        );
        let e = expanded(&run, "frames", false);
        conforms(&e);
        let ops = ops(&e);
        assert_eq!(ops.iter().filter(|o| *o == "open").count(), 1);
        // Rings done and skipped: two corrections, each aligned two ways, each of those
        // reconstructed two ways.
        assert_eq!(ops.iter().filter(|o| *o == "correct").count(), 2);
        assert_eq!(ops.iter().filter(|o| *o == "align").count(), 4);
        assert_eq!(ops.iter().filter(|o| *o == "reconstruct").count(), 8);
        assert_eq!(e.results.len(), 8);
        let first = &e.results[0];
        assert_eq!(first.name, "Rings suppressed · Centre only · Fourier");
        assert_eq!(
            first.path,
            "/dls/results/demo/k11-52567/Rings suppressed · Centre only · Fourier · 20 slices.nxs"
        );
        assert_eq!(first.stopped_after, None);
        let line = e
            .lines
            .iter()
            .find(|l| l["id"] == first.line.as_str())
            .unwrap();
        assert_eq!(line["publish"], true);
        assert_eq!(
            line["command"]["operation"]["slices"],
            json!({"type": "middle", "count": 20})
        );
        assert_eq!(line["command"]["operation"]["path"], json!(first.path));
        // A result's key does not depend on the run, so the same request again finds it.
        let again = expanded(
            &Run::new(
                &recipe,
                vec!["scan-1".into()],
                Extent::Middle { count: 20 },
                None,
                Where::Queue,
            ),
            "frames",
            false,
        );
        assert_eq!(again.results[0].key, first.key);
        let keys: std::collections::BTreeSet<_> = e.results.iter().map(|r| &r.key).collect();
        assert_eq!(keys.len(), 8);
        // The skipped rings step is in the record, not in the key's settings.
        let left_in = e
            .results
            .iter()
            .find(|r| r.name.starts_with("Rings left in"))
            .unwrap();
        assert_eq!(left_in.steps[1].settings, Value::Null);
    }

    #[test]
    fn a_run_stopped_at_align_shows_the_fit_as_slices_reconstructed_directly() {
        let recipe = usual_with_branches();
        let align = recipe
            .steps
            .iter()
            .find(|s| s.operation == "align")
            .unwrap()
            .id
            .clone();
        let run = Run::new(
            &recipe,
            vec![],
            Extent::Middle { count: 20 },
            Some(align),
            Where::Session,
        );
        let e = expanded(&run, "frames", false);
        conforms(&e);
        assert_eq!(e.results.len(), 4);
        assert_eq!(e.results[0].name, "Rings suppressed · Centre only");
        assert_eq!(e.results[0].stopped_after.as_deref(), Some("Align"));
        let line = e
            .lines
            .iter()
            .find(|l| l["id"] == e.results[0].line.as_str())
            .unwrap();
        assert_eq!(line["command"]["operation"]["method"], "fbp");
        assert_eq!(line["command"]["operation"]["source"]["member"], "scan");
        assert_eq!(e.results[0].found_by.len(), 1);
    }

    #[test]
    fn a_run_stopped_at_a_correction_saves_the_rows_of_its_extent() {
        let recipe = usual_with_branches();
        let rings = recipe.steps[1].id.clone();
        let run = Run::new(
            &recipe,
            vec![],
            Extent::Middle { count: 20 },
            Some(rings),
            Where::Session,
        );
        let e = expanded(&run, "frames", false);
        conforms(&e);
        assert_eq!(ops(&e), ["open", "correct", "save", "correct", "save"]);
        assert_eq!(e.results[0].name, "Rings suppressed");
        assert!(
            e.results[0]
                .path
                .ends_with("Rings suppressed · 20 rows.nxs")
        );
        let save = &e.lines[2]["command"]["operation"];
        assert_eq!(save["slices"], json!({"type": "middle", "count": 20}));
        assert_eq!(e.results[1].stopped_after.as_deref(), Some("Flat and dark"));
    }

    #[test]
    fn a_kept_output_is_saved_besides_the_result_that_uses_it() {
        let mut recipe = Recipe::usual();
        recipe.add_step(RecipeStep::new(
            "correct.Rings",
            vec![Way::new("Rings", Doing::Settings(json!({"views": 512})))],
        ));
        recipe.steps[1].keep = true;
        let run = Run::new(&recipe, vec![], Extent::Whole, None, Where::Queue);
        let e = expanded(&run, "frames", false);
        conforms(&e);
        assert_eq!(ops(&e), ["open", "correct", "save", "align", "reconstruct"]);
        assert_eq!(e.results.len(), 2);
        assert_eq!(e.results[0].name, "Usual treatment · Suppress rings");
        assert_eq!(e.results[1].name, "Usual treatment");
        assert!(
            e.results[1]
                .path
                .ends_with("k11-52567/Usual treatment · Whole scan.nxs")
        );
        assert_eq!(e.lines[4]["command"]["operation"]["slices"], Value::Null);
    }

    #[test]
    fn a_corrected_scan_is_not_corrected_again_unless_the_recipe_asks() {
        let run = Run::new(&Recipe::usual(), vec![], Extent::Whole, None, Where::Queue);
        let e = expanded(&run, "scan", false);
        assert_eq!(ops(&e), ["open", "align", "reconstruct"]);
        assert_eq!(
            e.lines[1]["command"]["operation"]["source"]["handle"],
            "job-1.open"
        );
    }

    #[test]
    fn records_and_kept_fits_are_sent_once_the_executor_keeps_them() {
        let run = Run::new(&Recipe::usual(), vec![], Extent::Whole, None, Where::Queue);
        let plain = expanded(&run, "frames", false);
        assert!(
            plain
                .lines
                .iter()
                .all(|l| l["command"].get("fit_directory").is_none()
                    && l["command"]["operation"].get("result").is_none())
        );
        let kept = expanded(&run, "frames", true);
        conforms(&kept);
        assert_eq!(
            kept.lines[0]["command"]["fit_directory"],
            "/dls/results/demo/fits/k11-52567"
        );
        let last = &kept.lines.last().unwrap()["command"]["operation"];
        assert_eq!(last["result"]["run_id"], json!(run.id));
        assert_eq!(last["result"]["steps"][1]["way"], "Centre only");
    }

    #[test]
    fn a_result_path_in_use_gets_a_number() {
        let run = Run::new(&Recipe::usual(), vec![], Extent::Whole, None, Where::Queue);
        let input = scan("frames");
        let results = PathBuf::from("/r");
        let taken = |p: &str| p == "/r/k11-52567/Usual treatment · Whole scan.nxs";
        let e = expand(
            &run,
            &Target {
                job: "j",
                input: &input,
                results: &results,
                fit_store: false,
                taken: &taken,
            },
        )
        .unwrap();
        assert_eq!(
            e.results[0].path,
            "/r/k11-52567/Usual treatment · Whole scan (2).nxs"
        );
    }
}
