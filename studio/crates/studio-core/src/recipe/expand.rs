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

impl Expansion {
    /// Only the results `wanted` keeps, and the lines they need. A result that already
    /// exists is not made again.
    pub fn only(mut self, wanted: impl Fn(&Planned) -> bool) -> Self {
        self.results.retain(|r| wanted(r));
        let mut needed: std::collections::BTreeSet<String> =
            self.results.iter().map(|r| r.line.clone()).collect();
        for line in self.lines.iter().rev() {
            let id = line["id"].as_str().unwrap_or_default();
            if needed.contains(id)
                && let Some(source) = line["command"]["operation"]["source"]["handle"].as_str()
            {
                needed.insert(source.to_owned());
            }
        }
        self.lines
            .retain(|l| needed.contains(l["id"].as_str().unwrap_or_default()));
        for line in &mut self.lines {
            let id = line["id"].as_str().unwrap_or_default().to_owned();
            if !self.results.iter().any(|r| r.line == id)
                && let Some(fields) = line.as_object_mut()
            {
                fields.remove("publish");
            }
        }
        self
    }
}

impl Expansion {
    /// Each result's numerical steps in order, for planning its memory without opening the
    /// scan: the scan's open command first, then each step reading from the scan's path.
    /// Saving and exporting take no working memory, so they are left out.
    pub fn branches(&self) -> BTreeMap<String, Vec<Value>> {
        let line = |id: &str| self.lines.iter().find(|l| l["id"] == id);
        let mut out = BTreeMap::new();
        for result in &self.results {
            let mut steps = vec![];
            let mut next = Some(result.line.clone());
            while let Some(id) = next.take() {
                let Some(found) = line(&id) else { break };
                let command = &found["command"];
                if command["type"] == "open" {
                    let path = json!({"type": "path", "path": command["path"]});
                    for step in &mut steps {
                        let step: &mut Value = step;
                        step["source"] = path.clone();
                    }
                    steps.push(command.clone());
                    break;
                }
                let operation = &command["operation"];
                next = operation["source"]["handle"].as_str().map(str::to_owned);
                if matches!(
                    operation["type"].as_str(),
                    Some("correct" | "align" | "reconstruct")
                ) {
                    let mut step = operation.clone();
                    if let Some(fields) = step.as_object_mut() {
                        fields.remove("path");
                        fields.remove("result");
                    }
                    steps.push(step);
                }
            }
            steps.reverse();
            out.insert(result.key.clone(), steps);
        }
        out
    }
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
    /// The scan's results made or being made: a new result with one's name and extent is named
    /// by what makes it different.
    pub others: &'a [Made],
    /// The centre of rotation this run is pinned to, in words ("centre at column 150"), or
    /// `None` when the run fits it or takes the file's.
    pub centre: Option<String>,
}

/// A result of the scan that exists or is being made: its name, extent, the steps it did and
/// the centre it was pinned to, in words.
pub struct Made {
    pub name: String,
    pub extent: Extent,
    pub done: Vec<MadeStep>,
    pub centre: Option<String>,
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
    let rows = ["projections", "counts"]
        .iter()
        .find_map(|k| target.input.arrays.get(*k))
        .and_then(|a| a.shape.get(1))
        .and_then(|&r| u32::try_from(r).ok());
    let mut script = Script::new(run, target, run.extent.within(rows)?);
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
    /// How much of the scan, as it applies to this scan's rows.
    extent: Extent,
    target: &'a Target<'a>,
    lines: Vec<Value>,
    keys: BTreeMap<String, Node>,
    results: Vec<Planned>,
    paths: Vec<String>,
}

impl<'a> Script<'a> {
    fn new(run: &'a Run, target: &'a Target<'a>, extent: Extent) -> Self {
        Self {
            run,
            extent,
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
        // Aligning and reconstructing send pictures as they go, for Activity to show live.
        json!({"type": "run", "operation": operation,
            "previews": matches!(op, "align" | "reconstruct")})
    }

    /// The lines of one branch, and the results it makes.
    fn branch(&mut self, recipe: &Recipe, branch: &Combination, open: Node) -> Result<(), String> {
        let mut b = Branch::new(recipe, branch, self.target, open)?;
        if self.corrections(&mut b)? {
            return Ok(());
        }
        let later: Vec<usize> = (0..b.made.len())
            .filter(|&p| !b.group(p).corrects() && b.done(p))
            .collect();
        for place in later {
            match b.group(place) {
                Group::Align => self.align(&mut b, place)?,
                Group::Reconstruct => self.reconstruct(&mut b, place)?,
                Group::Export => self.export(&mut b, place)?,
                _ => {}
            }
        }
        Ok(())
    }

    /// The branch's corrections, run together in one correct line that ends early where an
    /// output is kept. Returns whether the branch ends with them.
    fn corrections(&mut self, b: &mut Branch<'_>) -> Result<bool, String> {
        let frames = self.target.input.kind == "frames";
        let mut flat_dark = json!({});
        let mut corrections: Vec<Value> = vec![];
        for place in (0..b.made.len()).filter(|&p| b.group(p).corrects() && b.done(p)) {
            let step = &b.made[place];
            if step.operation == FLAT_DARK {
                flat_dark = step.settings.clone();
            } else if let Some(kind) = step.operation.strip_prefix(CORRECTION) {
                let mut correction = settings_object(&step.settings);
                correction["type"] = json!(kind);
                corrections.push(correction);
            }
            if b.keep(place)
                && let Some(node) = self.correct(&b.current, frames, &flat_dark, &corrections)
            {
                self.save(b, place, &node, true)?;
            }
        }
        if let Some(node) = self.correct(&b.current, frames, &flat_dark, &corrections) {
            b.current = (node, "self");
        }
        if !b.group(b.end).corrects() {
            return Ok(false);
        }
        if b.current.0.id.ends_with(".open") {
            return Err(
                "This run makes nothing: a corrected scan with no corrections to apply".into(),
            );
        }
        let planned = self.result(b, ".nxs", true);
        let mut operation = json!({"path": planned.path, "slices": self.extent.slices(), "include_scan": true, "force": true});
        self.record_field(&mut operation, &planned);
        let node = self.line(
            "save",
            Self::run("save", operation),
            Some((&b.current.0, b.current.1)),
        );
        self.publish(&node, planned);
        Ok(true)
    }

    fn align(&mut self, b: &mut Branch<'_>, place: usize) -> Result<(), String> {
        let node = self.line(
            "align",
            Self::run("align", b.made[place].settings.clone()),
            Some((&b.current.0, b.current.1)),
        );
        b.found_by.push(node.id.clone());
        if b.keep(place) {
            self.save(b, place, &node, false)?;
        }
        b.current = (node, "scan");
        if place == b.end {
            // An alignment is looked at as the extent's slices, reconstructed directly.
            let planned = self.result(b, ".nxs", false);
            let mut operation = json!({"method": "fbp", "slices": self.extent.slices(), "path": planned.path, "force": true});
            self.record_field(&mut operation, &planned);
            let node = self.line(
                "reconstruct",
                Self::run("reconstruct", operation),
                Some((&b.current.0, b.current.1)),
            );
            self.publish(&node, planned);
        }
        Ok(())
    }

    fn reconstruct(&mut self, b: &mut Branch<'_>, place: usize) -> Result<(), String> {
        let mut operation = settings_object(&b.made[place].settings);
        operation["slices"] = self.extent.slices();
        if place != b.end {
            let node = self.line(
                "reconstruct",
                Self::run("reconstruct", operation),
                Some((&b.current.0, b.current.1)),
            );
            if b.keep(place) {
                self.save(b, place, &node, false)?;
            }
            b.current = (node, "self");
            return Ok(());
        }
        // The reconstruction is the result, written straight into its file.
        let planned = self.result(b, ".nxs", false);
        operation["path"] = json!(planned.path);
        operation["force"] = json!(true);
        self.record_field(&mut operation, &planned);
        let node = self.line(
            "reconstruct",
            Self::run("reconstruct", operation),
            Some((&b.current.0, b.current.1)),
        );
        self.publish(&node, planned);
        Ok(())
    }

    fn export(&mut self, b: &mut Branch<'_>, place: usize) -> Result<(), String> {
        if b.current.1 != "self" || !b.current.0.id.ends_with("-reconstruct") {
            return Err("Saving as files needs a reconstruction before it".into());
        }
        let mut operation = settings_object(&b.made[place].settings);
        let suffix = operation
            .as_object_mut()
            .and_then(|o| o.remove("suffix"))
            .and_then(|s| s.as_str().map(str::to_owned))
            .unwrap_or_else(|| ".tif".into());
        let planned = self.result(b, &suffix, false);
        operation["path"] = json!(planned.path);
        operation["force"] = json!(true);
        self.record_field(&mut operation, &planned);
        let node = self.line(
            "export",
            Self::run("export", operation),
            Some((&b.current.0, b.current.1)),
        );
        self.publish(&node, planned);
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
    fn save(
        &mut self,
        b: &Branch<'_>,
        place: usize,
        node: &Node,
        rows: bool,
    ) -> Result<(), String> {
        let title = operation_title(&b.made[place].operation);
        let name = format!("{} · {title}", b.recipe.name(&prefix(b.combination, place)));
        let planned = self.plan(
            name,
            &b.made[..=place],
            &b.found_by,
            ".nxs",
            rows,
            Some(title),
        );
        let mut operation = json!({"path": planned.path, "include_scan": true, "force": true});
        if rows {
            operation["slices"] = self.extent.slices();
        }
        self.record_field(&mut operation, &planned);
        let saved = self.line("save", Self::run("save", operation), Some((node, "self")));
        self.publish(&saved, planned);
        Ok(())
    }

    /// The branch's own result.
    fn result(&mut self, b: &Branch<'_>, suffix: &str, rows: bool) -> Planned {
        self.plan(
            b.recipe.name(b.combination),
            &b.made,
            &b.found_by,
            suffix,
            rows,
            b.stopped_after.clone(),
        )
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
        let key = record::key(&self.source(), &done, self.extent);
        let name = self.distinct(name, &done);
        let path = self.path(&name, suffix, rows);
        Planned {
            line: String::new(),
            key,
            name,
            path,
            steps: made.to_vec(),
            extent: self.extent,
            stopped_after,
            found_by: found_by.to_vec(),
            asset: None,
        }
    }

    /// A name the scan's other results of this extent don't have: a result of a changed recipe
    /// says what changed, as in "Usual treatment · with Suppress rings", and one that differs
    /// in nothing a step records (a pinned centre, say) is a numbered version.
    fn distinct(&self, name: String, done: &[MadeStep]) -> String {
        let used = |candidate: &str| {
            self.target
                .others
                .iter()
                .any(|m| m.name == candidate && m.extent == self.extent)
                || self.results.iter().any(|r| r.name == candidate)
        };
        let Some(newest) = self
            .target
            .others
            .iter()
            .rev()
            .find(|m| m.name == name && m.extent == self.extent)
        else {
            return name;
        };
        // A result that differs from the newest only by its pinned centre is named by that
        // centre, as when several centres are tried to judge which is right.
        let centre = (self.target.centre != newest.centre).then(|| {
            self.target
                .centre
                .clone()
                .unwrap_or_else(|| "centre not pinned".into())
        });
        if let Some(change) = record::difference(done, &newest.done).or(centre)
            && !used(&format!("{name} · {change}"))
        {
            return format!("{name} · {change}");
        }
        let mut n = 2;
        loop {
            let candidate = format!("{name} · version {n}");
            if !used(&candidate) {
                return candidate;
            }
            n += 1;
        }
    }

    /// A free result path: `<results>/<scan>/<name>_<extent><suffix>`, with no spaces.
    fn path(&mut self, name: &str, suffix: &str, rows: bool) -> String {
        let folder = self.target.results.join(file_name(&self.target.input.name));
        let base = file_stem(&format!("{name} · {}", self.extent.words(rows)));
        let mut n = 1;
        loop {
            let file = if n == 1 {
                format!("{base}{suffix}")
            } else {
                format!("{base}_{n}{suffix}")
            };
            let path = folder.join(file).to_string_lossy().into_owned();
            if !(self.target.taken)(&path) && !self.paths.contains(&path) {
                self.paths.push(path.clone());
                return path;
            }
            n += 1;
        }
    }

    /// What the executor records with the result, in its file and in `files.made`, when it
    /// keeps records (protocol E4): the run, each step and way, the result's key, the scan as
    /// read, and how much of it.
    fn record_field(&self, operation: &mut Value, planned: &Planned) {
        if self.target.fit_store {
            operation["result"] = json!({
                "run_id": self.run.id,
                "steps": planned.steps,
                "key": planned.key,
                "source": self.source(),
                "extent": planned.extent,
            });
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

/// One branch of a run as it is written: what each of its steps does, the step that makes
/// its result, and the line the next step reads.
struct Branch<'r> {
    recipe: &'r Recipe,
    combination: &'r Combination,
    made: Vec<MadeStep>,
    /// The last step that is not skipped, which makes the result.
    end: usize,
    stopped_after: Option<String>,
    /// The alignment lines so far, whose findings the results' records carry.
    found_by: Vec<String>,
    current: (Node, &'static str),
}

impl<'r> Branch<'r> {
    fn new(
        recipe: &'r Recipe,
        combination: &'r Combination,
        target: &Target<'_>,
        open: Node,
    ) -> Result<Self, String> {
        // A scan that pins its centre is not fitted for it again.
        let pins_centre = target
            .input
            .open_parameters
            .pointer("/geometry/detector_center")
            .is_some_and(|c| !c.is_null());
        let made: Vec<MadeStep> = combination
            .0
            .iter()
            .map(|&(step, way)| {
                let (step, way) = (&recipe.steps[step], &recipe.steps[step].ways[way]);
                let mut settings = match &way.doing {
                    Doing::Settings(settings) => settings.clone(),
                    Doing::Skip => Value::Null,
                };
                if step.operation == "align" && pins_centre {
                    settings = unpinned(settings);
                }
                MadeStep {
                    operation: step.operation.clone(),
                    way: way.name.clone(),
                    settings,
                }
            })
            .collect();
        let end = (0..made.len())
            .rev()
            .find(|&p| !made[p].settings.is_null())
            .ok_or("This run makes nothing: every step it reaches is skipped")?;
        let recipe_last = recipe
            .steps
            .iter()
            .rposition(|s| s.on && s.ways.iter().any(|w| w.on));
        let stopped_after = (Some(combination.0[end].0) != recipe_last)
            .then(|| operation_title(&made[end].operation));
        Ok(Self {
            recipe,
            combination,
            made,
            end,
            stopped_after,
            found_by: vec![],
            // A simulation holds the scan it simulated; other inputs are the scan.
            current: (
                open,
                if target.input.kind == "simulation" {
                    "scan"
                } else {
                    "self"
                },
            ),
        })
    }

    fn done(&self, place: usize) -> bool {
        !self.made[place].settings.is_null()
    }

    fn group(&self, place: usize) -> Group {
        self.recipe.steps[self.combination.0[place].0].group()
    }

    /// Whether a step's output is saved besides the result that uses it.
    fn keep(&self, place: usize) -> bool {
        self.recipe.steps[self.combination.0[place].0].keep && place != self.end
    }
}

/// A step's settings as an object to add the run's own fields to.
fn settings_object(settings: &Value) -> Value {
    if settings.is_object() {
        settings.clone()
    } else {
        json!({})
    }
}

/// An alignment for a scan that pins its centre: the centre is not fitted again, and an
/// alignment that fitted only the centre is no step.
fn unpinned(mut settings: Value) -> Value {
    match &mut settings["fit"] {
        Value::Array(parts) => parts.retain(|p| p != "center"),
        fit if fit == "center" => *fit = json!([]),
        _ => {}
    }
    let fits = match &settings["fit"] {
        Value::Array(parts) => !parts.is_empty(),
        Value::String(one) => !one.is_empty(),
        _ => false,
    };
    if fits { settings } else { Value::Null }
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

/// A result's name as a file name a shell takes as it is: "Usual treatment · 20 slices" is
/// "Usual-treatment_20-slices".
fn file_stem(name: &str) -> String {
    file_name(&name.replace(" · ", "_").replace(' ', "-"))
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
                others: &[],
                centre: None,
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
    fn each_result_plans_from_the_scan_path_through_its_own_steps() {
        let recipe = usual_with_branches();
        let run = Run::new(
            &recipe,
            vec!["scan-1".into()],
            Extent::Middle { count: 20 },
            None,
            Where::Queue,
        );
        let e = expanded(&run, "frames", true);
        let branches = e.branches();
        assert_eq!(branches.len(), e.results.len());
        let path = json!({"type": "path", "path": "/dls/k11/nexus/k11-52567.nxs"});
        for (key, steps) in &branches {
            let kinds: Vec<_> = steps.iter().map(|s| s["type"].as_str().unwrap()).collect();
            assert_eq!(kinds, ["open", "correct", "align", "reconstruct"], "{key}");
            // The open command keeps what import supplied, and every step reads the path.
            assert_eq!(steps[0]["geometry"], "parallel");
            assert!(steps[1..].iter().all(|s| s["source"] == path), "{steps:?}");
            // Planning writes nothing.
            assert!(steps[3].get("path").is_none() && steps[3].get("result").is_none());
            assert_eq!(steps[3]["slices"], json!({"type": "middle", "count": 20}));
        }
        // Branches that differ only after Align still differ in their reconstruction.
        let distinct: std::collections::BTreeSet<String> = branches
            .values()
            .map(|s| Value::Array(s.clone()).to_string())
            .collect();
        assert_eq!(distinct.len(), branches.len());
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
            "/dls/results/demo/k11-52567/Rings-suppressed_Centre-only_Fourier_20-slices.nxs"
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
        assert!(e.results[0].path.ends_with("Rings-suppressed_20-rows.nxs"));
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
                .ends_with("k11-52567/Usual-treatment_Whole-scan.nxs")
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
        // The executor keeps Studio's key, the scan as read and the extent verbatim.
        assert_eq!(last["result"]["key"], json!(kept.results[0].key));
        assert_eq!(last["result"]["extent"], json!({"type": "whole"}));
        assert_eq!(last["result"]["source"]["name"], "k11-52567");
    }

    #[test]
    fn a_simulation_is_run_on_the_scan_it_holds() {
        let run = Run::new(
            &Recipe::usual(),
            vec!["s".into()],
            Extent::Whole,
            None,
            Where::Queue,
        );
        let e = expanded(&run, "simulation", false);
        let align = e
            .lines
            .iter()
            .find(|l| l["command"]["operation"]["type"] == "align")
            .unwrap();
        assert_eq!(align["command"]["operation"]["source"]["member"], "scan");
    }

    #[test]
    fn a_scan_that_pins_its_centre_is_not_fitted_again() {
        let run = Run::new(&Recipe::usual(), vec![], Extent::Whole, None, Where::Queue);
        let mut input = scan("frames");
        input.open_parameters = json!({"geometry": {"detector_center": [1.5, 0.0]}});
        let results = PathBuf::from("/r");
        let taken = |_: &str| false;
        let target = Target {
            job: "j",
            input: &input,
            results: &results,
            fit_store: false,
            taken: &taken,
            others: &[],
            centre: None,
        };
        let e = expand(&run, &target).unwrap();
        assert_eq!(ops(&e), ["open", "correct", "reconstruct"]);
        assert_eq!(e.results[0].steps[1].settings, Value::Null);
    }

    #[test]
    fn results_already_made_are_left_out_with_the_lines_only_they_need() {
        let recipe = usual_with_branches();
        let run = Run::new(
            &recipe,
            vec![],
            Extent::Middle { count: 20 },
            None,
            Where::Session,
        );
        let all = expanded(&run, "frames", false);
        let made: Vec<String> = all
            .results
            .iter()
            .filter(|r| r.name.starts_with("Rings left in"))
            .map(|r| r.key.clone())
            .collect();
        let rest = expanded(&run, "frames", false).only(|r| !made.contains(&r.key));
        assert_eq!(rest.results.len(), 4);
        // The rings-left-in branch's correction and alignments are not needed any more.
        assert_eq!(
            ops(&rest),
            [
                "open",
                "correct",
                "align",
                "reconstruct",
                "reconstruct",
                "align",
                "reconstruct",
                "reconstruct"
            ]
        );
        assert_eq!(
            rest.lines.iter().filter(|l| l["publish"] == true).count(),
            4
        );
        let none = expanded(&run, "frames", false).only(|_| false);
        assert!(none.lines.is_empty() && none.results.is_empty());
    }

    #[test]
    fn a_result_path_in_use_gets_a_number() {
        let run = Run::new(&Recipe::usual(), vec![], Extent::Whole, None, Where::Queue);
        let input = scan("frames");
        let results = PathBuf::from("/r");
        let taken = |p: &str| p == "/r/k11-52567/Usual-treatment_Whole-scan.nxs";
        let e = expand(
            &run,
            &Target {
                job: "j",
                input: &input,
                results: &results,
                fit_store: false,
                taken: &taken,
                others: &[],
                centre: None,
            },
        )
        .unwrap();
        assert_eq!(
            e.results[0].path,
            "/r/k11-52567/Usual-treatment_Whole-scan_2.nxs"
        );
    }

    /// A run of a changed recipe on the same slices makes a result named by the change, so
    /// the table, the scan list and Compare can tell the two apart.
    #[test]
    fn a_result_of_a_changed_recipe_is_named_by_its_change() {
        let input = scan("frames");
        let results = PathBuf::from("/r");
        let taken = |_: &str| false;
        let plain = Run::new(&Recipe::usual(), vec![], Extent::Whole, None, Where::Queue);
        let first = expand(
            &plain,
            &Target {
                job: "j",
                input: &input,
                results: &results,
                fit_store: false,
                taken: &taken,
                others: &[],
                centre: None,
            },
        )
        .unwrap();
        let first = &first.results[0];
        assert_eq!(first.name, "Usual treatment");
        let done = |p: &Planned| -> Vec<MadeStep> {
            p.steps
                .iter()
                .filter(|s| !s.settings.is_null())
                .cloned()
                .collect()
        };
        let made = |name: &str, extent: Extent, p: &Planned| Made {
            name: name.into(),
            extent,
            done: done(p),
            centre: None,
        };
        let mut rings = Recipe::usual();
        rings.add_step(crate::recipe::RecipeStep::new(
            &format!("{}Rings", super::CORRECTION),
            vec![crate::recipe::Way::new(
                "Suppress rings",
                crate::recipe::Doing::Settings(json!({})),
            )],
        ));
        let changed = Run::new(&rings, vec![], Extent::Whole, None, Where::Queue);
        let named_at = |run: &Run, others: &[Made], centre: Option<&str>| {
            expand(
                run,
                &Target {
                    job: "j",
                    input: &input,
                    results: &results,
                    fit_store: false,
                    taken: &taken,
                    others,
                    centre: centre.map(str::to_owned),
                },
            )
            .unwrap()
            .results[0]
                .name
                .clone()
        };
        let named = |others: &[Made]| {
            expand(
                &changed,
                &Target {
                    job: "j",
                    input: &input,
                    results: &results,
                    fit_store: false,
                    taken: &taken,
                    others,
                    centre: None,
                },
            )
            .unwrap()
            .results[0]
                .name
                .clone()
        };
        // Nothing of that name yet: the recipe's name.
        assert_eq!(named(&[]), "Usual treatment");
        // The same name on other slices is told apart by How much already.
        let elsewhere = [made("Usual treatment", Extent::Middle { count: 20 }, first)];
        assert_eq!(named(&elsewhere), "Usual treatment");
        let before = [made("Usual treatment", Extent::Whole, first)];
        assert_eq!(named(&before), "Usual treatment · with Suppress rings");
        // That name taken too, by an older result: a numbered version.
        let both = [
            made("Usual treatment", Extent::Whole, first),
            made(
                "Usual treatment · with Suppress rings",
                Extent::Whole,
                first,
            ),
        ];
        assert_eq!(named(&both), "Usual treatment · version 2");
        // Trying centres: the same recipe pinned to another column is named by its centre,
        // and going back to fitting it says so.
        let same = Run::new(&Recipe::usual(), vec![], Extent::Whole, None, Where::Queue);
        assert_eq!(
            named_at(&same, &before, Some("centre at column 150")),
            "Usual treatment · centre at column 150"
        );
        let pinned = [Made {
            centre: Some("centre at column 150".into()),
            ..made("Usual treatment", Extent::Whole, first)
        }];
        assert_eq!(
            named_at(&same, &pinned, None),
            "Usual treatment · centre not pinned"
        );
    }
}
