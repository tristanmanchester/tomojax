//! A scan's recipe: the processing steps one run applies to it, in order.
//!
//! A run is one job. Its script opens the scan, then corrects, aligns and reconstructs it,
//! each step reading the one before; the reconstruction is the job's product. Load reads the
//! file before any run, and Export writes the product once the run has made it.
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// The operation a recipe run is captured as.
pub const RUN: &str = "pipeline";

/// A step of the pipeline, in the order a run applies them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub enum Step {
    Load,
    #[default]
    Correct,
    Align,
    Reconstruct,
    Export,
}

impl Step {
    pub const ALL: [Self; 5] = [
        Self::Load,
        Self::Correct,
        Self::Align,
        Self::Reconstruct,
        Self::Export,
    ];

    /// The operation whose settings the step holds.
    pub fn operation(self) -> &'static str {
        match self {
            Self::Load => "open",
            Self::Correct => "correct",
            Self::Align => "align",
            Self::Reconstruct => "reconstruct",
            Self::Export => "export",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Load => "Load",
            Self::Correct => "Correct",
            Self::Align => "Align",
            Self::Reconstruct => "Reconstruct",
            Self::Export => "Export",
        }
    }

    pub fn of_operation(operation: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.operation() == operation)
    }

    /// The steps a run executes, in order.
    pub fn runs(self) -> bool {
        matches!(self, Self::Correct | Self::Align | Self::Reconstruct)
    }
}

/// What each step does when nothing has been chosen: the standard corrections, the centre
/// of rotation, and the reconstruction TomoJAX picks for the scan.
pub fn default_settings(step: Step) -> Value {
    match step {
        Step::Align => json!({"fit": "center"}),
        _ => json!({}),
    }
}

/// The settings a scan's run uses, with the saved recipe it follows.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ScanRecipe {
    /// The saved recipe the scan follows, by id; `None` follows the defaults.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    /// The scan's own settings for each step, by operation, where they differ from the recipe.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub edits: BTreeMap<String, Value>,
}

impl ScanRecipe {
    /// Whether the scan follows the defaults with no edits of its own.
    pub fn is_empty(&self) -> bool {
        self.recipe.is_none() && self.edits.is_empty()
    }

    /// A step's settings: the scan's own edit, else the recipe's, else the default.
    pub fn settings(&self, step: Step, recipe: Option<&Value>) -> Value {
        let op = step.operation();
        self.edits
            .get(op)
            .or_else(|| recipe.and_then(|r| r.get(op)))
            .cloned()
            .unwrap_or_else(|| default_settings(step))
    }

    /// Record a step's settings, dropping the edit when it matches what the scan would use anyway.
    pub fn set(&mut self, step: Step, settings: Value, recipe: Option<&Value>) {
        let op = step.operation();
        let base = recipe
            .and_then(|r| r.get(op))
            .cloned()
            .unwrap_or_else(|| default_settings(step));
        if same(&settings, &base) {
            self.edits.remove(op);
        } else {
            self.edits.insert(op.into(), settings);
        }
    }

    /// Record a step's settings as an edit unless they are the same as `base`, what the scan
    /// would run without one, as the settings form spells it out.
    pub fn keep(&mut self, step: Step, settings: Value, base: &Value) {
        if same(&settings, base) {
            self.edits.remove(step.operation());
        } else {
            self.edits.insert(step.operation().into(), settings);
        }
    }

    pub fn edited(&self, step: Step) -> bool {
        self.edits.contains_key(step.operation())
    }
}

/// Two settings objects are the same when they differ only in unset (null) fields.
pub fn same(a: &Value, b: &Value) -> bool {
    let set = |v: &Value| -> BTreeMap<String, Value> {
        v.as_object()
            .map(|m| {
                m.iter()
                    .filter(|(_, v)| !v.is_null())
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect()
            })
            .unwrap_or_default()
    };
    set(a) == set(b)
}

/// The steps a run executes for an input of `kind`: corrections for raw frames, or when a
/// corrected scan asks for any; alignment when it fits anything; always the reconstruction.
pub fn steps_to_run(kind: &str, settings: impl Fn(Step) -> Value) -> Vec<(Step, Value)> {
    let mut steps = Vec::new();
    let correct = settings(Step::Correct);
    let asks = correct
        .get("corrections")
        .and_then(Value::as_array)
        .is_some_and(|s| !s.is_empty());
    if kind == "frames" || asks {
        steps.push((Step::Correct, correct));
    }
    let align = settings(Step::Align);
    let fits = match align.get("fit") {
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        _ => false,
    };
    if fits {
        steps.push((Step::Align, align));
    }
    steps.push((Step::Reconstruct, settings(Step::Reconstruct)));
    steps
}

/// A run's job settings: its steps, in order, each with its operation's parameters.
pub fn run_parameters(steps: &[(Step, Value)]) -> Value {
    json!({
        "steps": steps
            .iter()
            .map(|(step, parameters)| json!({"operation": step.operation(), "parameters": parameters}))
            .collect::<Vec<_>>()
    })
}

/// The member of a step's product the next step reads: an alignment hands on its aligned scan.
pub fn handed_on(operation: &str) -> &'static str {
    if operation == "align" { "scan" } else { "self" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_is_one_script_whose_steps_read_the_step_before() {
        use crate::project::{CapturedInput, Job, script::Script};
        let input = CapturedInput {
            asset: "scan-1".into(),
            name: "k11-52567".into(),
            path: "/dls/k11/k11-52567.nxs".into(),
            kind: "frames".into(),
            open_parameters: json!({}),
            arrays: Default::default(),
        };
        let recipe = ScanRecipe::default();
        let steps = steps_to_run("frames", |s| recipe.settings(s, None));
        let job = Job::new(RUN, run_parameters(&steps), vec![input]);
        let script = Script::build(&job, true, String::new(), None).unwrap();
        let ids: Vec<_> = script
            .lines
            .iter()
            .map(|l| l["id"].as_str().unwrap())
            .collect();
        let id = &job.id;
        assert_eq!(
            ids,
            [
                format!("{id}.open-0"),
                format!("{id}.correct"),
                format!("{id}.align"),
                format!("{id}.result")
            ]
        );
        let op = |i: usize| &script.lines[i]["command"]["operation"];
        let candidate = &script.lines[1]["slabs"];
        assert_eq!(candidate["type"], "reconstruct_slabs");
        assert_eq!(candidate["alignment"]["fit"], op(2)["fit"]);
        assert_eq!(candidate["source"], op(1)["source"]);
        assert_eq!(op(1)["type"], "correct");
        assert_eq!(
            op(1)["source"],
            json!({"type":"member","handle":format!("{id}.open-0"),"member":"self"})
        );
        assert_eq!(op(2)["type"], "align");
        assert_eq!(op(2)["fit"], "center");
        assert_eq!(op(2)["source"]["handle"], format!("{id}.correct"));
        assert_eq!(op(3)["type"], "reconstruct");
        assert_eq!(
            op(3)["source"],
            json!({"type":"member","handle":format!("{id}.align"),"member":"scan"})
        );
        assert_eq!(script.lines[3]["command"]["previews"], true);
    }

    #[test]
    fn raw_frames_are_corrected_and_the_centre_found_before_reconstruction() {
        let recipe = ScanRecipe::default();
        let steps = steps_to_run("frames", |s| recipe.settings(s, None));
        let ops: Vec<_> = steps.iter().map(|(s, _)| s.operation()).collect();
        assert_eq!(ops, ["correct", "align", "reconstruct"]);
        assert_eq!(steps[1].1, json!({"fit": "center"}));
    }

    #[test]
    fn a_corrected_scan_skips_corrections_unless_it_asks_for_some() {
        let mut recipe = ScanRecipe::default();
        let ops = |r: &ScanRecipe| -> Vec<&str> {
            steps_to_run("scan", |s| r.settings(s, None))
                .iter()
                .map(|(s, _)| s.operation())
                .collect()
        };
        assert_eq!(ops(&recipe), ["align", "reconstruct"]);
        recipe.set(
            Step::Correct,
            json!({"corrections": [{"type": "Rings"}]}),
            None,
        );
        assert_eq!(ops(&recipe), ["correct", "align", "reconstruct"]);
        recipe.set(Step::Align, json!({"fit": null}), None);
        assert_eq!(ops(&recipe), ["correct", "reconstruct"]);
    }

    #[test]
    fn an_edit_matching_the_recipe_is_not_kept() {
        let saved = json!({"reconstruct": {"method": "fbp"}});
        let mut recipe = ScanRecipe {
            recipe: Some("r".into()),
            ..Default::default()
        };
        recipe.set(Step::Reconstruct, json!({"method": "sirt"}), Some(&saved));
        assert!(recipe.edited(Step::Reconstruct));
        assert_eq!(
            recipe.settings(Step::Reconstruct, Some(&saved)),
            json!({"method": "sirt"})
        );
        recipe.set(
            Step::Reconstruct,
            json!({"method": "fbp", "filter": null}),
            Some(&saved),
        );
        assert!(!recipe.edited(Step::Reconstruct));
        assert_eq!(
            recipe.settings(Step::Reconstruct, Some(&saved)),
            json!({"method": "fbp"})
        );
    }
}
