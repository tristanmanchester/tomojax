//! What made a result, kept with it, and the key that says whether it already exists.
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use super::run::Extent;

/// One step a result went through: its operation, the way it was done, and that way's
/// settings (null when the way skipped the step).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MadeStep {
    pub operation: String,
    pub way: String,
    pub settings: Value,
}

/// The scan a result was made from, as it was read.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Source {
    pub path: String,
    pub name: String,
    /// How the scan was opened: its geometry, flats and darks, a pinned centre.
    #[serde(default)]
    pub open: Value,
}

/// A result's record, as the worker writes it into the result file (`files.made`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub run_id: String,
    pub steps: Vec<MadeStep>,
    pub extent: Extent,
    pub source: Source,
    /// What the run found: centre, shifts, tilt, by the line that found them.
    #[serde(default)]
    pub found: Value,
    #[serde(default)]
    pub versions: Value,
    #[serde(default)]
    pub devices: Vec<String>,
    #[serde(default)]
    pub resources: Option<crate::resources::Resources>,
    #[serde(default)]
    pub started: Option<u64>,
    /// Milliseconds the run took.
    #[serde(default)]
    pub took: Option<u64>,
}

impl Record {
    /// The key of the result this record describes.
    pub fn key(&self) -> String {
        let done: Vec<MadeStep> = self
            .steps
            .iter()
            .filter(|s| !s.settings.is_null())
            .cloned()
            .collect();
        key(&self.source, &done, self.extent)
    }

    /// A recipe that makes this result again: each step it went through, done the one way
    /// it was done, or skipped where it was skipped. A run of the whole scan with it makes
    /// the whole volume this result is a trial of.
    pub fn recipe(&self, name: &str) -> super::Recipe {
        let steps = self
            .steps
            .iter()
            .map(|made| {
                let doing = if made.settings.is_null() {
                    super::Doing::Skip
                } else {
                    super::Doing::Settings(made.settings.clone())
                };
                super::RecipeStep::new(&made.operation, vec![super::Way::new(&made.way, doing)])
            })
            .collect();
        super::Recipe {
            id: crate::project::new_id("recipe"),
            name: name.into(),
            steps,
            left_out: vec![],
        }
    }
}

/// A result's key: the scan as read, the settings of every step that ran, and the extent.
/// Way and result names, the run and the time are not part of it, so asking again for a
/// result that exists finds it.
pub fn key(source: &Source, steps: &[MadeStep], extent: Extent) -> String {
    let steps: Vec<Value> = steps
        .iter()
        .map(|s| serde_json::json!([s.operation, canonical(&s.settings)]))
        .collect();
    let identity = serde_json::json!({
        "path": source.path,
        "open": canonical(&source.open),
        "steps": steps,
        "extent": extent.slices(),
    });
    let digest = Sha256::digest(identity.to_string().as_bytes());
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// What a result's steps do that another's don't, in a few words for its name: a step added
/// ("with Suppress rings"), dropped ("without Align"), done another way ("Joint alignment") or
/// with other settings ("Align changed"). The first two differences are named; `None` when
/// the steps do the same.
pub fn difference(new: &[MadeStep], old: &[MadeStep]) -> Option<String> {
    let title = |step: &MadeStep| super::expand::operation_title(&step.operation);
    let find = |steps: &'_ [MadeStep], operation: &str| -> Option<MadeStep> {
        steps.iter().find(|s| s.operation == operation).cloned()
    };
    let mut changes = vec![];
    for step in new {
        match find(old, &step.operation) {
            None => changes.push(format!("with {}", title(step))),
            Some(was) if was.way != step.way => changes.push(step.way.clone()),
            Some(was) if canonical(&was.settings) != canonical(&step.settings) => {
                changes.push(format!("{} changed", title(step)));
            }
            Some(_) => {}
        }
    }
    for step in old {
        if find(new, &step.operation).is_none() {
            changes.push(format!("without {}", title(step)));
        }
    }
    (!changes.is_empty()).then(|| changes.into_iter().take(2).collect::<Vec<_>>().join(" · "))
}

/// Settings with keys in order and unset (null) fields dropped, as `recipe::same` compares
/// them.
fn canonical(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = Map::new();
            for k in keys {
                if !map[k].is_null() {
                    out.insert(k.clone(), canonical(&map[k]));
                }
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonical).collect()),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_difference_names_what_the_new_steps_do() {
        let step = |operation: &str, way: &str, settings: serde_json::Value| MadeStep {
            operation: operation.into(),
            way: way.into(),
            settings,
        };
        let align = step("align", "Centre only", json!({"mode": "centre"}));
        let old = vec![align.clone(), step("reconstruct", "Fourier", json!({}))];
        let rings = step("correct.Rings", "Suppress rings", json!({}));
        let mut new = vec![
            rings,
            align.clone(),
            step("reconstruct", "Fourier", json!({})),
        ];
        assert_eq!(
            difference(&new, &old).as_deref(),
            Some("with Suppress rings")
        );
        assert_eq!(
            difference(&old, &new).as_deref(),
            Some("without Suppress rings")
        );
        new[1] = step("align", "Joint alignment", json!({"mode": "joint"}));
        assert_eq!(
            difference(&new, &old).as_deref(),
            Some("with Suppress rings · Joint alignment")
        );
        let tuned = vec![
            step(
                "align",
                "Centre only",
                json!({"mode": "centre", "levels": 2}),
            ),
            old[1].clone(),
        ];
        assert_eq!(difference(&tuned, &old).as_deref(), Some("Align changed"));
        // Unset fields are no change.
        let same = vec![
            step(
                "align",
                "Centre only",
                json!({"mode": "centre", "levels": null}),
            ),
            old[1].clone(),
        ];
        assert_eq!(difference(&same, &old), None);
    }

    use super::*;
    use serde_json::json;

    #[test]
    fn a_record_gives_back_the_recipe_that_made_it() {
        let record = Record {
            run_id: "run-1".into(),
            steps: vec![
                step("flat_dark", "Flats and darks", json!({})),
                step("correct.Rings", "Rings left in", Value::Null),
                step(
                    "align",
                    "Drift, tilt",
                    json!({"fit": ["center", "shifts", "tilt"]}),
                ),
                step("reconstruct", "Fourier", json!({"method": "fourier"})),
            ],
            extent: Extent::Middle { count: 20 },
            source: Source {
                path: "/scan.nxs".into(),
                name: "scan".into(),
                open: Value::Null,
            },
            found: Value::Null,
            versions: Value::Null,
            devices: vec![],
            resources: None,
            started: None,
            took: None,
        };
        let recipe = record.recipe("Drift, tilt · Fourier");
        assert_eq!(recipe.combinations().len(), 1);
        let ways: Vec<_> = recipe.steps.iter().map(|s| &s.ways[0]).collect();
        assert_eq!(ways[1].doing, super::super::Doing::Skip);
        assert_eq!(ways[2].name, "Drift, tilt");
        // Its result is named as the trial was.
        let combination = &recipe.combinations()[0];
        assert_eq!(recipe.name(combination), "Drift, tilt · Fourier");
    }

    fn step(op: &str, way: &str, settings: Value) -> MadeStep {
        MadeStep {
            operation: op.into(),
            way: way.into(),
            settings,
        }
    }

    #[test]
    fn a_key_names_what_was_made_not_what_it_was_called() {
        let source = Source {
            path: "/dls/k11/k11-52567.nxs".into(),
            name: "k11-52567".into(),
            open: json!({"kind": "frames"}),
        };
        let a = [
            step("align", "Centre only", json!({"fit": "center"})),
            step(
                "reconstruct",
                "Fourier",
                json!({"method": "fourier", "filter": null}),
            ),
        ];
        let renamed = [
            step("align", "Centre", json!({"fit": "center"})),
            step("reconstruct", "Fast", json!({"method": "fourier"})),
        ];
        let middle = Extent::Middle { count: 20 };
        assert_eq!(key(&source, &a, middle), key(&source, &renamed, middle));
        assert_ne!(key(&source, &a, middle), key(&source, &a, Extent::Whole));
        let stopped = &a[..1];
        assert_ne!(key(&source, &a, middle), key(&source, stopped, middle));
        let other = Source {
            open: json!({"kind": "frames", "geometry": {"center": 1281.4}}),
            ..source.clone()
        };
        assert_ne!(key(&source, &a, middle), key(&other, &a, middle));
    }
}
