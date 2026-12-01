//! Version 3 projects kept processing settings on each scan (`recipe.edits`), saved recipes
//! as settings by operation, and variants: a second entry for a scan with its own settings.
//! Version 4 keeps settings only in recipes. Each distinct set of a scan's settings becomes
//! one recipe, a variant becomes its scan plus a recipe, and each result a run made gets a
//! record of what made it, from its job.
use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::recipe::record::{MadeStep, Record, Source};
use crate::recipe::run::Extent;
use crate::recipe::{Doing, Recipe};

pub(super) fn migrate(project: &mut Value) {
    // Saved run recipes keep their ids, which series refer to. Recipes for one operation go.
    let saved: BTreeMap<String, (String, Value)> = take_array(project, "recipes")
        .into_iter()
        .filter(|r| r["operation"] == crate::recipe::RUN)
        .map(|r| {
            let id = text(&r["id"]);
            (id, (text(&r["name"]), r["parameters"].clone()))
        })
        .collect();
    let mut recipes = Recipes {
        list: saved
            .iter()
            .map(|(id, (name, settings))| Recipe::from_settings(id, name, settings))
            .collect(),
        usual: None,
        saved,
    };
    let mut variants: BTreeMap<String, String> = BTreeMap::new();
    let mut assets = take_array(project, "assets");
    for asset in &mut assets {
        if let Some((variant, parent)) = recipes.carry(asset) {
            variants.insert(variant, parent);
        }
    }
    // Variants go; what they made belongs to their scan.
    assets.retain(|a| !variants.contains_key(&text(&a["id"])));
    for asset in &mut assets {
        if let Some(parent) = asset["parent"]
            .as_str()
            .and_then(|p| variants.get(p))
            .cloned()
        {
            asset["parent"] = json!(parent);
        }
    }
    let jobs = take_array(project, "jobs");
    for job in jobs.iter().filter(|j| j["operation"] == crate::recipe::RUN) {
        let Some(result) = job["result"].as_str() else {
            continue;
        };
        if let Some(asset) = assets.iter_mut().find(|a| a["id"] == result) {
            asset["made"] = json!(record(job));
        }
    }
    let mut recipes = recipes.list;
    if recipes.is_empty() {
        // Every project has a recipe to start from.
        recipes.push(Recipe::usual());
    }
    project["assets"] = json!(assets);
    project["jobs"] = json!(jobs);
    project["recipes"] = json!(recipes);
    project["runs"] = json!([]);
    project["version"] = json!(super::VERSION);
}

/// The recipes a version 3 project becomes, as its scans are carried over.
struct Recipes {
    list: Vec<Recipe>,
    /// The id of the shared recipe for scans that followed none and changed nothing.
    usual: Option<String>,
    /// Saved run recipes by id: their name and settings by operation.
    saved: BTreeMap<String, (String, Value)>,
}

impl Recipes {
    /// Carry one asset over: its own Load settings stay on it, and a scan picks the recipe
    /// its settings make. Returns a variant's id and its scan's, as variants go.
    fn carry(&mut self, asset: &mut Value) -> Option<(String, String)> {
        let fields = asset.as_object_mut()?;
        let old = fields.remove("recipe").unwrap_or(Value::Null);
        let variant_of = fields.remove("variant_of").filter(|v| !v.is_null());
        let mut edits = old["edits"].as_object().cloned().unwrap_or_default();
        if let Some(load) = edits.remove("open") {
            fields.insert("load".into(), load);
        }
        // Scans pick a recipe; results and volumes do not.
        let result = fields
            .get("provenance")
            .and_then(|p| p["operation"].as_str())
            .is_some_and(|operation| operation != "open");
        let scan = matches!(
            text(&fields["kind"]).as_str(),
            "scan" | "frames" | "simulation"
        ) || fields
            .get("arrays")
            .is_some_and(|a| a.get("projections").is_some() || a.get("counts").is_some());
        if variant_of.is_none() && (result || !scan) {
            return None;
        }
        let follows = old["recipe"]
            .as_str()
            .filter(|id| self.saved.contains_key(*id))
            .map(str::to_owned);
        let recipe = self.pick(follows.as_deref(), &edits, &text(&fields["name"]));
        match variant_of {
            // The variant's scan is its parent entry; its settings are the recipe it made.
            Some(_) => {
                let parent = fields.get("parent").and_then(Value::as_str)?;
                Some((text(&fields["id"]), parent.to_owned()))
            }
            None => {
                fields.insert("recipe".into(), json!(recipe));
                None
            }
        }
    }

    /// The recipe a scan's settings make: the one it followed when it changed nothing, else
    /// its own, shared with any scan whose settings were the same.
    fn pick(
        &mut self,
        follows: Option<&str>,
        edits: &serde_json::Map<String, Value>,
        scan: &str,
    ) -> String {
        if edits.is_empty() {
            return match follows {
                Some(id) => id.to_owned(),
                None => self
                    .usual
                    .get_or_insert_with(|| {
                        let recipe = Recipe::usual();
                        let id = recipe.id.clone();
                        self.list.push(recipe);
                        id
                    })
                    .clone(),
            };
        }
        // The scan's settings over the recipe it followed, as one recipe of their own.
        let base = follows.and_then(|id| self.saved.get(id));
        let mut settings = base
            .map(|(_, s)| s.clone())
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({}));
        for (operation, value) in edits {
            settings[operation] = value.clone();
        }
        let name = match base {
            Some((base, _)) => format!("{base}, as for {scan}"),
            None => format!("As for {scan}"),
        };
        let candidate = Recipe::from_settings(&crate::project::new_id("recipe"), &name, &settings);
        if let Some(existing) = self.list.iter().find(|r| same_steps(r, &candidate)) {
            return existing.id.clone();
        }
        let id = candidate.id.clone();
        self.list.push(candidate);
        id
    }
}

/// What a version 3 run's job made a result from: its steps, the scan it read, and when.
fn record(job: &Value) -> Record {
    let input = &job["inputs"][0];
    let mut steps = vec![];
    for step in job["parameters"]["steps"].as_array().into_iter().flatten() {
        let operation = text(&step["operation"]);
        let settings = step["parameters"].clone();
        if operation == "correct" {
            let recipe = Recipe::from_settings("", "", &json!({"correct": settings, "align": {}}));
            for s in recipe.steps.iter().filter(|s| s.group().corrects()) {
                if let Doing::Settings(settings) = &s.ways[0].doing {
                    steps.push(MadeStep {
                        operation: s.operation.clone(),
                        way: s.ways[0].name.clone(),
                        settings: settings.clone(),
                    });
                }
            }
        } else {
            steps.push(MadeStep {
                way: crate::recipe::way_name(&operation, &settings),
                operation,
                settings,
            });
        }
    }
    let started = job["started"].as_u64();
    Record {
        run_id: text(&job["id"]),
        steps,
        extent: Extent::Whole,
        source: Source {
            path: text(&input["path"]),
            name: text(&input["name"]),
            open: input["open_parameters"].clone(),
        },
        found: job["found"].clone(),
        versions: Value::Null,
        devices: job["script"]["devices"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|d| d.as_str().map(str::to_owned))
            .collect(),
        resources: serde_json::from_value(job["script"]["resources"].clone()).ok(),
        started,
        took: job["finished"]
            .as_u64()
            .zip(started)
            .map(|(f, s)| f.saturating_sub(s)),
    }
}

/// Two recipes do the same: the same operations with the same settings, in order.
fn same_steps(a: &Recipe, b: &Recipe) -> bool {
    let settings = |r: &Recipe| -> Vec<(String, Value)> {
        r.steps
            .iter()
            .map(|s| {
                let doing = match &s.ways[0].doing {
                    Doing::Settings(v) => v.clone(),
                    Doing::Skip => Value::Null,
                };
                (s.operation.clone(), doing)
            })
            .collect()
    };
    let (x, y) = (settings(a), settings(b));
    x.len() == y.len()
        && x.iter()
            .zip(&y)
            .all(|((o1, s1), (o2, s2))| o1 == o2 && crate::recipe::same(s1, s2))
}

fn take_array(project: &mut Value, key: &str) -> Vec<Value> {
    match project.get_mut(key).map(Value::take) {
        Some(Value::Array(items)) => items,
        _ => vec![],
    }
}

fn text(value: &Value) -> String {
    value.as_str().unwrap_or_default().to_owned()
}
