//! A recipe as a list of steps, each done one or more ways.
//!
//! A step is a correction, the alignment, the reconstruction or an export. It can be
//! switched off without losing its settings, and done several ways, skipping it being one of
//! them. A run makes one result for every combination of the ways that are on, over the steps
//! that are on, except the combinations the recipe leaves out.
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// The operation that brings flats and darks to transmission: `correct`'s own settings.
pub const FLAT_DARK: &str = "flat_dark";
/// A correction step's operation is this prefix and the correction's type, `correct.Rings`.
pub const CORRECTION: &str = "correct.";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Recipe {
    pub id: String,
    pub name: String,
    pub steps: Vec<RecipeStep>,
    /// Combinations a run does not make, each as the ids of its ways on the steps that have
    /// more than one way on, in step order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub left_out: Vec<Vec<String>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RecipeStep {
    pub id: String,
    pub operation: String,
    pub on: bool,
    /// Write what this step produces even when a later step uses it.
    #[serde(default)]
    pub keep: bool,
    pub ways: Vec<Way>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Way {
    pub id: String,
    pub name: String,
    pub on: bool,
    #[serde(rename = "do")]
    pub doing: Doing,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Doing {
    /// The step's operation with these settings.
    Settings(Value),
    /// Leave the step out of this combination.
    Skip,
}

/// Where a step sits in a run. The engine applies corrections by what they act on, counts
/// first and line integrals last, so a step moves only among the steps of its group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Group {
    FlatDark,
    Transmission,
    LineIntegrals,
    Align,
    Reconstruct,
    Export,
}

impl Group {
    pub fn of(operation: &str) -> Self {
        match operation {
            FLAT_DARK => Self::FlatDark,
            "align" => Self::Align,
            "reconstruct" => Self::Reconstruct,
            "export" => Self::Export,
            _ => match operation.strip_prefix(CORRECTION) {
                Some("Zingers" | "RadialDistortion" | "Paganin") => Self::Transmission,
                _ => Self::LineIntegrals,
            },
        }
    }

    /// Whether the step is a correction, which a run applies in one `correct`.
    pub fn corrects(self) -> bool {
        self <= Self::LineIntegrals
    }
}

/// One way chosen for each step that is on, as indices: `(step, way)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Combination(pub Vec<(usize, usize)>);

impl Way {
    pub fn new(name: &str, doing: Doing) -> Self {
        Self {
            id: crate::project::new_id("way"),
            name: name.into(),
            on: true,
            doing,
        }
    }
}

impl RecipeStep {
    pub fn new(operation: &str, ways: Vec<Way>) -> Self {
        Self {
            id: crate::project::new_id("step"),
            operation: operation.into(),
            on: true,
            keep: false,
            ways,
        }
    }

    pub fn group(&self) -> Group {
        Group::of(&self.operation)
    }

    /// The ways a run uses.
    pub fn ways_on(&self) -> impl Iterator<Item = (usize, &Way)> {
        self.ways.iter().enumerate().filter(|(_, w)| w.on)
    }
}

impl Recipe {
    /// The recipe a project starts with: flats and darks, the centre, and the reconstruction
    /// TomoJAX picks for the scan.
    pub fn usual() -> Self {
        Self {
            id: crate::project::new_id("recipe"),
            name: "Usual treatment".into(),
            steps: vec![
                RecipeStep::new(
                    FLAT_DARK,
                    vec![Way::new("Flats and darks", Doing::Settings(json!({})))],
                ),
                RecipeStep::new(
                    "align",
                    vec![Way::new(
                        "Centre only",
                        Doing::Settings(json!({"fit": "center"})),
                    )],
                ),
                RecipeStep::new(
                    "reconstruct",
                    vec![Way::new("Automatic", Doing::Settings(json!({})))],
                ),
            ],
            left_out: vec![],
        }
    }

    pub fn step(&self, id: &str) -> Option<&RecipeStep> {
        self.steps.iter().find(|s| s.id == id)
    }

    pub fn step_mut(&mut self, id: &str) -> Option<&mut RecipeStep> {
        self.steps.iter_mut().find(|s| s.id == id)
    }

    /// The steps a run uses: switched on, with at least one way on.
    fn running(&self) -> impl Iterator<Item = (usize, &RecipeStep)> {
        self.steps
            .iter()
            .enumerate()
            .filter(|(_, s)| s.on && s.ways.iter().any(|w| w.on))
    }

    /// Whether a step's way is part of the combination's name: it has more than one way on.
    fn names(&self, step: usize) -> bool {
        self.steps[step].ways_on().nth(1).is_some()
    }

    /// Every combination of the ways that are on, in step order, including those left out.
    pub fn all_combinations(&self) -> Vec<Combination> {
        let mut all = vec![Combination(vec![])];
        for (index, step) in self.running() {
            all = all
                .into_iter()
                .flat_map(|c| {
                    step.ways_on().map(move |(way, _)| {
                        let mut next = c.0.clone();
                        next.push((index, way));
                        Combination(next)
                    })
                })
                .collect();
        }
        all
    }

    /// The combinations a run makes.
    pub fn combinations(&self) -> Vec<Combination> {
        self.all_combinations()
            .into_iter()
            .filter(|c| !self.left_out.contains(&self.identity(c)))
            .collect()
    }

    /// A combination as the recipe stores a left-out one.
    pub fn identity(&self, combination: &Combination) -> Vec<String> {
        combination
            .0
            .iter()
            .filter(|(step, _)| self.names(*step))
            .map(|&(step, way)| self.steps[step].ways[way].id.clone())
            .collect()
    }

    /// Leave a combination out of runs, or bring it back.
    pub fn set_left_out(&mut self, combination: &Combination, out: bool) {
        let identity = self.identity(combination);
        self.left_out.retain(|c| *c != identity);
        if out {
            self.left_out.push(identity);
        }
    }

    /// A result's name: its ways on the steps that have more than one way on, or the
    /// recipe's name when every step has one.
    pub fn name(&self, combination: &Combination) -> String {
        let parts: Vec<&str> = combination
            .0
            .iter()
            .filter(|(step, _)| self.names(*step))
            .map(|&(step, way)| self.steps[step].ways[way].name.as_str())
            .collect();
        if parts.is_empty() {
            self.name.clone()
        } else {
            parts.join(" · ")
        }
    }

    /// Put a step where it belongs: at the end of its group.
    pub fn add_step(&mut self, step: RecipeStep) {
        let group = step.group();
        let at = self
            .steps
            .iter()
            .rposition(|s| s.group() <= group)
            .map_or(0, |i| i + 1);
        self.steps.insert(at, step);
    }

    /// Move a step one place up or down, within its group. Returns whether it moved.
    pub fn move_step(&mut self, id: &str, up: bool) -> bool {
        let Some(at) = self.steps.iter().position(|s| s.id == id) else {
            return false;
        };
        let to = if up { at.checked_sub(1) } else { Some(at + 1) };
        match to {
            Some(to)
                if to < self.steps.len() && self.steps[to].group() == self.steps[at].group() =>
            {
                self.steps.swap(at, to);
                true
            }
            _ => false,
        }
    }

    /// Remove a step and the left-out combinations that named its ways.
    pub fn remove_step(&mut self, id: &str) {
        let ways: Vec<String> = self
            .step(id)
            .map(|s| s.ways.iter().map(|w| w.id.clone()).collect())
            .unwrap_or_default();
        self.steps.retain(|s| s.id != id);
        self.left_out
            .retain(|c| !c.iter().any(|w| ways.contains(w)));
    }

    /// Ways of one step, both on, that do the same: a run would make the same result twice.
    /// Each is the step and the two ways' names.
    pub fn same_ways(&self) -> Vec<(&RecipeStep, &str, &str)> {
        let mut same = vec![];
        for step in self.steps.iter().filter(|s| s.on) {
            let ways: Vec<&Way> = step.ways.iter().filter(|w| w.on).collect();
            for (i, a) in ways.iter().enumerate() {
                for b in &ways[i + 1..] {
                    let alike = match (&a.doing, &b.doing) {
                        (Doing::Skip, Doing::Skip) => true,
                        (Doing::Settings(x), Doing::Settings(y)) => super::same(x, y),
                        _ => false,
                    };
                    if alike {
                        same.push((step, a.name.as_str(), b.name.as_str()));
                    }
                }
            }
        }
        same
    }

    /// A copy under a new name, with new ids, so changing one leaves the other alone.
    pub fn duplicate(&self, name: &str) -> Self {
        let mut copy = self.clone();
        copy.id = crate::project::new_id("recipe");
        copy.name = name.into();
        let mut renamed = std::collections::BTreeMap::new();
        for step in &mut copy.steps {
            step.id = crate::project::new_id("step");
            for way in &mut step.ways {
                let id = crate::project::new_id("way");
                renamed.insert(std::mem::replace(&mut way.id, id.clone()), id);
            }
        }
        for combination in &mut copy.left_out {
            for way in combination.iter_mut() {
                if let Some(id) = renamed.get(way) {
                    way.clone_from(id);
                }
            }
        }
        copy
    }
}

/// A name for a way, from its operation and settings, until the person gives it one.
pub fn way_name(operation: &str, settings: &Value) -> String {
    match operation {
        FLAT_DARK => "Flats and darks".into(),
        "align" => fit_name(&settings["fit"]),
        "reconstruct" => settings["method"]
            .as_str()
            .filter(|m| *m != "auto")
            .map_or_else(|| "Automatic".into(), crate::operations::method_name),
        other => super::expand::operation_title(other),
    }
}

/// What an alignment fits, in words: "Centre only", "Centre, drift, tilt".
pub fn fit_name(fit: &Value) -> String {
    let parts: Vec<&str> = match fit {
        Value::String(one) => vec![one.as_str()],
        Value::Array(many) => many.iter().filter_map(Value::as_str).collect(),
        _ => vec![],
    };
    let words: Vec<&str> = parts
        .iter()
        .map(|p| match *p {
            "center" => "centre",
            "shifts" => "drift",
            other => other,
        })
        .collect();
    match words.as_slice() {
        [] => "Nothing fitted".into(),
        ["centre"] => "Centre only".into(),
        _ => {
            let joined = words.join(", ");
            let mut chars = joined.chars();
            chars
                .next()
                .map(|c| c.to_uppercase().chain(chars).collect())
                .unwrap_or_default()
        }
    }
}

impl Recipe {
    /// A recipe from settings by operation, as projects before version 4 kept them on a scan
    /// or a saved recipe: `{"correct": {..., "corrections": [...]}, "align": ..., "reconstruct": ...}`.
    /// A missing alignment fits the centre, as it did then; one that fits nothing is no step.
    pub fn from_settings(id: &str, name: &str, settings: &Value) -> Self {
        let mut steps = vec![];
        let mut flat = settings
            .get("correct")
            .filter(|c| c.is_object())
            .cloned()
            .unwrap_or_else(|| json!({}));
        let corrections = flat
            .as_object_mut()
            .and_then(|c| c.remove("corrections"))
            .and_then(|c| c.as_array().cloned())
            .unwrap_or_default();
        steps.push(step_with(FLAT_DARK, flat));
        for mut correction in corrections {
            let kind = correction["type"].as_str().unwrap_or_default().to_owned();
            if let Some(fields) = correction.as_object_mut() {
                fields.remove("type");
            }
            steps.push(step_with(&format!("{CORRECTION}{kind}"), correction));
        }
        let align = settings
            .get("align")
            .cloned()
            .unwrap_or_else(|| json!({"fit": "center"}));
        let fits = match &align["fit"] {
            Value::String(s) => !s.is_empty(),
            Value::Array(a) => !a.is_empty(),
            _ => false,
        };
        if fits {
            steps.push(step_with("align", align));
        }
        let reconstruct = settings
            .get("reconstruct")
            .filter(|r| r.is_object())
            .cloned()
            .unwrap_or_else(|| json!({}));
        steps.push(step_with("reconstruct", reconstruct));
        Self {
            id: id.into(),
            name: name.into(),
            steps,
            left_out: vec![],
        }
    }
}

fn step_with(operation: &str, settings: Value) -> RecipeStep {
    let name = way_name(operation, &settings);
    RecipeStep::new(operation, vec![Way::new(&name, Doing::Settings(settings))])
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn a_way_like_another_is_found_before_it_makes_the_same_result() {
        let mut recipe = Recipe::usual();
        let align = recipe
            .steps
            .iter_mut()
            .find(|s| s.operation == "align")
            .unwrap();
        align
            .ways
            .push(Way::new("Way 2", Doing::Settings(json!({"fit": "center"}))));
        let same = recipe.same_ways();
        assert_eq!(same.len(), 1);
        assert_eq!((same[0].1, same[0].2), ("Centre only", "Way 2"));
        let align = recipe
            .steps
            .iter_mut()
            .find(|s| s.operation == "align")
            .unwrap();
        align.ways[1].doing = Doing::Settings(json!({"fit": ["center", "translations"]}));
        assert!(recipe.same_ways().is_empty());
    }

    fn way(name: &str, settings: Value) -> Way {
        Way::new(name, Doing::Settings(settings))
    }

    /// The mock-up's recipe: rings two ways (done, skipped), align two ways, reconstruct two.
    pub(crate) fn usual_with_branches() -> Recipe {
        let mut recipe = Recipe::usual();
        recipe.add_step(RecipeStep::new(
            "correct.Rings",
            vec![
                way("Rings suppressed", json!({"views": 512})),
                Way::new("Rings left in", Doing::Skip),
            ],
        ));
        let find = |r: &Recipe, op: &str| r.steps.iter().position(|s| s.operation == op).unwrap();
        let align = find(&recipe, "align");
        recipe.steps[align].ways.push(way(
            "Drift, tilt",
            json!({"fit": ["center", "shifts", "tilt"]}),
        ));
        let reconstruct = find(&recipe, "reconstruct");
        recipe.steps[reconstruct].ways = vec![
            way("Fourier", json!({"method": "fourier"})),
            way("FISTA-TV", json!({"method": "fista", "iterations": 200})),
        ];
        recipe
    }

    #[test]
    fn a_run_makes_every_combination_of_the_ways_that_are_on() {
        let mut recipe = usual_with_branches();
        let ops: Vec<_> = recipe.steps.iter().map(|s| s.operation.as_str()).collect();
        assert_eq!(ops, [FLAT_DARK, "correct.Rings", "align", "reconstruct"]);
        let names: Vec<String> = recipe
            .combinations()
            .iter()
            .map(|c| recipe.name(c))
            .collect();
        assert_eq!(names.len(), 8);
        assert_eq!(names[0], "Rings suppressed · Centre only · Fourier");
        assert_eq!(names[7], "Rings left in · Drift, tilt · FISTA-TV");
        // A way switched off is not part of any combination, and the step's other way no
        // longer names results.
        recipe.steps[1].ways[1].on = false;
        let names: Vec<String> = recipe
            .combinations()
            .iter()
            .map(|c| recipe.name(c))
            .collect();
        assert_eq!(names[0], "Centre only · Fourier");
        assert_eq!(names.len(), 4);
        // A step switched off is left out, its settings kept.
        recipe.steps[2].on = false;
        assert_eq!(recipe.combinations().len(), 2);
        assert_eq!(recipe.steps[2].ways.len(), 2);
    }

    #[test]
    fn a_combination_left_out_stays_out_until_brought_back() {
        let mut recipe = usual_with_branches();
        let all = recipe.combinations();
        recipe.set_left_out(&all[5], true);
        assert_eq!(recipe.combinations().len(), 7);
        assert!(!recipe.combinations().contains(&all[5]));
        let copy = recipe.duplicate("Copy");
        assert_eq!(copy.combinations().len(), 7);
        assert_ne!(copy.steps[0].id, recipe.steps[0].id);
        recipe.set_left_out(&all[5], false);
        assert_eq!(recipe.combinations().len(), 8);
        let rings = recipe.steps[1].id.clone();
        recipe.set_left_out(&all[5], true);
        recipe.remove_step(&rings);
        assert!(recipe.left_out.is_empty());
        assert_eq!(recipe.combinations().len(), 4);
    }

    #[test]
    fn a_step_moves_only_among_steps_that_act_on_the_same_quantity() {
        let mut recipe = usual_with_branches();
        recipe.add_step(RecipeStep::new(
            "correct.Zingers",
            vec![way("Zingers", json!({}))],
        ));
        recipe.add_step(RecipeStep::new(
            "correct.RejectViews",
            vec![way("Reject views", json!({}))],
        ));
        let ops =
            |r: &Recipe| -> Vec<String> { r.steps.iter().map(|s| s.operation.clone()).collect() };
        assert_eq!(
            ops(&recipe),
            [
                FLAT_DARK,
                "correct.Zingers",
                "correct.Rings",
                "correct.RejectViews",
                "align",
                "reconstruct"
            ]
        );
        let zingers = recipe.steps[1].id.clone();
        let rings = recipe.steps[2].id.clone();
        let reject = recipe.steps[3].id.clone();
        // Zingers act on transmission, before every line-integral step.
        assert!(!recipe.move_step(&zingers, true));
        assert!(!recipe.move_step(&zingers, false));
        assert!(!recipe.move_step(&rings, true));
        assert!(recipe.move_step(&reject, true));
        assert_eq!(recipe.steps[2].id, reject);
        assert!(!recipe.move_step(&rings, false));
    }
}
