//! The Recipes page: a recipe as a list of steps, each done one or more ways.
use super::*;
use studio_core::recipe::list::{CORRECTION, FLAT_DARK};
use studio_core::recipe::{Doing, Recipe, RecipeStep, Way, way_name};

/// The recipe editor's own state: what is shown and the text being typed.
#[derive(Default)]
pub struct RecipeEditor {
    /// The recipe on the page, by id; the first recipe when none was chosen.
    pub shown: Option<String>,
    /// The step whose ways are open.
    pub open_step: Option<String>,
    pub query: rune::TextEdit,
    pub name: rune::TextEdit,
    /// The recipe whose name `name` holds.
    pub named: Option<String>,
    /// Steps whose ways show every setting, not only those in use.
    pub all_settings: std::collections::BTreeSet<String>,
    /// The menu of steps to add is open.
    pub adding: bool,
    /// Each way's name, by way id.
    pub way_names: BTreeMap<String, rune::TextEdit>,
    /// Each way's settings as typed, by way id and field.
    pub fields: BTreeMap<(String, String), rune::TextEdit>,
    /// The setting being varied: step, way and field.
    pub varying: Option<(String, String, String)>,
    /// The values typed for the setting being varied.
    pub vary_values: rune::TextEdit,
    /// The last removal, until the next edit: Undo puts it back.
    pub removed: Option<Removed>,
}

/// What a removal took away, kept whole so Undo restores it exactly: the project's recipes
/// and which recipe each scan picked, as they were before.
pub struct Removed {
    /// What was removed, in a sentence.
    pub words: String,
    recipes: Vec<Recipe>,
    picks: Vec<(String, Option<String>)>,
    shown: Option<String>,
}

#[derive(Clone, Debug)]
pub enum RecipeAction {
    Show(String),
    New,
    Duplicate,
    Delete,
    Add(String),
    Remove(String),
    Switch(String, bool),
    Keep(String, bool),
    Move(String, bool),
    Open(Option<String>),
    AddWay(String),
    AddSkip(String),
    RemoveWay(String, String),
    SwitchWay(String, String, bool),
    /// Set one setting of a way to a value.
    Set {
        step: String,
        way: String,
        field: String,
        value: Value,
    },
    /// Start giving a setting several values.
    Vary(String, String, String),
    /// Make one way per value typed for the setting being varied.
    ApplyVary,
    /// Leave a combination out of runs, or bring it back; by way ids.
    LeaveOut(Vec<String>, bool),
    ToggleAdding,
    /// Put back what the last removal took away.
    Undo,
}

impl AppState {
    /// The recipe the Recipes page shows.
    pub(crate) fn shown_recipe(&self) -> Option<&Recipe> {
        let recipes = &self.project.as_ref()?.document.recipes;
        self.ui
            .recipe
            .shown
            .as_ref()
            .and_then(|id| recipes.iter().find(|r| &r.id == id))
            .or_else(|| recipes.first())
    }

    fn shown_recipe_mut(&mut self) -> Result<&mut Recipe, String> {
        let shown = self.shown_recipe().ok_or("Make a recipe first")?.id.clone();
        self.project
            .as_mut()
            .ok_or("Open a project")?
            .document
            .recipes
            .iter_mut()
            .find(|r| r.id == shown)
            .ok_or_else(|| "The recipe is gone".into())
    }

    /// How many scans pick a recipe.
    pub(crate) fn recipe_users(&self, id: &str) -> usize {
        let Some(project) = &self.project else {
            return 0;
        };
        let first = project.document.recipes.first().map(|r| r.id.as_str());
        project
            .document
            .assets
            .iter()
            .filter(|a| super::scan_runs_recipe(a))
            .filter(|a| a.recipe.as_deref().or(first) == Some(id))
            .count()
    }

    pub(crate) fn recipe_edit(&mut self, action: RecipeAction) -> Result<(), String> {
        let removal = self.removal(&action);
        let looking = matches!(
            action,
            RecipeAction::Show(_) | RecipeAction::Open(_) | RecipeAction::ToggleAdding
        );
        self.apply_recipe_edit(action)?;
        // Any other edit keeps the removal: Undo would otherwise undo that edit too.
        if !looking {
            self.ui.recipe.removed = removal;
        }
        Ok(())
    }

    /// Put back the project's recipes and the scans' picks as they were before the last removal.
    fn undo_removal(&mut self) -> Result<(), String> {
        let removed = self.ui.recipe.removed.take().ok_or("Nothing to undo")?;
        let project = self.project.as_mut().ok_or("Open a project")?;
        project.document.recipes = removed.recipes;
        for (id, pick) in removed.picks {
            if let Some(asset) = project.document.asset_mut(&id) {
                asset.recipe = pick;
            }
        }
        self.show_recipe(removed.shown);
        Ok(())
    }

    fn apply_recipe_edit(&mut self, action: RecipeAction) -> Result<(), String> {
        match action {
            RecipeAction::Undo => self.undo_removal()?,
            RecipeAction::Show(id) => self.show_recipe(Some(id)),
            RecipeAction::New => {
                let mut recipe = Recipe::usual();
                recipe.name = self.free_recipe_name("New recipe");
                self.add_recipe(recipe)?;
            }
            RecipeAction::Duplicate => {
                let shown = self.shown_recipe().ok_or("Make a recipe first")?;
                let name = self.free_recipe_name(&format!("{} copy", shown.name));
                let copy = shown.duplicate(&name);
                self.add_recipe(copy)?;
            }
            RecipeAction::Delete => {
                let shown = self.shown_recipe().ok_or("Make a recipe first")?.id.clone();
                let project = self.project.as_mut().ok_or("Open a project")?;
                if project.document.recipes.len() == 1 {
                    return Err("A project keeps at least one recipe".into());
                }
                project.document.recipes.retain(|r| r.id != shown);
                for asset in &mut project.document.assets {
                    if asset.recipe.as_deref() == Some(shown.as_str()) {
                        asset.recipe = None;
                    }
                }
                self.show_recipe(None);
            }
            RecipeAction::Add(operation) => {
                let settings = json!({});
                let step = RecipeStep::new(
                    &operation,
                    vec![Way::new(
                        &way_name(&operation, &settings),
                        Doing::Settings(settings),
                    )],
                );
                let id = step.id.clone();
                self.shown_recipe_mut()?.add_step(step);
                self.ui.recipe.adding = false;
                self.ui.recipe.open_step = Some(id);
            }
            RecipeAction::Remove(step) => self.shown_recipe_mut()?.remove_step(&step),
            RecipeAction::Switch(step, on) => self.with_step(&step, |s| s.on = on)?,
            RecipeAction::Keep(step, keep) => self.with_step(&step, |s| s.keep = keep)?,
            RecipeAction::Move(step, up) => {
                self.shown_recipe_mut()?.move_step(&step, up);
            }
            RecipeAction::Open(step) => self.ui.recipe.open_step = step,
            action @ (RecipeAction::AddWay(_)
            | RecipeAction::AddSkip(_)
            | RecipeAction::RemoveWay(..)
            | RecipeAction::SwitchWay(..)
            | RecipeAction::Set { .. }
            | RecipeAction::Vary(..)) => self.way_edit(action)?,
            RecipeAction::ApplyVary => self.apply_vary()?,
            RecipeAction::LeaveOut(identity, out) => {
                let recipe = self.shown_recipe_mut()?;
                recipe.left_out.retain(|c| *c != identity);
                if out {
                    recipe.left_out.push(identity);
                }
            }
            RecipeAction::ToggleAdding => self.ui.recipe.adding = !self.ui.recipe.adding,
        }
        self.mark_dirty();
        Ok(())
    }

    /// An edit of one of a step's ways.
    fn way_edit(&mut self, action: RecipeAction) -> Result<(), String> {
        match action {
            RecipeAction::AddWay(step) => self.with_step(&step, |s| {
                let settings = s
                    .ways
                    .iter()
                    .rev()
                    .find_map(|w| match &w.doing {
                        Doing::Settings(v) => Some(v.clone()),
                        Doing::Skip => None,
                    })
                    .unwrap_or_else(|| json!({}));
                let name = format!("{PLACEHOLDER} {}", s.ways.len() + 1);
                s.ways.push(Way::new(&name, Doing::Settings(settings)));
            })?,
            RecipeAction::AddSkip(step) => self.with_step(&step, |s| {
                if !s.ways.iter().any(|w| w.doing == Doing::Skip) {
                    s.ways.push(Way::new("Skip this step", Doing::Skip));
                }
            })?,
            RecipeAction::RemoveWay(step, way) => {
                let recipe = self.shown_recipe_mut()?;
                let s = recipe.step_mut(&step).ok_or("The step is gone")?;
                if s.ways.len() == 1 {
                    return Err("A step keeps at least one way; switch the step off instead".into());
                }
                s.ways.retain(|w| w.id != way);
                recipe.left_out.retain(|c| !c.contains(&way));
            }
            RecipeAction::SwitchWay(step, way, on) => self.with_step(&step, |s| {
                if let Some(w) = s.ways.iter_mut().find(|w| w.id == way) {
                    w.on = on;
                }
            })?,
            RecipeAction::Set {
                step,
                way,
                field,
                value,
            } => {
                self.ui.recipe.fields.remove(&(way.clone(), field.clone()));
                let typed = self.ui.recipe.way_names.contains_key(&way);
                self.with_step(&step, |s| {
                    let operation = s.operation.clone();
                    let others: Vec<String> = s
                        .ways
                        .iter()
                        .filter(|w| w.id != way)
                        .map(|w| w.name.clone())
                        .collect();
                    let Some(w) = s.ways.iter_mut().find(|w| w.id == way) else {
                        return;
                    };
                    let Doing::Settings(settings) = &mut w.doing else {
                        return;
                    };
                    if !settings.is_object() {
                        *settings = json!({});
                    }
                    let given = way_name(&operation, settings);
                    set_field(settings, &field, value);
                    // A way still under a name Studio gave it is named by what it now does,
                    // so its results are too.
                    let named = way_name(&operation, settings);
                    if !typed
                        && (w.name == given || placeholder(&w.name))
                        && !others.contains(&named)
                    {
                        w.name = named;
                    }
                })?;
            }
            RecipeAction::Vary(step, way, field) => {
                let current = self
                    .shown_recipe()
                    .and_then(|r| r.step(&step))
                    .and_then(|s| s.ways.iter().find(|w| w.id == way))
                    .and_then(|w| match &w.doing {
                        Doing::Settings(v) => v.get(&field).cloned(),
                        Doing::Skip => None,
                    })
                    .map(|v| text_of(&v))
                    .unwrap_or_default();
                self.ui.recipe.varying = Some((step, way, field));
                self.ui.recipe.vary_values = rune::TextEdit::new(current);
            }
            _ => {}
        }
        Ok(())
    }

    /// What `action` would remove, kept so Undo can put it back, when it removes something.
    fn removal(&self, action: &RecipeAction) -> Option<Removed> {
        let recipe = self.shown_recipe()?;
        let words = match action {
            RecipeAction::Remove(step) => Some(format!(
                "Removed the {} step.",
                super::scans::step_title(&recipe.step(step)?.operation)
            )),
            RecipeAction::RemoveWay(step, way) => {
                let step = recipe.step(step)?;
                // A step's last way stays; removing it is refused, so nothing is kept.
                (step.ways.len() > 1).then_some(())?;
                let way = step.ways.iter().find(|w| &w.id == way)?;
                Some(format!("Removed the way {}.", way.name))
            }
            RecipeAction::Delete => Some(format!("Deleted the recipe {}.", recipe.name)),
            _ => None,
        }?;
        let document = &self.project.as_ref()?.document;
        Some(Removed {
            words,
            recipes: document.recipes.clone(),
            picks: document
                .assets
                .iter()
                .map(|a| (a.id.clone(), a.recipe.clone()))
                .collect(),
            shown: self.ui.recipe.shown.clone(),
        })
    }

    fn show_recipe(&mut self, id: Option<String>) {
        self.ui.recipe.shown = id;
        self.ui.recipe.open_step = None;
        self.ui.recipe.varying = None;
        self.ui.recipe.fields.clear();
        self.ui.recipe.way_names.clear();
        self.ui.recipe.named = None;
    }

    fn add_recipe(&mut self, recipe: Recipe) -> Result<(), String> {
        let id = recipe.id.clone();
        self.project
            .as_mut()
            .ok_or("Open a project")?
            .document
            .recipes
            .push(recipe);
        self.show_recipe(Some(id));
        self.set_workspace(Workspace::Recipes);
        Ok(())
    }

    fn free_recipe_name(&self, base: &str) -> String {
        let taken = |name: &str| {
            self.project
                .as_ref()
                .is_some_and(|p| p.document.recipes.iter().any(|r| r.name == name))
        };
        let mut n = 1;
        loop {
            let name = if n == 1 {
                base.to_owned()
            } else {
                format!("{base} {n}")
            };
            if !taken(&name) {
                return name;
            }
            n += 1;
        }
    }

    fn with_step(
        &mut self,
        step: &str,
        change: impl FnOnce(&mut RecipeStep),
    ) -> Result<(), String> {
        let recipe = self.shown_recipe_mut()?;
        change(recipe.step_mut(step).ok_or("The step is gone")?);
        Ok(())
    }

    /// One way per value typed for the setting being varied, each named by its value.
    fn apply_vary(&mut self) -> Result<(), String> {
        let (step, way, field) = self
            .ui
            .recipe
            .varying
            .take()
            .ok_or("Choose a setting to vary")?;
        let values: Vec<Value> = self
            .ui
            .recipe
            .vary_values
            .text
            .split(',')
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(parse_value)
            .collect();
        if values.len() < 2 {
            self.ui.recipe.varying = Some((step, way, field));
            return Err("Give two or more values, separated by commas".into());
        }
        let operation = self
            .shown_recipe()
            .and_then(|r| r.step(&step))
            .map(|s| s.operation.clone())
            .unwrap_or_default();
        let label = crate::wording::label(definition(&operation), &field);
        self.with_step(&step, |s| {
            let Some(index) = s.ways.iter().position(|w| w.id == way) else {
                return;
            };
            let base = s.ways.remove(index);
            let Doing::Settings(settings) = &base.doing else {
                s.ways.insert(index, base);
                return;
            };
            for (n, value) in values.iter().enumerate() {
                let mut varied = settings.clone();
                set_field(&mut varied, &field, value.clone());
                let mut new = Way::new(
                    &format!("{label} {}", text_of(value)),
                    Doing::Settings(varied),
                );
                if n == 0 {
                    new.id.clone_from(&base.id);
                }
                s.ways.insert(index + n, new);
            }
        })?;
        self.ui.recipe.fields.clear();
        Ok(())
    }

    /// Take what has been typed into the recipe: its name, way names and settings. Runs
    /// each frame; a setting is stored once its text reads as the schema's type, and an
    /// emptied one is unset.
    pub(crate) fn sync_recipe_text(&mut self) -> bool {
        let Some(recipe) = self.shown_recipe() else {
            return false;
        };
        let shown = recipe.id.clone();
        let operation_of = |way: &str| {
            recipe
                .steps
                .iter()
                .find(|s| s.ways.iter().any(|w| w.id == way))
                .map(|s| s.operation.clone())
        };
        let typed: Vec<(String, String, Value)> = self
            .ui
            .recipe
            .fields
            .iter()
            .filter_map(|((way, field), edit)| {
                let operation = operation_of(way)?;
                let schema = self.field_schema(&operation, field);
                let value = typed_value(edit.text.trim(), &schema)?;
                Some((way.clone(), field.clone(), value))
            })
            .collect();
        let names: Vec<(String, String)> = self
            .ui
            .recipe
            .way_names
            .iter()
            .map(|(way, edit)| (way.clone(), edit.text.trim().to_owned()))
            .filter(|(_, name)| !name.is_empty())
            .collect();
        // The name field holds this recipe's name once it has been typed in.
        let recipe_name = if self.ui.recipe.named.as_deref() == Some(shown.as_str()) {
            self.ui.recipe.name.text.trim().to_owned()
        } else {
            String::new()
        };
        let Some(recipe) = self
            .project
            .as_mut()
            .and_then(|p| p.document.recipes.iter_mut().find(|r| r.id == shown))
        else {
            return false;
        };
        let mut changed = false;
        if !recipe_name.is_empty() && recipe.name != recipe_name {
            recipe.name = recipe_name;
            changed = true;
        }
        for way in recipe.steps.iter_mut().flat_map(|s| s.ways.iter_mut()) {
            if let Some((_, name)) = names.iter().find(|(id, _)| *id == way.id)
                && way.name != *name
            {
                way.name.clone_from(name);
                changed = true;
            }
            let Doing::Settings(settings) = &mut way.doing else {
                continue;
            };
            for (_, field, value) in typed.iter().filter(|(id, _, _)| *id == way.id) {
                let current = settings.get(field).cloned().unwrap_or(Value::Null);
                if current != *value {
                    if !settings.is_object() {
                        *settings = json!({});
                    }
                    set_field(settings, field, value.clone());
                    changed = true;
                }
            }
        }
        if changed {
            self.mark_dirty();
        }
        changed
    }

    /// A step's field as the worker's schema describes it.
    pub(crate) fn field_schema(&self, operation: &str, field: &str) -> Value {
        self.catalog
            .definition(definition(operation))
            .and_then(|d| d.pointer(&format!("/properties/{field}")))
            .cloned()
            .unwrap_or(Value::Null)
    }

    /// The steps the shown recipe can still add, from the worker's catalogue: flats and darks,
    /// corrections by type, then the rest.
    pub(crate) fn step_catalogue(&self) -> Vec<String> {
        let mut operations = vec![FLAT_DARK.to_owned()];
        if let Some(kinds) = self
            .catalog
            .definition("Correct")
            .and_then(|c| c.pointer("/properties/corrections/items/discriminator/mapping"))
            .and_then(Value::as_object)
        {
            operations.extend(kinds.keys().map(|k| format!("{CORRECTION}{k}")));
        }
        operations.extend(["align", "reconstruct", "export"].map(str::to_owned));
        // A recipe does each operation once; its ways hold the variations.
        if let Some(recipe) = self.shown_recipe() {
            operations.retain(|o| !recipe.steps.iter().any(|s| &s.operation == o));
        }
        operations
    }
}

/// The schema definition whose fields a step's way sets.
pub(crate) fn definition(operation: &str) -> &str {
    match operation {
        FLAT_DARK => "Correct",
        "align" => "Align",
        "reconstruct" => "Reconstruct",
        "export" => "Export",
        other => other.strip_prefix(CORRECTION).unwrap_or(other),
    }
}

/// The fields of a step's settings that a run sets itself, which a way does not show.
pub(crate) fn set_by_run(operation: &str, field: &str) -> bool {
    matches!(
        field,
        "type" | "source" | "path" | "force" | "result" | "checkpoint" | "slices" | "devices"
    ) || (operation == FLAT_DARK && field == "corrections")
}

fn set_field(settings: &mut Value, field: &str, value: Value) {
    if let Some(fields) = settings.as_object_mut() {
        if value.is_null() {
            fields.remove(field);
        } else {
            fields.insert(field.into(), value);
        }
    }
}

/// A typed value: a number, true or false, a list or object in JSON, else text.
fn parse_value(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.into()))
}

/// What `text` sets a field to, by the field's schema: null when empty, `None` while it does
/// not read as the field's type yet.
fn typed_value(text: &str, schema: &Value) -> Option<Value> {
    if text.is_empty() {
        return Some(Value::Null);
    }
    let types: Vec<&str> = std::iter::once(schema)
        .chain(schema["anyOf"].as_array().into_iter().flatten())
        .filter_map(|s| s["type"].as_str())
        .collect();
    let parsed = serde_json::from_str::<Value>(text).ok();
    let accepts = |kind: &str| types.contains(&kind);
    match parsed {
        Some(v @ Value::Number(_))
            if accepts("number") || accepts("integer") || types.is_empty() =>
        {
            (!accepts("integer") || v.is_i64() || v.is_u64() || accepts("number")).then_some(v)
        }
        Some(v @ Value::Bool(_)) if accepts("boolean") || types.is_empty() => Some(v),
        Some(v @ (Value::Array(_) | Value::Object(_))) => Some(v),
        _ if accepts("string") || types.is_empty() => Some(Value::String(text.into())),
        _ => None,
    }
}

/// A value as it is typed.
pub(crate) fn text_of(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// The start of the name a new way gets until its settings or its user name it: "Way 2".
const PLACEHOLDER: &str = "Way";

fn placeholder(name: &str) -> bool {
    name.strip_prefix(PLACEHOLDER)
        .and_then(|n| n.trim().parse::<u32>().ok())
        .is_some()
}
