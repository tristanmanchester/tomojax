//! A scan's recipe in the app: the step shown, its settings kept on the scan, and the run.
use super::*;
use studio_core::recipe::{RUN, ScanRecipe, Step, run_parameters, steps_to_run};

/// How a step stands for the active scan, for the step strip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepState {
    /// The last run used these settings, or Load has read the file.
    Done,
    /// A run including the step is queued or running.
    Running,
    /// The scan's settings differ from its recipe and have not run.
    Edited,
    /// Nothing has run with these settings.
    NotRun,
}

/// Whether an item is a scan a recipe runs on: measured or simulated projections, raw or
/// corrected, but not a volume or an alignment.
pub(crate) fn runs_recipe(asset: &Asset) -> bool {
    matches!(asset.kind.as_str(), "scan" | "frames" | "simulation")
        || (!asset.is_result() && asset.projections().is_some())
}

impl AppState {
    /// The scan the step strip edits: the active item, when it holds projections.
    pub(crate) fn recipe_scan(&self) -> Option<&Asset> {
        let id = self.model.active_asset.as_ref()?;
        let asset = self.project.as_ref()?.document.asset(id)?;
        runs_recipe(asset).then_some(asset)
    }

    /// The saved recipe a scan follows, as settings by operation.
    fn saved_recipe(&self, scan: &Asset) -> Option<&Value> {
        let id = scan.recipe.recipe.as_ref()?;
        self.project
            .as_ref()?
            .document
            .recipes
            .iter()
            .find(|r| &r.id == id && r.operation == RUN)
            .map(|r| &r.parameters)
    }

    /// The name of the recipe the active scan follows.
    pub(crate) fn recipe_name(&self) -> Option<String> {
        let scan = self.recipe_scan()?;
        let id = scan.recipe.recipe.as_ref()?;
        self.project
            .as_ref()?
            .document
            .recipes
            .iter()
            .find(|r| &r.id == id)
            .map(|r| r.name.clone())
    }

    /// The steps the active scan's settings differ from its recipe in.
    pub(crate) fn edited_steps(&self) -> Vec<Step> {
        self.recipe_scan().map_or_else(Vec::new, |scan| {
            Step::ALL
                .into_iter()
                .filter(|s| scan.recipe.edited(*s))
                .collect()
        })
    }

    /// A step's settings for a scan: its own edit, else its recipe's, else the default.
    pub(crate) fn step_settings(&self, scan: &Asset, step: Step) -> Value {
        scan.recipe.settings(step, self.saved_recipe(scan))
    }

    /// The step whose settings the inspector shows, if it is one of the pipeline's.
    pub(crate) fn current_step(&self) -> Option<Step> {
        Step::of_operation(&self.ui.operation).filter(|_| {
            matches!(
                self.ui.workspace,
                Workspace::Prepare | Workspace::Reconstruct
            ) && self.recipe_scan().is_some()
        })
    }

    /// Keep the inspector's settings for the step it shows on the active scan.
    pub(super) fn keep_step_settings(&mut self) {
        let Some(step) = self.current_step().filter(|s| s.runs()) else {
            return;
        };
        let Ok(settings) = forms::parameters(&self.ui, &self.catalog) else {
            return;
        };
        let Some(scan) = self.recipe_scan() else {
            return;
        };
        let (id, recipe) = (scan.id.clone(), self.saved_recipe(scan).cloned());
        let Some(asset) = self
            .project
            .as_mut()
            .and_then(|p| p.document.asset_mut(&id))
        else {
            return;
        };
        let before = asset.recipe.clone();
        asset.recipe.set(step, settings, recipe.as_ref());
        if asset.recipe != before {
            self.mark_dirty();
        }
    }

    /// Show a step: keep what the inspector holds, then load the step's settings for the scan.
    pub(super) fn show_step(&mut self, step: Step) {
        self.keep_step_settings();
        let values = self
            .recipe_scan()
            .map(|scan| self.step_settings(scan, step));
        let operation = step.operation();
        self.set_operation(operation, values.as_ref());
        self.set_workspace(Workspace::for_operation(operation));
    }

    /// How each step stands for the active scan.
    pub(crate) fn step_state(&self, step: Step) -> StepState {
        let Some(scan) = self.recipe_scan() else {
            return StepState::NotRun;
        };
        if step == Step::Load {
            return if scan.arrays.is_empty() {
                StepState::NotRun
            } else {
                StepState::Done
            };
        }
        let runs = self
            .project
            .as_ref()
            .map_or(&[][..], |p| &p.document.jobs[..]);
        let latest = runs
            .iter()
            .filter(|j| j.operation == RUN && j.inputs.iter().any(|i| i.asset == scan.id))
            .max_by_key(|j| j.submitted);
        let included = |job: &project::Job| -> Option<Value> {
            job.parameters["steps"]
                .as_array()?
                .iter()
                .find(|s| s["operation"] == step.operation())
                .map(|s| s["parameters"].clone())
        };
        if let Some(job) = latest {
            if job.status.active() && included(job).is_some() {
                return StepState::Running;
            }
            if job.status == project::JobStatus::Completed
                && let Some(ran) = included(job)
            {
                let now = self.step_settings(scan, step);
                if studio_core::recipe::same(&ran, &now) {
                    return StepState::Done;
                }
            }
            if step == Step::Export
                && job.status == project::JobStatus::Completed
                && job.result.is_some()
            {
                return StepState::Done;
            }
        }
        if scan.recipe.edited(step) {
            StepState::Edited
        } else {
            StepState::NotRun
        }
    }

    /// Run the recipe on the selected scans, or the active one: one job each.
    pub(super) fn run_recipe(&mut self) -> Result<(), String> {
        if !self.model.backend.ready && !self.detached_jobs() {
            return Err("Wait for TomoJAX to connect".into());
        }
        self.keep_step_settings();
        let project = self.project.as_ref().ok_or("No project")?;
        let mut ids = self.selected_inputs();
        if ids.is_empty() {
            return Err("Select a scan to run".into());
        }
        ids.retain(|id| project.document.asset(id).is_some_and(runs_recipe));
        let mut jobs = Vec::new();
        for id in ids {
            let scan = project.document.asset(&id).ok_or("Select a scan to run")?;
            let input = project.capture(&id)?;
            let steps = steps_to_run(&scan.kind, |s| self.step_settings(scan, s));
            let mut job = project::Job::new(RUN, run_parameters(&steps), vec![input]);
            job.name = format!("Run · {}", scan.name);
            jobs.push(job);
        }
        if jobs.is_empty() {
            return Err("Select a scan to run".into());
        }
        let queued = self.capture_jobs(jobs)?;
        self.model.status = match queued.len() {
            1 => "Run queued. Editing the settings now does not change it.".into(),
            n => format!("{n} runs queued. Editing the settings now does not change them."),
        };
        self.ui.activity.follow(queued);
        self.refresh_model();
        Ok(())
    }

    /// Drop the active scan's edits so it follows its recipe again.
    pub(super) fn revert_recipe(&mut self) -> Result<(), String> {
        let id = self.recipe_scan().ok_or("Select a scan")?.id.clone();
        let asset = self
            .project
            .as_mut()
            .and_then(|p| p.document.asset_mut(&id))
            .ok_or("Select a scan")?;
        asset.recipe.edits.clear();
        self.mark_dirty();
        if let Some(step) = self.current_step() {
            let values = self
                .recipe_scan()
                .map(|scan| self.step_settings(scan, step));
            self.set_operation(step.operation(), values.as_ref());
        }
        Ok(())
    }

    /// The active scan's settings for every step that runs, as a recipe's parameters.
    fn recipe_parameters(&self) -> Result<Value, String> {
        let scan = self.recipe_scan().ok_or("Select a scan")?;
        let mut steps = serde_json::Map::new();
        for step in Step::ALL.into_iter().filter(|s| s.runs()) {
            steps.insert(step.operation().into(), self.step_settings(scan, step));
        }
        Ok(Value::Object(steps))
    }

    /// Save the active scan's settings as a new recipe, which the scan then follows.
    pub(super) fn save_recipe_as(&mut self, name: &str) -> Result<(), String> {
        self.keep_step_settings();
        let name = name.trim();
        if name.is_empty() {
            return Err("Name the recipe".into());
        }
        let parameters = self.recipe_parameters()?;
        let id = self.recipe_scan().ok_or("Select a scan")?.id.clone();
        let project = self.project.as_mut().ok_or("No project")?;
        let recipe = project::Recipe {
            id: project::new_id("recipe"),
            name: name.into(),
            operation: RUN.into(),
            parameters,
        };
        let recipe_id = recipe.id.clone();
        project.document.recipes.push(recipe);
        if let Some(asset) = project.document.asset_mut(&id) {
            asset.recipe = ScanRecipe {
                recipe: Some(recipe_id),
                edits: Default::default(),
            };
        }
        self.mark_dirty();
        self.model.status = format!("Saved the recipe {name}");
        Ok(())
    }

    /// Write the active scan's edits into the recipe it follows, for every scan using it.
    pub(super) fn update_recipe(&mut self) -> Result<(), String> {
        self.keep_step_settings();
        let parameters = self.recipe_parameters()?;
        let scan = self.recipe_scan().ok_or("Select a scan")?;
        let (id, recipe_id) = (
            scan.id.clone(),
            scan.recipe
                .recipe
                .clone()
                .ok_or("This scan follows no saved recipe")?,
        );
        let project = self.project.as_mut().ok_or("No project")?;
        let recipe = project
            .document
            .recipes
            .iter_mut()
            .find(|r| r.id == recipe_id)
            .ok_or("Recipe not found")?;
        recipe.parameters = parameters;
        if let Some(asset) = project.document.asset_mut(&id) {
            asset.recipe.edits.clear();
        }
        self.mark_dirty();
        Ok(())
    }

    /// Make the active scan follow a saved recipe, dropping its own edits.
    pub(super) fn use_recipe(&mut self, recipe_id: Option<String>) -> Result<(), String> {
        let id = self.recipe_scan().ok_or("Select a scan")?.id.clone();
        let asset = self
            .project
            .as_mut()
            .and_then(|p| p.document.asset_mut(&id))
            .ok_or("Select a scan")?;
        asset.recipe = ScanRecipe {
            recipe: recipe_id,
            edits: Default::default(),
        };
        self.mark_dirty();
        if let Some(step) = self.current_step() {
            let values = self
                .recipe_scan()
                .map(|scan| self.step_settings(scan, step));
            self.set_operation(step.operation(), values.as_ref());
        }
        Ok(())
    }

    /// How many scans follow a recipe, so updating it can say what it changes.
    pub(crate) fn recipe_users(&self, recipe_id: &str) -> usize {
        self.project.as_ref().map_or(0, |p| {
            p.document
                .assets
                .iter()
                .filter(|a| a.recipe.recipe.as_deref() == Some(recipe_id))
                .count()
        })
    }
}
