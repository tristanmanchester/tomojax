//! A scan's recipe in the app: the step shown, its settings kept on the scan, and the run.
use super::*;
use crate::project::{Recipe, new_id};
use studio_core::recipe::{RUN, ScanRecipe, Step, run_parameters, steps_to_run};

/// How a step stands for the active scan, for the step strip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepState {
    /// The last run used these settings, or Load has read the file.
    Done,
    /// A run including the step is waiting in the queue.
    Queued,
    /// A run including the step is running.
    Running,
    /// The scan's settings differ from its recipe and have not run.
    Edited,
    /// Nothing has run with these settings.
    NotRun,
    /// The step lacks a value only the user knows, such as a laminography tilt.
    NeedsInput,
}

/// Whether an item is a scan a recipe runs on: measured or simulated projections, raw or
/// corrected, but not a volume or an alignment.
pub(crate) fn runs_recipe(asset: &Asset) -> bool {
    // An image stack waits for its question to be answered before it is a scan.
    asset.kind != "image_stack"
        && (asset.variant_of.is_some()
            || matches!(asset.kind.as_str(), "scan" | "frames" | "simulation")
            || (!asset.is_result() && asset.projections().is_some()))
}

impl AppState {
    /// Recipes and the steps of a scan's recipe.
    pub(super) fn recipe_action(&mut self, action: UiAction) -> Result<(), String> {
        match action {
            UiAction::SaveRecipe => {
                let parameters = forms::parameters(&self.ui, &self.catalog)?;
                let name = self.ui.recipe_name.text.trim();
                if name.is_empty() {
                    return Err("Give this recipe a name".into());
                }
                let project = self
                    .project
                    .as_mut()
                    .ok_or("Create or open a project first")?;
                project.document.recipes.push(Recipe {
                    id: new_id("recipe"),
                    name: name.into(),
                    operation: self.ui.operation.clone(),
                    parameters,
                });
                self.mark_dirty();
            }
            UiAction::EditResultStep(step) => {
                let result = self.model.active_asset.clone().ok_or("Select a result")?;
                let id = self
                    .project
                    .as_mut()
                    .ok_or("No project")?
                    .document
                    .fork_variant(&result)?;
                self.model.selected_assets = [id.clone()].into_iter().collect();
                self.activate(id);
                self.load_step(step);
                self.set_workspace(Workspace::for_operation(step.operation()));
                self.mark_dirty();
            }
            UiAction::ShowStep(step) => self.show_step(step),
            UiAction::RunRecipe => self.run_recipe()?,
            UiAction::RevertRecipe => self.revert_recipe()?,
            UiAction::SaveRecipeAs => {
                let name = self.ui.recipe_name.text.clone();
                self.save_recipe_as(&name)?;
                self.ui.recipe_name = rune::TextEdit::default();
            }
            UiAction::UpdateRecipe => self.update_recipe()?,
            UiAction::UseRecipe(id) => self.use_recipe(id)?,
            UiAction::SetAlignFit(parts) => self.set_align_fit(&parts),
            UiAction::PinCentre => self.pin_centre()?,
            UiAction::PreviewBinned => self.preview_binned()?,
            UiAction::SetGeometryKind(kind) => self.ui.geometry.kind = kind,
            UiAction::ApplyRecipe(id) => {
                let recipe = self
                    .project
                    .as_ref()
                    .and_then(|p| p.document.recipes.iter().find(|r| r.id == id))
                    .cloned()
                    .ok_or("Recipe not found")?;
                self.set_operation(&recipe.operation, Some(&recipe.parameters));
                self.set_workspace(Workspace::for_operation(&recipe.operation));
            }
            _ => {}
        }
        Ok(())
    }

    /// The scan the step strip edits: the active item, when it holds projections.
    /// The active scan's views: a raw stack's leave out the flats and darks its image
    /// key marks; otherwise every one of `stored`.
    pub(crate) fn sample_views(&self, stored: usize) -> usize {
        self.recipe_scan()
            .and_then(|scan| scan.inspection.pointer("/flats_darks/sample_count"))
            .and_then(Value::as_u64)
            .map_or(stored, |samples| samples as usize)
    }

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
        self.scan_recipe_name(self.recipe_scan()?)
            .map(str::to_owned)
    }

    fn scan_recipe_name(&self, scan: &Asset) -> Option<&str> {
        let id = scan.recipe.recipe.as_ref()?;
        self.project
            .as_ref()?
            .document
            .recipes
            .iter()
            .find(|r| &r.id == id)
            .map(|r| r.name.as_str())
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
        if self.current_step() == Some(Step::Load) {
            self.keep_load_settings();
            return;
        }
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
        // Compare with the recipe's settings as the form fills them in, defaults and all, so
        // looking at a step is not an edit.
        let op = step.operation();
        let base = recipe
            .as_ref()
            .and_then(|r| r.get(op))
            .cloned()
            .unwrap_or_else(|| studio_core::recipe::default_settings(step));
        let mut scratch = UiState::default();
        forms::initialize(&mut scratch, &self.catalog, op, Some(&base));
        let base = forms::parameters(&scratch, &self.catalog).unwrap_or(base);
        let Some(asset) = self
            .project
            .as_mut()
            .and_then(|p| p.document.asset_mut(&id))
        else {
            return;
        };
        let before = asset.recipe.clone();
        asset.recipe.keep(step, settings, &base);
        if asset.recipe != before {
            self.mark_dirty();
        }
    }

    /// Show a step: keep what the inspector holds, then load the step's settings for the scan.
    pub(crate) fn show_step(&mut self, step: Step) {
        self.keep_step_settings();
        self.load_step(step);
        self.set_workspace(Workspace::for_operation(step.operation()));
    }

    pub(super) fn load_step(&mut self, step: Step) {
        let values = self
            .recipe_scan()
            .map(|scan| self.step_settings(scan, step));
        let operation = step.operation();
        self.set_operation(operation, values.as_ref());

        if step == Step::Correct {
            self.ui.main_view = PlaneKind::Sinogram;
        }
        if step == Step::Load
            && let Some(scan) = self.recipe_scan()
        {
            self.ui.geometry = geometry_edit(scan);
        }
        // The trial centre starts where the scan's geometry puts it.
        if step == Step::Align
            && let Some(scan) = self.recipe_scan()
            && let Some((_, pitch)) = detector_columns(scan)
        {
            let load = load_settings(scan);
            let placed = load["geometry"]["detector_center"][0]
                .as_f64()
                .or_else(|| scan.open_parameters["geometry"]["detector_center"][0].as_f64())
                .unwrap_or(0.);
            self.ui.align_center = placed / pitch;
        }
    }

    /// How each step stands for the active scan.
    pub(crate) fn step_state(&self, step: Step) -> StepState {
        let Some(scan) = self.recipe_scan() else {
            return StepState::NotRun;
        };
        if step == Step::Load {
            return if self.geometry_missing(scan).is_some() {
                StepState::NeedsInput
            } else if scan.arrays.is_empty() {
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
        if let Some(job) = latest {
            if job.status.active() && job.ran_step(step).is_some() {
                return if job.status == project::JobStatus::Queued {
                    StepState::Queued
                } else {
                    StepState::Running
                };
            }
            if job.status == project::JobStatus::Completed
                && let Some(ran) = job.ran_step(step)
            {
                let now = self.step_settings(scan, step);
                if studio_core::recipe::same(ran, &now) {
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
            jobs.push(self.recipe_job(scan)?);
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

    pub(super) fn recipe_job(&self, scan: &Asset) -> Result<project::Job, String> {
        let input = self.opened_with_load(
            self.project
                .as_ref()
                .ok_or("Open a project")?
                .capture(&scan.id)?,
        );
        let steps = steps_to_run(&scan.kind, |s| self.step_settings(scan, s));
        let mut job = project::Job::new(RUN, run_parameters(&steps), vec![input]);
        job.recipe_name = Some(self.scan_recipe_name(scan).unwrap_or("Defaults").to_owned());
        job.name = format!("Run · {}", scan.name);
        Ok(job)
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

    /// What the Align step fits, from its form: none, one parameter or several.
    pub(crate) fn align_fit(&self) -> Vec<String> {
        let text = self
            .ui
            .parameter_edits
            .get("fit")
            .map(|t| t.text.trim().to_owned())
            .unwrap_or_default();
        match serde_json::from_str::<Value>(&text) {
            Ok(Value::Array(parts)) => parts
                .iter()
                .filter_map(|p| p.as_str().map(str::to_owned))
                .collect(),
            _ if text.is_empty() => Vec::new(),
            _ => vec![text.trim_matches('"').to_owned()],
        }
    }

    /// Fit `parts` in the Align step; per-view parts move smoothly unless chosen otherwise.
    pub(crate) fn set_align_fit(&mut self, parts: &[String]) {
        let text = match parts {
            [] => String::new(),
            [one] => one.clone(),
            many => Value::from(many.to_vec()).to_string(),
        };
        self.ui
            .parameter_edits
            .insert("fit".into(), rune::TextEdit::new(&text));
        self.ui.parameter_choices.insert("fit".into(), text);
        let per_view = parts
            .iter()
            .any(|p| matches!(p.as_str(), "translations" | "rotations"));
        // Motion between views only means something when views move; it is smooth by default.
        if !per_view {
            self.ui
                .parameter_choices
                .insert("motion".into(), String::new());
        } else if self
            .ui
            .parameter_choices
            .get("motion")
            .is_none_or(String::is_empty)
        {
            self.ui
                .parameter_choices
                .insert("motion".into(), "smooth".into());
        }
        self.keep_step_settings();
    }

    /// The detector column a trial centre offset falls on, counting from 0 at the left.
    pub(crate) fn centre_column(&self, offset: f64) -> Option<f64> {
        let scan = self.recipe_scan()?;
        let (columns, _) = detector_columns(scan)?;
        Some((columns as f64 - 1.) / 2. - offset)
    }

    /// Make the previewed trial centre the scan's own: its Load settings place the detector
    /// there for every run and preview, and Align no longer fits the centre.
    pub(super) fn pin_centre(&mut self) -> Result<(), String> {
        let scan = self.recipe_scan().ok_or("Select a scan")?;
        let (_, pitch) =
            detector_columns(scan).ok_or("Studio hasn't read this scan's detector yet")?;
        let offset = self.ui.align_center;
        let mut load = load_settings(scan);
        let vertical = load["geometry"]["detector_center"][1]
            .as_f64()
            .unwrap_or(0.);
        if !load["geometry"].is_object() {
            load["geometry"] = serde_json::json!({});
        }
        load["geometry"]["detector_center"] = serde_json::json!([offset * pitch, vertical]);
        let id = scan.id.clone();
        let asset = self
            .project
            .as_mut()
            .and_then(|p| p.document.asset_mut(&id))
            .ok_or("Select a scan")?;
        asset
            .recipe
            .edits
            .insert(Step::Load.operation().into(), load);
        self.mark_dirty();
        let fit: Vec<_> = self
            .align_fit()
            .into_iter()
            .filter(|p| p != "center")
            .collect();
        self.set_align_fit(&fit);
        self.model.status = format!(
            "The centre of rotation is now column {} for this scan's runs",
            self.centre_column(offset)
                .map_or_else(|| format!("{offset:+} px"), |c| format!("{c:.2}"))
        );
        Ok(())
    }

    /// A scan as a run or preview opens it: the file's open settings with Load's on top.
    pub(super) fn opened_with_load(
        &self,
        mut input: project::CapturedInput,
    ) -> project::CapturedInput {
        let Some(scan) = self
            .project
            .as_ref()
            .and_then(|p| p.document.asset(&input.asset))
        else {
            return input;
        };
        input.open_parameters = effective_open(scan);
        input
    }

    /// The geometry the Load step gives a scan: the inspector's while Load is shown, else the
    /// scan's own Load settings. Holds only what differs from the file.
    pub(crate) fn load_geometry(&self, scan: &Asset) -> Value {
        if self.current_step() == Some(Step::Load) {
            self.geometry_from_inspector(scan)
        } else {
            load_settings(scan)["geometry"].clone()
        }
    }

    /// What the scan still needs before it can run, in words, if anything.
    pub(crate) fn geometry_missing(&self, scan: &Asset) -> Option<&'static str> {
        let geometry = self.load_geometry(scan);
        match geometry["kind"].as_str() {
            Some("lamino") if geometry["tilt"].is_null() => {
                Some("Enter the laminography tilt in Load to run this scan.")
            }
            Some("cone")
                if geometry["source_to_axis"].is_null()
                    || geometry["source_to_detector"].is_null() =>
            {
                Some("Enter the source distances in Load to run this scan.")
            }
            _ => None,
        }
    }

    /// The Load geometry the inspector describes, on top of the scan's other Load settings
    /// (a pinned centre stays). A value left empty, or a geometry the file already records,
    /// is left to the file.
    fn geometry_from_inspector(&self, scan: &Asset) -> Value {
        let mut fields = load_settings(scan)["geometry"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        let edit = &self.ui.geometry;
        for key in ["kind", "tilt", "source_to_axis", "source_to_detector"] {
            fields.remove(key);
        }
        // An inspector that has not read this scan yet has no geometry to give.
        if !edit.kind.is_empty() && edit.kind != recorded_geometry(scan) {
            fields.insert("kind".into(), edit.kind.clone().into());
        }
        let number = |text: &rune::TextEdit| text.text.trim().parse::<f64>().ok();
        let values: &[(&str, &rune::TextEdit)] = match edit.kind.as_str() {
            "lamino" => &[("tilt", &edit.tilt)],
            "cone" => &[
                ("source_to_axis", &edit.source_to_axis),
                ("source_to_detector", &edit.source_to_detector),
            ],
            _ => &[],
        };
        for (key, text) in values {
            if let Some(value) = number(text) {
                fields.insert((*key).into(), value.into());
            }
        }
        Value::Object(fields)
    }

    /// Keep the inspector's Load geometry on the active scan.
    fn keep_load_settings(&mut self) {
        let Some(scan) = self.recipe_scan() else {
            return;
        };
        let geometry = self.geometry_from_inspector(scan);
        let mut load = load_settings(scan);
        if geometry.as_object().is_some_and(|g| g.is_empty()) {
            if let Some(load) = load.as_object_mut() {
                load.remove("geometry");
            }
        } else {
            load["geometry"] = geometry;
        }
        let id = scan.id.clone();
        let Some(asset) = self
            .project
            .as_mut()
            .and_then(|p| p.document.asset_mut(&id))
        else {
            return;
        };
        let before = asset.recipe.clone();
        if load.as_object().is_some_and(|l| l.is_empty()) {
            asset.recipe.edits.remove(Step::Load.operation());
        } else {
            asset
                .recipe
                .edits
                .insert(Step::Load.operation().into(), load);
        }
        if asset.recipe != before {
            self.mark_dirty();
        }
    }
}

/// The geometry a scan's file records: "parallel", "cone" or "lamino".
pub(crate) fn recorded_geometry(scan: &Asset) -> &str {
    scan.inspection
        .pointer("/geometry/type")
        .and_then(Value::as_str)
        .unwrap_or("parallel")
}

/// The scan's detector width and pixel size, from its projections' last axis.
fn detector_columns(scan: &Asset) -> Option<(usize, f64)> {
    let projections = scan.projections()?;
    let columns = *projections.shape.last()?;
    let axis = projections.axes.last()?;
    let pitch = match axis.coordinates {
        crate::protocol::Coordinates::Uniform { spacing, .. } => spacing.abs(),
        _ => return None,
    };
    Some((columns, pitch))
}

pub(crate) fn effective_open(scan: &Asset) -> Value {
    let mut parameters = scan.open_parameters.clone();
    let load = load_settings(scan);
    if let Some(load) = load.as_object().filter(|l| !l.is_empty()) {
        if !parameters.is_object() {
            parameters = serde_json::json!({});
        }
        for (key, value) in load {
            // Load's geometry adds to one the file's open settings declare.
            match (value, parameters[key].as_object_mut()) {
                (Value::Object(fields), Some(declared)) if key == "geometry" => {
                    declared.extend(fields.clone());
                }
                _ => parameters[key] = value.clone(),
            }
        }
    }
    parameters
}

/// What Load changes when opening the scan: its geometry and pixel size, over the file's.
pub(crate) fn load_settings(scan: &Asset) -> Value {
    let mut load = scan
        .recipe
        .edits
        .get(Step::Load.operation())
        .cloned()
        .filter(Value::is_object)
        .unwrap_or_else(|| serde_json::json!({}));
    // An empty geometry type, as 1.0.0rc12 could save, is no choice: the file's stands.
    if load.pointer("/geometry/kind").and_then(Value::as_str) == Some("")
        && let Some(geometry) = load["geometry"].as_object_mut()
    {
        geometry.remove("kind");
        if geometry.is_empty()
            && let Some(load) = load.as_object_mut()
        {
            load.remove("geometry");
        }
    }
    load
}

/// How many detector pixels a side the binned alignment preview combines: enough that its
/// longest side is about 256 pixels.
pub(crate) fn preview_binning(scan: &Asset) -> usize {
    let longest = scan
        .projections()
        .map_or(1, |p| p.shape.iter().skip(1).copied().max().unwrap_or(1));
    longest.div_ceil(256).max(1)
}

/// The inspector's copy of a scan's Load geometry.
fn geometry_edit(scan: &Asset) -> GeometryEdit {
    let geometry = &load_settings(scan)["geometry"];
    let text = |key: &str| {
        rune::TextEdit::new(
            geometry[key]
                .as_f64()
                .map(|v| v.to_string())
                .unwrap_or_default(),
        )
    };
    GeometryEdit {
        kind: geometry["kind"]
            .as_str()
            .unwrap_or_else(|| recorded_geometry(scan))
            .to_owned(),
        tilt: text("tilt"),
        source_to_axis: text("source_to_axis"),
        source_to_detector: text("source_to_detector"),
    }
}
