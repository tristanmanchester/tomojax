//! Connect edit intents to temporary worker previews without a durable submission.
use super::*;
use crate::previews::{PreviewKind, PreviewPhase};
use crate::protocol::{ArrayDescriptor, Grid};
use std::collections::BTreeMap;

#[derive(Default)]
pub(super) struct PreviewContext {
    pub active: Option<PreviewKind>,
    pub(super) shown: Shown,
    pub(super) signature: String,
    retained: String,
    suppressed: Option<String>,
    plan: Option<(Value, Value, Grid)>,
}

/// What the viewer shows for the active preview's current settings.
#[derive(Default)]
pub(super) enum Shown {
    /// Nothing yet.
    #[default]
    Nothing,
    /// The settings changed: until their result arrives, the image last shown of
    /// `source` in `view` stays on screen.
    Holding {
        source: String,
        view: PlaneKind,
        data: std::sync::Arc<crate::imaging::PlaneData>,
    },
    /// The arrays of the result of worker request `request`.
    Result {
        request: String,
        arrays: BTreeMap<String, ArrayDescriptor>,
    },
}

impl Shown {
    pub(super) fn arrays(&self) -> Option<&BTreeMap<String, ArrayDescriptor>> {
        match self {
            Self::Nothing | Self::Holding { .. } => None,
            Self::Result { arrays, .. } => Some(arrays),
        }
    }

    fn has_image(&self) -> bool {
        self.arrays().is_some_and(|arrays| !arrays.is_empty())
    }

    /// New settings replace a shown result with `held`, the image on screen when the
    /// result was of the same source, until their own result arrives. A held image
    /// stays held through further edits.
    fn supersede(&mut self, held: Option<Self>) {
        *self = match std::mem::take(self) {
            Self::Result { .. } => held.unwrap_or_default(),
            Self::Nothing => Self::Nothing,
            holding @ Self::Holding { .. } => holding,
        };
    }
}

pub(crate) fn kind(operation: &str) -> Option<PreviewKind> {
    match operation {
        "slice" => Some(PreviewKind::Slice),
        "center_sweep" => Some(PreviewKind::Centers),
        "correction_preview" => Some(PreviewKind::Corrections),
        "align_preview" => Some(PreviewKind::Align),
        "region_preview" => Some(PreviewKind::Region),
        _ => None,
    }
}

impl AppState {
    /// The preview a recipe step shows as its settings change: Correct a detector band
    /// or a reconstructed slice, Reconstruct the middle slice, and Align with only the centre to fit a sweep
    /// of trial centres reconstructed with the scan's Reconstruct settings.
    pub(crate) fn step_preview(&self) -> Option<(PreviewKind, Result<Value, String>)> {
        let step = self.current_step()?;
        let scan = self.recipe_scan()?;
        let rows = self
            .model
            .active()
            .and_then(|a| a.shape.get(1).copied())
            .filter(|&r| r > 0)
            .unwrap_or(2);
        let middle = rows / 2;
        // Raw frames are corrected as the run will correct them before a plane of them is
        // reconstructed: the worker corrects only the detector rows around the plane.
        let correct = (scan.kind == "frames")
            .then(|| self.step_settings(scan, studio_core::recipe::Step::Correct));
        let corrected = |settings: &mut Value| {
            if let Some(Value::Object(correct)) = &correct {
                for key in ["corrections", "epsilon", "flat_weights"] {
                    if let Some(value) = correct.get(key) {
                        settings[key] = value.clone();
                    }
                }
            }
        };
        let plane = |mut settings: Value| {
            if settings.is_object() {
                settings["axis"] = json!("z");
                settings["index"] = json!(middle);
                corrected(&mut settings);
            }
            settings
        };
        let preview = |kind: PreviewKind, settings: Result<Value, String>| {
            // A preview accepts its step's settings less those only a job takes.
            let schema = self
                .catalog
                .definition(&forms::definition(kind.operation()))
                .map(|d| d["properties"].clone());
            let settings = settings.map(|mut settings| {
                if let (Some(map), Some(Value::Object(known))) = (settings.as_object_mut(), schema)
                {
                    map.retain(|key, _| known.contains_key(key));
                }
                settings
            });
            (kind, settings)
        };
        let (kind, settings) = match step {
            studio_core::recipe::Step::Correct => (
                PreviewKind::Corrections,
                self.correction_preview_settings(rows),
            ),
            studio_core::recipe::Step::Reconstruct => (
                PreviewKind::Slice,
                forms::parameters(&self.ui, &self.catalog).map(plane),
            ),
            // Fits beyond the centre take minutes: they preview on a binned copy, and only
            // when asked, with the settings they were asked with.
            studio_core::recipe::Step::Align if self.align_fit() != ["center"] => {
                let (id, settings) = self.ui.binned_preview.as_ref()?;
                if *id != scan.id {
                    return None;
                }
                let mut settings = settings.clone();
                settings["binning"] = json!(super::recipe::preview_binning(scan));
                settings["axis"] = json!("z");
                corrected(&mut settings);
                (PreviewKind::Align, Ok(settings))
            }
            studio_core::recipe::Step::Align => {
                let mut settings =
                    plane(self.step_settings(scan, studio_core::recipe::Step::Reconstruct));
                settings["centers"] = json!([self.ui.align_center]);
                (PreviewKind::Centers, Ok(settings))
            }
            _ => return None,
        };
        Some(preview(kind, settings))
    }

    fn initialize_preview_cursor(&mut self, kind: PreviewKind, parameters: &Value) {
        if kind == PreviewKind::Corrections {
            if self.ui.main_view == PlaneKind::Sinogram
                && let Some(row) = parameters["rows"][0].as_u64()
            {
                self.ui.display.sinogram_row = row as usize;
                self.center_sinogram = false;
            }
        } else {
            self.center_sinogram = true;
        }
    }

    fn correction_preview_settings(&self, rows: usize) -> Result<Value, String> {
        forms::parameters(&self.ui, &self.catalog).map(|mut settings| {
            let bin = settings["binning"].as_u64().unwrap_or(1).max(1) as usize;
            let height = (rows / bin).max(1);
            settings["paired"] = json!(true);
            settings["reconstruct_slice"] = json!(self.ui.main_view == PlaneKind::Axial);
            if self.ui.main_view == PlaneKind::Sinogram {
                let row = if self.center_sinogram {
                    height / 2
                } else {
                    self.ui.display.sinogram_row.min(height - 1)
                };
                settings["rows"] = json!([row, row + 1]);
            } else {
                settings["rows"] = json!([0, height]);
                if self.ui.main_view != PlaneKind::Axial {
                    let count = self
                        .model
                        .active()
                        .and_then(|a| a.shape.first())
                        .copied()
                        .unwrap_or(1);
                    settings["view"] = json!(
                        self.ui
                            .display
                            .projection_index
                            .min(self.sample_views(count).saturating_sub(1))
                    );
                }
            }
            settings
        })
    }

    /// The requested frame or sinogram indexes the acquisition; the reply contains one.
    pub(crate) fn correction_cursor(&self, kind: PlaneKind) -> Option<(usize, usize)> {
        if self.current_step() != Some(studio_core::recipe::Step::Correct)
            || kind != self.ui.main_view
        {
            return None;
        }
        let shape = &self.model.active()?.shape;
        let (index, count) = match kind {
            PlaneKind::Projection => (
                self.ui.display.projection_index,
                self.sample_views(*shape.first()?),
            ),
            PlaneKind::Sinogram => {
                let settings = forms::parameters(&self.ui, &self.catalog).ok()?;
                (
                    self.ui.display.sinogram_row,
                    shape.get(1)? / settings["binning"].as_u64().unwrap_or(1).max(1) as usize,
                )
            }
            _ => return None,
        };
        Some((index.min(count.saturating_sub(1)), count))
    }

    pub(crate) fn frame_omissions(&self) -> Option<&'static str> {
        self.correction_cursor(PlaneKind::Projection)?;
        let settings = forms::parameters(&self.ui, &self.catalog).ok()?;
        let steps = settings["corrections"].as_array()?;
        let has = |name| steps.iter().any(|step| step["type"] == name);
        match (has("Rings"), has("RejectViews")) {
            (true, true) => {
                Some("Ring removal and view rejection are shown in Sinogram and Slice.")
            }
            (true, false) => Some("Ring removal is shown in Sinogram and Slice."),
            (false, true) => Some("View rejection is shown in Sinogram and Slice."),
            _ => None,
        }
    }

    /// Align a binned copy of the active scan with the Align step's settings as they are now.
    pub(super) fn preview_binned(&mut self) -> Result<(), String> {
        let scan = self.recipe_scan().ok_or("Select a scan")?;
        let settings = forms::parameters(&self.ui, &self.catalog)?;
        self.ui.binned_preview = Some((scan.id.clone(), settings));
        self.ui.preview_array = "after".into();
        self.preview_context.suppressed = None;
        Ok(())
    }

    /// Whether the binned alignment preview shown ran with other settings than the step's.
    pub(crate) fn binned_preview_stale(&self) -> bool {
        self.ui
            .binned_preview
            .as_ref()
            .is_some_and(|(_, settings)| {
                forms::parameters(&self.ui, &self.catalog).is_ok_and(|now| now != *settings)
            })
    }

    /// What the binned alignment preview found for the active scan, once it has.
    pub(crate) fn binned_fit(&self) -> Option<&BTreeMap<String, f64>> {
        let (id, _) = self.ui.binned_preview.as_ref()?;
        let current = self.previews.current(PreviewKind::Align)?;
        if current.input.asset != *id || self.model.active_asset.as_ref() != Some(id) {
            return None;
        }
        match &current.output.value {
            Product::AlignPreview { fitted, .. } => Some(fitted),
            _ => None,
        }
    }

    pub(crate) fn pending_preview_plane(
        &self,
    ) -> Option<&std::sync::Arc<crate::imaging::PlaneData>> {
        let Shown::Holding { source, view, data } = &self.preview_context.shown else {
            return None;
        };
        let preview = self.model.preview.as_ref()?;
        (self.model.active_asset.as_ref() == Some(source)
            && *view == self.ui.main_view
            && !preview.has_image
            && matches!(
                preview.phase,
                PreviewPhase::Debouncing
                    | PreviewPhase::Opening
                    | PreviewPhase::Queued
                    | PreviewPhase::Running
            ))
        .then_some(data)
    }
    pub(super) fn disconnect_interactive(&mut self) {
        self.previews.disconnected();
        self.preview_context.shown = Shown::Nothing;
        self.preview_context.signature.clear();
        self.preview_context.retained.clear();
        self.preview_context.plan = None;
        self.model.preview = None;
        self.refresh_images();
    }

    pub(crate) fn preview_blocker(&self) -> Option<&JobView> {
        self.model.jobs.iter().find(|job| {
            job.can_pause && matches!(job.status, JobStatus::Running | JobStatus::Paused)
        })
    }

    /// An explicit refresh uses the same channel as automatic edits.
    pub(super) fn request_interactive(&mut self, operation: &str) -> Result<(), String> {
        if kind(operation).is_none() {
            return Err("Choose an interactive preview operation".into());
        }
        if !self.model.backend.ready {
            return Err("Wait for TomoJAX to start".into());
        }
        self.ui.workspace = Workspace::for_operation(operation);
        self.preview_context.suppressed = None;
        if self.ui.operation != operation {
            self.set_operation(operation, None);
        }
        self.poll_form_context();
        self.poll_interactive();
        Ok(())
    }

    pub(super) fn poll_interactive(&mut self) -> bool {
        if self.shutting_down {
            return false;
        }
        let processing = matches!(
            self.ui.workspace,
            Workspace::Prepare | Workspace::Reconstruct
        );
        let step_preview = processing.then(|| self.step_preview()).flatten();
        let active = processing
            .then(|| kind(&self.ui.operation).or(step_preview.as_ref().map(|(k, _)| *k)))
            .flatten();
        let mut changed = false;
        if self.preview_context.active != active {
            // Leaving a preview's form stops its request, which would otherwise
            // hold the durable queue with no control left to stop it.
            if let Some(previous) = self.preview_context.active {
                self.previews.clear(previous);
            }
            self.preview_context.active = active;
            self.preview_context.shown = Shown::Nothing;
            self.preview_context.signature.clear();
            self.preview_context.suppressed = None;
            self.model.preview = None;
            if active.is_none() {
                self.ui.main_view = self.default_view();
            }
            self.refresh_images();
            changed = true;
        }

        // Only the inputs used by this form stay pinned. Selection alone does not
        // load every scan in a batch into device memory.
        let definition = forms::definition(&self.ui.operation);
        let properties = self
            .catalog
            .definition(&definition)
            .map(|schema| &schema["properties"]);
        let inputs = if self.validating_export() {
            self.current_form_input().into_iter().collect()
        } else if !processing {
            Vec::new()
        } else if properties.is_some_and(|p| {
            ["sources", "volume", "projections"]
                .iter()
                .any(|key| p.get(*key).is_some())
        }) {
            // Multi-input forms (combine, forward and back projection) validate
            // with every selected input open at once.
            self.current_form_inputs().to_vec()
        } else if properties.is_some_and(|p| p.get("source").is_some()) {
            self.current_form_input().into_iter().collect()
        } else {
            Vec::new()
        };
        let retained = serde_json::to_string(&inputs).unwrap_or_default();
        if retained != self.preview_context.retained {
            if let Err(error) = self.previews.retain_inputs(&inputs) {
                self.model.error = Some(error);
            }
            self.preview_context.retained = retained;
            changed = true;
        }

        if let Some(kind) = active {
            let input = self
                .current_form_input()
                .map(|input| self.opened_with_load(input));
            let parameters = match step_preview {
                Some((_, parameters)) => parameters,
                None => forms::parameters(&self.ui, &self.catalog),
            };
            let mut message = None;
            if input.is_none() {
                message = Some("Select a scan to preview".to_owned());
            } else if let Err(error) = &parameters {
                message = Some(error.clone());
            } else if !self.model.backend.ready {
                message = Some(self.model.backend.status.clone());
            }
            if let (Some(input), Ok(parameters)) = (input, parameters) {
                let signature = json!([input, parameters, kind.operation()]).to_string();
                if signature != self.preview_context.signature {
                    let held = self
                        .previews
                        .current(kind)
                        .filter(|current| current.input.asset == input.asset)
                        .and_then(|_| self.imaging.plane(self.ui.main_view.mark()))
                        .map(|data| Shown::Holding {
                            source: input.asset.clone(),
                            view: self.ui.main_view,
                            data: data.clone(),
                        });
                    self.preview_context.shown.supersede(held);
                    self.preview_context.signature = signature.clone();
                    self.ui.main_view = if kind == PreviewKind::Corrections
                        && parameters["reconstruct_slice"] != true
                    {
                        match self.ui.main_view {
                            PlaneKind::Sinogram => PlaneKind::Sinogram,
                            _ => PlaneKind::Projection,
                        }
                    } else {
                        match parameters["axis"].as_str().unwrap_or("z") {
                            "x" => PlaneKind::Sagittal,
                            "y" => PlaneKind::Coronal,
                            _ => PlaneKind::Axial,
                        }
                    };
                    self.refresh_images();
                    changed = true;
                }
                if message.is_none()
                    && self.preview_context.suppressed.as_ref() != Some(&signature)
                    && let Err(error) =
                        self.previews
                            .request(kind, input.clone(), parameters.clone())
                {
                    message = Some(error);
                }
                let plan_signature = forms::plan_signature(&self.ui, &self.catalog);
                let plan_input = match serde_json::to_value(&input) {
                    Ok(input) => Some(input),
                    Err(error) => {
                        message = Some(format!("Could not encode the preview input: {error}"));
                        None
                    }
                };
                if let Some(Product::ReconstructionPlan { grid, .. }) = &self.model.validation.plan
                    && self.model.validation.plan_signature == plan_signature
                    && let (Some(signature), Some(input)) = (&plan_signature, &plan_input)
                    && self.model.validation.plan_inputs.as_ref() == Some(input)
                {
                    self.preview_context.plan =
                        Some((signature.clone(), input.clone(), grid.clone()));
                }
                if let Some(current) = self.previews.current(kind)
                    && self.previews.status(kind).phase == PreviewPhase::Ready
                    && current.parameters == parameters
                    && current.input.asset == input.asset
                    && !matches!(&self.preview_context.shown,
                        Shown::Result { request, .. } if *request == current.request)
                {
                    let arrays = owned_preview_arrays(&current.output.value);
                    self.preview_context.shown = Shown::Result {
                        request: current.request.clone(),
                        arrays,
                    };
                    self.ui.display.indices = [0; 3];
                    self.initialize_preview_cursor(kind, &parameters);
                    self.refresh_images();
                    changed = true;
                }
                let status = self.previews.status(kind);
                let axis = parameters["axis"].as_str().unwrap_or("z");
                let count = self
                    .preview_context
                    .plan
                    .as_ref()
                    .filter(|(signature, source, _)| {
                        Some(signature) == plan_signature.as_ref()
                            && Some(source) == plan_input.as_ref()
                    })
                    .map(|(_, _, grid)| match axis {
                        "x" => grid.nx,
                        "y" => grid.ny,
                        _ => grid.nz,
                    });
                let model = PreviewView {
                    operation: kind.operation().into(),
                    message: message.unwrap_or_else(|| {
                        if self.preview_context.suppressed.as_ref() == Some(&signature) {
                            "Preview stopped. Change a setting or choose Update preview.".into()
                        } else if status.message.is_empty() {
                            "Preparing preview".into()
                        } else {
                            status.message.clone()
                        }
                    }),
                    phase: status.phase,
                    revision: status.revision,
                    can_keep: status.phase == PreviewPhase::Ready
                        && self.preview_context.shown.has_image(),
                    has_image: self.preview_context.shown.has_image(),
                    index: parameters["index"].as_u64().unwrap_or(0) as usize,
                    count,
                    center: parameters["centers"].as_array().and_then(|values| {
                        (values.len() == 1).then(|| values[0].as_f64()).flatten()
                    }),
                    error_path: status.error_path,
                };
                changed |= self.model.preview.as_ref() != Some(&model);
                self.model.preview = Some(model);
            } else {
                if !self.preview_context.signature.is_empty()
                    || matches!(self.preview_context.shown, Shown::Result { .. })
                {
                    self.previews.clear(kind);
                    self.preview_context.signature.clear();
                    self.preview_context.shown = Shown::Nothing;
                    self.refresh_images();
                    changed = true;
                }
                self.model.preview = Some(PreviewView {
                    operation: kind.operation().into(),
                    message: message.unwrap_or_default(),
                    ..Default::default()
                });
            }
        }
        if self.model.backend.ready
            && let Some(engine) = self.engine.as_mut()
        {
            self.previews.poll(engine);
        }
        changed
    }

    pub(super) fn keep_interactive(&mut self) -> Result<(), String> {
        // Text edits and source selection can occur before the next frame poll.
        // Observe that intent before transferring any completed result.
        self.poll_form_context();
        self.poll_interactive();
        if !self
            .model
            .preview
            .as_ref()
            .is_some_and(|preview| preview.can_keep)
        {
            return Err("Wait for the preview to finish".into());
        }
        let kind = self
            .preview_context
            .active
            .ok_or("No interactive preview is selected")?;
        let preview = self.previews.take_for_keep(kind)?;
        self.preview_context.suppressed = Some(self.preview_context.signature.clone());
        self.preview_context.shown = Shown::Nothing;
        self.preview_context.active = None;
        self.model.preview = None;
        self.ui.workspace = Workspace::Explore;
        self.refresh_images();
        let id = self.keep_preview(preview)?;
        self.ui.selected_job = Some(id);
        Ok(())
    }

    pub(super) fn stop_preview(&mut self, kind: PreviewKind) -> Result<(), String> {
        if self.preview_context.active == Some(kind) {
            self.cancel_interactive();
        } else if let Some(engine) = self.engine.as_mut() {
            self.previews.control(kind, "cancel", engine)?;
        }
        Ok(())
    }

    pub(super) fn cancel_interactive(&mut self) {
        if let Some(kind) = self.preview_context.active {
            self.previews.clear(kind);
            self.preview_context.suppressed = Some(self.preview_context.signature.clone());
            self.preview_context.shown = Shown::Nothing;
            self.refresh_images();
        }
    }
}

/// The images a preview's result shows, by name.
pub(super) fn preview_arrays(product: &Product) -> Vec<(&str, &ArrayDescriptor)> {
    match product {
        Product::Plane { plane } => vec![("plane", plane)],
        Product::Sweep { planes } => vec![("sweep", planes)],
        Product::CorrectionPreview {
            before,
            after,
            views,
        } => [("before", before), ("after", after)]
            .into_iter()
            .chain(views.iter().map(|v| ("views", v)))
            .collect(),
        Product::AlignPreview { before, after, .. } => vec![("before", before), ("after", after)],
        Product::Region { arrays, .. } => {
            arrays.iter().map(|(name, a)| (name.as_str(), a)).collect()
        }
        _ => Vec::new(),
    }
}

fn owned_preview_arrays(product: &Product) -> BTreeMap<String, ArrayDescriptor> {
    preview_arrays(product)
        .into_iter()
        .map(|(name, array)| (name.to_owned(), array.clone()))
        .collect()
}
