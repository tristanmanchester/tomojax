//! Edit-time preflight uses the worker's exact operation and rejects obsolete drafts.
use super::{AppState, recipe};
use crate::engine::EngineEvent;
use crate::forms::{self, DraftError, FieldIssue};
use crate::project::script::ProjectionRoles;
use crate::protocol::{ErrorKind, Product, Response, ResultValue, SchemaCatalog};
use crate::ui::model::{JobStatus, Workspace};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::time::{Duration, Instant};

const DEBOUNCE: Duration = Duration::from_millis(350);
const VALIDATE_CHANNEL: &str = "studio.form.validate";
const PLAN_CHANNEL: &str = "studio.form.plan";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    #[default]
    Idle,
    Editing,
    Waiting,
    Validating,
    Planning,
    Valid,
    Invalid,
    Unavailable,
}

#[derive(Clone, Debug, Default)]
pub struct ValidationView {
    pub revision: u64,
    pub phase: Phase,
    pub message: String,
    pub issues: Vec<FieldIssue>,
    pub plan: Option<Product>,
    pub plan_signature: Option<Value>,
    pub plan_inputs: Option<Value>,
    pub scope: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Work {
    Validate,
    Plan,
}

#[derive(Clone, Copy, Debug)]
struct Request {
    revision: u64,
    work: Work,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Next {
    #[default]
    Validate,
    Plan,
    Complete,
}

#[derive(Default)]
pub struct Controller {
    /// The run's planned grid and host bytes, with the settings they were planned for.
    run_grid: Option<(Value, [u64; 3], u64)>,
    signature: Option<Value>,
    changed_at: Option<Instant>,
    next: Next,
    in_flight: Option<String>,
    operation: Option<Value>,
    planned_operation: Option<Value>,
    input_context: Option<Value>,
    requests: HashMap<String, Request>,
    view: ValidationView,
}

impl Controller {
    /// Keep old request ownership while a project or form context is replaced.
    pub(super) fn reset(&mut self) {
        let revision = self.view.revision + 1;
        self.run_grid = None;
        self.signature = None;
        self.changed_at = None;
        self.next = Next::Validate;
        self.in_flight = None;
        self.operation = None;
        self.planned_operation = None;
        self.input_context = None;
        self.view = ValidationView {
            revision,
            ..Default::default()
        };
    }

    fn observe(&mut self, signature: Value, now: Instant) -> bool {
        if self.signature.as_ref() == Some(&signature) {
            return false;
        }
        self.signature = Some(signature);
        self.changed_at = Some(now);
        self.next = Next::Validate;
        self.in_flight = None;
        self.operation = None;
        self.planned_operation = None;
        self.input_context = None;
        self.view = ValidationView {
            revision: self.view.revision + 1,
            phase: Phase::Editing,
            message: "Waiting for you to finish typing…".into(),
            ..Default::default()
        };
        true
    }

    fn settled(&self, now: Instant) -> bool {
        self.changed_at
            .is_some_and(|changed| now.saturating_duration_since(changed) >= DEBOUNCE)
    }

    fn status(&mut self, phase: Phase, message: impl Into<String>) -> bool {
        let message = message.into();
        // A field's error lasts as long as the settings are invalid.
        if phase != Phase::Invalid {
            self.view.issues.clear();
        }
        let changed = self.view.phase != phase || self.view.message != message;
        self.view.phase = phase;
        self.view.message = message;
        changed
    }

    fn submitted(&mut self, id: String, work: Work) {
        self.requests.insert(
            id.clone(),
            Request {
                revision: self.view.revision,
                work,
            },
        );
        self.in_flight = Some(id);
    }

    fn current(&self, id: &str, request: Request, stale: bool) -> bool {
        !stale && request.revision == self.view.revision && self.in_flight.as_deref() == Some(id)
    }
}

/// Read supported nested operation tags from the public schema's discriminated union.
fn accepts_operation(catalog: &SchemaCatalog, wrapper: &str, operation: &str) -> bool {
    fn visit(catalog: &SchemaCatalog, schema: &Value, operation: &str, depth: usize) -> bool {
        if depth > 16 {
            return false;
        }
        if let Some(reference) = schema.get("$ref").and_then(Value::as_str)
            && let Some(name) = reference.strip_prefix("#/$defs/")
        {
            return catalog
                .definition(name)
                .is_some_and(|schema| visit(catalog, schema, operation, depth + 1));
        }
        if schema["properties"]["type"]["enum"]
            .as_array()
            .is_some_and(|tags| tags.iter().any(|tag| tag == operation))
        {
            return true;
        }
        ["anyOf", "oneOf"].iter().any(|key| {
            schema[*key].as_array().is_some_and(|alternatives| {
                alternatives
                    .iter()
                    .any(|item| visit(catalog, item, operation, depth + 1))
            })
        })
    }
    catalog
        .definition(wrapper)
        .is_some_and(|schema| visit(catalog, &schema["properties"]["operation"], operation, 0))
}

impl AppState {
    pub(super) fn validating_export(&self) -> bool {
        self.ui.workspace == Workspace::Explore
            && self.ui.export_path.is_some()
            && self.interchange_format().is_some()
    }

    pub(crate) fn export_plan_current(&self) -> bool {
        self.validating_export()
            && self.validation.view.phase == Phase::Valid
            && self.validation.signature.as_ref() == Some(&self.validation_signature())
            && matches!(self.validation.view.plan, Some(Product::Validated { ref details }) if details["format"] == self.active_export_format())
    }

    fn validated_operation_name(&self) -> &str {
        if self.validating_export() {
            "export"
        } else if self.ui.operation == "plan" {
            "reconstruct"
        } else {
            &self.ui.operation
        }
    }

    fn validation_signature(&self) -> Value {
        if self.validating_export() {
            return json!({
                "export": self.active_export_format(), "parameters": self.export_parameters(),
                "active": self.model.active_asset, "input": self.current_form_input(),
            });
        }
        let edits: HashMap<_, _> = self
            .ui
            .parameter_edits
            .iter()
            .map(|(key, edit)| (key, &edit.text))
            .collect();
        let corrections: HashMap<_, _> = self
            .ui
            .corrections
            .fields
            .iter()
            .map(|(key, edit)| (key, &edit.text))
            .collect();
        json!({
            "processing": matches!(self.ui.workspace, Workspace::Prepare | Workspace::Reconstruct),
            "operation": self.ui.operation, "edits": edits,
            "choices": self.ui.parameter_choices, "toggles": self.ui.parameter_toggles,
            "correction_fields": corrections, "correction_json": self.ui.corrections.json_mode,
            "active": self.model.active_asset, "selected": self.model.selected_assets,
            "active_input": self.current_form_input(),
            "inputs": self.current_form_inputs(),
        })
    }

    pub(super) fn validation_pending(&self) -> bool {
        !self.validation.requests.is_empty()
            || matches!(self.validation.view.phase, Phase::Editing | Phase::Waiting)
                && self.model.backend.ready
    }

    /// A known-invalid draft cannot be submitted, but an old error must not
    /// block corrected text or a newly selected source before the next poll.
    pub(crate) fn current_validation_error(&self, operation: &str) -> Option<String> {
        if operation != self.ui.operation
            || self.validation.view.phase != Phase::Invalid
            || self.validation.signature.as_ref() != Some(&self.validation_signature())
        {
            return None;
        }
        Some(
            self.validation
                .view
                .issues
                .first()
                .map(FieldIssue::sentence)
                .unwrap_or_else(|| self.validation.view.message.clone()),
        )
    }

    /// Called after the asynchronous form-input capture and preview controller poll.
    pub(super) fn poll_validation(&mut self) -> bool {
        let now = Instant::now();
        let processing = matches!(
            self.ui.workspace,
            Workspace::Prepare | Workspace::Reconstruct
        );
        let signature = self.validation_signature();
        let mut changed = self.validation.observe(signature, now);
        self.validation.view.plan_signature = forms::plan_signature(&self.ui, &self.catalog);
        if (!processing && !self.validating_export()) || self.shutting_down {
            changed |= self.validation.status(Phase::Idle, "");
            self.model.validation = self.validation.view.clone();
            return changed;
        }
        // With nothing to work on, settings have nothing to be wrong about: the footer says
        // inputs are needed, and the form shows no errors.
        if self.model.selection_count() == 0
            && (self.ui.operation != "simulate" || self.validating_export())
        {
            changed |= self.validation.status(Phase::Idle, "");
            self.model.validation = self.validation.view.clone();
            return changed;
        }
        if self.data_offline() {
            changed |= self.validation.status(Phase::Waiting, "Not connected");
            self.model.validation = self.validation.view.clone();
            return changed;
        }
        let draft = if self.validating_export() {
            self.export_parameters()
                .map_err(|e| DraftError::new("export", e))
        } else {
            forms::parameters_detailed(&self.ui, &self.catalog)
        };
        let parameters = match draft {
            Ok(parameters) => parameters,
            Err(error) => {
                if changed || self.validation.view.phase != Phase::Invalid {
                    self.validation_error(error);
                    changed = true;
                }
                self.model.validation = self.validation.view.clone();
                return changed;
            }
        };
        if !self.model.backend.ready {
            changed |= self
                .validation
                .status(Phase::Waiting, "Waiting for TomoJAX");
            self.model.validation = self.validation.view.clone();
            return changed;
        }
        if !self.validation.settled(now) {
            self.model.validation = self.validation.view.clone();
            return changed;
        }
        changed |= self.advance_validation(parameters);
        self.model.validation = self.validation.view.clone();
        changed
    }

    fn advance_validation(&mut self, parameters: Value) -> bool {
        if self.validation.in_flight.is_some() || self.validation.next == Next::Complete {
            return false;
        }
        if !self.model.backend.ready {
            return self
                .validation
                .status(Phase::Waiting, "Waiting for TomoJAX");
        }
        let operation = self.validated_operation_name();
        if !self
            .model
            .backend
            .capabilities
            .iter()
            .any(|name| name == "validate")
            || !accepts_operation(&self.catalog, "Validate", operation)
        {
            self.validation.next = Next::Complete;
            return self.validation.status(
                Phase::Unavailable,
                "These settings are checked when the job runs.",
            );
        }
        if self.validation.next == Next::Validate {
            match self.validation_operation(parameters) {
                Ok(Some(operation)) => {
                    self.validation.planned_operation =
                        forms::plan_operation(&operation, &self.catalog);
                    self.validation.operation = Some(operation);
                }
                Ok(None) => {
                    return self.validation.status(
                        Phase::Waiting,
                        self.validation_wait_message("Reading the input to check the settings…"),
                    );
                }
                Err(error) => {
                    self.validation_error(error);
                    return true;
                }
            }
        }
        if self.previews.has_priority_work() {
            return self.validation.status(
                Phase::Waiting,
                self.validation_wait_message("Waiting for the preview…"),
            );
        }
        let work = if self.validation.next == Next::Plan {
            Work::Plan
        } else {
            Work::Validate
        };
        let channel = if work == Work::Validate {
            VALIDATE_CHANNEL
        } else {
            PLAN_CHANNEL
        };
        let Some(engine) = self.engine.as_mut() else {
            return self
                .validation
                .status(Phase::Waiting, "Waiting for TomoJAX");
        };
        if engine.channel_capacity(channel) == 0 {
            return self
                .validation
                .status(Phase::Waiting, "Waiting for TomoJAX to finish other work…");
        }
        let tag = if work == Work::Validate {
            "validate"
        } else {
            "plan"
        };
        let command = json!({"type": tag, "operation": if work == Work::Validate {
            &self.validation.operation
        } else {
            &self.validation.planned_operation
        }});
        match engine.request(command, Some(channel)) {
            Ok(id) => {
                self.validation.submitted(id, work);
                self.validation.status(
                    Phase::Waiting,
                    self.validation_wait_message(if work == Work::Validate {
                        "Waiting to check the settings…"
                    } else {
                        "Waiting to plan the reconstruction…"
                    }),
                );
            }
            Err(message) => {
                self.validation.next = Next::Complete;
                self.validation.status(Phase::Unavailable, message);
            }
        }
        true
    }

    fn validation_wait_message(&self, otherwise: &str) -> String {
        if self
            .model
            .jobs
            .iter()
            .any(|job| job.status == JobStatus::Paused)
        {
            "A paused job is holding TomoJAX. Resume or cancel it in Jobs.".into()
        } else if self
            .model
            .jobs
            .iter()
            .any(|job| job.status == JobStatus::Running)
        {
            "Waiting for the running job to finish".into()
        } else {
            otherwise.into()
        }
    }

    fn validation_operation(&mut self, parameters: Value) -> Result<Option<Value>, DraftError> {
        let operation = self.validated_operation_name();
        let mut value = parameters.as_object().cloned().unwrap_or_default();
        value.insert("type".into(), json!(operation));
        let definition = forms::definition(operation);
        let schema = self
            .catalog
            .definition(&definition)
            .cloned()
            .unwrap_or_default();
        let properties = &schema["properties"];
        if operation == "simulate" {
            self.validation.view.scope = "Current simulation settings".into();
            return Ok(Some(Value::Object(value)));
        }
        let input = self.current_form_input().ok_or_else(|| {
            DraftError::new("source", "Select a scan to check these settings against.")
        })?;
        self.validation.input_context = Some(json!(input));
        if self.validating_export() {
            self.previews
                .ensure_input(input.clone())
                .map_err(|e| DraftError::new("source", e))?;
            let product = self
                .previews
                .source_product(&input)
                .map_err(|e| DraftError::new("source", e))?;
            let Some(handle) = product.and_then(Product::handle) else {
                return Ok(None);
            };
            let member = value.remove("member").unwrap_or_else(|| json!("self"));
            value.insert(
                "source".into(),
                json!({"type": "member", "handle": handle, "member": member}),
            );
            self.validation.view.scope = input.name;
            return Ok(Some(Value::Object(value)));
        }
        if properties.get("path").is_some() && properties.get("source").is_none() {
            value.insert("path".into(), json!(input.path));
            self.validation.view.scope = input.name;
            return Ok(Some(Value::Object(value)));
        }
        let combined = properties.get("sources").is_some();
        let array_key = ["volume", "projections"]
            .into_iter()
            .find(|key| properties.get(*key).is_some());
        let inputs = if combined || array_key.is_some() {
            self.current_form_inputs().to_vec()
        } else {
            vec![input.clone()]
        };
        // Forward and back projection: the array and the geometry are chosen from
        // the opened inputs exactly as execution chooses them.
        if let Some(key) = array_key {
            let mut operation = Value::Object(value);
            let roles = ProjectionRoles::choose(&self.ui.operation, &inputs, &operation)
                .map_err(|e| DraftError::new(key, e))?;
            let mut handles = HashMap::new();
            for index in std::iter::once(roles.geometry).chain(roles.array) {
                let input = &inputs[index];
                if input.dataset() {
                    self.previews
                        .ensure_input(input.clone())
                        .map_err(|e| DraftError::new("source", e))?;
                    let Some(handle) = self
                        .previews
                        .source_product(input)
                        .map_err(|e| DraftError::new("source", e))?
                        .and_then(Product::handle)
                    else {
                        return Ok(None);
                    };
                    handles.insert(index, handle.to_owned());
                }
            }
            let Some(source) = self
                .previews
                .source_ref(&inputs[roles.geometry])
                .map_err(|e| DraftError::new("source", e))?
            else {
                return Ok(None);
            };
            roles.apply(&mut operation, |i| handles[&i].clone());
            operation["source"] = json!(source);
            self.validation.view.scope = roles.describe(&inputs);
            return Ok(Some(operation));
        }
        let mut sources = Vec::new();
        for input in &inputs {
            self.previews
                .ensure_input(input.clone())
                .map_err(|message| DraftError::new("source", message))?;
            let source = self
                .previews
                .source_ref(input)
                .map_err(|message| DraftError::new("source", message))?;
            match source {
                Some(source) => sources.push(source),
                None => return Ok(None),
            }
        }
        if combined {
            value.insert("sources".into(), json!(sources));
            self.validation.view.scope = format!("{} selected inputs", inputs.len());
        } else if properties.get("source").is_some() {
            let source = sources.first().ok_or_else(|| {
                DraftError::new("source", "Select a result that still has its source scan.")
            })?;
            value.insert("source".into(), json!(source));
            self.validation.view.scope = if self.current_form_inputs().len() > 1 {
                format!(
                    "{} · the other inputs are checked when the job runs",
                    input.name
                )
            } else {
                input.name
            };
        }
        Ok(Some(Value::Object(value)))
    }

    fn validation_error(&mut self, error: DraftError) {
        let issue = forms::field_issue(&self.ui, &self.model.parameters, error);
        if issue.control.as_deref() == Some("corrections-json") {
            crate::ui::corrections::reveal_json(&mut self.ui);
        }
        if self.model.parameters.iter().any(|parameter| {
            parameter.name == issue.parameter && self.advanced_parameter(parameter)
        }) {
            self.ui.advanced_open = true;
        }
        let highlighted = issue.control.is_some();
        self.validation.view.issues = vec![issue];
        self.validation.view.plan = None;
        self.validation.view.plan_inputs = None;
        self.validation.next = Next::Complete;
        self.validation.status(
            Phase::Invalid,
            if highlighted {
                "Check the highlighted setting."
            } else {
                "TomoJAX found a problem with these settings."
            },
        );
        // Revealing a JSON editor preserves the submitted values; it is not a new edit.
        self.validation.signature = Some(self.validation_signature());
    }

    fn validation_worker_error(&mut self, error: &crate::protocol::WorkerError) {
        self.validation.in_flight = None;
        if matches!(error.kind, ErrorKind::Unavailable) && self.detached_jobs() {
            self.validation.next = Next::Complete;
            self.validation.status(
                Phase::Unavailable,
                "TomoJAX checks for a GPU when the job starts.",
            );
        } else if matches!(error.kind, ErrorKind::Canceled | ErrorKind::Superseded) {
            self.validation.next = Next::Complete;
            self.validation
                .status(Phase::Unavailable, "The settings check didn't finish.");
        } else {
            self.validation_error(DraftError::new(
                error.path.clone().unwrap_or_default(),
                &error.message,
            ));
        }
    }

    /// A checked reconstruction grid remains useful in the run summary on the other steps.
    fn run_grid_key(&self) -> Option<Value> {
        let scan = self.recipe_scan()?;
        Some(json!([
            scan.id,
            scan.path,
            scan.intent,
            recipe::effective_open(scan),
            self.step_settings(scan, studio_core::recipe::Step::Align),
            self.step_settings(scan, studio_core::recipe::Step::Correct),
            self.step_settings(scan, studio_core::recipe::Step::Reconstruct)
        ]))
    }

    pub(crate) fn planned_run_grid(&self) -> Option<[u64; 3]> {
        let (key, dims, _) = self.validation.run_grid.as_ref()?;
        (self.run_grid_key()?.eq(key)).then_some(*dims)
    }

    /// The host memory TomoJAX's plan says the run of the active scan needs, in MiB.
    pub(crate) fn planned_run_memory(&self) -> Option<u64> {
        let (key, _, bytes) = self.validation.run_grid.as_ref()?;
        (self.run_grid_key()?.eq(key)).then_some(bytes.div_ceil(1 << 20))
    }

    fn accept_plan(&mut self, plan: &Product) {
        if let Product::ReconstructionPlan {
            grid, placement, ..
        } = plan
            && self.current_step() == Some(studio_core::recipe::Step::Reconstruct)
        {
            self.validation.run_grid = self.run_grid_key().map(|key| {
                let dims = [grid.nx as u64, grid.ny as u64, grid.nz as u64];
                (key, dims, placement.host_bytes)
            });
        }
        self.validation.view.plan = Some(plan.clone());
        self.validation.view.plan_inputs = self.validation.input_context.clone();
        self.validation.next = Next::Complete;
        self.validation
            .status(Phase::Valid, "Settings and plan checked.");
    }

    /// Returns true only for requests owned by this controller.
    pub(super) fn validation_event(&mut self, event: &EngineEvent) -> bool {
        let EngineEvent::Reply { response, stale } = event else {
            if matches!(event, EngineEvent::Disconnected { .. }) {
                self.validation.requests.clear();
                self.validation.in_flight = None;
                self.validation.next = Next::Complete;
                self.validation.view.plan = None;
                self.validation.view.plan_inputs = None;
                self.validation.status(
                    Phase::Unavailable,
                    "Disconnected before the settings were checked.",
                );
                self.model.validation = self.validation.view.clone();
            }
            return false;
        };
        let Some(id) = response.request() else {
            return false;
        };
        let Some(request) = self.validation.requests.get(id).copied() else {
            return false;
        };
        // Input events can precede poll(): reject an old terminal already in the pipe.
        self.validation
            .observe(self.validation_signature(), Instant::now());
        self.validation.view.plan_signature = forms::plan_signature(&self.ui, &self.catalog);
        let current = self.validation.current(id, request, *stale);
        if response.terminal() {
            self.validation.requests.remove(id);
            if !current && self.validation.in_flight.as_deref() == Some(id) {
                self.validation.in_flight = None;
                self.validation.next = Next::Complete;
                self.validation
                    .status(Phase::Unavailable, "The settings changed during the check.");
            }
        }
        if !current {
            self.release_response(response);
            self.model.validation = self.validation.view.clone();
            return true;
        }
        match response {
            Response::Progress { .. } => {
                self.validation.status(
                    if request.work == Work::Validate {
                        Phase::Validating
                    } else {
                        Phase::Planning
                    },
                    if request.work == Work::Validate {
                        "Checking settings…"
                    } else {
                        "Planning the reconstruction…"
                    },
                );
            }
            Response::Result {
                result: ResultValue::Output(output),
                ..
            } => {
                self.validation.in_flight = None;
                match (&output.value, request.work) {
                    (Product::Validated { details }, Work::Validate)
                        if self.validating_export() =>
                    {
                        self.validation.next = Next::Complete;
                        if details["format"] == self.active_export_format() {
                            self.validation.view.plan = Some(output.value.clone());
                            self.validation.status(Phase::Valid, "Ready to export");
                        } else {
                            self.validation.status(
                                Phase::Invalid,
                                "Choose a file name that ends in the selected format's extension.",
                            );
                        }
                    }
                    (Product::Validated { .. }, Work::Validate) => {
                        let operation = self
                            .validation
                            .planned_operation
                            .as_ref()
                            .and_then(|operation| operation["type"].as_str())
                            .unwrap_or("");
                        if accepts_operation(&self.catalog, "Plan", operation)
                            && self
                                .model
                                .backend
                                .capabilities
                                .iter()
                                .any(|name| name == "plan")
                        {
                            self.validation.next = Next::Plan;
                            self.validation
                                .status(Phase::Waiting, "Settings are fine. Updating the plan…");
                        } else {
                            self.validation.next = Next::Complete;
                            self.validation.status(Phase::Valid, "Settings checked.");
                        }
                    }
                    (plan, Work::Plan) if plan.is_plan() => {
                        self.accept_plan(plan);
                    }
                    _ => {
                        self.validation.next = Next::Complete;
                        self.validation.status(
                            Phase::Unavailable,
                            "TomoJAX sent an unexpected reply while checking the settings.",
                        );
                    }
                }
                self.release_response(response);
            }
            Response::Error { error, .. } => {
                self.validation_worker_error(error);
            }
            Response::ProtocolError { message, .. } => {
                self.validation.in_flight = None;
                self.validation.next = Next::Complete;
                self.validation.status(Phase::Invalid, message);
            }
            _ => {}
        }
        self.model.validation = self.validation.view.clone();
        true
    }
}

#[cfg(test)]
mod tests;
