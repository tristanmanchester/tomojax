//! A job: one submission of captured inputs and settings, and what became of it.
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::*;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KeptPreviewContext {
    pub request: String,
    pub revision: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Job {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub series: Option<String>,
    #[serde(default)]
    pub found: crate::series::Measurements,
    pub id: String,
    pub name: String,
    pub operation: String,
    pub parameters: Value,
    pub inputs: Vec<CapturedInput>,
    /// Recipe name at submission, independent of later renames and edits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe_name: Option<String>,
    pub submitted: u64,
    pub started: Option<u64>,
    pub finished: Option<u64>,
    pub status: JobStatus,
    pub stage: String,
    pub error: Option<String>,
    pub result: Option<String>,
    pub destination: Option<WorkerPath>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<WorkerPath>,
    #[serde(default)]
    pub progress: Option<f32>,
    #[serde(default)]
    pub telemetry: crate::progress::JobProgress,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kept_preview: Option<KeptPreviewContext>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script: Option<script::Script>,
    /// The run this job is one scan of.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<String>,
    /// The results its script makes, by line.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub planned: Vec<crate::recipe::expand::Planned>,
    /// What its alignments found, by line, for its results' records.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub findings: BTreeMap<String, Value>,
    /// The executor's versions, as its ready line gave them.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub versions: Value,
}

impl Job {
    /// The record of one of its planned results: what made it, from the plan and what the
    /// job saw while running.
    pub fn record(
        &self,
        planned: &crate::recipe::expand::Planned,
    ) -> crate::recipe::record::Record {
        receipt::record(self, planned)
    }

    /// Submit the same captured inputs and settings under a fresh job ID.
    pub fn resubmit(&self) -> Self {
        let mut job = Self::new(
            &self.operation,
            self.parameters.clone(),
            self.inputs.clone(),
        );
        job.recipe_name.clone_from(&self.recipe_name);
        job.run.clone_from(&self.run);
        job
    }

    /// Whether it runs in the open session: a quick read of a file, or a run asked for there.
    pub fn session_operation(&self) -> bool {
        matches!(self.operation.as_str(), "inspect" | "plan" | "open")
            || self.script.as_ref().is_some_and(|s| s.session)
    }

    pub fn display_operation(&self) -> String {
        let old = self.operation.replace('_', " ");
        if let Some(suffix) = self.name.strip_prefix(&old) {
            format!("{}{suffix}", crate::operations::title(&self.operation))
        } else {
            self.name.clone()
        }
    }

    pub fn subject(&self) -> String {
        if self.operation == "simulate" {
            let phantom = self.parameters["phantom"]
                .as_str()
                .unwrap_or("shepp")
                .replace('_', " ");
            let mut chars = phantom.chars();
            return format!(
                "{}{} phantom",
                chars
                    .next()
                    .map(|c| c.to_uppercase().to_string())
                    .unwrap_or_default(),
                chars.as_str()
            );
        }
        self.inputs
            .iter()
            .map(|input| input.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    }

    pub fn result_name(&self, subject: &str, method: Option<&str>) -> String {
        if self.operation == "simulate" {
            return self.subject();
        }
        let product = method
            .map(crate::operations::method_name)
            .unwrap_or_else(|| crate::operations::title(&self.operation).into());
        if subject.is_empty() {
            product
        } else {
            format!("{subject} · {product}")
        }
    }
    pub fn new(operation: &str, parameters: Value, inputs: Vec<CapturedInput>) -> Self {
        Self {
            series: None,
            found: Default::default(),
            id: new_id("job"),
            name: crate::operations::title(operation).into(),
            operation: operation.into(),
            parameters,
            inputs,
            recipe_name: None,
            submitted: now_ms(),
            started: None,
            finished: None,
            status: JobStatus::Queued,
            stage: "Waiting".into(),
            error: None,
            result: None,
            destination: None,
            outputs: vec![],
            progress: None,
            telemetry: crate::progress::JobProgress::default(),
            kept_preview: None,
            script: None,
            run: None,
            planned: vec![],
            findings: BTreeMap::new(),
            versions: Value::Null,
        }
    }
}
