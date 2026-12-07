use super::*;
use crate::project::{Job, JobStatus, now_ms};
use crate::protocol::Progress;

#[cfg(test)]
#[path = "jobs_tests.rs"]
mod tests;

impl AppState {
    fn retire_output(&mut self, output: &Output) {
        let artifacts = output
            .value
            .arrays()
            .into_iter()
            .chain(output.info.arrays.values())
            .flat_map(|array| array.artifacts().map(str::to_owned))
            .collect();
        self.opened
            .retire(artifacts, output.value.handle().map(str::to_owned));
    }

    pub(crate) fn queue_action(&self, operation: &str) -> (&'static str, bool, UiAction) {
        if matches!(operation, "save" | "export" | "export_array") {
            let format = self.active_export_format();
            let queue = self.interchange_format().is_some() && self.export_path().is_some();
            let ready = !self.data_offline() && !format.is_empty();
            if queue {
                return (
                    "Queue export",
                    ready && self.export_ready(),
                    UiAction::QueueExport,
                );
            }
            let label = match format {
                "array" => "Export NumPy arrays",
                "nxs" => "Save TomoJAX result",
                _ => "Choose destination…",
            };
            return (label, ready, UiAction::Export(format.into()));
        }
        if operation == studio_core::recipe::RUN {
            let ready = self.run_preview().is_ok_and(|p| !p.planned.is_empty());
            return ("Run", ready, UiAction::Run(super::scans::RunAction::Start));
        }
        let label = match operation {
            "open" => "Open selected scans",
            "reconstruct" => "Queue reconstruction",
            "correct" => "Queue corrections",
            "align" => "Queue alignment",
            "simulate" => "Queue simulation",
            _ => "Queue operation",
        };
        let ready = !self.data_offline()
            && (self.model.backend.ready || self.detached_jobs())
            && (self.model.selection_count() > 0 || operation == "simulate")
            && self.model.active().is_none_or(|a| !a.missing)
            && self.current_validation_error(operation).is_none();
        (label, ready, UiAction::QueueOperation(operation.into()))
    }

    pub(super) fn queue_operation(&mut self, operation: &str) -> Result<(), String> {
        if !self.model.backend.ready && !self.detached_jobs() {
            return Err("Wait for TomoJAX to connect".into());
        }
        self.poll_form_context();
        if let Some(error) = self.current_validation_error(operation) {
            return Err(error);
        }
        let parameters = forms::parameters(&self.ui, &self.catalog)?;
        let selected = self.selected_inputs();
        if operation != "simulate" && selected.is_empty() {
            return Err("Select a scan or result first".into());
        }
        let inputs = if operation == "simulate" {
            vec![]
        } else {
            self.current_form_inputs().to_vec()
        };
        // Results are saved as datasets, which hold scans, not raw frames.
        if matches!(operation, "crop" | "select")
            && inputs.iter().any(|input| input.kind == "frames")
        {
            return Err(
                "Raw frames can't be saved after cropping or selecting views. Run Corrections first, then crop or select views of the corrected scan.".into(),
            );
        }
        let jobs = if matches!(
            operation,
            "simulate" | "combine" | "project" | "backproject"
        ) {
            vec![Job::new(operation, parameters, inputs)]
        } else {
            inputs
                .into_iter()
                .map(|input| Job::new(operation, parameters.clone(), vec![input]))
                .collect()
        };
        let queued = self.capture_jobs(jobs)?;
        self.model.status = match queued.len() {
            1 => "Queued. Editing the settings now does not change it.".into(),
            n => format!("{n} runs queued. Editing the settings now does not change them."),
        };
        self.ui.activity.follow(queued);
        self.refresh_model();
        Ok(())
    }

    pub(super) fn complete_job(&mut self, id: &str, result: Option<String>) {
        if let Some(project) = &mut self.project
            && let Some(job) = project.document.job_mut(id)
        {
            job.status = JobStatus::Completed;
            job.finished = Some(now_ms());
            job.result = result;
            job.progress = Some(1.);
            self.model.status = outcome(job);
            if !matches!(job.operation.as_str(), "plan") {
                job.stage = "Complete".into();
            }
        }
        self.mark_dirty();
    }

    pub(super) fn fail_job(&mut self, id: &str, error: &str, canceled: bool) {
        if let Some(project) = &mut self.project
            && let Some(job) = project.document.job_mut(id)
        {
            job.status = if canceled {
                JobStatus::Canceled
            } else {
                JobStatus::Failed
            };
            job.error = Some(error.into());
            job.stage = if canceled { "Cancelled" } else { "Failed" }.into();
            job.finished = Some(now_ms());
            self.model.status = outcome(job);
        }
        self.mark_dirty();
    }

    pub(super) fn release_response(&mut self, response: &Response) {
        if let Response::Progress {
            record: Progress::Preview { arrays, .. },
            ..
        } = response
        {
            self.opened.retire(
                arrays
                    .values()
                    .flat_map(|a| a.artifacts().map(str::to_owned))
                    .collect(),
                None,
            );
        }
        if let Response::Result {
            result: ResultValue::Output(output),
            ..
        } = response
        {
            self.release_output(output);
        }
    }

    pub(super) fn release_output(&mut self, output: &Output) {
        if let Some(handle) = output.value.handle() {
            self.opened.retire(Default::default(), Some(handle.into()));
        } else {
            self.retire_output(output);
        }
    }
}

impl AppState {
    /// The project's jobs as Activity and the status line show them.
    pub(super) fn job_views(&self) -> Vec<JobView> {
        let Some(p) = &self.project else {
            return Vec::new();
        };
        p.document
            .jobs
            .iter()
            .map(|job| {
                let waiting = self.jobs.waiting.contains_key(&job.id);
                JobView::from_record(p, job, waiting, self.job_unconfirmed(job))
            })
            .collect()
    }
}

impl JobView {
    pub(super) fn from_record(p: &Project, job: &Job, waiting: bool, unconfirmed: bool) -> Self {
        let script = job.script.as_ref();
        let state_label = if unconfirmed {
            match job.status {
                JobStatus::Queued => "Last seen queued",
                JobStatus::Paused => "Last seen paused",
                _ => "Last seen running",
            }
        } else if job.status == JobStatus::Queued && waiting {
            "Waiting to submit"
        } else if job.status == JobStatus::Queued && script.is_some_and(|s| s.seen.is_none()) {
            "Waiting for TomoJAX to confirm"
        } else {
            job.status.title()
        };
        let name = job
            .result
            .as_deref()
            .and_then(|id| p.document.asset(id))
            .map(|a| a.name.clone())
            .unwrap_or_else(|| job.subject());
        // "Run · k11-54013" under a title that already says "k11-54013" reads "Run".
        let operation = job.display_operation();
        let operation = operation
            .strip_suffix(&format!(" · {name}"))
            .map_or_else(|| operation.clone(), str::to_owned);
        Self {
            id: job.id.clone(),
            name,
            inputs: job
                .inputs
                .iter()
                .map(|input| input.name.as_str())
                .collect::<Vec<_>>()
                .join(", "),
            operation,
            status: job.status,
            state_label,
            // What the run was doing when last seen may be over: until TomoJAX answers,
            // the view says only that Studio is checking.
            stage: if unconfirmed {
                "Studio is checking this run with TomoJAX. What it is doing shows again once TomoJAX answers.".into()
            } else {
                job.stage.clone()
            },
            progress: job.progress.filter(|_| !unconfirmed),
            error: job.error.clone(),
            settings: job
                .parameters
                .as_object()
                .into_iter()
                .flatten()
                .map(|(k, v)| {
                    (
                        k.clone(),
                        v.as_str()
                            .map(str::to_owned)
                            .unwrap_or_else(|| v.to_string()),
                    )
                })
                .collect(),
            resources: script
                .map(|s| {
                    s.resources
                        .as_ref()
                        .map(|r| r.summary())
                        .unwrap_or_else(|| s.options.clone())
                })
                .unwrap_or_default(),
            devices: script
                .map(|s| {
                    let names: Vec<_> = s
                        .devices
                        .iter()
                        .map(|d| crate::ui::device_name(d))
                        .collect();
                    names.join(", ")
                })
                .unwrap_or_default(),
            elapsed: job.started.map(|start| {
                let seconds =
                    job.finished.unwrap_or_else(now_ms).saturating_sub(start) as f64 / 1000.;
                format!("{seconds:.1} s")
            }),
            result_asset: job.result.clone(),
            can_pause: matches!(job.status, JobStatus::Running | JobStatus::Paused)
                && script.and_then(|s| s.launcher.as_deref()) == Some("inline"),
            pause_requested: script.is_some_and(|s| s.pause_requested),
            can_resume: matches!(job.status, JobStatus::Interrupted | JobStatus::Canceled)
                && script
                    .and_then(|s| s.checkpoint.as_ref())
                    .is_some_and(|c| c.usable),
            waiting,
            unconfirmed,
            over_time_limit: over_time_limit(job).filter(|_| !unconfirmed),
        }
    }
}

/// A running job whose time left reaches past the time limit it asked Slurm for, in words.
fn over_time_limit(job: &Job) -> Option<String> {
    if job.status != JobStatus::Running {
        return None;
    }
    let limit = f64::from(job.script.as_ref()?.resources.as_ref()?.time_minutes?) * 60.;
    let task = job.telemetry.current()?;
    // A count still settling can be far off; the least of the recent ones warns only
    // when even that outlasts the limit.
    let left = task.least_left()?;
    // Task times count from when this attempt's request began running, so the latest of
    // them is how long the job has run; earlier requests are left out, which errs late.
    let ran = job
        .telemetry
        .tasks
        .iter()
        .filter(|t| t.request == task.request)
        .map(|t| t.time)
        .fold(0., f64::max);
    let remaining = (limit - ran).max(0.);
    let time = crate::ui::time_left;
    (left > remaining).then(|| {
        format!(
            "About {} left, but Slurm stops this job at its {} time limit in about {}. Stop it and run it again with a longer time limit.",
            time(left),
            time(limit),
            time(remaining)
        )
    })
}

/// The status line once a job has ended, whichever path brought the news.
pub(super) fn outcome(job: &project::Job) -> String {
    let what = job.display_operation();
    match job.status {
        JobStatus::Completed => format!("{what} complete"),
        JobStatus::Failed => format!("{what} failed"),
        JobStatus::Canceled => format!("{what} cancelled"),
        status => format!("{what}: {}", status.title().to_lowercase()),
    }
}

/// The outcome of job `id` once it has ended: a job that ends while Studio watches replaces
/// the "queued" line with it.
pub(super) fn ended(project: &crate::project::Project, id: &str) -> Option<String> {
    let job = project.document.job(id)?;
    (!job.status.active()).then(|| outcome(job))
}
