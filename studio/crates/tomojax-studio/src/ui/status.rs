//! Foreground work shares one line. Activity lists the other requests.
use super::{progress::task_count, *};
use crate::progress::TaskProgress;

pub(super) struct Work<'a> {
    title: String,
    task: Option<std::borrow::Cow<'a, TaskProgress>>,
    action: Option<UiAction>,
    /// A short warning after the time left, such as a job running past its time limit.
    warning: Option<&'static str>,
    /// What the cancel button stops, in its own words.
    cancel: &'static str,
    /// Whether the task's step writes the result, so its time left lasts until the result.
    runs_to_the_result: bool,
}

impl<'a> Work<'a> {
    fn new(
        title: impl Into<String>,
        task: Option<&'a TaskProgress>,
        action: Option<UiAction>,
    ) -> Self {
        Self {
            title: title.into(),
            task: task.map(std::borrow::Cow::Borrowed),
            action,
            warning: None,
            cancel: "Cancel",
            runs_to_the_result: true,
        }
    }

    fn cancelling(mut self, words: &'static str) -> Self {
        self.cancel = words;
        self
    }

    fn line(&self, key: &str) -> El {
        let mut line_view = row()
            .items_center()
            .gap(8.)
            .child(label(&self.title, 11., ink()).shrink().min_w(0.).truncate());
        if let Some(task) = self.task.as_deref() {
            if let Some(fraction) = task.fraction() {
                line_view = line_view.child(
                    el().w(86.)
                        .h(4.)
                        .radius(2.)
                        .fill(line())
                        .child(el().h_full().w_frac(fraction).radius(2.).fill(forest())),
                );
            }
            line_view = line_view.child(number(task_count(task), 11., muted()));
            if let Some(eta) = task.left() {
                line_view = line_view.child(label(
                    left_words(eta, self.runs_to_the_result),
                    11.,
                    muted(),
                ));
            }
        }
        if let Some(warning) = self.warning {
            line_view = line_view.child(label(warning, 11., super::tokens::warning()));
        }
        if let Some(action) = self.action.clone() {
            line_view = line_view.child(
                quiet_button(key, self.cancel, false, move |s, tx| {
                    s.dispatch(action.clone(), tx)
                })
                .h(24.),
            );
        }
        line_view
    }
}

fn interactive(state: &AppState) -> Vec<Work<'_>> {
    let mut work = Vec::new();
    use crate::app::session::ExecutorRun;
    if matches!(state.executor_run(), ExecutorRun::Starting(_)) {
        let title = if state.remote_project().is_some() {
            state.connection_status()
        } else {
            "Starting TomoJAX".into()
        };
        work.push(
            Work::new(
                title,
                None,
                state
                    .can_control_startup()
                    .then_some(UiAction::SessionStartup(false)),
            )
            .cancelling("Cancel start"),
        );
    }
    if state.opened.opening() {
        work.push(Work::new("Opening the scan", None, None));
    }
    for (id, title, task) in state.file_activity() {
        work.push(Work {
            title: title.into(),
            task: task.map(std::borrow::Cow::Owned),
            action: Some(UiAction::CancelFileTask(id.into())),
            warning: None,
            cancel: "Cancel",
            runs_to_the_result: true,
        });
    }
    let mut reads: Vec<_> = state.imaging.pending_reads().collect();
    reads.sort_unstable_by_key(|id| (*id != state.ui.main_view.mark(), *id));
    for slot in reads {
        let title = state
            .imaging
            .volume_progress(slot)
            .map_or_else(|| "Reading image data".into(), |p| p.caption());
        work.push(
            Work::new(title, None, Some(UiAction::CancelImageRead(slot)))
                .cancelling("Stop reading"),
        );
    }
    work
}

pub(super) fn transient_rows(state: &AppState) -> Vec<El> {
    interactive(state)
        .iter()
        .enumerate()
        .map(|(i, w)| w.line(&format!("activity-cancel-{i}")))
        .collect()
}

fn current_work(state: &AppState) -> Vec<Work<'_>> {
    let mut work = interactive(state);
    let mut jobs: Vec<_> = state
        .model
        .jobs
        .iter()
        .filter(|j| j.status.active())
        .collect();
    jobs.sort_by_key(|j| {
        (
            state.ui.selected_job.as_deref() != Some(&j.id),
            j.status == JobStatus::Queued,
        )
    });
    let interactive_count = work.len();
    for job in jobs {
        // What a job not heard of since the project opened was doing is no longer news.
        let known = state
            .project
            .as_ref()
            .filter(|_| !job.unconfirmed)
            .and_then(|p| p.document.job(&job.id));
        let task = known.and_then(|j| j.telemetry.current());
        let step = if job.stage.is_empty() || job.unconfirmed {
            job.state_label
        } else {
            &job.stage
        };
        let mut line = Work::new(
            format!("{} · {step}", job.name),
            task,
            Some(UiAction::CancelJob(job.id.clone())),
        )
        .cancelling("Cancel job");
        if job.over_time_limit.is_some() {
            line.warning = Some("past its time limit");
        }
        line.runs_to_the_result = known
            .and_then(|j| j.script.as_ref())
            .zip(task)
            .is_none_or(|(script, task)| script.runs_to_the_result(task));
        work.push(line);
    }
    if state.ui.workspace == Workspace::Jobs {
        work.rotate_left(interactive_count);
    }
    work
}

pub(super) fn statusbar(state: &AppState) -> El {
    let work = current_work(state);
    let mut bar = row()
        .key("statusbar")
        .role("status")
        .h(28.)
        .w_full()
        .px(16.)
        .gap(8.)
        .items_center()
        .fill(paper())
        .child(status_dot(if state.model.backend.ready {
            forest()
        } else {
            muted()
        }));
    if let Some(front) = work.first() {
        bar = bar.child(front.line("status-cancel"));
        if work.len() > 1 {
            bar = bar.child(
                quiet_button(
                    "status-activity",
                    &format!("+{} more", work.len() - 1),
                    false,
                    |s, _| s.show_activity(),
                )
                .h(24.),
            );
        }
    }
    let start = matches!(
        state.executor_run(),
        crate::app::session::ExecutorRun::Canceled | crate::app::session::ExecutorRun::Failed(_)
    );
    if work.is_empty() {
        // Beside Start session, the line says why the session is not running; otherwise the
        // latest news, if any.
        let status = if start {
            state.connection_status()
        } else {
            state.model.status.clone()
        };
        bar = bar.child(
            label(status.clone(), 11., muted())
                .shrink()
                .min_w(0.)
                .truncate()
                .help(status),
        );
    }
    if start {
        bar = bar.child(
            action_button(
                "start-session",
                "Start session",
                false,
                true,
                UiAction::SessionStartup(true),
            )
            .h(24.),
        );
    }
    bar = bar.child(spacer());
    if let Some(project) = &state.model.project {
        let (text, tone) = if project.save_error.is_some() {
            ("Autosave failed", error())
        } else if project.saving {
            ("Saving project…", muted())
        } else if project.dirty {
            ("Changes pending", muted())
        } else {
            ("Project saved", muted())
        };
        bar = bar.child(
            label(text, 11., tone).help(project.save_error.as_deref().unwrap_or(&project.path)),
        );
    }
    bar
}
