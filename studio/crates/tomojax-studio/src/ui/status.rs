//! Foreground work shares one line. Activity lists the other requests.
use super::{progress::task_count, *};
use crate::previews::{PreviewKind, PreviewPhase};
use crate::progress::TaskProgress;

pub(super) struct Work<'a> {
    title: String,
    task: Option<std::borrow::Cow<'a, TaskProgress>>,
    action: Option<UiAction>,
    /// A short warning after the time left, such as a job running past its time limit.
    warning: Option<&'static str>,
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
        }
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
            if let Some(eta) = task.eta {
                line_view =
                    line_view.child(label(format!("{} left", time_left(eta)), 11., muted()));
            }
        }
        if let Some(warning) = self.warning {
            line_view = line_view.child(label(warning, 11., super::tokens::warning()));
        }
        if let Some(action) = self.action.clone() {
            line_view = line_view.child(
                quiet_button(key, "Cancel", false, move |s, tx| {
                    s.dispatch(action.clone(), tx)
                })
                .h(24.),
            );
        }
        line_view
    }
}

fn preview_title(kind: PreviewKind, phase: PreviewPhase) -> &'static str {
    if phase == PreviewPhase::Opening {
        return "Opening the scan";
    }
    match kind {
        PreviewKind::Slice => "Reconstructing a slice",
        PreviewKind::Centers => "Previewing the centre",
        PreviewKind::Corrections => "Previewing corrections",
        PreviewKind::Align => "Previewing alignment",
        PreviewKind::Region => "Finding the specimen",
    }
}

fn interactive(state: &AppState) -> Vec<Work<'_>> {
    let mut work = Vec::new();
    if state.model.backend.status.starts_with("Starting TomoJAX") {
        let title = if state.remote_project().is_some() {
            state.connection_status()
        } else {
            "Starting TomoJAX".into()
        };
        work.push(Work::new(
            title,
            None,
            state
                .can_control_startup()
                .then_some(UiAction::SessionStartup(false)),
        ));
    }
    let mut previews: Vec<_> = state.previews.activity().collect();
    previews.sort_by_key(|(kind, _, _)| {
        use studio_core::recipe::Step;
        !matches!((state.current_step(), kind),
            (Some(Step::Correct), PreviewKind::Corrections) |
            (Some(Step::Align), PreviewKind::Align | PreviewKind::Centers) |
            (Some(Step::Reconstruct), PreviewKind::Slice | PreviewKind::Region) if state.ui.workspace != Workspace::Jobs)
    });
    for (kind, phase, task) in previews {
        let title = preview_title(kind, phase);
        let title = task
            .filter(|t| !t.label.is_empty() && !t.label.contains('_'))
            .map_or_else(|| title.into(), |t| format!("{title} · {}", t.title()));
        work.push(Work::new(title, task, Some(UiAction::StopPreview(kind))));
    }
    for (id, title, task) in state.file_activity() {
        work.push(Work {
            title: title.into(),
            task: task.map(std::borrow::Cow::Owned),
            action: Some(UiAction::CancelFileTask(id.into())),
            warning: None,
        });
    }
    let mut reads: Vec<_> = state.imaging.pending_reads().collect();
    reads.sort_unstable_by_key(|id| (*id != state.ui.main_view.mark(), *id));
    for slot in reads {
        let title = state
            .imaging
            .volume_progress(slot)
            .map_or_else(|| "Reading image data".into(), |p| p.caption());
        work.push(Work::new(
            title,
            None,
            Some(UiAction::CancelImageRead(slot)),
        ));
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
        let task = state
            .project
            .as_ref()
            .and_then(|p| p.document.jobs.iter().find(|j| j.id == job.id))
            .and_then(|j| j.telemetry.current());
        let step = if job.stage.is_empty() {
            job.state_label
        } else {
            &job.stage
        };
        let mut line = Work::new(
            format!("{} · {step}", job.name),
            task,
            Some(UiAction::CancelJob(job.id.clone())),
        );
        if job.over_time_limit.is_some() {
            line.warning = Some("past its time limit");
        }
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
    } else {
        let status = if state.model.status.is_empty() {
            "Create or open a project"
        } else {
            &state.model.status
        };
        bar = bar.child(label(status, 11., muted()).shrink().min_w(0.).truncate());
    }
    if state.model.backend.status.ends_with("startup canceled") || state.session_failed.is_some() {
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
