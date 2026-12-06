//! Whether Studio may leave the open project, and the demo project it opens itself.
use super::*;

impl AppState {
    /// Create and open a new project under the demo folder, named "Demo project", "Demo
    /// project 2" and so on, so earlier demos are kept.
    pub(super) fn open_demo_project(&mut self) -> Result<(), String> {
        let folder = crate::preferences::Preferences::data_dir().join("Demo projects");
        let path = (1..=u32::MAX)
            .map(|n| match n {
                1 => folder.join("Demo project"),
                n => folder.join(format!("Demo project {n}")),
            })
            .find(|path| !path.exists())
            .ok_or("Could not find an unused demo project name")?;
        // A scan passed at launch belongs in the user's own project, not the demo.
        let pending = self.startup_input.take();
        let opened = self.open_project(&path, true);
        self.startup_input = pending;
        opened
    }

    pub(super) fn flush_workspace(&mut self) -> Result<(), String> {
        let workspace = self.capture_workspace();
        if let Some(current) = &mut self.project {
            current.document.workspace = workspace;
            current
                .changed()
                .and_then(|()| current.flush())
                .map_err(|error| {
                    format!(
                        "{} could not be saved, so it stays open: {error}",
                        current.document.name
                    )
                })?;
        }
        Ok(())
    }

    pub(super) fn close_project(&mut self) -> Result<(), String> {
        self.can_switch_project()?;
        self.flush_workspace()?;
        self.switch_to(None);
        self.model = Default::default();
        self.executor_run = session::ExecutorRun::Absent;
        self.engine = session::Session::Closed;
        self.jobs = Default::default();
        self.resources = Default::default();
        self.pending.clear();
        self.imaging.invalidate();
        self.imaging.detach();
        self.demo = Demo::Off;
        // The start screen's demo needs TomoJAX here, whichever computer the project used.
        if super::runs_local_tomojax() {
            self.start_engine();
        }
        Ok(())
    }

    /// Make `project` the open one and drop the state that belonged to the last: its
    /// panels, views, undo history and connection's late replies.
    pub(super) fn switch_to(&mut self, project: Option<Project>) {
        self.project = project;
        self.switch_agent_panel();
        self.connection_epoch += 1;
        self.series = Default::default();
        self.view_history.clear();
        self.view_future.clear();
        self.files = Default::default();
        self.ui = Default::default();
        self.opened.reset();
        self.live.clear();
        self.validation.reset();
        self.imports.clear();
        self.last_context = Value::Null;
    }

    pub(super) fn can_switch_project(&self) -> Result<(), String> {
        // Kept previews copy their arrays on a local task while their job runs.
        let running_job = self.project.as_ref().is_some_and(|project| {
            project.document.jobs.iter().any(|job| {
                matches!(
                    job.status,
                    project::JobStatus::Running | project::JobStatus::Paused
                ) && (project.document.connection.is_none() || self.local_job(&job.id))
            })
        });
        if !self.jobs.waiting.is_empty()
            || running_job
            || self.copying > 0
            || self.metadata_pending > 0
            || (self.remote_project().is_none() && !self.pending.is_empty())
        {
            return Err("Finish or cancel active work before switching projects".into());
        }
        Ok(())
    }
}
