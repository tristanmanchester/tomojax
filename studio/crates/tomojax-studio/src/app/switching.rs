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

    pub(super) fn can_switch_project(&self) -> Result<(), String> {
        // Kept previews copy their arrays on a local task while their job runs.
        let running_job = self.project.as_ref().is_some_and(|project| {
            project.document.jobs.iter().any(|job| {
                job.status == project::JobStatus::Running
                    && (project.document.connection.is_none() || self.local_job(&job.id))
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
