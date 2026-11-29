//! Studio owns one connection. An engine becomes available to project reads only
//! after the worker confirms the marker in the manifest's results folder.
use super::conditions::Condition;
use super::*;
use studio_core::connection::{Owner, Profile, State};
use studio_core::engine::WorkerCommand;

#[derive(Default)]
pub(super) enum Session {
    #[default]
    Closed,
    Local(Box<Engine>),
    Named {
        owner: Box<Owner>,
        verified: bool,
    },
}

/// What a connected project still needs before Studio can use its data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ResultsFolder {
    /// No results folder is chosen yet.
    Choose,
    /// The worker is checking the chosen folder.
    Checking,
    /// The check failed; another folder must be chosen.
    Unusable,
}

impl Session {
    pub fn local(engine: Engine) -> Self {
        Self::Local(Box::new(engine))
    }
    pub fn named(name: &str, wake: rune::Waker) -> Result<Self, String> {
        Ok(Self::Named {
            owner: Box::new(Owner::new(
                WorkerCommand::binary()?,
                name.into(),
                &[
                    "fetch",
                    "project_results",
                    "list",
                    "copy",
                    "stored",
                    "submit",
                    "jobs",
                    "job",
                    "job_control",
                ],
                wake,
            )),
            verified: false,
        })
    }
    pub fn as_ref(&self) -> Option<&Engine> {
        match self {
            Self::Local(engine) => Some(engine),
            Self::Named {
                owner,
                verified: true,
            } => owner.engine(),
            _ => None,
        }
    }
    pub fn as_mut(&mut self) -> Option<&mut Engine> {
        match self {
            Self::Local(engine) => Some(engine),
            Self::Named {
                owner,
                verified: true,
            } => owner.engine_mut(),
            _ => None,
        }
    }
    pub fn is_none(&self) -> bool {
        matches!(self, Self::Closed)
    }
    pub fn poll(&mut self) -> Vec<EngineEvent> {
        match self {
            Self::Local(engine) => engine.poll(),
            Self::Named { owner, .. } => owner.poll(),
            Self::Closed => Vec::new(),
        }
    }
    pub fn owner(&self) -> Option<&Owner> {
        match self {
            Self::Named { owner, .. } => Some(owner),
            _ => None,
        }
    }
    pub fn owner_mut(&mut self) -> Option<&mut Owner> {
        match self {
            Self::Named { owner, .. } => Some(owner),
            _ => None,
        }
    }
}

impl AppState {
    /// What the project's results folder still needs while the connection is up and the project
    /// cannot yet use its data; `None` when it can, or while the connection itself is not up.
    pub(crate) fn results_folder_needed(&self) -> Option<ResultsFolder> {
        let Session::Named { owner, verified } = &self.engine else {
            return None;
        };
        if *verified || !matches!(owner.state(), State::Connected(_)) {
            return None;
        }
        let project = self.project.as_ref()?;
        Some(if project.document.results.is_none() {
            ResultsFolder::Choose
        } else if self.results_problem.is_some() {
            ResultsFolder::Unusable
        } else {
            ResultsFolder::Checking
        })
    }

    pub(crate) fn connection_status(&self) -> String {
        let name = self.remote_project().unwrap_or("the connection");
        match self.results_folder_needed() {
            Some(ResultsFolder::Choose) => return format!("Choose a results folder on {name}"),
            Some(ResultsFolder::Checking) => {
                return format!("Checking the results folder on {name}…");
            }
            Some(ResultsFolder::Unusable) => {
                return format!("Studio can't use the results folder on {name}. Choose another.");
            }
            None => {}
        }
        self.engine.owner().map_or_else(
            || "This computer".into(),
            |owner| owner.status_text(Instant::now()),
        )
    }
    /// The remote diagnostic for an attempt that needs attention or is waiting to retry.
    pub(crate) fn connection_problem(&self) -> Option<&str> {
        self.engine
            .owner()
            .filter(|owner| matches!(owner.state(), State::Blocked | State::Waiting(_)))
            .map(Owner::diagnostic)
            .filter(|message| !message.is_empty())
    }
    pub(crate) fn connection_state(&self) -> Option<State> {
        self.engine.owner().map(Owner::state)
    }
    pub(crate) fn data_offline(&self) -> bool {
        self.remote_project().is_some() && self.engine.as_ref().is_none()
    }
    pub(super) fn interrupt_file_jobs(&mut self, reason: &str) {
        let ids: Vec<_> = self
            .local_tasks
            .values()
            .filter_map(|task| task.job.clone())
            .collect();
        for id in ids {
            if self.project.as_ref().is_some_and(|p| {
                p.document
                    .jobs
                    .iter()
                    .any(|j| j.id == id && j.status.active())
            }) {
                self.fail_job(&id, reason, false);
            }
        }
    }

    pub(super) fn session_ready(&mut self) {
        let Some(owner) = self.engine.owner() else {
            return;
        };
        if !matches!(owner.state(), State::Connected(_)) {
            return;
        }
        let Some(files) = owner.engine().map(Engine::files) else {
            return;
        };
        let Some(project) = &self.project else { return };
        if let Some(path) = project.document.results.clone() {
            let id = project.document.id.clone();
            self.results_problem = None;
            self.spawn_local(None, move |_| LocalEvent::Identity(files.request(json!({"type":"project_results","action":"verify","path":path,"project":id})).map(|_| ())));
        } else if let Err(error) = self.choose_results() {
            self.model.error = Some(error);
        }
    }

    pub(super) fn verified(&mut self, result: Result<(), String>) {
        let Session::Named { verified, owner } = &mut self.engine else {
            return;
        };
        if let Err(error) = result {
            self.imaging.invalidate();
            self.refresh_plane_model();
            self.files.names = Profile::catalog()
                .map(|catalog| catalog.into_keys().collect())
                .unwrap_or_default();
            self.files.creating = false;
            self.files.panel = files::Panel::Connections;
            self.results_problem = Some(error.clone());
            self.report(Condition::ResultsFolder, error);
            return;
        }
        *verified = true;
        self.results_problem = None;
        let Some(engine) = owner.engine() else { return };
        self.imaging.invalidate();
        self.imaging.bind(engine);
        self.live.bind(engine.files());
        self.image_key.clear();
        self.refresh_images();
        let unread: Vec<_> = self
            .project
            .iter()
            .flat_map(|p| &p.document.assets)
            .filter(|a| a.arrays.is_empty())
            .map(|a| a.id.clone())
            .collect();
        for id in unread {
            self.start_metadata(&id, false);
        }
        // What the user asked for while the folder was being chosen or checked goes on now.
        if let Some(purpose) = self.files.after_results.take()
            && let Err(error) = self.browse(purpose)
        {
            self.model.error = Some(error);
        }
    }
}

impl AppState {
    /// The worker's news of its TomoJAX executor.
    pub(super) fn executor_state(&mut self, state: crate::protocol::ExecutorState) {
        use crate::protocol::ExecutorState;
        match state {
            ExecutorState::Ready(ready) => {
                self.executor_said = None;
                self.model.backend = ready.into()
            }
            ExecutorState::Starting(detail) => {
                self.model.backend.ready = false;
                self.executor_said = detail
                    .as_str()
                    .map(str::to_owned)
                    .or(self.executor_said.take());
                self.model.backend.status = detail.as_str().map_or_else(
                    || "Starting TomoJAX".into(),
                    |message| format!("Starting TomoJAX · {}", launcher_news(message)),
                );
            }
            ExecutorState::Gone(detail) => {
                self.model.backend.ready = false;
                // An executor that never started says why on its last line (Python's
                // "No module named 'tomojax'"); the worker only knows its output ended.
                let reason = self
                    .executor_said
                    .take()
                    .or_else(|| detail.as_str().map(str::to_owned));
                self.model.backend.status = format!(
                    "TomoJAX stopped: {}",
                    reason.as_deref().unwrap_or("restarting")
                );
                // The worker still reads stored planes, so the panes keep their pictures and
                // navigation goes on. Only what the executor made (previews, live frames) goes.
                self.live.disconnected();
                self.disconnect_interactive();
            }
        }
    }
}

/// srun's own progress lines, in Studio's words; anything else as the launcher said it.
pub(crate) fn launcher_news(message: &str) -> String {
    let job = |rest: &str| {
        rest.split_whitespace()
            .next()
            .unwrap_or_default()
            .to_owned()
    };
    if let Some(rest) = message.strip_prefix("srun: job ") {
        let id = job(rest);
        if rest.ends_with("queued and waiting for resources") {
            return format!("waiting in the Slurm queue as job {id}");
        }
        if rest.ends_with("has been allocated resources") {
            return format!("Slurm job {id} has its resources");
        }
    }
    message.to_owned()
}

#[cfg(test)]
#[test]
fn srun_progress_reads_as_a_queue_position() {
    assert_eq!(
        launcher_news("srun: job 808 queued and waiting for resources"),
        "waiting in the Slurm queue as job 808"
    );
    assert_eq!(
        launcher_news("srun: job 808 has been allocated resources"),
        "Slurm job 808 has its resources"
    );
    assert_eq!(launcher_news("Loading modules"), "Loading modules");
}
