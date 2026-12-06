//! Studio owns one connection. An engine becomes available to project reads only
//! after the worker confirms the marker in the manifest's results folder.
use super::conditions::Condition;
use super::*;
use studio_core::connection::{Owner, State};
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

/// What a connected project's interactive session is doing while it cannot answer yet. Files
/// and queued jobs go through the worker, so they stay available in each of these.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum SessionWait {
    /// A change of session resources is being submitted.
    Restarting,
    /// The session waits in the Slurm queue as this job.
    Queued(String),
    /// TomoJAX is starting.
    Starting,
    /// The session ended or was stopped; the next work that needs one starts it.
    Stopped,
    /// TomoJAX stopped before it was ready, for this reason; it starts again only when asked.
    Failed(String),
    /// No session runs yet; the first setting tried or step previewed starts one.
    Idle,
}

/// How the backend status begins once TomoJAX has stopped.
pub(crate) const STOPPED: &str = "TomoJAX stopped";
/// The backend status while no session runs and none is starting.
pub(crate) const NO_SESSION: &str = "No session";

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

    /// What the connection's session is doing while it cannot answer; `None` when it is ready,
    /// or while the connection or its results folder comes first.
    pub(crate) fn session_waiting(&self) -> Option<SessionWait> {
        let Session::Named { owner, .. } = &self.engine else {
            return None;
        };
        if !matches!(owner.state(), State::Connected(_)) || self.results_folder_needed().is_some() {
            return None;
        }
        if self.resources.changing_session {
            return Some(SessionWait::Restarting);
        }
        if self.model.backend.ready {
            return None;
        }
        if self.model.backend.status.starts_with(STOPPED) {
            return Some(match self.session_failed() {
                Some(why) => SessionWait::Failed(why.to_owned()),
                None => SessionWait::Stopped,
            });
        }
        if self.model.backend.status == NO_SESSION {
            return Some(SessionWait::Idle);
        }
        let said = match &self.executor_run {
            ExecutorRun::Starting(said) => said.as_deref(),
            _ => None,
        };
        Some(match said.and_then(srun_queued) {
            Some(job) => SessionWait::Queued(job.to_owned()),
            None => SessionWait::Starting,
        })
    }

    /// Why the session stopped before it became ready; the worker does not start it again.
    pub(crate) fn session_failed(&self) -> Option<&str> {
        match &self.executor_run {
            ExecutorRun::Failed(why) => Some(why.as_str()),
            _ => None,
        }
    }

    /// Something asked to compute (a run in the session, or a form whose settings TomoJAX
    /// checks): a connection with no session asks for one, once until it ends. Opening a
    /// project or a page asks for nothing.
    pub(crate) fn want_session(&mut self) {
        if self.session_asked
            || self.session_waiting() != Some(SessionWait::Idle)
            || !self.can_control_startup()
        {
            return;
        }
        self.session_asked = true;
        if let Err(error) = self.session_startup(true) {
            self.model.error = Some(error);
        }
    }

    /// What a form that TomoJAX checks is waiting for while it cannot answer, in words that
    /// say where and, when the person has to act, what to do.
    pub(crate) fn tomojax_wait(&self) -> String {
        let name = self.remote_project().unwrap_or("the connection");
        match self.session_waiting() {
            Some(SessionWait::Idle | SessionWait::Starting) => {
                format!("Starting TomoJAX on {name}…")
            }
            Some(SessionWait::Queued(job)) => {
                format!("Waiting for Slurm to start the session on {name} (job {job})…")
            }
            Some(SessionWait::Restarting) => format!("Restarting the session on {name}…"),
            Some(SessionWait::Stopped) => {
                format!("No TomoJAX session is running on {name}. Start one to go on.")
            }
            Some(SessionWait::Failed(_)) => format!(
                "The session on {name} did not start. Start it again once its reason, shown under {name} at the top, is fixed."
            ),
            None => "Waiting for TomoJAX to start…".into(),
        }
    }

    /// Whether the person has to start the session for a form to go on: it stopped, or
    /// failed to start, and Studio starts one again only when asked.
    pub(crate) fn session_needs_start(&self) -> bool {
        self.can_control_startup()
            && matches!(
                self.session_waiting(),
                Some(SessionWait::Stopped | SessionWait::Failed(_))
            )
    }

    pub(super) fn session_startup(&mut self, enabled: bool) -> Result<(), String> {
        let engine = self.engine.as_mut().ok_or("The session is disconnected")?;
        engine.request(json!({"type":"session_startup","enabled":enabled}), None)?;
        Ok(())
    }

    pub(crate) fn can_control_startup(&self) -> bool {
        self.engine
            .as_ref()
            .and_then(Engine::ready)
            .is_some_and(|r| r.capabilities.iter().any(|c| c == "session_startup"))
    }

    /// The connection's state in a sentence that names the computer.
    pub(crate) fn connection_status(&self) -> String {
        self.connection_words(Some(self.remote_project().unwrap_or("the connection")))
    }

    /// The connection's state in a sentence, naming the computer only when `name` is given:
    /// beside the computer's name, as on the Connections page, it goes without.
    pub(crate) fn connection_words(&self, name: Option<&str>) -> String {
        let on = name.map(|n| format!(" on {n}")).unwrap_or_default();
        let to = name.map(|n| format!(" to {n}")).unwrap_or_default();
        match self.session_waiting() {
            Some(SessionWait::Restarting) => return format!("Restarting the session{on}…"),
            Some(SessionWait::Queued(job)) => {
                return format!("Session waiting in the queue{on} (job\u{a0}{job})");
            }
            Some(SessionWait::Starting) => return format!("Starting TomoJAX{on}…"),
            Some(SessionWait::Stopped) => {
                return format!("The session{on} stopped; the next run starts another");
            }
            Some(SessionWait::Idle) => return format!("Connected{to}"),
            Some(SessionWait::Failed(why)) => {
                return format!("TomoJAX did not start{on}: {why}");
            }
            None => {}
        }
        match self.results_folder_needed() {
            Some(ResultsFolder::Choose) => return format!("Choose a results folder{on}"),
            Some(ResultsFolder::Checking) => {
                return format!("Checking the results folder{on}…");
            }
            Some(ResultsFolder::Unusable) => {
                return format!("Studio can't use the results folder{on}");
            }
            None => {}
        }
        let Some(owner) = self.engine.owner() else {
            return "This computer".into();
        };
        match owner.state() {
            State::Closed => "Not connected".into(),
            State::Connecting if !owner.diagnostic().is_empty() => owner.diagnostic().to_owned(),
            State::Connecting => format!("Connecting{to}…"),
            State::Connected(_) => format!("Connected{to}"),
            State::Waiting(at) => format!(
                "Reconnecting in {} s",
                at.saturating_duration_since(Instant::now())
                    .as_secs_f64()
                    .ceil() as u64
            ),
            State::LoginNeeded => match name {
                Some(name) => format!("{name} needs you to log in"),
                None => "Needs you to log in".into(),
            },
            State::LoggingIn => format!("Logging in{to}…"),
            State::Blocked => format!("Can't connect{to}"),
            State::WrongTomojax => match name {
                Some(name) => format!("{name} needs TomoJAX {}", studio_core::TOMOJAX_VERSION),
                None => format!("Needs TomoJAX {}", studio_core::TOMOJAX_VERSION),
            },
        }
    }
    /// What is wrong with the connection when it needs attention, or that it was lost while
    /// Studio reconnects. A lost connection's last words ("Connection cancelled") are how it
    /// ended, not why, so they are not shown as the problem.
    pub(crate) fn connection_problem(&self) -> Option<String> {
        let owner = self.engine.owner()?;
        match owner.state() {
            State::Waiting(_) => Some(format!(
                "Lost the connection to {}. Studio is reconnecting.",
                self.remote_project().unwrap_or("the computer")
            )),
            State::Blocked | State::WrongTomojax => {
                Some(owner.diagnostic().to_owned()).filter(|message| !message.is_empty())
            }
            _ => None,
        }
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
        } else if let Some(dest) = &project.document.requested_results {
            let (parent, name, exact) = match dest {
                project::ResultsDestination::In { parent } => {
                    (parent.clone(), project.document.name.clone(), false)
                }
                project::ResultsDestination::Exact(path) => {
                    let Some(parent) = path.parent() else { return };
                    (parent, path.name().to_owned(), true)
                }
            };
            self.claim_results(files, parent, name, project.document.id.clone(), exact);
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
            match files::saved_connections() {
                Ok(names) => self.files.names = names,
                Err(problem) => self.files.error = Some(problem),
            }
            self.files.dialog = files::ProjectDialog::Off;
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
        self.refresh_images();
        self.start_due_metadata();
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
            ExecutorState::Idle(_) => {
                self.model.backend.ready = false;
                self.model.backend.status = NO_SESSION.into();
                if matches!(self.executor_run, ExecutorRun::Starting(_)) {
                    self.executor_run = ExecutorRun::Quiet;
                }
                self.session_asked = false;
            }
            ExecutorState::Ready(ready) => {
                self.executor_run = ExecutorRun::Ran;
                self.model.backend = ready.into()
            }
            ExecutorState::Starting(detail) => {
                // A generation that is starting has not been ready, whatever came before it.
                self.model.backend.ready = false;
                let mut said = match std::mem::replace(&mut self.executor_run, ExecutorRun::Quiet) {
                    ExecutorRun::Starting(said) => said,
                    _ => None,
                };
                // What the program said outlasts srun's own report of how it ended.
                let program_said = said
                    .as_deref()
                    .is_some_and(|line| !line.starts_with("srun: "));
                match detail.as_str() {
                    Some(line) if !(program_said && line.starts_with("srun: ")) => {
                        said = Some(line.to_owned());
                    }
                    _ => {}
                }
                self.executor_run = ExecutorRun::Starting(said);
                self.model.backend.status = detail.as_str().map_or_else(
                    || "Starting TomoJAX".into(),
                    |message| format!("Starting TomoJAX · {}", launcher_news(message)),
                );
            }
            ExecutorState::Gone(detail) => {
                self.model.backend.ready = false;
                // An executor that never started says why on its last line (Python's
                // "No module named 'tomojax'"); the worker only knows its output ended.
                let run = std::mem::replace(&mut self.executor_run, ExecutorRun::Quiet);
                let said = match &run {
                    ExecutorRun::Starting(said) => said.clone(),
                    _ => None,
                };
                let reason = said.or_else(|| detail.as_str().map(str::to_owned));
                // Stopping a session, or its start, is the person's choice, not a failure.
                let canceled = matches!(
                    detail.as_str(),
                    Some("Session startup canceled" | "Session stopped")
                );
                self.executor_run = match run {
                    ExecutorRun::Ran => ExecutorRun::Quiet,
                    // A cancel keeps the cause of an earlier failure.
                    failed @ ExecutorRun::Failed(_) if canceled => failed,
                    _ if canceled => ExecutorRun::Quiet,
                    _ => ExecutorRun::Failed(
                        reason
                            .clone()
                            .unwrap_or_else(|| "it ended without saying why".into()),
                    ),
                };
                self.model.backend.status = if detail.as_str() == Some("Session startup canceled") {
                    format!("{STOPPED} · startup canceled")
                } else {
                    format!("{STOPPED}: {}", reason.as_deref().unwrap_or("it ended"))
                };
                self.session_asked = false;
                // The worker still reads stored planes, so the panes keep their pictures and
                // navigation goes on. Only what the executor made (previews, live frames) goes.
                self.live.disconnected();
            }
            // The connection stops on this; its banner offers to set up TomoJAX.
            ExecutorState::Refused(detail) => {
                self.model.backend.ready = false;
                self.model.backend.status = detail
                    .as_str()
                    .map_or_else(|| detail.to_string(), str::to_owned);
            }
        }
    }
}

/// How the current session's executor got on, from the worker's news of it.
#[derive(Debug)]
pub(super) enum ExecutorRun {
    /// Nothing to report: no session yet, or one that was ready or stopped as asked.
    Quiet,
    /// Starting, with its last line so far: why it stopped if it never becomes ready.
    Starting(Option<String>),
    /// It became ready.
    Ran,
    /// It stopped before it became ready, for this reason.
    Failed(String),
}

/// The job srun says is waiting in the queue: "srun: job 808 queued and waiting for resources".
fn srun_queued(message: &str) -> Option<&str> {
    message
        .strip_prefix("srun: job ")?
        .strip_suffix(" queued and waiting for resources")
}

/// srun's own progress lines, in Studio's words; anything else as the launcher said it.
pub(crate) fn launcher_news(message: &str) -> String {
    if let Some(id) = srun_queued(message) {
        return format!("waiting in the Slurm queue as job {id}");
    }
    if let Some(id) = message
        .strip_prefix("srun: job ")
        .and_then(|rest| rest.strip_suffix(" has been allocated resources"))
    {
        return format!("Slurm job {id} has its resources");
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
