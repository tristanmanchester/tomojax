//! Ask an agent: open the person's own Claude Code or Codex in a terminal with Studio's tools
//! for that session and a first prompt about what they were doing, or copy the prompt.
use super::*;
use std::sync::mpsc;
use studio_core::agents::{self, Agent, Readiness, Situation};

/// What a person does with Ask an agent.
#[derive(Clone)]
pub(crate) enum Ask {
    /// Offer an agent about what the window shows now.
    Open,
    /// Offer an agent about the failed job with this id.
    AboutJob(String),
    Agent(Agent),
    Copy,
    Close,
}

#[derive(Default)]
pub(crate) struct Asking {
    /// Studio's window server, for the agents it opens; none when it could not listen.
    pub access: Option<crate::agent::Access>,
    /// The open dialog's situation.
    pub open: Option<Situation>,
    /// Each agent's readiness, as the checks the dialog started come back.
    pub readiness: HashMap<Agent, Readiness>,
    checks: Option<mpsc::Receiver<(Agent, Readiness)>>,
    /// What the last action did, or why it could not.
    pub said: Option<Result<String, String>>,
}

impl AppState {
    /// What the person is doing now and what Studio last said went wrong, for the agent.
    pub(crate) fn situation(&self) -> Situation {
        use super::files::Panel;
        let editing = self.files.editor[0].text.trim();
        let (doing, problem) = match &self.files.panel {
            Panel::Editor if editing.is_empty() => (
                "setting up a connection to a computer".to_owned(),
                self.files.error.clone(),
            ),
            Panel::Editor => (
                format!("setting up the connection {editing}"),
                self.files.error.clone(),
            ),
            Panel::Connections => ("choosing a connection".into(), self.files.error.clone()),
            Panel::Browser(_) => ("choosing files".into(), self.files.error.clone()),
            Panel::Closed if self.model.project.is_none() => {
                ("on Studio's start page".into(), self.model.error.clone())
            }
            Panel::Closed => (
                format!("in the {} workspace", self.ui.workspace.title()),
                self.connection_problem()
                    .map(str::to_owned)
                    .or_else(|| self.model.error.clone()),
            ),
        };
        Situation {
            project: self.model.project.as_ref().map(|p| p.name.clone()),
            connection: self.remote_project().map(str::to_owned),
            doing,
            problem,
        }
    }

    pub(crate) fn ask(&mut self, ask: Ask, tx: &mut rune::Tx) {
        match ask {
            Ask::Open => self.ask_agent(self.situation()),
            Ask::AboutJob(id) => {
                let Some(job) = self.model.jobs.iter().find(|j| j.id == id) else {
                    return;
                };
                let mut situation = self.situation();
                situation.doing = format!("running the job {} ({})", job.name, job.operation);
                situation.problem = job.error.clone();
                self.ask_agent(situation);
            }
            Ask::Agent(agent) => self.open_agent(agent),
            Ask::Copy => self.copy_agent_prompt(tx),
            Ask::Close => self.asking.open = None,
        }
    }

    fn ask_agent(&mut self, situation: Situation) {
        self.asking.open = Some(situation);
        self.asking.said = None;
        self.asking.readiness.clear();
        let (send, receive) = mpsc::channel();
        self.asking.checks = Some(receive);
        let wake = self.wake.clone();
        std::thread::spawn(move || {
            for agent in [Agent::Claude, Agent::Codex] {
                if send.send((agent, agents::readiness(agent))).is_err() {
                    return;
                }
                wake();
            }
        });
    }

    /// Take in the readiness checks that have come back; true when the dialog changes.
    pub(crate) fn poll_asking(&mut self) -> bool {
        let Some(checks) = &self.asking.checks else {
            return false;
        };
        let found: Vec<_> = checks.try_iter().collect();
        if self.asking.readiness.len() + found.len() == 2 {
            self.asking.checks = None;
        }
        let changed = !found.is_empty();
        self.asking.readiness.extend(found);
        changed
    }

    fn open_agent(&mut self, agent: Agent) {
        let opened = self.tools().and_then(|(situation, tools)| {
            let workdir = self
                .project
                .as_ref()
                .map_or_else(std::env::temp_dir, |p| p.root.clone());
            let dir = std::env::temp_dir()
                .join("tomojax-agents")
                .join(project::new_id(agent.name()));
            let script = agents::script(agent, &situation, &tools, &dir, &workdir)
                .map_err(|e| format!("Studio could not write the agent's files: {e}"))?;
            agents::open_terminal(&script)
        });
        // Once it opens, the dialog closes so the agent sees what the person was looking at.
        match opened {
            Ok(()) => self.asking.open = None,
            Err(why) => self.asking.said = Some(Err(why)),
        }
    }

    fn copy_agent_prompt(&mut self, tx: &mut rune::Tx) {
        self.asking.said = Some(self.tools().map(|(situation, tools)| {
            tx.copy(agents::copied_prompt(&situation, &tools));
            "The prompt is on the clipboard. Paste it into your agent.".to_owned()
        }));
    }

    /// The open dialog's situation and the tools an agent gets, with a token for it alone.
    fn tools(&self) -> Result<(Situation, agents::Tools), String> {
        let situation = self.asking.open.clone().ok_or("Nothing to ask about")?;
        let studio = match &self.asking.access {
            Some(access) => Some((
                access.url.clone(),
                access
                    .issue(crate::agent::Holder::Outside)
                    .map_err(|e| e.to_string())?,
            )),
            None => None,
        };
        let worker = studio_core::engine::WorkerCommand::binary()?;
        Ok((situation, agents::Tools { studio, worker }))
    }
}
