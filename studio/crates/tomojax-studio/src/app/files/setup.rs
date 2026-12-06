//! First login, host inspection and publication of the shared connection profile.
use super::*;

impl AppState {
    /// Check the project connection's Python again and offer to install or choose TomoJAX.
    pub(super) fn set_up_tomojax(&mut self, tx: &mut Tx) -> Result<(), String> {
        let name = self
            .remote_project()
            .ok_or("This project runs on this computer")?
            .to_owned();
        self.file_action(Action::Connections(false), tx)?;
        self.edit_connection(Some(name))?;
        let (name, profile) = self.connection_draft()?;
        self.start_setup(name, profile, SetupStep::Discover, false)
    }

    pub(super) fn edit_connection(&mut self, name: Option<String>) -> Result<(), String> {
        let profile = name
            .as_deref()
            .map(Profile::load)
            .transpose()
            .map_err(|e| e.to_string())?;
        let value = serde_json::to_value(&profile).map_err(|e| e.to_string())?;
        let hops = profile.as_ref().map_or(&[][..], |p| p.hops());
        self.files.gateway = TextEdit::new(if hops.len() == 2 { &hops[0] } else { "" });
        self.files.advanced = false;
        self.files.removing = false;
        self.files.login_needed = None;
        self.files.review = None;
        self.files.error = None;
        self.files.editor = [
            name.as_deref().unwrap_or(""),
            hops.last().map_or("", String::as_str),
            value["python"].as_str().unwrap_or(""),
            value["session"].as_str().unwrap_or(""),
            value["jobs"].as_str().unwrap_or(""),
            value["sbatch"].as_str().unwrap_or(""),
            value["results"].as_str().unwrap_or(""),
        ]
        .map(TextEdit::new);
        self.files.original = profile;
        self.files.panel = Panel::Editor;
        Ok(())
    }
    pub(super) fn connection_draft(&self) -> Result<(String, Profile), String> {
        let [name, host, python, session, jobs, sbatch, results] =
            self.files.editor.each_ref().map(|edit| edit.text.trim());
        let gateway = self.files.gateway.text.trim();
        if host.is_empty() && (!gateway.is_empty() || !self.files.advanced) {
            return Err("Enter the host name or IP address of the computer.".into());
        }
        // Scheduler options only mean something to Slurm; the editor hides them otherwise.
        let sbatch = if jobs == "slurm" { sbatch } else { "" };
        let ssh = [gateway, host]
            .into_iter()
            .filter(|h| !h.is_empty())
            .collect::<Vec<_>>();
        let mut draft = json!({"ssh":ssh});
        for (key, value) in [
            ("python", python),
            ("session", session),
            ("jobs", jobs),
            ("sbatch", sbatch),
            ("results", results),
        ] {
            if !value.is_empty() {
                draft[key] = json!(value);
            }
        }
        let profile: Profile = serde_json::from_value(draft).map_err(|e| e.to_string())?;
        let name = if name.is_empty() {
            profile
                .suggested_name(&Profile::catalog().map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?
        } else {
            name.to_owned()
        };
        Ok((name, profile))
    }

    pub(super) fn start_setup(
        &mut self,
        name: String,
        profile: Profile,
        step: SetupStep,
        saved: bool,
    ) -> Result<(), String> {
        let worker = studio_core::engine::WorkerCommand::binary()?;
        let task = if saved {
            SetupTask::login(&worker, &name, &worker)
        } else {
            SetupTask::draft(&worker, &profile, &worker, step)
        }
        .map_err(|e| e.to_string())?;
        self.files.error = None;
        self.files.setup = Some(ConnectionAttempt {
            task,
            progress: String::new(),
            started: std::time::Instant::now(),
            shown_seconds: 0,
            target: SetupTarget {
                name,
                profile,
                using_saved: saved,
            },
        });
        Ok(())
    }

    fn after_login(&mut self, name: String, tx: &mut Tx) -> Result<(), String> {
        if self.files.dialog.is_open() {
            self.choose_connection(Some(name))
        } else {
            self.file_action(Action::Connections(false), tx)
        }
    }

    fn accept_setup(&mut self, tx: &mut Tx) -> Result<(), String> {
        let review = self
            .files
            .review
            .as_ref()
            .ok_or("Check this computer first.")?;
        let profile = review
            .report
            .configure(review.profile.clone())
            .map_err(|e| e.to_string())?;
        Profile::save(&review.name, self.files.original.as_ref(), &profile)
            .map_err(|e| e.to_string())?;
        let name = review.name.clone();
        self.files.review = None;
        // The new project dialog lists saved connections, this one among them now.
        self.files.names = super::saved_connections()?;
        // The project's own connection starts again with what was just saved: its worker
        // reads the Python and launcher only as it starts, as when the connection form saves.
        if self.remote_project() == Some(name.as_str()) {
            self.select_project_source();
        }
        self.after_login(name, tx)
    }

    fn setup_reply(
        &mut self,
        attempt: ConnectionAttempt,
        reply: SetupReply,
        tx: &mut Tx,
    ) -> Result<(), String> {
        let SetupTarget {
            name,
            mut profile,
            using_saved,
        } = attempt.target;
        match reply {
            SetupReply::LoggedIn if using_saved => self.after_login(name, tx),
            SetupReply::LoggedIn => self.start_setup(name, profile, SetupStep::Discover, false),
            SetupReply::Installed(path) => {
                profile.set_python(path);
                self.start_setup(name, profile, SetupStep::Discover, false)
            }
            SetupReply::Discovered(report) => {
                let ready = report.matching_python().is_some();
                self.files.editor[2] = TextEdit::new(profile.python().unwrap_or(""));
                self.files.install_into = TextEdit::new(profile.envs.as_deref().unwrap_or(""));
                self.files.review = Some(HostReview {
                    report,
                    name,
                    profile,
                });
                if ready {
                    self.accept_setup(tx)?;
                }
                Ok(())
            }
        }
    }

    pub(crate) fn poll_connection_form(&mut self, tx: &mut Tx) -> bool {
        let Some(attempt) = &mut self.files.setup else {
            return false;
        };
        let result = match attempt.task.poll() {
            Ok(None) => {
                tx.wake_after(Duration::from_millis(120));
                if attempt.task.step == SetupStep::Login {
                    return false;
                }
                let mut changed = false;
                if let Ok(lines) = attempt.task.progress() {
                    let latest = lines.lines().last().unwrap_or("").to_owned();
                    changed = latest != attempt.progress;
                    attempt.progress = latest;
                }
                let seconds = attempt.started.elapsed().as_secs();
                changed |= seconds != attempt.shown_seconds;
                attempt.shown_seconds = seconds;
                return changed;
            }
            Ok(Some(reply)) => Ok(reply),
            Err(error) => Err(error),
        };
        let Some(attempt) = self.files.setup.take() else {
            return false;
        };
        let next = match result {
            Ok(reply) => self.setup_reply(attempt, reply, tx),
            Err(error) if error.status.needs_login() => {
                self.files.login_needed = Some(attempt.target);
                Ok(())
            }
            Err(error) => Err(error.to_string()),
        };
        if let Err(error) = next {
            if self.files.original.is_some()
                && self.files.review.is_none()
                && self.files.dialog.is_open()
            {
                self.files.panel = Panel::Connections;
            }
            self.files.error = Some(error);
        }
        if self.files.setup.is_some() {
            tx.wake_after(Duration::from_millis(30));
        }
        true
    }

    pub(super) fn setup_action(&mut self, action: SetupAction, tx: &mut Tx) -> Result<(), String> {
        match action {
            SetupAction::Login => {
                if let Some(login) = self.files.login_needed.take() {
                    self.start_setup(
                        login.name,
                        login.profile,
                        SetupStep::Login,
                        login.using_saved,
                    )?;
                }
            }
            SetupAction::Connect => {
                let (name, profile) = self.connection_draft()?;
                self.start_setup(name, profile, SetupStep::Login, false)?;
            }
            SetupAction::AcceptSetup => self.accept_setup(tx)?,
            SetupAction::AdjustSetup => {
                self.files.review = None;
                self.files.advanced = true;
            }
            SetupAction::Install | SetupAction::CheckPython => {
                let review = self
                    .files
                    .review
                    .as_ref()
                    .ok_or("Check this computer first.")?;
                let mut profile = review.profile.clone();
                let into = self.files.install_into.text.trim();
                profile.envs = (!into.is_empty()).then(|| into.to_owned());
                let step = if matches!(action, SetupAction::Install) {
                    SetupStep::Install {
                        gpu: !review.report.site.devices.is_empty()
                            || review
                                .report
                                .site
                                .partitions
                                .iter()
                                .flatten()
                                .any(|p| p.gpu),
                    }
                } else {
                    profile.set_python(self.files.editor[2].text.trim().to_owned());
                    SetupStep::Discover
                };
                self.start_setup(review.name.clone(), profile, step, false)?;
            }
        }
        Ok(())
    }
}
