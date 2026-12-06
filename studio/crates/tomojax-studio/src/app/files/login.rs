//! Challenges for a new connection and a reopened project use the same field.
use super::*;
use studio_core::connection::{Challenge, Prompted};

pub(crate) fn focus_question(prompt: &studio_core::connection::SshPrompt, tx: &mut Tx) {
    match prompt.challenge {
        Challenge::Answer(_) => tx.focus_when_shown("ssh-answer", true),
        Challenge::Trust(_) | Challenge::Confirm(_) => tx.focus_when_shown("close-files", true),
        Challenge::Notice(_) => {}
    }
}

impl AppState {
    fn active_login(&mut self) -> Option<&mut SetupTask> {
        if let Some(attempt) = &mut self.files.setup {
            return (attempt.task.step == SetupStep::Login).then_some(&mut attempt.task);
        }
        self.engine.owner_mut()?.active_login()
    }

    pub(crate) fn poll_ssh_prompt(&mut self, tx: &mut Tx) -> bool {
        let Some(login) = self.active_login() else {
            if self.files.prompt.take().is_some() {
                self.files.answer = TextEdit::new("").secure();
                return true;
            }
            return false;
        };
        tx.wake_after(Duration::from_millis(50));
        match login.next_prompt() {
            Ok(Some(Prompted::Question(prompt))) => {
                self.files.answer = TextEdit::new("").secure();
                focus_question(&prompt, tx);
                self.files.prompt = Some(prompt);
                true
            }
            // The answer being typed stays; only the note above it changes.
            Ok(Some(Prompted::Reason(reason))) => match &mut self.files.prompt {
                Some(prompt) => {
                    prompt.retry = Some(reason);
                    true
                }
                None => false,
            },
            Ok(None) => false,
            Err(error) => {
                self.close_file_panel(tx);
                self.model.error = Some(error.to_string());
                true
            }
        }
    }

    pub(super) fn answer_ssh(&mut self, tx: &mut Tx) -> Result<(), String> {
        let Some(prompt) = self.files.prompt.take() else {
            return Ok(());
        };
        // Secure TextEdit wipes its model and editing buffers on drop, including on error.
        let field = std::mem::replace(&mut self.files.answer, TextEdit::new("").secure());
        let answer = match prompt.challenge {
            Challenge::Trust(_) | Challenge::Confirm(_) => "yes",
            Challenge::Answer(_) => field.text.as_str(),
            Challenge::Notice(_) => return Ok(()),
        };
        if let Some(login) = self.active_login()
            && let Err(error) = login.answer(answer)
        {
            self.close_file_panel(tx);
            return Err(error.to_string());
        }
        Ok(())
    }

    pub(crate) fn close_file_panel(&mut self, tx: &mut Tx) {
        let cancel_form = matches!(self.files.panel, Panel::Editor)
            && (self.files.setup.is_some() || self.files.login_needed.is_some());
        let cancel_saved =
            self.connection_state() == Some(studio_core::connection::State::LoggingIn);
        if let Some(owner) = self.engine.owner_mut() {
            owner.cancel_login();
        }
        // Closing the results question unanswered drops what was to follow it.
        if matches!(self.files.panel, Panel::Browser(Purpose::Results)) {
            self.files.after_results = None;
        }
        let settings = self.files.editing_project;
        let creating = self.files.creating;
        let editing_project = creating && matches!(self.files.panel, Panel::Editor);
        let selected = self.files.new_connection.clone();
        self.files.close_browser();
        self.files.editing_project = settings && (cancel_form || editing_project);
        if cancel_form {
            self.files.creating = creating;
            self.files.panel = Panel::Editor;
            tx.focus_when_shown("host", true);
        } else if editing_project {
            self.files.creating = true;
            self.files.new_connection = selected;
            self.files.panel = Panel::Connections;
        } else if cancel_saved {
            self.files.panel = Panel::Connections;
            tx.focus_when_shown("login", true);
        }
    }
}
