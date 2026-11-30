//! A message about a condition lasts as long as the condition. Messages about something that
//! happened (a job failed, a file could not be read) stay until dismissed; one raised with
//! [`AppState::report`] goes away by itself once what it describes is no longer true.
use super::*;

/// A state of things a message can be about.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Condition {
    /// No project is open.
    NoProject,
    /// The worker on this computer is not running.
    WorkerStopped,
    /// The connection project's results folder cannot be used yet.
    ResultsFolder,
    /// The most recent poll of this job failed.
    JobRead(String),
    /// Choosing a destination for this asset and format failed.
    ExportDestination(String, String),
}

impl AppState {
    /// Which banners sit above the workspace: the message, and the connection's failure.
    pub(crate) fn banners(&self) -> (bool, bool) {
        let failure =
            matches!(self.files.panel, files::Panel::Closed) && self.connection_problem().is_some();
        (self.model.error.is_some(), failure)
    }

    /// When a banner came or went since `before`, the page below moves at once: animated, the
    /// whole workspace would slide and fade into its new place, as if wiped.
    pub(crate) fn move_for_banners(&self, before: (bool, bool), tx: &mut rune::Tx) {
        if self.banners() != before {
            tx.instant();
        }
    }

    /// Shows `message` about `condition` until the condition no longer holds.
    pub(super) fn report(&mut self, condition: Condition, message: String) {
        self.model.error = Some(message.clone());
        self.condition_message = Some((condition, message));
    }

    pub(super) fn resolve(&mut self, condition: &Condition) {
        if self
            .condition_message
            .as_ref()
            .is_some_and(|(owner, _)| owner == condition)
            && let Some((_, message)) = self.condition_message.take()
            && self.model.error.as_ref() == Some(&message)
        {
            self.model.error = None;
        }
    }

    fn holds(&self, condition: &Condition) -> bool {
        match condition {
            Condition::NoProject => self.project.is_none(),
            Condition::WorkerStopped => match &self.engine {
                session::Session::Local(engine) => {
                    engine.lifecycle() != &studio_core::engine::Lifecycle::Ready
                }
                _ => false,
            },
            Condition::ResultsFolder => self.data_offline(),
            Condition::ExportDestination(asset, format) => {
                self.model.active_asset.as_ref() == Some(asset)
                    && self.active_export_format() == format
            }
            Condition::JobRead(id) => {
                self.project
                    .as_ref()
                    .is_some_and(|p| p.document.jobs.iter().any(|job| &job.id == id))
                    && !self.job_seen(id)
            }
        }
    }

    /// Takes away a condition's message once the condition is gone; true when it did.
    pub(super) fn expire_condition_message(&mut self) -> bool {
        let Some((condition, message)) = &self.condition_message else {
            return false;
        };
        // Another message has replaced it, or it was dismissed: it is no longer this one's.
        if self.model.error.as_ref() != Some(message) {
            self.condition_message = None;
            return false;
        }
        if self.holds(condition) {
            return false;
        }
        self.model.error = None;
        self.condition_message = None;
        true
    }
}
