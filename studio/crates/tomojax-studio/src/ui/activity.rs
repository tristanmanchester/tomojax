//! Which jobs the Activity popover lists, and when it closes by itself.

/// The Activity popover over the jobs panel. Each open state lists the jobs it has shown
/// or opened for; a failed one stays listed with its error until Activity closes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Activity {
    #[default]
    Closed,
    /// Opened by the user; it stays open until they close it.
    Shown { jobs: Vec<String> },
    /// Opened for queued work; it closes once that work has finished without a failure.
    Following { jobs: Vec<String> },
}

impl Activity {
    pub fn is_open(&self) -> bool {
        match self {
            Self::Closed => false,
            Self::Shown { .. } | Self::Following { .. } => true,
        }
    }

    /// Whether open Activity has shown, or opened for, the job `id`.
    pub fn tracks(&self, id: &str) -> bool {
        match self {
            Self::Closed => false,
            Self::Shown { jobs } | Self::Following { jobs } => jobs.iter().any(|job| job == id),
        }
    }

    /// Opens Activity as the user's choice, over the `active` jobs.
    pub fn show(&mut self, active: Vec<String>) {
        *self = Self::Shown { jobs: active };
    }

    /// Lists newly `queued` jobs, opening Activity for them when it is closed.
    pub fn follow(&mut self, queued: Vec<String>) {
        match self {
            Self::Closed => *self = Self::Following { jobs: queued },
            Self::Shown { jobs } | Self::Following { jobs } => jobs.extend(queued),
        }
    }

    pub fn close(&mut self) {
        *self = Self::Closed;
    }

    /// Lists every active job of `all`, and closes Activity opened for queued work once
    /// every job it lists has finished without a failure.
    pub fn observe(&mut self, all: &[crate::project::Job]) {
        use crate::project::JobStatus;
        let listed = match self {
            Self::Closed => return,
            Self::Shown { jobs } | Self::Following { jobs } => jobs,
        };
        for job in all.iter().filter(|job| job.status.active()) {
            if !listed.contains(&job.id) {
                listed.push(job.id.clone());
            }
        }
        let finished = all
            .iter()
            .filter(|job| listed.contains(&job.id))
            .all(|job| match job.status {
                JobStatus::Completed | JobStatus::Canceled | JobStatus::Interrupted => true,
                JobStatus::Queued
                | JobStatus::Running
                | JobStatus::Paused
                | JobStatus::Unknown
                | JobStatus::Failed => false,
            });
        if finished && matches!(self, Self::Following { .. }) {
            self.close();
        }
    }
}
