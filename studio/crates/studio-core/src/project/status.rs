//! Where a job stands: queued, running, paused, finished, failed or cancelled.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    #[default]
    Queued,
    Running,
    Paused,
    Completed,
    Failed,
    Canceled,
    Interrupted,
    Unknown,
}
impl JobStatus {
    pub fn title(self) -> &'static str {
        match self {
            Self::Queued => "Queued",
            Self::Running => "Running",
            Self::Paused => "Paused",
            Self::Completed => "Complete",
            Self::Failed => "Failed",
            Self::Canceled => "Cancelled",
            Self::Interrupted => "Interrupted",
            Self::Unknown => "State unknown",
        }
    }
    pub fn active(self) -> bool {
        matches!(
            self,
            Self::Queued | Self::Running | Self::Paused | Self::Unknown
        )
    }
}
