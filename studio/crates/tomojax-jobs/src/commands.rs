//! Worker request payloads. The dispatcher supplies the ordinary protocol reply envelope.
use crate::service::{self, Service};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    io,
    path::{Path, PathBuf},
};

#[derive(Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    SeriesControl {
        jobs: PathBuf,
        series: String,
        paused: bool,
    },
    Submit {
        series: Option<String>,
        directory: PathBuf,
        script: Vec<Value>,
        #[serde(default)]
        options: String,
        resources: Option<crate::resources::Resources>,
        /// Run in the interactive session rather than as a job of its own.
        #[serde(default)]
        session: bool,
    },
    StageArrayTask {
        /// The series the scan belongs to; an Overview run's scans belong to none.
        #[serde(default)]
        series: Option<String>,
        directory: PathBuf,
        script: Vec<Value>,
    },
    SubmitArray {
        directories: Vec<PathBuf>,
        resources: Option<crate::resources::Resources>,
        concurrency: std::num::NonZeroUsize,
    },
    Jobs {
        root: PathBuf,
    },
    Job {
        directory: PathBuf,
        #[serde(default)]
        offset: u64,
        #[serde(default = "page_size")]
        limit: u64,
    },
    JobControl {
        directory: PathBuf,
        action: String,
    },
}
fn page_size() -> u64 {
    65536
}

impl Command {
    pub fn execute(
        self,
        service: &Service,
        resolve: impl Fn(&Path) -> io::Result<PathBuf>,
    ) -> io::Result<Value> {
        let mut row = match self {
            Self::SeriesControl {
                jobs,
                series,
                paused,
            } => {
                crate::series::set_paused(&resolve(&jobs)?, &series, paused)?;
                return Ok(json!({"type":"jobs","jobs":[]}));
            }
            Self::Submit {
                series,
                directory,
                script,
                options,
                resources,
                session,
            } => {
                if resources.is_some() && !options.trim().is_empty() {
                    return Err(io::Error::other(
                        "Put additional Slurm settings in resources.additional.",
                    ));
                }
                let args = shlex::split(&options)
                    .ok_or_else(|| io::Error::other("unclosed quote in scheduler options"))?;
                let dir = resolve(&directory)?;
                if let Some(series) = series {
                    crate::script::publish_script(&dir, &script)?;
                    crate::series::attach(&dir, &series)?;
                }
                service.submit(&dir, &script, &args, resources.as_ref(), session)?
            }
            Self::StageArrayTask {
                directory,
                script,
                series,
            } => {
                let dir = resolve(&directory)?;
                crate::script::publish_script(&dir, &script)?;
                if let Some(series) = &series {
                    crate::series::attach(&dir, series)?;
                }
                return Ok(json!({"type":"jobs","jobs":[{"directory":dir}]}));
            }
            Self::SubmitArray {
                directories,
                resources,
                concurrency,
            } => {
                let dirs = directories
                    .iter()
                    .map(|d| resolve(d))
                    .collect::<io::Result<Vec<_>>>()?;
                return service.submit_array(&dirs, resources.as_ref(), concurrency);
            }
            Self::Jobs { root } => {
                return Ok(json!({"type":"jobs","jobs":service::jobs(&resolve(&root)?)?}));
            }
            Self::Job {
                directory,
                offset,
                limit,
            } => service::job(&resolve(&directory)?, offset, limit)?,
            Self::JobControl { directory, action } => {
                service::control(&resolve(&directory)?, &action)?
            }
        };
        row["type"] = json!("job");
        Ok(row)
    }
}
