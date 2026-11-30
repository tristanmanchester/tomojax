//! Blocking I/O runs in bounded pools. The owner retains request admission and file leases.
use super::Session;
use crate::{Event, files, pixels, transfer, wire::Payload};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use tomojax_jobs::{
    resources::Resources, script::Launcher, service::Service, session_resources::SessionLauncher,
};

impl Session {
    pub(super) fn schedule(
        &self,
        work: Work,
        id: String,
        sequence: u64,
        cancel: Arc<AtomicBool>,
    ) -> Result<()> {
        let send = self.events.clone();
        let pool = if matches!(work, Work::Job(..)) {
            &self.job_pool
        } else {
            &self.pool
        };
        pool.submit(move || {
            if cancel.load(Ordering::Acquire) {
                let _ = send.send(Event::Done(id, sequence, Err(anyhow::anyhow!("canceled"))));
                return;
            }
            let start = std::time::Instant::now();
            let mut last = start;
            let result = work.run(&cancel, |done, total| {
                let time = start.elapsed().as_secs_f64();
                let record = if done == 0 {
                    json!({"schema":2,"event":"started","task":1,"time":time,"parent":null,
                           "name":"copy","label":"Copying scan files","unit":"bytes","total":total})
                } else {
                    if last.elapsed().as_millis() < 100 && total != Some(done) {
                        return;
                    }
                    last = std::time::Instant::now();
                    let eta = total.map(|n| n.saturating_sub(done) as f64 * time / done as f64);
                    json!({"schema":2,"event":"advanced","task":1,"time":time,"done":done,
                           "total":total,"eta":eta,"metrics":{}})
                };
                let _ = send.send(Event::Progress(id.clone(), sequence, record));
            });
            let _ = send.send(Event::Done(id, sequence, result));
        })
    }

    pub fn progress(&mut self, id: &str, sequence: u64, record: Value) {
        if let Some(a) = self.active.get(id)
            && a.sequence == sequence
        {
            self.out.send(
                json!({"type":"progress","request":id,"channel":a.reply.channel,"record":record}),
            );
        }
    }

    pub(super) fn prepare(
        &self,
        kind: &str,
        cmd: &Value,
        leases: &mut Vec<String>,
    ) -> Result<Option<Work>> {
        Ok(Some(match kind {
            "site_resources" => Work::Site(self.jobs.clone(), self.opts.session.clone()),
            "set_session_resources" => {
                anyhow::ensure!(
                    self.opts.jobs == Launcher::Slurm,
                    "Session allocations require a Slurm site."
                );
                Work::Allocation(
                    self.jobs.clone(),
                    self.opts.session.clone(),
                    serde_json::from_value(cmd["resources"].clone())?,
                )
            }
            "submit" | "series_control" | "stage_array_task" | "submit_array" | "jobs" | "job"
            | "job_control" => {
                Work::Job(serde_json::from_value(cmd.clone())?, Arc::clone(&self.jobs))
            }
            "fetch" => {
                let fetch: pixels::Fetch = serde_json::from_value(cmd.clone())?;
                if let Some(path) = cmd["storage"]["path"].as_str() {
                    leases.extend(self.lease(path, fetch.storage.artifact())?);
                }
                Work::Fetch(fetch, self.planes.clone())
            }
            "copy" => {
                let request: files::Copy = serde_json::from_value(cmd.clone())?;
                for source in &request.sources {
                    leases.extend(self.lease(&source.path, source.artifact.as_deref())?);
                }
                Work::Copy(request)
            }
            "project_results" => Work::Results(serde_json::from_value(cmd.clone())?),
            "read_image_stack" => Work::ImageStack(
                self.opts.python.clone(),
                serde_json::from_value(cmd.clone())?,
            ),
            "stored" => Work::Stored(
                files::resolve(cmd["path"].as_str().context("expected path")?)?,
                cmd.get("inspection").cloned(),
            ),
            "list" => {
                let path: Option<String> = serde_json::from_value(cmd["path"].clone())?;
                Work::List(
                    files::resolve(path.as_deref().unwrap_or("~"))?,
                    cmd["after"].as_str().map(str::to_owned),
                    cmd.get("limit")
                        .map(|v| serde_json::from_value(v.clone()))
                        .transpose()?
                        .unwrap_or(4096),
                )
            }
            "peek" => Work::Peek(files::resolve(
                cmd["path"].as_str().context("expected path")?,
            )?),
            "download" => {
                let path = cmd["path"].as_str().context("expected path")?;
                leases.extend(self.lease(path, cmd["artifact"].as_str())?);
                Work::Download(files::resolve(path)?)
            }
            _ => return Ok(None),
        }))
    }
}

pub(super) enum Work {
    Site(Arc<Service>, Vec<String>),
    Allocation(Arc<Service>, Vec<String>, Resources),
    Job(
        tomojax_jobs::commands::Command,
        Arc<tomojax_jobs::service::Service>,
    ),
    Fetch(pixels::Fetch, Arc<pixels::PlaneCache>),
    Copy(files::Copy),
    Results(crate::results::Results),
    Stored(PathBuf, Option<Value>),
    ImageStack(String, crate::image_stack::Read),
    List(PathBuf, Option<String>, usize),
    Peek(PathBuf),
    Download(PathBuf),
}
pub enum Output {
    Allocation(Resources, Vec<String>),
    Result(Value),
    Stream(Payload),
}
impl Work {
    fn run(self, cancel: &AtomicBool, progress: impl FnMut(u64, Option<u64>)) -> Result<Output> {
        Ok(match self {
            Work::Site(service, command) => {
                let site = service.site()?;
                let defaults = service.defaults();
                let session = SessionLauncher::parse(&command);
                let managed = SessionLauncher::is_srun(&command);
                let current = if site.partitions.is_some() && managed {
                    match Resources::from_options(&session.resource_options) {
                        Ok(r) => json!(r),
                        Err(e) => json!({"error":e.to_string()}),
                    }
                } else {
                    Value::Null
                };
                // A stale profile default can still be repaired in the resource chooser.
                let job_defaults = match site.resolve(defaults, &Default::default()) {
                    Ok(r) => json!(r),
                    Err(e) => json!({"error":e.to_string()}),
                };
                Output::Result(
                    json!({"type":"site_resources","site":site,"defaults":defaults,"job_defaults":job_defaults,"session":command,"session_resources":current}),
                )
            }
            Work::Allocation(service, command, request) => {
                let session = SessionLauncher::parse(&command);
                let allocation = service
                    .site()?
                    .resolve(&session.resource_options, &request)?;
                tomojax_jobs::slurm::check_allocation(&allocation)?;
                let command = session.command(&allocation);
                Output::Allocation(allocation, command)
            }
            Work::Job(command, service) => {
                use tomojax_jobs::commands::Command;
                let execute = |cmd: Command| -> Result<_> {
                    Ok(cmd.execute(&service, |path| {
                        files::resolve(
                            path.to_str()
                                .ok_or_else(|| std::io::Error::other("expected a UTF-8 path"))?,
                        )
                        .map_err(std::io::Error::other)
                    })?)
                };
                let result = match command {
                    Command::Job { .. } | Command::Jobs { .. } => {
                        after_stale(|| execute(command.clone()))?
                    }
                    command => execute(command)?,
                };
                Output::Result(result)
            }
            Work::Fetch(request, cache) => {
                let (result, bytes) = after_stale(|| pixels::fetch(&request, &cache))?;
                Output::Stream(Payload::Frame {
                    result,
                    bytes,
                    offset: 0,
                })
            }
            Work::Copy(request) => Output::Result(files::copy(&request, cancel, progress)?),
            Work::Results(request) => Output::Result(request.run()?),
            Work::ImageStack(python, request) => Output::Result(request.run(&python)?),
            Work::Stored(path, report) => Output::Result(match report {
                Some(report) => {
                    let arrays = after_stale(|| {
                        crate::metadata::inspection_arrays(&report, &path)
                            .map_err(anyhow::Error::msg)
                    })?;
                    json!({"type":"stored","kind":crate::metadata::suggested_kind(&report),"arrays":arrays,"report":report})
                }
                None => after_stale(|| files::stored(&path))?,
            }),
            Work::List(path, after, limit) => {
                Output::Result(files::list(&path, after.as_deref(), limit)?)
            }
            Work::Peek(path) => Output::Result(files::peek(&path)?),
            Work::Download(path) => Output::Stream(Payload::File(transfer::Download::open(&path)?)),
        })
    }
}

/// NFS reports a file another machine has just replaced, such as a result a job
/// published moments ago, as a stale handle until the name is looked up again; a
/// second attempt looks it up afresh.
fn after_stale<T>(mut read: impl FnMut() -> Result<T>) -> Result<T> {
    const ESTALE: i32 = 116;
    match read() {
        Err(error)
            if error.chain().any(|cause| {
                cause
                    .downcast_ref::<std::io::Error>()
                    .and_then(std::io::Error::raw_os_error)
                    == Some(ESTALE)
                    || cause.to_string().contains("Stale file handle")
            }) =>
        {
            std::thread::sleep(std::time::Duration::from_millis(200));
            read()
        }
        result => result,
    }
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    #[test]
    fn a_stale_handle_is_read_again_and_other_errors_are_not() {
        let mut attempts = 0;
        let value = after_stale(|| {
            attempts += 1;
            if attempts == 1 {
                Err(std::io::Error::from_raw_os_error(116).into())
            } else {
                Ok(7)
            }
        });
        assert_eq!((value.unwrap(), attempts), (7, 2));
        let mut attempts = 0;
        let failed: Result<()> = after_stale(|| {
            attempts += 1;
            Err(anyhow::anyhow!("no such dataset"))
        });
        assert!(failed.is_err());
        assert_eq!(attempts, 1);
    }
}
