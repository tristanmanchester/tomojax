//! Bind durable jobs to this worker's executor generation and stored-array reader.
use crate::{Options, files, inline};
use anyhow::{Context, Result};
use serde_json::Value;
use std::{
    fs::File,
    io,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};
use tomojax_jobs::{
    executor::Executor,
    locks::Machine,
    runner::{self, InlineSession},
    script::Launcher,
    service::Service,
};

impl Executor for inline::Stream {
    fn send(&mut self, line: &Value) -> io::Result<()> {
        self.send(line)
    }
    fn receive(&mut self, timeout: Duration) -> io::Result<Option<Value>> {
        self.receive(timeout)
    }
}

impl InlineSession for inline::Scripts {
    fn acquire(&self, stopping: &dyn Fn() -> bool) -> io::Result<Box<dyn Executor + '_>> {
        Ok(Box::new(self.acquire(stopping)?))
    }
}

fn stored(path: &Path) -> io::Result<Value> {
    let mut header = files::stored(path).map_err(io::Error::other)?;
    if header["kind"].is_null() {
        return Err(io::Error::other(
            "could not read the published dataset's metadata",
        ));
    }
    Ok(header["arrays"].take())
}

/// After a job publishes a large volume, write its side views beside it, so its sagittal
/// planes open quickly on a network file system. The result opens at once and the side views
/// follow; without them the planes still read, slowly, so a failure goes to the job's log
/// rather than failing the job.
fn side_views(arrays: &Value) {
    for array in arrays.as_object().into_iter().flatten().map(|(_, a)| a) {
        let storage = &array["storage"];
        let (Some(path), Some(dataset)) = (storage["path"].as_str(), storage["dataset"].as_str())
        else {
            continue;
        };
        if storage["type"] != "hdf5" || array["shape"].as_array().is_none_or(|s| s.len() != 3) {
            continue;
        }
        let path = Path::new(path);
        let started = Instant::now();
        match tomojax_io::pixels::views::build(path, dataset) {
            Ok(true) => eprintln!(
                "Wrote side views of {dataset} in {:.1} s",
                started.elapsed().as_secs_f64()
            ),
            Ok(false) => {}
            Err(error) => eprintln!("Could not write side views of {dataset}: {error:#}"),
        }
    }
}

pub(crate) fn service(opts: &Options, scripts: inline::Scripts) -> Result<Arc<Service>> {
    Ok(Arc::new(
        Service::new(
            opts.jobs,
            (&opts.python).into(),
            std::env::current_exe()?,
            &opts.sbatch,
            Arc::new(scripts),
            Arc::new(stored),
        )?
        .with_site_probe(|launcher, defaults| {
            studio_core::connection::inspect_site(launcher == Launcher::Slurm, defaults)
                .map_err(io::Error::other)
        }),
    ))
}

pub(crate) fn run(mut args: impl Iterator<Item = String>) -> Result<u8> {
    let path = args.next().context("job requires a directory")?;
    anyhow::ensure!(args.next().is_none(), "job takes one directory");
    let dir = files::resolve(&path)?;
    let status = runner::run_detached(&dir, &stored)?;
    if status == 0
        && let Ok(text) = std::fs::read(dir.join("result/receipt.json"))
        && let Ok(receipt) = serde_json::from_slice::<Value>(&text)
    {
        for result in receipt["results"].as_array().map_or_else(
            || std::slice::from_ref(&receipt),
            |results| results.as_slice(),
        ) {
            side_views(&result["arrays"]);
        }
    }
    Ok(status as u8)
}

/// The lease travels with a move to CPU, so its drop follows the synchronous reap.
pub enum Move {
    ToCpu(File),
    ToGpu,
}

pub struct Placement {
    machine: Machine,
    lease: Option<File>,
    next: Instant,
}

impl Placement {
    pub fn new(launcher: Launcher) -> Result<Option<Self>> {
        if launcher != Launcher::Process {
            return Ok(None);
        }
        let machine = Machine::local()?;
        let lease = machine.session_gpu()?;
        Ok(Some(Self {
            machine,
            lease,
            next: Instant::now(),
        }))
    }
    pub fn cpu_only(&self) -> bool {
        self.lease.is_none()
    }
    pub fn check(&mut self, idle: bool) -> io::Result<Option<Move>> {
        if Instant::now() < self.next {
            return Ok(None);
        }
        self.next = Instant::now() + Duration::from_secs(1);
        if self.lease.is_some() && self.machine.job_waiting_or_running()? {
            return Ok(self.lease.take().map(Move::ToCpu));
        }
        if self.lease.is_none()
            && idle
            && let Some(lease) = self.machine.session_gpu()?
        {
            self.lease = Some(lease);
            return Ok(Some(Move::ToGpu));
        }
        Ok(None)
    }
}
