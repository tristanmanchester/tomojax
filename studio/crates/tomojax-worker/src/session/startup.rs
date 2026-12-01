//! Executor generations: starting one when none runs, retrying after it ends, restarting it
//! when the GPU changes hands, and never starting one with another release's TomoJAX.
use super::{Session, Side};
use crate::executor::Executor;
use anyhow::{Result, bail};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

impl Session {
    pub fn tick(&mut self) -> Result<()> {
        if self.shutdown_deadline.is_none()
            && let Some(placement) = &mut self.placement
        {
            let idle =
                self.scripts.idle() && !self.active.values().any(|a| a.side == Side::Executor);
            match placement.check(idle)? {
                Some(crate::jobs::Move::ToCpu(lease)) => {
                    self.restart(true, "the GPU was given to a job");
                    drop(lease);
                }
                Some(crate::jobs::Move::ToGpu) => self.restart(false, "the GPU is available"),
                None => {}
            }
        }
        // No executor starts before Python has answered, nor ever with another release's TomoJAX.
        if !matches!(self.tomojax, Tomojax::Allowed) {
            return Ok(());
        }
        if self.shutdown_deadline.is_none()
            && self.startup_enabled
            && self.executor.is_none()
            && Instant::now() >= self.retry
        {
            self.generation += 1;
            self.state("starting", Value::Null);
            match Executor::start(&self.opts, self.generation, &self.events, self.cpu_only) {
                Ok(child) => self.executor = Some(child),
                Err(e) => self.gone(self.generation, format!("{e:#}")),
            }
        }
        Ok(())
    }

    pub fn gone(&mut self, generation: u64, reason: String) {
        if generation != self.generation || self.detail["state"] == "gone" {
            return;
        }
        self.executor.take();
        self.root = None;
        match self.up.take() {
            Some(at) if at.elapsed() >= Duration::from_secs(30) => {
                self.delay = Duration::from_secs(1);
            }
            Some(_) => {}
            // A session that never became ready (a missing interpreter, a refused
            // allocation) fails the same way again: it waits until it is asked for.
            None => self.startup_enabled = false,
        }
        self.retry = Instant::now() + self.delay;
        self.delay = (self.delay * 2).min(Duration::from_secs(300));
        // An ended allocation is not asked for again until something needs it; a local
        // process restarts after its delay.
        self.startup_enabled &= self.opts.session.is_empty();
        if self.shutdown_deadline.is_none() {
            self.state("gone", json!(reason));
        }
        let failed = self
            .active
            .iter()
            .filter(|(_, a)| {
                a.side == Side::Executor
                    || self.leases.get(&a.sequence).is_some_and(|l| !l.is_empty())
            })
            .map(|(k, _)| k.clone())
            .collect::<Vec<_>>();
        for id in failed {
            self.cancel(&id, "input", &reason);
        }
        self.scripts = Default::default();
        self.artifacts.clear();
        self.deferred.clear();
    }

    /// Restart after changing GPU ownership. Existing generation leases end before the new start.
    pub fn restart(&mut self, cpu_only: bool, reason: &str) {
        let wanted = self.startup_enabled || self.executor.is_some();
        self.gone(self.generation, reason.into());
        self.cpu_only = cpu_only;
        self.startup_enabled = wanted;
        self.retry = Instant::now();
    }

    /// Something needs the session: start it if none runs or is starting.
    pub(super) fn want(&mut self) {
        if !self.startup_enabled && self.executor.is_none() {
            self.startup_enabled = true;
            self.retry = Instant::now();
        }
    }

    /// Python's answer: None lets executors and jobs start; a refusal stops them for good.
    /// Job submissions held for it go on, or are refused with the same reason.
    pub fn environment(&mut self, refusal: Option<String>) {
        self.tomojax = match refusal {
            None => Tomojax::Allowed,
            Some(why) => {
                self.state("refused", json!(why));
                Tomojax::Refused(why)
            }
        };
        for (request, bytes) in std::mem::take(&mut self.held) {
            let id = request.id.clone();
            if let Err(e) = self.admit(request, bytes) {
                self.reject(Some(&id), &e.to_string());
            }
        }
    }

    /// A job that comes before Python has answered waits for it, as a numerical request
    /// waits for the executor.
    pub(super) fn admit_or_hold(&mut self, request: super::Request, bytes: Vec<u8>) -> Result<()> {
        if matches!(self.tomojax, Tomojax::Checking)
            && is_job(request.command["type"].as_str().unwrap_or(""))
        {
            self.held.push((request, bytes));
            return Ok(());
        }
        self.admit(request, bytes)
    }

    /// Numerical work and jobs need this release's TomoJAX in the worker's environment.
    pub(super) fn refuse_without_tomojax(&self, kind: &str, side: Side) -> Result<()> {
        match &self.tomojax {
            Tomojax::Refused(why) if side == Side::Executor || is_job(kind) => bail!("{why}"),
            _ => Ok(()),
        }
    }
}

pub(super) fn is_job(kind: &str) -> bool {
    matches!(kind, "submit" | "submit_array" | "stage_array_task")
}

/// Whether this worker's Python may run TomoJAX work.
pub(super) enum Tomojax {
    Checking,
    Allowed,
    Refused(String),
}
