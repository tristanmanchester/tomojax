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
        if let Some(refusal) = &self.environment.refusal {
            // Said once: the executor never starts with another release's TomoJAX.
            if self.detail.is_null() {
                let refusal = refusal.clone();
                self.state("gone", json!(refusal));
            }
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
        if self
            .up
            .take()
            .is_some_and(|at| at.elapsed() >= Duration::from_secs(30))
        {
            self.delay = Duration::from_secs(1);
        }
        self.retry = Instant::now() + self.delay;
        self.delay = (self.delay * 2).min(Duration::from_secs(300));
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
        self.gone(self.generation, reason.into());
        self.cpu_only = cpu_only;
        self.retry = Instant::now();
    }

    /// Numerical work and jobs need this release's TomoJAX in the worker's environment.
    pub(super) fn refuse_without_tomojax(&self, kind: &str, side: Side) -> Result<()> {
        if let Some(refusal) = &self.environment.refusal
            && (side == Side::Executor
                || matches!(kind, "submit" | "submit_array" | "stage_array_task"))
        {
            bail!("{refusal}");
        }
        Ok(())
    }
}
