//! Close admission and drain the executor before returning the shutdown acknowledgment.
use super::{Session, Side};
use anyhow::{Result, bail};
use serde_json::{Value, json};
use std::time::{Duration, Instant};
use studio_core::protocol::CHECKPOINT_GRACE;

// A Python call can enter a checkpointed TomoJAX loop at any time.
pub(super) fn may_checkpoint(cmd: &Value) -> bool {
    cmd["type"] == "python" || !cmd["operation"]["checkpoint"].is_null()
}

impl Session {
    /// Start the session, or stop it whether it waits in the queue or runs. A session an
    /// inline job holds stays until the job ends.
    pub(super) fn configure_startup(&mut self, enabled: bool) {
        if enabled {
            self.want();
        } else if self.scripts.idle() {
            let reason = if self.ready.is_none() {
                "Session startup canceled"
            } else {
                "Session stopped"
            };
            if self.executor.is_none() {
                self.startup_enabled = false;
                self.state("idle", Value::Null);
            } else {
                self.gone(self.generation, reason.into());
            }
        }
    }

    pub fn finish_shutdown(&mut self) -> bool {
        if let Some(reply) = self.shutdown.take() {
            self.out.send(reply.result(json!({"type":"ack"})));
            return false;
        }
        true
    }

    pub fn check_shutdown_deadline(&mut self) -> Result<()> {
        if let Some(deadline) = self.shutdown_deadline
            && Instant::now() >= deadline
        {
            if self.executor.is_some() {
                self.gone(self.generation, "executor did not shut down".into());
            }
            if deadline.elapsed() > Duration::from_secs(2) {
                bail!("worker output stalled during shutdown");
            }
        }
        Ok(())
    }

    pub fn stop(&mut self) {
        if self.shutdown_deadline.is_some() {
            return;
        }
        self.jobs.stop_inline();
        let saving =
            self.active.values().any(|a| a.may_checkpoint) || self.scripts.may_checkpoint();
        let grace = if saving {
            if let Some(reply) = &self.shutdown {
                self.out.send(
                    json!({"type":"progress","request":reply.id,"channel":reply.channel,
                    "record":{"schema":2,"event":"note","task":null,"time":0.0,"level":"info",
                              "message":"Waiting for a possible final checkpoint"}}),
                );
            }
            CHECKPOINT_GRACE
        } else {
            Duration::from_secs(5)
        };
        self.shutdown_deadline = Some(Instant::now() + grace);
        let local = self
            .active
            .values()
            .filter(|a| a.side == Side::Native)
            .map(|a| a.reply.id.clone())
            .collect::<Vec<_>>();
        for id in local {
            self.cancel(&id, "canceled", "canceled");
        }
        if self.ready.is_none() {
            self.executor.take();
        } else if let Some(executor) = &mut self.executor {
            executor.eof();
        }
    }
}
