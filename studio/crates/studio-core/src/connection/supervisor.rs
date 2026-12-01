// Ported from T3 Code (MIT, © 2026 T3 Tools Inc.), packages/client-runtime/src/connection/{supervisor,presentation}.ts at d2c44031. See THIRD_PARTY_NOTICES.md.
use super::auth::SetupTask;
use crate::engine::{Engine, EngineEvent, Wake, WorkerCommand};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum State {
    Closed,
    Connecting,
    Connected(Instant),
    Waiting(Instant),
    LoginNeeded,
    LoggingIn,
    Blocked,
    /// The machine's Python has another TomoJAX than this Studio; nothing may run there
    /// until the connection names an environment with the same release.
    WrongTomojax,
}

#[derive(Default)]
struct Retry {
    state: State,
    failures: u32,
}
impl Default for State {
    fn default() -> Self {
        Self::Waiting(Instant::now())
    }
}
impl Retry {
    fn begin(&mut self, now: Instant) -> bool {
        if let State::Waiting(at) = self.state
            && now >= at
        {
            self.state = State::Connecting;
            true
        } else {
            false
        }
    }
    fn retry_now(&mut self) {
        if !matches!(
            self.state,
            State::Connecting | State::LoggingIn | State::Connected(_)
        ) {
            self.state = State::Waiting(Instant::now());
        }
    }
    fn connected(&mut self, now: Instant) {
        self.state = State::Connected(now);
    }
    fn exited(&mut self, code: Option<i32>, now: Instant, jitter: f64) {
        if let State::Connected(since) = self.state
            && now.duration_since(since) >= Duration::from_secs(30)
        {
            self.failures = 0;
        }
        self.state = match code {
            Some(3 | 6) => State::LoginNeeded,
            Some(5) => State::Blocked,
            Some(WRONG_TOMOJAX) => State::WrongTomojax,
            Some(130) => State::Closed,
            _ => {
                let delay = retry_delay(self.failures, jitter);
                self.failures = self.failures.saturating_add(1);
                State::Waiting(now + delay)
            }
        };
    }
}

/// A stop code no worker process exits with: the owner sets it itself when it ends a
/// session whose environment has another TomoJAX.
const WRONG_TOMOJAX: i32 = -2;

/// Why the worker's environment cannot run this Studio's work, in plain words.
pub(super) fn wrong_tomojax(ready: &crate::protocol::Ready) -> Option<String> {
    let crate::protocol::Peer::Worker {
        python, tomojax, ..
    } = &ready.peer
    else {
        return None;
    };
    let needed = crate::TOMOJAX_VERSION;
    match tomojax.as_deref() {
        Some(found) if found == needed => None,
        Some(found) => Some(format!(
            "This connection's TomoJAX is {found} and this Studio is {needed}. Nothing runs until they match: install TomoJAX {needed} there, or choose an environment that has it. Environment: {python}"
        )),
        None => Some(format!(
            "This connection's Python environment has no TomoJAX. Install TomoJAX {needed} there, or choose an environment that has it. Environment: {python}"
        )),
    }
}

pub(super) fn retry_delay(failures: u32, jitter: f64) -> Duration {
    let ceiling = (2000u64 << failures.min(8)).min(300000);
    Duration::from_millis(((ceiling / 2) as f64 * (1.0 + jitter)).round() as u64)
}

/// Owns one session. Poll at next_wake and when the engine's waker fires.
/// Requests belong exclusively to the engine that admitted them.
pub struct Owner {
    worker: PathBuf,
    profile: String,
    required: &'static [&'static str],
    stop_code: Option<i32>,
    wake: Wake,
    retry: Retry,
    engine: Option<Engine>,
    login: Option<SetupTask>,
    next_ping: Instant,
    ping: Option<(String, Instant)>,
    diagnostic: String,
}

impl Owner {
    pub fn new(
        worker: PathBuf,
        profile: String,
        required: &'static [&'static str],
        wake: Wake,
    ) -> Self {
        Self {
            worker,
            profile,
            required,
            stop_code: None,
            wake,
            retry: Retry::default(),
            engine: None,
            login: None,
            next_ping: Instant::now(),
            ping: None,
            diagnostic: String::new(),
        }
    }
    pub fn state(&self) -> State {
        self.retry.state
    }
    pub fn status_text(&self, now: Instant) -> String {
        match self.state() {
            State::Closed => "Not connected".into(),
            State::Connecting if !self.diagnostic.is_empty() => self.diagnostic.clone(),
            State::Connecting => format!("Connecting to {}…", self.profile),
            State::Connected(_) => format!("Connected to {}", self.profile),
            State::Waiting(at) => format!(
                "Reconnecting in {} s",
                at.saturating_duration_since(now).as_secs_f64().ceil() as u64
            ),
            State::LoginNeeded => format!("{} needs you to log in", self.profile),
            State::LoggingIn => format!("Logging in to {}…", self.profile),
            // The diagnostic says why; the connections panel shows it under this line.
            State::Blocked => format!("Cannot connect to {}", self.profile),
            State::WrongTomojax => {
                format!("{} needs TomoJAX {}", self.profile, crate::TOMOJAX_VERSION)
            }
        }
    }
    pub fn diagnostic(&self) -> &str {
        &self.diagnostic
    }
    pub fn next_wake(&self) -> Option<Instant> {
        match self.state() {
            State::Waiting(at) => Some(at),
            State::LoggingIn => Some(Instant::now() + Duration::from_millis(50)),
            State::Connected(_) => Some(
                self.ping
                    .as_ref()
                    .map_or(self.next_ping, |(_, deadline)| *deadline),
            ),
            _ => None,
        }
    }
    pub fn retry_now(&mut self) {
        self.retry.retry_now();
        (self.wake)();
    }
    pub fn login(&mut self, askpass: &Path) -> Result<(), String> {
        if self.login.is_some() || self.engine.is_some() {
            return Err("Already connecting".into());
        }
        self.login = Some(
            SetupTask::login(&self.worker, &self.profile, askpass).map_err(|e| e.to_string())?,
        );
        self.retry.state = State::LoggingIn;
        (self.wake)();
        Ok(())
    }

    pub fn active_login(&mut self) -> Option<&mut SetupTask> {
        self.login.as_mut()
    }
    pub fn cancel_login(&mut self) {
        if self.login.take().is_some() {
            self.retry.state = State::LoginNeeded;
            (self.wake)();
        }
    }

    fn poll_login(&mut self, now: Instant) {
        let Some(login) = self.login.as_mut() else {
            return;
        };
        match login.poll() {
            Ok(None) => return,
            Ok(Some(_)) => {
                self.diagnostic.clear();
                self.retry.state = State::Waiting(now);
            }
            Err(e) => {
                self.diagnostic = e.message;
                self.retry
                    .exited(Some(e.status as i32), now, fastrand::f64());
            }
        }
        self.login.take();
    }
    pub fn close(&mut self) {
        self.login.take();
        self.engine.take();
        self.ping = None;
        self.retry.state = State::Closed;
    }
    pub fn engine_mut(&mut self) -> Option<&mut Engine> {
        self.engine.as_mut()
    }
    pub fn engine(&self) -> Option<&Engine> {
        self.engine.as_ref()
    }
    pub fn request(&mut self, command: Value, channel: Option<&str>) -> Result<String, String> {
        self.engine
            .as_mut()
            .ok_or("Not connected to TomoJAX")?
            .request(command, channel)
    }

    /// Why a worker that has answered may not be used, with the stop code that says what the
    /// user can do about it.
    fn refusal(
        required: &[&str],
        profile: &str,
        ready: &crate::protocol::Ready,
    ) -> Option<(i32, String)> {
        let missing: Vec<_> = required
            .iter()
            .copied()
            .filter(|name| !ready.capabilities.iter().any(|c| c == name))
            .collect();
        if !missing.is_empty() {
            return Some((
                5,
                format!(
                    "The TomoJAX on {profile} lacks features this Studio needs: {}",
                    missing.join(", ")
                ),
            ));
        }
        wrong_tomojax(ready).map(|reason| (WRONG_TOMOJAX, reason))
    }

    pub fn poll(&mut self) -> Vec<EngineEvent> {
        let now = Instant::now();
        self.poll_login(now);
        if self.retry.begin(now) {
            self.stop_code = None;
            self.diagnostic.clear();
            match Engine::spawn(
                WorkerCommand::profile(&self.worker, &self.profile),
                self.wake.clone(),
            ) {
                Ok(engine) => self.engine = Some(engine),
                Err(error) => {
                    self.diagnostic = error;
                    self.retry.exited(Some(5), now, 0.0);
                }
            }
        }
        let Some(engine) = self.engine.as_mut() else {
            return Vec::new();
        };
        let mut events = engine.poll();
        let mut refused = false;
        for event in &events {
            match event {
                EngineEvent::Ready(ready) => {
                    if let Some((code, reason)) = Self::refusal(self.required, &self.profile, ready)
                    {
                        self.diagnostic = reason;
                        self.stop_code = Some(code);
                        engine.abort(&self.diagnostic);
                        refused = true;
                        continue;
                    }
                    self.diagnostic.clear();
                    self.retry.connected(now);
                    self.next_ping = now + Duration::from_secs(15);
                }
                // Once the owner ends a session itself, its own reason stays: the transport's
                // last words as it closes ("Connection cancelled") are not the cause.
                EngineEvent::Diagnostic(message) if self.stop_code.is_none() => {
                    self.diagnostic = message.clone();
                }
                EngineEvent::Reply { response, .. }
                    if response.terminal()
                        && self
                            .ping
                            .as_ref()
                            .is_some_and(|(id, _)| response.request() == Some(id)) =>
                {
                    self.ping = None;
                    self.next_ping = now + Duration::from_secs(15);
                }
                EngineEvent::Disconnected { code, reason, .. } => {
                    self.retry
                        .exited(self.stop_code.take().or(*code), now, fastrand::f64());
                    if self.diagnostic.is_empty() {
                        self.diagnostic.clone_from(reason);
                    }
                    self.ping = None;
                    self.engine.take();
                    if refused {
                        events.retain(|e| !matches!(e, EngineEvent::Ready(_)));
                    }
                    return events;
                }
                _ => {}
            }
        }
        if matches!(self.retry.state, State::Connected(_)) {
            if self
                .ping
                .as_ref()
                .is_some_and(|(_, deadline)| now >= *deadline)
            {
                self.stop_code = Some(4);
                engine.abort("TomoJAX didn't answer within 30 s");
            } else if self.ping.is_none() && now >= self.next_ping {
                match engine.request(json!({"type":"status"}), None) {
                    Ok(id) => self.ping = Some((id, now + Duration::from_secs(30))),
                    Err(error) => {
                        self.stop_code = Some(4);
                        engine.abort(&error);
                    }
                }
            }
        }
        if refused {
            events.retain(|e| !matches!(e, EngineEvent::Ready(_)));
        }
        events
    }
}
#[cfg(test)]
#[path = "supervisor_tests.rs"]
mod tests;
