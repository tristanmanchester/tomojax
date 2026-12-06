//! Asynchronous client for the official TomoJAX worker.
//!
//! The worker owns numerical state and commits. The UI owns this connection and
//! applies correlated replies; cancellation acknowledgment is never a terminal
//! for the target job. Normal shutdown keeps draining through process exit.

mod files;
pub use files::FileReads;

use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::connection::process::{own_group, terminate as terminate_worker};
use crate::protocol::{ExecutorState, Peer, Ready, Response, ResultValue, SchemaCatalog};

pub type Wake = Arc<dyn Fn() + Send + Sync>;
const REQUEST_BYTES: usize = 1024 * 1024;
const EXECUTION_LIMIT: usize = 60;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Lifecycle {
    Starting,
    Ready,
    Stopping,
    Exited,
    Failed(String),
}

#[derive(Debug)]
pub enum EngineEvent {
    Ready(Ready),
    Reply {
        response: Response,
        stale: bool,
    },
    /// A line the worker wrote to its error output: its log, not a failure by itself.
    Diagnostic(String),
    /// Something Studio asked of TomoJAX failed, in words for the person.
    Problem(String),
    Disconnected {
        code: Option<i32>,
        reason: String,
        unfinished: Vec<String>,
    },
}

enum Incoming {
    Response(Box<Response>),
    Diagnostic(String),
    Fault(String),
    Exited {
        code: Option<i32>,
        description: String,
    },
}
enum Outgoing {
    Line(Vec<u8>),
    Close,
}

#[derive(Debug)]
struct Pending {
    channel: Option<String>,
    revision: Option<u64>,
    execution: bool,
}

/// Tracks observed admissions, not speculative channel replacements.
#[derive(Default)]
struct Requests {
    next: u64,
    reads: u64,
    pending: HashMap<String, Pending>,
    revisions: BTreeMap<String, u64>,
}

impl Requests {
    fn observe(&mut self, response: &Response) -> Result<bool, String> {
        let Some(id) = response.request() else {
            return Ok(false);
        };
        let Some(pending) = self.pending.get_mut(id) else {
            return Err(format!(
                "Worker replied to unknown or completed request {id}"
            ));
        };
        let mut stale = false;
        if !matches!(response, Response::ProtocolError { .. }) {
            let actual = response.channel();
            if pending.channel.as_deref() != actual.map(|c| c.name.as_str()) {
                return Err(format!("Worker changed the channel for request {id}"));
            }
            if let Some(channel) = actual {
                if channel.revision == 0 {
                    return Err("Worker channel revisions start at one".into());
                }
                if pending
                    .revision
                    .is_some_and(|revision| revision != channel.revision)
                {
                    return Err(format!(
                        "Worker changed the admitted revision for request {id}"
                    ));
                }
                pending.revision = Some(channel.revision);
                let newest = self.revisions.entry(channel.name.clone()).or_default();
                stale = channel.revision < *newest;
                *newest = (*newest).max(channel.revision);
            }
        }
        if response.terminal() {
            self.pending.remove(id);
        }
        Ok(stale)
    }
}

/// A worker shutdown in progress (`Engine::begin_close`).
#[derive(Debug)]
pub struct Closing {
    request: Option<String>,
    grace: Duration,
    deadline: Instant,
    forced: bool,
    done: bool,
    /// The worker said a solve is saving its checkpoint before it stops.
    pub saving: bool,
}

impl Closing {
    /// Stops waiting: the next step stops the worker, losing what it has not saved.
    pub fn now(&mut self) {
        self.deadline = Instant::now();
    }
}

pub struct Engine {
    lifecycle: Lifecycle,
    ready: Option<Ready>,
    executor: Option<Ready>,
    catalog: Option<SchemaCatalog>,
    requests: Requests,
    files: FileReads,
    incoming: Option<mpsc::Receiver<Incoming>>,
    outgoing: Option<mpsc::SyncSender<Outgoing>>,
    terminate: mpsc::Sender<()>,
    supervisor: Option<JoinHandle<()>>,
    /// The last line the worker wrote to its error output: why it stopped, if it crashes.
    said: Option<String>,
    _workspace: tempfile::TempDir,
}

/// A local Python executor or a named Rust worker connection.
pub struct WorkerCommand(Command);
impl WorkerCommand {
    pub fn binary() -> Result<std::path::PathBuf, String> {
        let current = std::env::current_exe().map_err(|e| e.to_string())?;
        let parent = current.parent().ok_or("Missing executable directory")?;
        // Cargo puts integration tests under debug/deps (or release/deps).
        let parent = if parent.ends_with("deps") {
            parent.parent().unwrap_or(parent)
        } else {
            parent
        };
        Ok(parent.join("tomojax-worker"))
    }
    pub fn local(python: &Path) -> Result<Self, String> {
        let mut command = Command::new(Self::binary()?);
        command.args(["serve", "--python"]).arg(python);
        Ok(Self(command))
    }
    pub(crate) fn profile(worker: &Path, profile: &str) -> Self {
        let mut command = Command::new(worker);
        command.args(["connect", profile]);
        Self(command)
    }
}

impl Engine {
    /// In development, prefix the real worker with a stdio relay run by the same interpreter.
    pub fn spawn_through(
        python: impl AsRef<Path>,
        relay: &[String],
        wake: Wake,
    ) -> Result<Self, String> {
        let worker = WorkerCommand::local(python.as_ref())?;
        if relay.is_empty() {
            return Self::spawn(worker, wake);
        }
        let mut command = Command::new(python.as_ref());
        command
            .args(relay)
            .arg("--")
            .arg(worker.0.get_program())
            .args(worker.0.get_args());
        Self::spawn(WorkerCommand(command), wake)
    }

    pub fn spawn(worker: WorkerCommand, wake: Wake) -> Result<Self, String> {
        let WorkerCommand(mut command) = worker;
        let workspace = tempfile::Builder::new()
            .prefix("tomojax-studio-serve-")
            .tempdir()
            .map_err(|error| format!("Could not create TomoJAX's working folder: {error}"))?;
        let child = own_group(&mut command)
            .env("TMPDIR", workspace.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Could not start {:?}: {e}", command.get_program()))?;
        Self::attach(child, workspace, wake)
    }

    fn attach(
        mut child: std::process::Child,
        workspace: tempfile::TempDir,
        wake: Wake,
    ) -> Result<Self, String> {
        let (Some(mut input), Some(output), Some(errors)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            let _ = terminate_worker(&mut child);
            return Err("TomoJAX worker started without its protocol pipes".into());
        };
        let (send, incoming) = mpsc::sync_channel(128);
        let (outgoing, receive) = mpsc::sync_channel(128);
        let (terminate, stopping) = mpsc::channel();
        let writer_send = send.clone();
        let writer_wake = wake.clone();
        let writer_stop = terminate.clone();
        let writer = thread::spawn(move || {
            while let Ok(Outgoing::Line(line)) = receive.recv() {
                if let Err(error) = input.write_all(&line).and_then(|()| input.flush()) {
                    let _ = writer_send.send(Incoming::Fault(format!(
                        "Lost the connection to TomoJAX: {error}"
                    )));
                    writer_wake();
                    let _ = writer_stop.send(());
                    break;
                }
            }
        });
        let files = FileReads::new(outgoing.clone());
        let reader = {
            let files = files.clone();
            let (send, credits, stop, wake) = (
                send.clone(),
                outgoing.clone(),
                terminate.clone(),
                wake.clone(),
            );
            thread::spawn(move || read_worker(output, send, credits, stop, wake, files))
        };
        let stderr = {
            let (send, wake) = (send.clone(), wake.clone());
            thread::spawn(move || read_diagnostics(errors, send, wake))
        };
        let writer_close = outgoing.clone();
        let supervisor = thread::spawn(move || {
            let status = loop {
                match child.try_wait() {
                    Ok(Some(status)) => break Some(status),
                    Err(error) => {
                        let _ = send.send(Incoming::Fault(format!(
                            "Could not observe worker exit: {error}"
                        )));
                        break terminate_worker(&mut child).ok();
                    }
                    Ok(None) => {}
                }
                match stopping.recv_timeout(Duration::from_millis(25)) {
                    Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                        break terminate_worker(&mut child).ok();
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                }
            };
            let _ = writer_close.try_send(Outgoing::Close);
            let _ = writer.join();
            let _ = reader.join();
            let _ = stderr.join();
            let description = status
                .map(|status| status.to_string())
                .unwrap_or_else(|| "exit status unavailable".into());
            let _ = send.send(Incoming::Exited {
                code: status.and_then(|status| status.code()),
                description,
            });
            wake();
        });
        Ok(Self {
            lifecycle: Lifecycle::Starting,
            ready: None,
            executor: None,
            catalog: None,
            requests: Requests::default(),
            files,
            incoming: Some(incoming),
            outgoing: Some(outgoing),
            terminate,
            supervisor: Some(supervisor),
            said: None,
            _workspace: workspace,
        })
    }

    pub(crate) fn abort(&mut self, reason: impl Into<String>) {
        self.lifecycle = Lifecycle::Failed(reason.into());
        let _ = self.terminate.send(());
    }

    pub fn lifecycle(&self) -> &Lifecycle {
        &self.lifecycle
    }
    pub fn files(&self) -> FileReads {
        self.files.clone()
    }
    pub fn ready(&self) -> Option<&Ready> {
        self.ready.as_ref()
    }
    pub fn catalog(&self) -> Option<&SchemaCatalog> {
        self.catalog.as_ref()
    }
    pub fn pending_count(&self) -> usize {
        self.requests.pending.len()
    }

    pub fn execution_capacity(&self) -> usize {
        if self.lifecycle != Lifecycle::Ready
            || (self
                .ready
                .as_ref()
                .is_some_and(|r| matches!(r.peer, Peer::Worker { .. }))
                && self.executor.is_none())
        {
            return 0;
        }
        EXECUTION_LIMIT.saturating_sub(
            self.requests
                .pending
                .values()
                .filter(|request| request.execution)
                .count(),
        )
    }

    /// A replacement on a channel with outstanding work may displace queued work
    /// even when ordinary execution admission is full.
    pub fn channel_capacity(&self, channel: &str) -> usize {
        if self.lifecycle != Lifecycle::Ready {
            return 0;
        }
        self.execution_capacity().max(usize::from(
            self.requests
                .pending
                .values()
                .any(|pending| pending.execution && pending.channel.as_deref() == Some(channel)),
        ))
    }

    /// Queue a complete immutable command. Its terminal, not sending, establishes outcome.
    pub fn request(&mut self, command: Value, channel: Option<&str>) -> Result<String, String> {
        self.try_request(command, channel)?
            .ok_or_else(|| "TomoJAX is still receiving earlier requests. Try again".into())
    }

    /// Send `command` and return its request id, or `None` while the line to TomoJAX is
    /// still full of earlier requests, so the caller can send it again later. Every other
    /// refusal is an error.
    pub fn try_request(
        &mut self,
        command: Value,
        channel: Option<&str>,
    ) -> Result<Option<String>, String> {
        let tag = command
            .get("type")
            .and_then(Value::as_str)
            .ok_or("A command needs its type tag")?;
        let shutdown = tag == "shutdown";
        if self.lifecycle != Lifecycle::Ready
            && !(shutdown && self.lifecycle == Lifecycle::Starting)
        {
            return Err("TomoJAX isn't accepting work right now".into());
        }
        if let Some(ready) = &self.ready
            && !ready
                .capabilities
                .iter()
                .chain(self.executor.iter().flat_map(|e| &e.capabilities))
                .any(|c| c == tag)
        {
            return Err(format!("This version of TomoJAX can't run {tag}"));
        }
        if channel.is_some_and(|name| name.is_empty() || name.len() > 256) {
            return Err("A channel name must contain 1–256 UTF-8 bytes".into());
        }
        let execution = !matches!(
            tag,
            "submit"
                | "series_control"
                | "stage_array_task"
                | "submit_array"
                | "job"
                | "jobs"
                | "job_control"
                | "stored"
                | "fetch"
                | "describe"
                | "devices"
                | "session_startup"
                | "status"
                | "control"
                | "close"
                | "release"
                | "shutdown"
        );
        if execution
            && channel.map_or_else(
                || self.execution_capacity(),
                |name| self.channel_capacity(name),
            ) == 0
        {
            return Err("TomoJAX has too much work waiting. Wait for a job to finish".into());
        }
        let read = matches!(tag, "fetch" | "job" | "jobs");
        if !read && !shutdown && self.requests.next >= 99000 {
            return Err("Restart Studio before queueing more work".into());
        }
        let id = if read {
            self.requests.reads += 1;
            format!("read-{}", self.requests.reads)
        } else {
            self.requests.next += 1;
            format!("studio-{}", self.requests.next)
        };
        let mut line = serde_json::to_vec(&json!({"id":id,"command":command,"channel":channel}))
            .map_err(|e| format!("Could not encode request: {e}"))?;
        if line.len() > REQUEST_BYTES {
            return Err(
                "These settings are too large to send to TomoJAX: they are over 1 MiB".into(),
            );
        }
        line.push(b'\n');
        match self
            .outgoing
            .as_ref()
            .ok_or("The connection to TomoJAX is closed")?
            .try_send(Outgoing::Line(line))
        {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(_)) => return Ok(None),
            Err(mpsc::TrySendError::Disconnected(_)) => {
                return Err("The connection to TomoJAX is closed".into());
            }
        }
        self.requests.pending.insert(
            id.clone(),
            Pending {
                channel: channel.map(str::to_owned),
                revision: None,
                execution,
            },
        );
        if shutdown {
            self.lifecycle = Lifecycle::Stopping;
        }
        Ok(Some(id))
    }

    pub fn control(&mut self, target: &str, action: &str) -> Result<String, String> {
        if !matches!(action, "pause" | "resume" | "cancel") {
            return Err("Control must be pause, resume or cancel".into());
        }
        self.request(
            json!({"type":"control","target":target,"action":action}),
            None,
        )
    }

    pub fn close_handle(&mut self, handle: &str) -> Result<String, String> {
        self.request(json!({"type":"close","handle":handle}), None)
    }

    pub fn shutdown(&mut self) -> Result<String, String> {
        self.request(json!({"type":"shutdown"}), None)
    }

    /// Closing-window path: drain real terminals through EOF before giving up on
    /// a noncooperative kernel. The caller applies these events before flushing
    /// the project; unfinished requests must be recorded as interrupted.
    pub fn drain_shutdown(&mut self, grace: Duration) -> Vec<EngineEvent> {
        let (mut closing, mut events) = self.begin_close(grace);
        loop {
            let (next, done) = self.close_step(&mut closing);
            events.extend(next);
            if done {
                return events;
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    /// Asks the worker to shut down; `close_step` follows it without blocking.
    pub fn begin_close(&mut self, grace: Duration) -> (Closing, Vec<EngineEvent>) {
        let mut events = Vec::new();
        let mut request = None;
        if matches!(self.lifecycle, Lifecycle::Ready | Lifecycle::Starting) {
            match self.shutdown() {
                Ok(id) => request = Some(id),
                Err(error) => events.push(EngineEvent::Problem(format!(
                    "Studio couldn't ask TomoJAX to stop cleanly ({error}), so it stops it now."
                ))),
            }
        }
        let closing = Closing {
            request,
            grace,
            deadline: Instant::now() + grace,
            forced: false,
            saving: false,
            done: self.lifecycle == Lifecycle::Exited,
        };
        (closing, events)
    }

    /// One look at a closing worker: its events, and whether it has gone. A worker saving a
    /// solve's checkpoint gets `CHECKPOINT_GRACE` more; past the deadline it is stopped.
    pub fn close_step(&mut self, closing: &mut Closing) -> (Vec<EngineEvent>, bool) {
        if closing.done {
            return (vec![], true);
        }
        let mut events = self.poll();
        if !closing.forced
            && events.iter().any(|event| {
                matches!(event,
                    EngineEvent::Reply {response: Response::Progress {request, ..}, ..}
                    if Some(request) == closing.request.as_ref()
                )
            })
        {
            closing.request = None;
            closing.saving = true;
            closing.deadline = Instant::now() + crate::protocol::CHECKPOINT_GRACE + closing.grace;
        }
        if events
            .iter()
            .any(|event| matches!(event, EngineEvent::Disconnected { .. }))
        {
            closing.done = true;
            return (events, true);
        }
        if Instant::now() >= closing.deadline {
            if closing.forced {
                events.push(EngineEvent::Problem(
                    "TomoJAX is still stopping. Studio closes without waiting for it.".into(),
                ));
                closing.done = true;
                return (events, true);
            }
            self.abort("TomoJAX couldn't reach a point to stop cleanly in time, so its unfinished work was interrupted");
            closing.forced = true;
            closing.deadline = Instant::now() + Duration::from_secs(1);
        }
        (events, false)
    }

    fn receive(&mut self, response: Response, events: &mut Vec<EngineEvent>) {
        match response {
            Response::Ready(ready) => {
                if self.ready.is_some() || !ready.supported() {
                    self.abort("Unsupported or repeated worker handshake");
                    return;
                }
                self.ready = Some(ready.clone());
                if self.lifecycle == Lifecycle::Starting {
                    self.lifecycle = Lifecycle::Ready;
                    if matches!(ready.peer, Peer::Executor { .. })
                        && ready.capabilities.iter().any(|tag| tag == "describe")
                        && let Err(error) = self.request(json!({"type":"describe"}), None)
                    {
                        self.abort(error);
                    }
                }
                events.push(EngineEvent::Ready(ready));
            }
            Response::Executor(state) => {
                self.catalog = None;
                self.executor = match &state {
                    ExecutorState::Ready(executor) if executor.supported() => {
                        Some(executor.clone())
                    }
                    _ => None,
                };
                if self.executor.is_some()
                    && self.lifecycle == Lifecycle::Ready
                    && let Err(error) = self.request(json!({"type":"describe"}), None)
                {
                    events.push(EngineEvent::Problem(format!(
                        "Studio couldn't ask TomoJAX which settings each step takes ({error}), so forms can't check their settings. Restart the session to try again."
                    )));
                }
                events.push(EngineEvent::Reply {
                    response: Response::Executor(state),
                    stale: false,
                });
            }
            response => match self.requests.observe(&response) {
                Ok(stale) => {
                    if let Response::Result {
                        result: ResultValue::Description { parameters },
                        ..
                    } = &response
                    {
                        match SchemaCatalog::new(parameters.clone()) {
                            Ok(catalog) => self.catalog = Some(catalog),
                            Err(error) => {
                                self.abort(error);
                            }
                        }
                    }
                    events.push(EngineEvent::Reply { response, stale });
                }
                Err(error) => {
                    self.abort(error);
                }
            },
        }
    }

    /// Drain without blocking the UI. All terminals survive stale display revisions.
    pub fn poll(&mut self) -> Vec<EngineEvent> {
        let messages: Vec<_> = self
            .incoming
            .as_ref()
            .map(|r| r.try_iter().collect())
            .unwrap_or_default();
        let mut events = Vec::with_capacity(messages.len());
        for message in messages {
            match message {
                Incoming::Response(response) => self.receive(*response, &mut events),
                Incoming::Diagnostic(message) => {
                    self.said = Some(message.clone());
                    events.push(EngineEvent::Diagnostic(message));
                }
                Incoming::Fault(message) => {
                    self.abort(message);
                }
                Incoming::Exited { code, description } => {
                    let normal = self.lifecycle == Lifecycle::Stopping && code == Some(0);
                    let reason = match &self.lifecycle {
                        Lifecycle::Failed(message) => message.clone(),
                        _ if normal => "TomoJAX shut down cleanly".into(),
                        _ => match &self.said {
                            Some(said) => format!(
                                "TomoJAX disconnected ({description}). It last said: {said}. Check which results were saved before you retry"
                            ),
                            None => format!(
                                "TomoJAX disconnected ({description}); check which results were saved before you retry"
                            ),
                        },
                    };
                    self.lifecycle = if normal {
                        Lifecycle::Exited
                    } else {
                        Lifecycle::Failed(reason.clone())
                    };
                    let unfinished = self.requests.pending.drain().map(|(id, _)| id).collect();
                    events.push(EngineEvent::Disconnected {
                        code,
                        reason,
                        unfinished,
                    });
                }
            }
        }
        events
    }
}

fn read_worker(
    output: impl Read,
    incoming: mpsc::SyncSender<Incoming>,
    credits: mpsc::SyncSender<Outgoing>,
    stop: mpsc::Sender<()>,
    wake: Wake,
    files: FileReads,
) {
    let mut wire = crate::pixels::wire::WireReader::new(BufReader::new(output));
    loop {
        let message = match wire.next_with_files(
            |flow| {
                let mut line = serde_json::to_vec(&flow).map_err(|e| e.to_string())?;
                line.push(b'\n');
                credits
                    .send(Outgoing::Line(line))
                    .map_err(|e| e.to_string())
            },
            |id, block| files.download_block(id, block),
        ) {
            Ok(Some(response)) => match files.route(response) {
                Some(response) => Incoming::Response(Box::new(response)),
                None => continue,
            },
            Ok(None) => break,
            Err(error) => Incoming::Fault(error),
        };
        let failed = matches!(message, Incoming::Fault(_));
        if incoming.send(message).is_err() {
            break;
        }
        wake();
        if failed {
            let _ = stop.send(());
            break;
        }
    }
    files.close();
}
fn read_diagnostics(errors: impl Read, incoming: mpsc::SyncSender<Incoming>, wake: Wake) {
    let mut buffered = BufReader::new(errors);
    loop {
        let mut line = Vec::new();
        match buffered.by_ref().take(65536).read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                let message = String::from_utf8_lossy(&line).trim_end().to_owned();
                if !message.is_empty() {
                    if incoming.send(Incoming::Diagnostic(message)).is_err() {
                        break;
                    }
                    wake();
                }
            }
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // Graceful application close calls shutdown() and keeps polling. A lost
        // window or panic must still reap the child; dropping the receiver first
        // unblocks bounded output writers before joining the supervisor.
        self.files.close();
        self.incoming.take();
        self.outgoing.take();
        let _ = self.terminate.send(());
        if let Some(supervisor) = self.supervisor.take() {
            let _ = supervisor.join();
        }
    }
}

/// What a test engine has sent to its worker.
#[cfg(any(test, feature = "test-support"))]
pub struct Sent(mpsc::Receiver<Outgoing>);

#[cfg(any(test, feature = "test-support"))]
impl Sent {
    /// The request envelopes sent since the last look.
    pub fn envelopes(&self) -> Vec<Value> {
        self.0
            .try_iter()
            .filter_map(|outgoing| match outgoing {
                Outgoing::Line(line) => serde_json::from_slice(&line).ok(),
                Outgoing::Close => None,
            })
            .collect()
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Engine {
    /// A ready engine with no worker behind it, for tests: its line to the worker holds
    /// `capacity` requests until the test reads them with [`Sent::envelopes`].
    pub fn connected(ready: Option<Ready>, capacity: usize) -> std::io::Result<(Self, Sent)> {
        let (outgoing, received) = mpsc::sync_channel(capacity);
        let (terminate, _) = mpsc::channel();
        let engine = Engine {
            lifecycle: Lifecycle::Ready,
            ready,
            executor: None,
            catalog: None,
            requests: Requests::default(),
            files: FileReads::new(outgoing.clone()),
            incoming: None,
            outgoing: Some(outgoing),
            terminate,
            supervisor: None,
            said: None,
            _workspace: tempfile::tempdir()?,
        };
        Ok((engine, Sent(received)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reply(id: &str, revision: u64) -> Response {
        serde_json::from_value(json!({"type":"result","request":id,
            "channel":{"name":"plane","revision":revision},"result":{"type":"ack"}}))
        .unwrap()
    }

    #[test]
    fn rejected_replacement_does_not_advance_channel_and_old_terminals_remain_correlated() {
        let mut requests = Requests::default();
        for id in ["old", "replacement", "new"] {
            requests.pending.insert(
                id.into(),
                Pending {
                    channel: Some("plane".into()),
                    revision: None,
                    execution: true,
                },
            );
        }
        let rejection = Response::ProtocolError {
            kind: "invalid_request".into(),
            message: "invalid parameter".into(),
            request: Some("replacement".into()),
        };
        assert!(!requests.observe(&rejection).unwrap());
        assert!(requests.revisions.is_empty());
        assert!(!requests.observe(&reply("new", 2)).unwrap());
        assert!(requests.observe(&reply("old", 1)).unwrap());
        assert!(requests.pending.is_empty());
        assert!(requests.observe(&reply("old", 1)).is_err());
    }

    #[test]
    fn mismatched_response_channel_cannot_complete_another_job() {
        let mut requests = Requests::default();
        requests.pending.insert(
            "job".into(),
            Pending {
                channel: None,
                revision: None,
                execution: true,
            },
        );
        assert!(requests.observe(&reply("job", 1)).is_err());
        assert!(requests.pending.contains_key("job"));
    }

    #[test]
    fn a_full_execution_queue_still_admits_replacement_on_its_existing_channel() {
        let (mut engine, sent) = Engine::connected(None, 2).unwrap();
        for index in 0..EXECUTION_LIMIT {
            engine.requests.pending.insert(
                format!("queued-{index}"),
                Pending {
                    channel: (index == 0).then(|| "preview.slice".into()),
                    revision: (index == 0).then_some(1),
                    execution: true,
                },
            );
        }
        let command = json!({"type":"slice","source":{"type":"member","handle":"scan","member":"self"},"axis":"z","index":1});
        assert_eq!(engine.execution_capacity(), 0);
        assert!(engine.request(command.clone(), None).is_err());
        assert!(
            engine
                .request(command.clone(), Some("preview.other"))
                .is_err()
        );
        let replacement = engine.request(command, Some("preview.slice")).unwrap();
        let envelopes = sent.envelopes();
        assert_eq!(envelopes.len(), 1);
        assert_eq!(envelopes[0]["id"], replacement);
        assert_eq!(envelopes[0]["channel"], "preview.slice");
        assert_eq!(engine.execution_capacity(), 0);
    }

    #[test]
    fn a_worker_that_crashes_is_reported_with_the_last_line_it_wrote() {
        let (mut engine, _sent) = Engine::connected(None, 2).unwrap();
        let (send, incoming) = mpsc::sync_channel(4);
        engine.incoming = Some(incoming);
        send.send(Incoming::Diagnostic(
            "MemoryError: cannot allocate 8 GiB".into(),
        ))
        .unwrap();
        send.send(Incoming::Exited {
            code: Some(1),
            description: "exit status: 1".into(),
        })
        .unwrap();
        let reason = engine
            .poll()
            .into_iter()
            .find_map(|event| match event {
                EngineEvent::Disconnected { reason, .. } => Some(reason),
                _ => None,
            })
            .unwrap();
        assert!(
            reason.contains("It last said: MemoryError: cannot allocate 8 GiB"),
            "{reason}"
        );
    }

    #[test]
    fn an_executor_whose_settings_cannot_be_asked_for_is_a_problem_the_person_sees() {
        let (mut engine, _sent) = Engine::connected(None, 2).unwrap();
        engine.outgoing = None;
        let executor = serde_json::from_value(json!({"type":"ready","protocol":1,"progress":2,"versions":{"tomojax":"t","jax":"j"},"capabilities":[],"devices":[]})).unwrap();
        let mut events = Vec::new();
        engine.receive(
            Response::Executor(crate::protocol::ExecutorState::Ready(executor)),
            &mut events,
        );
        let problem = events
            .iter()
            .find_map(|event| match event {
                EngineEvent::Problem(problem) => Some(problem),
                _ => None,
            })
            .unwrap();
        assert!(problem.contains("Restart the session"), "{problem}");
    }
}
