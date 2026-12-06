//! Scans a form opens in the worker to check its settings against, and the worker handles
//! and artifacts Studio has finished with, closed or released once nothing on screen reads
//! them.
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use serde_json::{Value, json};

use crate::engine::{Engine, Lifecycle};
use crate::project::CapturedInput;
use crate::protocol::{Output, Product, Progress, Response, ResultValue, Storage};

enum State {
    Waiting,
    Opening(String),
    Ready(Box<Output>),
    Failed(String),
}

struct Source {
    input: CapturedInput,
    state: State,
    touched: u64,
}

/// What a request in flight is for.
enum Pending {
    /// Opening the source with this key.
    Open(String),
    /// Closing a handle or releasing an artifact.
    Cleanup,
}

#[derive(Default)]
pub struct Opened {
    sources: BTreeMap<String, Source>,
    clock: u64,
    /// Artifacts and the handle that owns them, waiting until nothing reads them.
    retired: Vec<(BTreeSet<String>, Option<String>)>,
    commands: VecDeque<Value>,
    pending: HashMap<String, Pending>,
}

fn key(input: &CapturedInput) -> Result<String, String> {
    let bytes = serde_json::to_vec(input).map_err(|error| error.to_string())?;
    Ok(blake3::hash(&bytes).to_hex().to_string())
}

impl Opened {
    /// Open `input` in the worker unless it is open or opening already.
    pub fn ensure(&mut self, input: CapturedInput) -> Result<(), String> {
        let key = key(&input)?;
        self.clock += 1;
        let clock = self.clock;
        self.sources
            .entry(key)
            .or_insert(Source {
                input,
                state: State::Waiting,
                touched: clock,
            })
            .touched = clock;
        Ok(())
    }

    /// The opened scan, once open; an error when it could not be opened.
    pub fn product(&self, input: &CapturedInput) -> Result<Option<&Product>, String> {
        match self.sources.get(&key(input)?).map(|source| &source.state) {
            Some(State::Ready(output)) => Ok(Some(&output.value)),
            Some(State::Failed(error)) => Err(error.clone()),
            _ => Ok(None),
        }
    }

    /// The opened scan as an operation's source.
    pub fn source_ref(&self, input: &CapturedInput) -> Result<Option<Storage>, String> {
        let Some(product) = self.product(input)? else {
            return Ok(None);
        };
        if let Some(source) = product.scan_source() {
            return Ok(Some(source));
        }
        if let Product::Frames { handle, .. } = product {
            return Ok(Some(Storage::Member {
                handle: handle.clone(),
                member: "self".into(),
            }));
        }
        Err(
            "This result has no source scan. Select its original acquisition for processing."
                .into(),
        )
    }

    /// Whether a scan is still being opened.
    pub fn opening(&self) -> bool {
        self.sources
            .values()
            .any(|s| matches!(s.state, State::Waiting | State::Opening(_)))
    }

    /// Close `handle`, or release `artifacts` when there is no handle, once unused.
    pub fn retire(&mut self, artifacts: BTreeSet<String>, handle: Option<String>) {
        if !artifacts.is_empty() || handle.is_some() {
            self.retired.push((artifacts, handle));
        }
    }

    fn retire_output(&mut self, output: Box<Output>) {
        let artifacts = output
            .value
            .arrays()
            .into_iter()
            .chain(output.info.arrays.values())
            .flat_map(|array| array.artifacts().map(str::to_owned))
            .collect();
        self.retire(artifacts, output.value.handle().map(str::to_owned));
    }

    /// Open what is waiting, keep the two most recently used scans besides, and close or
    /// release what nothing uses any more. Returns why a close or release TomoJAX refused
    /// could not be sent; it is not tried again.
    pub fn poll(
        &mut self,
        engine: &mut Engine,
        in_use: impl Fn(&BTreeSet<String>) -> bool,
    ) -> Option<String> {
        let mut idle: Vec<_> = self
            .sources
            .iter()
            .map(|(key, source)| (source.touched, key.clone()))
            .collect();
        idle.sort_unstable();
        let extra = idle.len().saturating_sub(2);
        for (_, key) in idle.into_iter().take(extra) {
            if let Some(source) = self.sources.remove(&key) {
                self.close(source.state);
            }
        }
        for (key, source) in self
            .sources
            .iter_mut()
            .filter(|(_, source)| matches!(source.state, State::Waiting))
        {
            if engine.execution_capacity() == 0 {
                break;
            }
            let mut command = source
                .input
                .open_parameters
                .as_object()
                .cloned()
                .unwrap_or_default();
            command.insert("type".into(), json!("open"));
            command.insert("path".into(), json!(source.input.path));
            command.insert("kind".into(), json!(source.input.kind));
            match engine.try_request(Value::Object(command), Some(&format!("source.{key}"))) {
                Ok(Some(id)) => {
                    source.state = State::Opening(id.clone());
                    self.pending.insert(id, Pending::Open(key.clone()));
                }
                // The line to TomoJAX is full; the next poll sends it.
                Ok(None) => break,
                Err(error) => source.state = State::Failed(error),
            }
        }
        let mut remaining = Vec::new();
        for (artifacts, handle) in self.retired.drain(..) {
            if in_use(&artifacts) {
                remaining.push((artifacts, handle));
            } else if let Some(handle) = handle {
                self.commands
                    .push_back(json!({"type": "close", "handle": handle}));
            } else {
                for artifact in artifacts {
                    self.commands
                        .push_back(json!({"type": "release", "artifact": artifact}));
                }
            }
        }
        self.retired = remaining;
        // Until TomoJAX takes work again; a new worker session starts with none of these.
        if engine.lifecycle() != &Lifecycle::Ready {
            return None;
        }
        let mut refused = None;
        while let Some(command) = self.commands.pop_front() {
            match engine.try_request(command.clone(), None) {
                Ok(Some(id)) => {
                    self.pending.insert(id, Pending::Cleanup);
                }
                Ok(None) => {
                    self.commands.push_front(command);
                    break;
                }
                Err(error) => {
                    refused.get_or_insert(format!(
                        "Studio couldn't free memory TomoJAX holds for a scan it no longer shows: {error}. Restart the session to free it."
                    ));
                }
            }
        }
        refused
    }

    fn close(&mut self, state: State) {
        match state {
            State::Ready(output) => self.retire_output(output),
            State::Opening(id) => self
                .commands
                .push_back(json!({"type": "control", "target": id, "action": "cancel"})),
            State::Waiting | State::Failed(_) => {}
        }
    }

    /// Take the replies to Studio's own opens, closes and releases; others go back.
    pub fn consume(&mut self, response: Response, stale: bool) -> Option<Response> {
        let Some(request) = response.request().map(str::to_owned) else {
            return Some(response);
        };
        let Some(pending) = self.pending.remove(&request) else {
            return Some(response);
        };
        let terminal = response.terminal();
        if let Pending::Open(key) = &pending {
            let key = key.clone();
            self.opened(&key, &request, response, stale);
        }
        if !terminal {
            self.pending.insert(request, pending);
        }
        None
    }

    fn opened(&mut self, key: &str, request: &str, response: Response, stale: bool) {
        let current = self
            .sources
            .get_mut(key)
            .filter(|source| matches!(&source.state, State::Opening(id) if id == request));
        match (response, current) {
            (
                Response::Result {
                    result: ResultValue::Output(output),
                    ..
                },
                Some(source),
            ) if !stale => {
                if output.value.handle().is_some() {
                    source.state = State::Ready(output);
                } else {
                    source.state =
                        State::Failed("The source did not return a reusable handle".into());
                    self.retire_output(output);
                }
            }
            (
                Response::Result {
                    result: ResultValue::Output(output),
                    ..
                },
                _,
            ) => self.retire_output(output),
            (Response::Error { error, .. }, Some(source)) => {
                source.state = State::Failed(error.message);
            }
            (Response::ProtocolError { message, .. }, Some(source)) => {
                source.state = State::Failed(message);
            }
            (
                Response::Progress {
                    record: Progress::Preview { arrays, .. },
                    ..
                },
                _,
            ) => self.retire(
                arrays
                    .values()
                    .flat_map(|array| array.artifacts().map(str::to_owned))
                    .collect(),
                None,
            ),
            _ => {}
        }
    }

    pub fn has_work(&self) -> bool {
        self.opening()
            || !self.retired.is_empty()
            || !self.commands.is_empty()
            || !self.pending.is_empty()
    }

    /// Close every opened scan: a new project opens its own.
    pub fn reset(&mut self) {
        for source in std::mem::take(&mut self.sources).into_values() {
            self.close(source.state);
        }
    }

    /// Handles and artifacts belong to one worker session; a new one starts with none.
    pub fn disconnected(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_close_tomojax_refuses_is_reported_once_and_not_sent_again() {
        // A worker that predates handle closing refuses the request outright.
        let ready = json!({"type":"ready","protocol":1,"progress":2,"versions":{"tomojax":"t","jax":"j"},"capabilities":["status"],"devices":[]});
        let (mut engine, _sent) =
            Engine::connected(Some(serde_json::from_value(ready).unwrap()), 4).unwrap();
        let mut opened = Opened::default();
        opened.retire(BTreeSet::new(), Some("scan-1".into()));
        let problem = opened.poll(&mut engine, |_| false).unwrap();
        assert!(problem.contains("Restart the session"), "{problem}");
        assert!(problem.contains("can't run close"), "{problem}");
        assert_eq!(opened.poll(&mut engine, |_| false), None);
        assert!(!opened.has_work());
    }

    #[test]
    fn a_close_waits_while_the_line_to_tomojax_is_full_and_goes_once_it_clears() {
        let (mut engine, sent) = Engine::connected(None, 1).unwrap();
        let mut opened = Opened::default();
        opened.retire(BTreeSet::new(), Some("scan-1".into()));
        opened.retire(BTreeSet::new(), Some("scan-2".into()));
        assert_eq!(opened.poll(&mut engine, |_| false), None);
        let first = sent.envelopes();
        assert_eq!(first.len(), 1);
        assert_eq!(first[0]["command"]["handle"], "scan-1");
        assert_eq!(opened.poll(&mut engine, |_| false), None);
        let second = sent.envelopes();
        assert_eq!(second.len(), 1);
        assert_eq!(second[0]["command"]["handle"], "scan-2");
    }
}
