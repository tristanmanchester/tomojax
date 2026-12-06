//! A ready engine with no worker behind it, for tests here and in other crates.
use super::*;

/// What a test engine has sent to its worker.
pub struct Sent(mpsc::Receiver<Outgoing>);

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
