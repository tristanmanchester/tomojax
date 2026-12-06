//! Background file reads share the worker that issued session artifacts.
//! The pipe reader delivers their terminals directly, independently of UI polling.
use super::{Outgoing, Response, ResultValue};
use crate::sync::Locked;
use crate::{
    protocol::Listing,
    transfer::{self, Upload},
    worker_path::WorkerPath,
};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, atomic::AtomicBool, mpsc};

#[derive(Default)]
struct Routes {
    next: u64,
    pending: HashMap<String, mpsc::Sender<Response>>,
    downloads: HashMap<String, Result<Upload, String>>,
    progress: HashMap<String, (Arc<AtomicBool>, crate::progress::JobProgress)>,
    closed: bool,
}

const LOST: &str = "Lost the connection to the files. Reconnect, then try again.";

#[derive(Clone)]
pub struct FileReads {
    routes: Arc<Mutex<Routes>>,
    writer: mpsc::SyncSender<Outgoing>,
}

impl FileReads {
    pub(super) fn new(writer: mpsc::SyncSender<Outgoing>) -> Self {
        Self {
            routes: Arc::default(),
            writer,
        }
    }

    fn send(&self, command: Value) -> Result<(String, mpsc::Receiver<Response>), String> {
        self.start(command, None, None)
    }

    /// Ask the worker to stop request `target`. It waits for room on the line, outside the
    /// routes lock, so a busy line delays it rather than dropping it; nothing waits on its
    /// reply.
    fn cancel(&self, target: &str) -> Result<(), String> {
        let id = {
            let mut routes = self.routes.locked();
            if routes.closed {
                return Err(LOST.into());
            }
            routes.next += 1;
            format!("file-{}", routes.next)
        };
        let command = json!({"type":"control","target":target,"action":"cancel"});
        let mut line =
            serde_json::to_vec(&json!({"id":id, "command":command})).map_err(|e| e.to_string())?;
        line.push(b'\n');
        self.writer
            .send(Outgoing::Line(line))
            .map_err(|_| LOST.to_owned())
    }

    fn start(
        &self,
        command: Value,
        download: Option<Upload>,
        owner: Option<&Arc<AtomicBool>>,
    ) -> Result<(String, mpsc::Receiver<Response>), String> {
        let (send, receive) = mpsc::channel();
        let mut routes = self.routes.locked();
        if routes.closed {
            return Err(LOST.into());
        }
        routes.next += 1;
        let id = format!("file-{}", routes.next);
        let mut line =
            serde_json::to_vec(&json!({"id":id, "command":command})).map_err(|e| e.to_string())?;
        line.push(b'\n');
        // Under the routes lock, waiting for room could hold up the replies that make room.
        self.writer
            .try_send(Outgoing::Line(line))
            .map_err(|e| match e {
                mpsc::TrySendError::Full(_) => {
                    "TomoJAX is still receiving earlier requests. Try again.".to_owned()
                }
                mpsc::TrySendError::Disconnected(_) => LOST.to_owned(),
            })?;
        if let Some(stage) = download {
            routes.downloads.insert(id.clone(), Ok(stage));
        }
        if let Some(owner) = owner {
            routes
                .progress
                .insert(id.clone(), (owner.clone(), Default::default()));
        }
        routes.pending.insert(id.clone(), send);
        Ok((id, receive))
    }

    pub fn request(&self, command: Value) -> Result<ResultValue, String> {
        let (_, receive) = self.send(command)?;
        Self::result(receive.recv().map_err(|_| LOST)?)
    }

    pub fn list(
        &self,
        path: Option<&WorkerPath>,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Listing, String> {
        match self.request(json!({"type":"list","path":path,"after":after,"limit":limit}))? {
            ResultValue::List(list) => Ok(list),
            _ => Err("Expected a file listing".into()),
        }
    }

    /// The members of the HDF5 file at `path` that could not be opened, each with why.
    pub fn unreadable(
        &self,
        path: &WorkerPath,
    ) -> Result<std::collections::BTreeMap<String, String>, String> {
        match self.request(json!({"type":"peek","path":path}))? {
            ResultValue::Peek { unreadable } => Ok(unreadable),
            _ => Err("Expected what the file holds".into()),
        }
    }

    pub fn download(
        &self,
        source: &WorkerPath,
        size: u64,
        destination: &Path,
    ) -> Result<(), String> {
        let stage = Upload::download(destination.into(), size).map_err(|e| e.to_string())?;
        let (id, receive) =
            self.start(json!({"type":"download","path":source}), Some(stage), None)?;
        let terminal = receive.recv();
        let stage = self.routes.locked().downloads.remove(&id);
        let result = Self::result(terminal.map_err(|_| "The file connection closed")?)?;
        let ResultValue::Download { bytes, sha256 } = result else {
            return Err("Expected a download receipt".into());
        };
        stage
            .ok_or("The file connection closed")??
            .finish_download(bytes, sha256)
            .map_err(|e| e.to_string())
    }

    pub(super) fn download_block(&self, id: &str, bytes: &[u8]) -> bool {
        let mut routes = self.routes.locked();
        let Some(stage) = routes.downloads.get_mut(id) else {
            return false;
        };
        if let Ok(file) = stage
            && let Err(error) = file.write(bytes)
        {
            *stage = Err(error.to_string());
        }
        true
    }

    pub fn upload(&self, source: &Path, destination: &WorkerPath) -> Result<(), String> {
        use sha2::{Digest, Sha256};
        use std::io::{Read, Seek};
        let io = |e: std::io::Error| e.to_string();
        let mut file = std::fs::File::open(source).map_err(io)?;
        let meta = file.metadata().map_err(io)?;
        if !meta.is_file() {
            return Err("Choose a regular file to copy".into());
        }
        transfer::check_size(meta.len()).map_err(|e| e.to_string())?;
        let mut hash = Sha256::new();
        let read = std::io::copy(&mut (&mut file).take(meta.len() + 1), &mut hash).map_err(io)?;
        if read != meta.len() {
            return Err("The source changed during the copy".into());
        }
        file.rewind().map_err(io)?;
        let (id, receive) = self.send(json!({"type":"upload","path":destination,"bytes":read,"sha256":format!("{:x}",hash.finalize())}))?;
        let send = || -> Result<(), String> {
            let mut left = read;
            let mut data = vec![0u8; 64 << 10];
            while left > 0 {
                if let Ok(reply) = receive.try_recv() {
                    return Self::result(reply).map(|_| ());
                }
                let n = data.len().min(left as usize);
                file.read_exact(&mut data[..n]).map_err(io)?;
                let mut frame = serde_json::to_vec(&json!({"type":"block","request":id,"bytes":n}))
                    .map_err(|e| e.to_string())?;
                frame.push(b'\n');
                frame.extend_from_slice(&data[..n]);
                self.writer
                    .send(Outgoing::Line(frame))
                    .map_err(|e| e.to_string())?;
                left -= n as u64;
            }
            Self::result(receive.recv().map_err(|_| "The file connection closed")?).map(|_| ())
        };
        let result = {
            let mut send = send;
            send()
        };
        if let Err(error) = result {
            // The worker stops receiving the file; a cancel that can't be sent means the
            // connection, and the upload with it, is gone.
            return Err(match self.cancel(&id) {
                Ok(()) => error,
                Err(lost) => format!("{error}. {lost}"),
            });
        }
        Ok(())
    }

    pub fn request_cancelable(
        &self,
        command: Value,
        canceled: &Arc<AtomicBool>,
    ) -> Result<ResultValue, String> {
        let (id, receive) = self.start(command, None, Some(canceled))?;
        let mut stopping = false;
        loop {
            match receive.recv_timeout(std::time::Duration::from_millis(50)) {
                Ok(response) => return Self::result(response),
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(LOST.into());
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if !stopping && canceled.load(std::sync::atomic::Ordering::Acquire) {
                        self.cancel(&id)?;
                        stopping = true;
                    }
                }
            }
        }
    }

    fn result(response: Response) -> Result<ResultValue, String> {
        match response {
            Response::Result { result, .. } => Ok(result),
            Response::Error { error, .. } => Err(error.message),
            Response::ProtocolError { message, .. } => Err(message),
            _ => Err("Expected a file request terminal".into()),
        }
    }

    pub fn current_progress(
        &self,
        owner: &Arc<AtomicBool>,
    ) -> Option<crate::progress::TaskProgress> {
        self.routes
            .locked()
            .progress
            .values()
            .find(|(token, _)| Arc::ptr_eq(token, owner))
            .and_then(|(_, p)| p.current().cloned())
    }

    pub(super) fn route(&self, response: Response) -> Option<Response> {
        if let Some(id) = response.request()
            && id.starts_with("file-")
        {
            let mut routes = self.routes.locked();
            if let Response::Progress { record, .. } = &response {
                if let Some((_, progress)) = routes.progress.get_mut(id) {
                    progress.apply(id, record);
                }
            } else if response.terminal() {
                routes.progress.remove(id);
                if let Some(send) = routes.pending.remove(id) {
                    let _ = send.send(response);
                }
            }
            return None;
        }
        Some(response)
    }

    pub fn close(&self) {
        let mut routes = self.routes.locked();
        routes.closed = true;
        routes.pending.clear();
        routes.progress.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cancel_waits_for_room_on_a_busy_line_instead_of_being_dropped() {
        let (writer, lines) = mpsc::sync_channel(1);
        let files = FileReads::new(writer);
        let canceled = Arc::new(AtomicBool::new(true));
        let reads = files.clone();
        let read =
            std::thread::spawn(move || reads.request_cancelable(json!({"type":"copy"}), &canceled));
        let line = || match lines.recv_timeout(std::time::Duration::from_secs(5)) {
            Ok(Outgoing::Line(bytes)) => serde_json::from_slice::<Value>(&bytes).unwrap(),
            other => panic!("expected a line, got {}", other.is_ok()),
        };
        // The copy request fills the line, so the cancel that follows it must wait.
        std::thread::sleep(std::time::Duration::from_millis(150));
        let copy = line();
        let cancel = line();
        assert_eq!(cancel["command"]["action"], "cancel");
        assert_eq!(cancel["command"]["target"], copy["id"]);
        files.close();
        drop(lines);
        assert!(read.join().unwrap().is_err());
    }

    #[test]
    fn concurrent_file_reads_keep_their_own_progress_until_the_terminal() {
        let (writer, _reader) = mpsc::sync_channel(4);
        let files = FileReads::new(writer);
        let first = Arc::new(AtomicBool::new(false));
        let second = Arc::new(AtomicBool::new(false));
        let (id, _one) = files
            .start(json!({"type":"copy"}), None, Some(&first))
            .unwrap();
        let (_other, _two) = files
            .start(json!({"type":"copy"}), None, Some(&second))
            .unwrap();
        let started = json!({"type":"progress","request":id,"record":{
            "schema":2,"event":"started","task":1,"time":0.0,"name":"copy",
            "label":"Copying scan files","total":4096,"unit":"bytes"
        }});
        assert!(
            files
                .route(serde_json::from_value(started).unwrap())
                .is_none()
        );
        assert_eq!(files.current_progress(&first).unwrap().total, Some(4096));
        assert!(files.current_progress(&second).is_none());
        let end = json!({"type":"result","request":id,"result":{"type":"ack"}});
        assert!(files.route(serde_json::from_value(end).unwrap()).is_none());
        assert!(files.current_progress(&first).is_none());
    }
}
