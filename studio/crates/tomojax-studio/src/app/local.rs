//! File work has its own cancellation and lifetime, independent of the JAX worker.
use super::*;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::thread::JoinHandle;

pub(super) const CANCELED: &str = "Canceled";
pub(super) type Cancellation = Arc<AtomicBool>;

pub(super) struct LocalTask {
    pub job: Option<String>,
    label: Option<String>,
    pub canceled: Cancellation,
    pub thread: JoinHandle<()>,
}

pub(super) enum LocalEvent {
    SeriesThumbnail(String, Option<rune::Pixels>),
    Resources(Result<(studio_core::resources::Site, Vec<String>, Vec<String>), String>),
    SessionAllocation(Result<(Vec<String>, Result<(), String>), String>),
    Identity(Result<(), String>),
    Stack(String, u64, Result<local::HeaderMetadata, String>),
    FilePanel(files::FileReply),
    Copied {
        asset: Asset,
        result: Result<PathBuf, String>,
        /// The selection when the copy started; the copy opens only if it stands.
        selection: Vec<String>,
    },
    Persisted {
        job: String,
        asset: Asset,
        artifacts: Vec<String>,
        handle: Option<String>,
        result: Result<(), String>,
    },
    Metadata {
        inspect_if_unknown: bool,
        intent: u64,
        asset: String,
        result: Result<Option<local::HeaderMetadata>, String>,
    },
    Exported {
        job: String,
        result: Result<(), String>,
    },
}

pub(super) struct LocalMessage {
    pub task: String,
    pub epoch: u64,
    pub event: LocalEvent,
}

impl AppState {
    pub(crate) fn file_activity(&self) -> Vec<(&str, &str, Option<crate::progress::TaskProgress>)> {
        let files = self.engine.as_ref().map(Engine::files);
        let mut rows: Vec<_> = self
            .local_tasks
            .iter()
            .filter_map(|(id, task)| {
                let label = task.label.as_deref()?;
                let progress = files
                    .as_ref()
                    .and_then(|f| f.current_progress(&task.canceled));
                Some((id.as_str(), label, progress))
            })
            .collect();
        rows.sort_unstable_by(|a, b| (a.1, a.0).cmp(&(b.1, b.0)));
        rows
    }

    pub(super) fn cancel_file_task(&self, id: &str) {
        if let Some(task) = self.local_tasks.get(id) {
            task.canceled.store(true, Ordering::Release);
        }
    }

    pub(super) fn file_reads(&mut self) -> Option<studio_core::engine::FileReads> {
        if self.engine.is_none() {
            self.start_engine();
        }
        self.engine.as_ref().map(Engine::files)
    }

    pub(super) fn spawn_local(
        &mut self,
        job: Option<String>,
        work: impl FnOnce(Cancellation) -> LocalEvent + Send + 'static,
    ) {
        self.start_local(job, None, work);
    }

    pub(super) fn start_local(
        &mut self,
        job: Option<String>,
        label: Option<String>,
        work: impl FnOnce(Cancellation) -> LocalEvent + Send + 'static,
    ) {
        let task = project::new_id("io");
        let canceled = Arc::new(AtomicBool::new(false));
        let token = canceled.clone();
        let send = self.local_send.clone();
        let wake = self.wake.clone();
        let id = task.clone();
        let epoch = self.connection_epoch;
        let thread = std::thread::spawn(move || {
            let event = work(token);
            let _ = send.send(LocalMessage {
                task: id,
                event,
                epoch,
            });
            wake();
        });
        self.local_tasks.insert(
            task,
            LocalTask {
                job,
                label,
                canceled,
                thread,
            },
        );
    }

    pub(super) fn finish_local(&mut self, id: &str) {
        if let Some(task) = self.local_tasks.remove(id) {
            let _ = task.thread.join();
        }
    }

    pub(super) fn cancel_local(&mut self, job: &str) -> bool {
        let mut found = false;
        for task in self
            .local_tasks
            .values()
            .filter(|task| task.job.as_deref() == Some(job))
        {
            task.canceled.store(true, Ordering::Release);
            found = true;
        }
        found
    }

    pub(super) fn local_job(&self, job: &str) -> bool {
        self.local_tasks
            .values()
            .any(|task| task.job.as_deref() == Some(job))
    }

    pub(super) fn stop_local_tasks(&mut self) {
        for task in self.local_tasks.values() {
            task.canceled.store(true, Ordering::Release);
        }
        for (_, task) in self.local_tasks.drain() {
            let _ = task.thread.join();
        }
    }
}

pub(super) fn check_cancel(canceled: &AtomicBool) -> Result<(), String> {
    if canceled.load(Ordering::Acquire) {
        Err(CANCELED.into())
    } else {
        Ok(())
    }
}

pub(super) fn copy(
    files: Option<studio_core::engine::FileReads>,
    destination: &Path,
    sources: Vec<Value>,
    documents: Value,
    canceled: &Cancellation,
) -> Result<(), String> {
    check_cancel(canceled)?;
    let result = files.ok_or("Lost the connection to the files. Reconnect, then try again.")?.request_cancelable(
        json!({"type":"copy","destination":destination,"sources":sources,"documents":documents}),
        canceled,
    );
    result.map(|_| ()).map_err(|error| {
        if canceled.load(Ordering::Acquire) {
            CANCELED.into()
        } else {
            error
        }
    })
}

pub(super) type HeaderMetadata = (
    String,
    std::collections::BTreeMap<String, crate::protocol::ArrayDescriptor>,
    Value,
);

pub(super) fn stored(
    files: Option<studio_core::engine::FileReads>,
    path: &Path,
    sample_cache: Option<&Path>,
    inspection: Option<&Value>,
    canceled: &Cancellation,
) -> Result<Option<HeaderMetadata>, String> {
    let files = files.ok_or("Lost the connection to the files. Reconnect, then try again.")?;
    let mut command = json!({"type":"stored","path":path});
    if let Some(report) = inspection {
        command["inspection"] = report.clone();
    }
    let read = |command| {
        check_cancel(canceled)?;
        let result = files.request_cancelable(command, canceled);
        check_cancel(canceled)?;
        result
    };
    let mut reply = read(command)?;
    // An image stack shows a sample while its question is answered.
    if let Some(sample_cache) = sample_cache
        && matches!(&reply, ResultValue::Stored {kind:Some(kind),..} if kind == "image_stack")
    {
        reply = read(
            json!({"type":"read_image_stack","path":path,"cache":sample_cache,"settings":{"sample":true}}),
        )?;
    }
    let ResultValue::Stored {
        kind,
        arrays,
        report,
    } = reply
    else {
        return Err("Expected stored metadata".into());
    };
    Ok(kind.map(|k| (k, arrays, report)))
}

/// Copies a chosen input into `inputs` and returns the copy to open. A header
/// file brings its folder, whose frames it reads. An HDF5 file that reads data
/// from other files can't be copied: its links would still reach the originals.
pub(super) fn copy_acquisition(
    files: Option<studio_core::engine::FileReads>,
    path: &Path,
    folder: bool,
    inputs: &Path,
    canceled: &Cancellation,
) -> Result<PathBuf, String> {
    let name = path.file_name().ok_or("Missing acquisition name")?;
    let source = if !folder && !project::holds_whole_acquisition(path) {
        path.parent().ok_or("Missing acquisition folder")?
    } else {
        path
    };
    let source_name = source
        .file_name()
        .ok_or("Missing acquisition folder name")?;
    let destination = inputs;
    local::copy(
        files,
        destination,
        vec![json!({"path":source,"name":source_name.to_string_lossy()})],
        json!({}),
        canceled,
    )?;
    let copy = destination.join(source_name);
    Ok(if source == path {
        copy
    } else {
        copy.join(name)
    })
}
