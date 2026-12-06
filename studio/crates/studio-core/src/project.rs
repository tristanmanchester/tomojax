//! Durable project state. Worker handles are deliberately absent from this file.
//!
//! A submission captures its input paths and parameters once. Session handles are
//! resolved by the scheduler; changing a form or relinking an asset cannot silently
//! change an already submitted job.
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::protocol::{ArrayDescriptor, Provenance};
use crate::sync::Locked;
use crate::worker_path::WorkerPath;
pub use job::Job;
mod files;
mod job;
mod manifest;
pub mod receipt;
pub mod script;
mod status;

pub use files::{holds_whole_acquisition, is_hdf5};
pub use status::JobStatus;

/// The project's own name, from its manifest, without opening the project.
pub fn manifest_name(root: &Path) -> Option<String> {
    let text = std::fs::read_to_string(root.join(MANIFEST)).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    value
        .get("name")?
        .as_str()
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
}

pub const MANIFEST: &str = "project.tomojax.json";

/// The project folder `path` names. Opening accepts the manifest file as well as its
/// folder; a new project's path is always its folder, whatever it is called.
pub fn folder(path: &Path, create: bool) -> &Path {
    match path.parent() {
        Some(parent)
            if !create && path.is_file() && path.file_name().is_some_and(|n| n == MANIFEST) =>
        {
            parent
        }
        _ => path,
    }
}
const LOCK: &str = ".tomojax.lock";
const MAX_MANIFEST_BYTES: u64 = 32 * 1024 * 1024;

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub fn new_id(prefix: &str) -> String {
    let random = rand::random::<u64>();
    format!("{prefix}-{:x}-{random:016x}", now_ms())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Asset {
    pub id: String,
    pub name: String,
    pub kind: String,
    pub path: WorkerPath,
    pub managed: bool,
    pub parent: Option<String>,
    pub created: u64,
    pub simulated: bool,
    pub method: Option<String>,
    #[serde(default)]
    pub arrays: BTreeMap<String, ArrayDescriptor>,
    #[serde(default)]
    pub inspection: Value,
    pub provenance: Option<Provenance>,
    #[serde(default)]
    pub issue: Option<String>,
    #[serde(default)]
    pub open_parameters: Value,
    #[serde(default)]
    pub intent: u64,
    /// The source is a folder (a TIFF stack, frames beside a header), recorded
    /// when it was imported, so a moved one is reconnected by choosing a folder.
    #[serde(default)]
    pub folder: bool,
    /// The recipe this scan's runs use, by id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    /// What describes the scan beyond its file: geometry, flats and darks, a pinned centre.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub load: Value,
    /// For a result, what made it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub made: Option<crate::recipe::record::Record>,
}

impl Asset {
    pub fn input(path: PathBuf, managed: bool) -> Self {
        let folder = path.is_dir();
        Self::at(path.into(), managed, folder)
    }

    pub fn at(path: WorkerPath, managed: bool, folder: bool) -> Self {
        Self {
            id: new_id("scan"),
            name: path
                .lexical()
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into(),
            kind: "scan".into(),
            path,
            managed,
            parent: None,
            created: now_ms(),
            simulated: false,
            method: None,
            arrays: BTreeMap::new(),
            inspection: Value::Null,
            provenance: None,
            issue: None,
            open_parameters: Value::Null,
            intent: 0,
            folder,
            recipe: None,
            load: Value::Null,
            made: None,
        }
    }
    /// Records the kind and arrays a reader found in this asset's file (the
    /// header reader, or the worker's inspection). A worker result keeps the kind
    /// and arrays the worker registered, which know its units and domain (the
    /// file alone can't tell a crop of a reconstruction's scan, or a scan with
    /// poses, from its source); the read only fills in arrays it lacks. Paths
    /// inside the project are stored relative to it.
    /// Keep what a read of the file reported. A file once found to record no geometry still
    /// records none when a later reader leaves the question out, so the geometry stays the
    /// person's to choose rather than falling back to one nobody chose. The header read's map
    /// of which stored frames are projections, flats and darks stays too: TomoJAX's own read
    /// counts them but does not place them.
    pub fn take_inspection(&mut self, mut report: Value) {
        const KEPT: [(&str, &str); 3] = [
            ("loading", "geometry"),
            ("flats_darks", "first_sample"),
            ("flats_darks", "frame_runs"),
        ];
        for (section, key) in KEPT {
            let Some(old) = self.inspection.get(section).and_then(|s| s.get(key)) else {
                continue;
            };
            if old.is_null()
                || report
                    .get(section)
                    .and_then(|s| s.get(key))
                    .is_some_and(|v| !v.is_null())
            {
                continue;
            }
            if let Some(fields) = report.as_object_mut()
                && let Some(part) = fields
                    .entry(section)
                    .or_insert_with(|| Value::Object(Default::default()))
                    .as_object_mut()
            {
                part.insert(key.into(), old.clone());
            }
        }
        self.inspection = report;
    }

    pub fn register_read(
        &mut self,
        kind: &str,
        arrays: BTreeMap<String, ArrayDescriptor>,
        root: &Path,
    ) {
        if !self.is_result() {
            if self
                .provenance
                .as_ref()
                .is_none_or(|p| p.operation != "open")
            {
                self.kind = kind.into();
            }
            self.arrays.clear();
        }
        for (key, mut array) in arrays {
            array.relative_to(root);
            self.arrays.entry(key).or_insert(array);
        }
    }

    /// Points this asset at `path` (stored as the project stores paths). An
    /// import's registration is dropped, to be read again from the new file; a
    /// worker result keeps its registration (no reader can recover it from an
    /// array file), with storage that named the old file now naming the new one.
    pub fn relink(&mut self, path: PathBuf, root: &Path) {
        let resolve = |path: &Path| {
            if path.is_absolute() {
                path.to_owned()
            } else {
                root.join(path)
            }
        };
        self.intent += 1;
        let old = resolve(self.path.lexical());
        let new = resolve(&path);
        // Files that sat beside the old file (a sweep's coordinates) moved with it.
        let (old_folder, new_folder) = (
            old.parent().map(Path::to_owned),
            new.parent().map(Path::to_owned),
        );
        self.path = path.into();

        self.managed = false;
        self.issue = None;
        if !self.is_result() {
            self.arrays.clear();
            return;
        }
        let repoint = |storage: &mut crate::protocol::Storage| {
            if let crate::protocol::Storage::Hdf5 { path, .. }
            | crate::protocol::Storage::Npy { path, .. } = storage
            {
                let stored = resolve(Path::new(path.as_str()));
                let moved = if stored == old {
                    Some(new.clone())
                } else {
                    old_folder
                        .as_ref()
                        .zip(new_folder.as_ref())
                        .and_then(|(from, to)| Some(to.join(stored.strip_prefix(from).ok()?)))
                };
                if let Some(moved) = moved {
                    *path = moved.to_string_lossy().into();
                }
            }
        };
        for array in self.arrays.values_mut() {
            repoint(&mut array.storage);
            for axis in &mut array.axes {
                if let crate::protocol::Coordinates::Coordinates { values } = &mut axis.coordinates
                {
                    repoint(values);
                }
            }
            // Paths inside the project stay relative, so the project can move.
            array.relative_to(root);
        }
    }

    /// What Load changes when opening the scan: its geometry, flats and darks, a pinned
    /// centre, over what the file declares.
    pub fn load_settings(&self) -> Value {
        let mut load = Some(self.load.clone())
            .filter(Value::is_object)
            .unwrap_or_else(|| serde_json::json!({}));
        // An empty geometry type, as 1.0.0rc12 could save, is no choice: the file's stands.
        if load.pointer("/geometry/kind").and_then(Value::as_str) == Some("")
            && let Some(geometry) = load["geometry"].as_object_mut()
        {
            geometry.remove("kind");
            if geometry.is_empty()
                && let Some(load) = load.as_object_mut()
            {
                load.remove("geometry");
            }
        }
        load
    }

    /// How a run opens the scan: the file's open settings with Load's on top.
    pub fn opened(&self) -> Value {
        let mut parameters = self.open_parameters.clone();
        let load = self.load_settings();
        if let Some(load) = load.as_object().filter(|l| !l.is_empty()) {
            if !parameters.is_object() {
                parameters = serde_json::json!({});
            }
            for (key, value) in load {
                // Load's geometry adds to one the file's open settings declare.
                match (value, parameters[key].as_object_mut()) {
                    (Value::Object(fields), Some(declared)) if key == "geometry" => {
                        declared.extend(fields.clone());
                    }
                    _ => parameters[key] = value.clone(),
                }
            }
        }
        parameters
    }

    /// Whether Studio reads this asset's file when its project opens: it has not been read,
    /// or only its headers were. A header read is a copy of what the file says, which a newer
    /// Studio may read more of.
    pub fn header_read_due(&self) -> bool {
        self.arrays.is_empty() || self.inspection["source"] == "header_only"
    }

    pub fn is_result(&self) -> bool {
        self.parent.is_some()
            || self
                .provenance
                .as_ref()
                .is_some_and(|record| record.operation != "open")
    }

    pub fn volume(&self) -> Option<&ArrayDescriptor> {
        ["volume", "phantom", "image"]
            .iter()
            .find_map(|key| self.arrays.get(*key))
    }
    pub fn projections(&self) -> Option<&ArrayDescriptor> {
        self.arrays
            .get("projections")
            .or_else(|| self.arrays.get("counts"))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CapturedInput {
    pub asset: String,
    pub name: String,
    pub path: WorkerPath,
    pub kind: String,
    #[serde(default)]
    pub open_parameters: Value,
    #[serde(default)]
    pub arrays: BTreeMap<String, ArrayDescriptor>,
}

impl CapturedInput {
    /// The asset as a job reads it: its path and array storage made absolute.
    pub fn from_asset(asset: &Asset, root: &Path) -> Self {
        let absolute = |path: &Path| {
            if path.is_absolute() {
                path.to_owned()
            } else {
                root.join(path)
            }
        };
        let mut arrays = asset.arrays.clone();
        let resolve = |storage: &mut crate::protocol::Storage| {
            if let crate::protocol::Storage::Hdf5 { path: stored, .. }
            | crate::protocol::Storage::Npy { path: stored, .. } = storage
            {
                *stored = absolute(Path::new(stored)).to_string_lossy().into();
            }
        };
        for array in arrays.values_mut() {
            resolve(&mut array.storage);
            for axis in &mut array.axes {
                if let crate::protocol::Coordinates::Coordinates { values } = &mut axis.coordinates
                {
                    resolve(values);
                }
            }
        }
        Self {
            asset: asset.id.clone(),
            name: asset.name.clone(),
            kind: asset.kind.clone(),
            path: absolute(asset.path.lexical()).into(),
            open_parameters: asset.open_parameters.clone(),
            arrays,
        }
    }
}

fn compared<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    let ids: Vec<Option<String>> = Deserialize::deserialize(d)?;
    Ok(ids.into_iter().flatten().collect())
}

#[derive(Clone, Debug, Serialize, Deserialize, Default, PartialEq)]
pub struct Workspace {
    pub active: Option<String>,
    pub selected: BTreeSet<String>,
    /// The results compared side by side, in order. A version 3 project saved two places,
    /// either of them empty.
    #[serde(deserialize_with = "compared")]
    pub compare: Vec<String>,
    pub view: String,
    pub workspace: String,
    pub indices: [usize; 3],
    pub projection: usize,
    pub sinogram: usize,
    pub window: Option<[f32; 2]>,
    pub colormap: String,
    pub invert: bool,
    pub camera: [f32; 2],
    #[serde(default)]
    pub opacity_curve: Option<[f32; 3]>,
    #[serde(default)]
    pub brightest: bool,
    #[serde(default)]
    pub only_box: bool,
    pub density: f32,
    #[serde(default)]
    pub threshold: f32,
    pub lighting: f32,
    pub zoom: f32,
    pub pan: [f32; 2],
    /// Zoom and pan each image other than the active one was left at, by asset.
    #[serde(default)]
    pub views: BTreeMap<String, (f32, [f32; 2])>,
    pub operation: String,
    pub parameters: Value,
    #[serde(default)]
    pub draft_edits: BTreeMap<String, String>,
    #[serde(default)]
    pub draft_choices: BTreeMap<String, String>,
    #[serde(default)]
    pub measurements: Vec<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResultsDestination {
    Exact(WorkerPath),
    In { parent: WorkerPath },
}

impl ResultsDestination {
    pub fn path(&self) -> &Path {
        match self {
            Self::Exact(path) | Self::In { parent: path } => path.lexical(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Document {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connection: Option<String>,
    #[serde(default)]
    pub results: Option<WorkerPath>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested_results: Option<ResultsDestination>,
    pub version: u32,
    pub id: String,
    pub name: String,
    pub created: u64,
    pub modified: u64,
    #[serde(default)]
    pub series: Vec<crate::series::Series>,
    pub assets: Vec<Asset>,
    pub jobs: Vec<Job>,
    pub recipes: Vec<crate::recipe::Recipe>,
    #[serde(default)]
    pub runs: Vec<crate::recipe::run::Run>,
    pub workspace: Workspace,
}

impl Document {
    fn new(path: &Path) -> Self {
        Self {
            version: manifest::VERSION,
            results: Some(".".into()),
            requested_results: None,
            connection: None,
            id: new_id("project"),
            name: path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into(),
            created: now_ms(),
            modified: now_ms(),
            series: vec![],
            assets: Vec::new(),
            jobs: Vec::new(),
            recipes: vec![crate::recipe::Recipe::usual()],
            runs: Vec::new(),
            workspace: Workspace::default(),
        }
    }
    pub fn asset(&self, id: &str) -> Option<&Asset> {
        self.assets.iter().find(|a| a.id == id)
    }
    pub fn asset_mut(&mut self, id: &str) -> Option<&mut Asset> {
        self.assets.iter_mut().find(|a| a.id == id)
    }
    pub fn job(&self, id: &str) -> Option<&Job> {
        self.jobs.iter().find(|j| j.id == id)
    }
    pub fn job_mut(&mut self, id: &str) -> Option<&mut Job> {
        self.jobs.iter_mut().find(|j| j.id == id)
    }
    pub fn recover(&mut self) -> usize {
        let mut count = 0;
        for job in &mut self.jobs {
            if job.status.active() && job.script.is_none() {
                job.status = JobStatus::Interrupted;
                job.stage = "Review before resuming".into();
                job.error=Some("Studio closed while it was submitting this job. Check its output folder, then retry it.".into());
                count += 1;
            }
        }
        count
    }
}

struct Snapshot {
    generation: u64,
    bytes: Vec<u8>,
}
#[derive(Debug)]
pub struct SaveAck {
    pub generation: u64,
    pub error: Option<String>,
}

/// One coalescing background writer holds the OS lock for its complete lifetime.
pub struct Project {
    pub root: PathBuf,
    pub document: Document,
    pub generation: u64,
    pub saved_generation: u64,
    pub save_error: Option<String>,
    pending: Arc<Mutex<Option<Snapshot>>>,
    signal: mpsc::Sender<()>,
    completed: mpsc::Receiver<SaveAck>,
    writer: Option<JoinHandle<()>>,
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or("A project manifest needs a parent directory")?;
    // Named after the file it replaces, so folder fingerprints can skip it.
    let mut temp = tempfile::Builder::new()
        .prefix(path.file_name().unwrap_or_default())
        .tempfile_in(parent)
        .map_err(|e| e.to_string())?;
    temp.write_all(bytes)
        .and_then(|()| temp.as_file().sync_all())
        .map_err(|e| e.to_string())?;
    temp.persist(path).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    File::open(parent)
        .and_then(|file| file.sync_all())
        .map_err(|e| e.to_string())?;
    Ok(())
}

impl Project {
    pub fn open(path: &Path, create: bool) -> Result<Self, String> {
        Self::open_on(path, create, None)
    }

    pub fn open_on(path: &Path, create: bool, connection: Option<String>) -> Result<Self, String> {
        let path = folder(path, create);
        if create {
            fs::create_dir_all(path).map_err(|e| e.to_string())?;
        }
        let root = fs::canonicalize(path)
            .map_err(|e| format!("Could not open project {}: {e}", path.display()))?;
        let manifest = root.join(MANIFEST);
        if create && manifest.exists() {
            return Err("This directory already contains a project. Open it instead.".into());
        }
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(root.join(LOCK))
            .map_err(|e| e.to_string())?;
        lock.try_lock()
            .map_err(|_| "This project is already open in another TomoJAX window".to_string())?;
        let mut document = if create {
            let mut doc = Document::new(&root);
            if connection.is_some() {
                doc.connection = connection;
                doc.results = None;
            }
            doc
        } else {
            let size = fs::metadata(&manifest)
                .map_err(|e| format!("No TomoJAX project in {}: {e}", root.display()))?
                .len();
            if size > MAX_MANIFEST_BYTES {
                return Err("The project file is larger than 32 MiB".into());
            }
            let value =
                serde_json::from_slice::<Value>(&fs::read(&manifest).map_err(|e| e.to_string())?)
                    .map_err(|e| format!("The project file is damaged: {e}"))?;
            manifest::upgrade(value)?
        };
        manifest::validate_document(&document)?;
        document.recover();
        if document.connection.is_none() {
            Self::prepare_local_folders(document.data_root(&root))?;
        } else if document
            .results
            .as_ref()
            .is_some_and(|p| !p.lexical().is_absolute())
        {
            return Err("Enter the results folder as a full path, starting with /".into());
        }
        if create {
            atomic_write(
                &manifest,
                &serde_json::to_vec_pretty(&document).map_err(|e| e.to_string())?,
            )?;
        }
        let pending = Arc::new(Mutex::new(None::<Snapshot>));
        let writer_pending = pending.clone();
        let (signal, work) = mpsc::channel();
        let (ack, completed) = mpsc::channel();
        let writer = thread::spawn(move || {
            loop {
                let closed = work.recv().is_err();
                while work.try_recv().is_ok() {}
                let snapshot = writer_pending.locked().take();
                if let Some(snapshot) = snapshot {
                    let error = atomic_write(&manifest, &snapshot.bytes).err();
                    let _ = ack.send(SaveAck {
                        generation: snapshot.generation,
                        error,
                    });
                }
                if closed {
                    break;
                }
            }
            // A concurrently forked child can retain this file description until exec.
            let _ = lock.unlock();
        });
        let mut project = Self {
            root,
            document,
            generation: 0,
            saved_generation: 0,
            save_error: None,
            pending,
            signal,
            completed,
            writer: Some(writer),
        };
        project.changed()?;
        Ok(project)
    }
    pub fn prepare_local_folders(root: &Path) -> Result<(), String> {
        for directory in ["derived", "inputs", "cache", "kept", "jobs"] {
            fs::create_dir_all(root.join(directory)).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Base for stored paths. By default a local project's data moves with its manifest.
    pub fn data_root(&self) -> &Path {
        self.document.data_root(&self.root)
    }

    pub fn resolve(&self, path: &WorkerPath) -> WorkerPath {
        self.resolve_storage(path.lexical()).into()
    }
    pub fn resolve_storage(&self, path: &Path) -> PathBuf {
        if path.is_absolute() {
            path.into()
        } else {
            self.data_root().join(path)
        }
    }
    pub fn stored_path(&self, path: &Path) -> WorkerPath {
        path.strip_prefix(self.data_root()).unwrap_or(path).into()
    }
    pub fn missing_local_asset(&self, asset: &Asset) -> bool {
        self.document.connection.is_none() && !self.resolve(&asset.path).lexical().exists()
    }
    pub fn capture(&self, id: &str) -> Result<CapturedInput, String> {
        let asset = self
            .document
            .asset(id)
            .ok_or("The selected scan or result is no longer in the project")?;
        Ok(CapturedInput::from_asset(asset, self.data_root()))
    }
    pub fn changed(&mut self) -> Result<(), String> {
        self.document.modified = now_ms();
        self.save_error = None;
        self.generation += 1;
        let bytes = match serde_json::to_vec_pretty(&self.document) {
            Ok(bytes) => bytes,
            Err(error) => {
                let error = error.to_string();
                self.save_error = Some(error.clone());
                return Err(error);
            }
        };
        if bytes.len() as u64 > MAX_MANIFEST_BYTES {
            let error = "The project file would be larger than 32 MiB, so the latest changes aren't saved. The last saved version is unchanged.".to_owned();
            self.save_error = Some(error.clone());
            return Err(error);
        }
        *self.pending.locked() = Some(Snapshot {
            generation: self.generation,
            bytes,
        });
        self.signal
            .send(())
            .map_err(|_| "Studio can no longer save the project".to_string())
    }
    pub fn poll(&mut self) -> bool {
        let mut changed = false;
        while let Ok(ack) = self.completed.try_recv() {
            changed = true;
            self.apply(ack);
        }
        changed
    }
    /// Only the latest generation's acknowledgment decides the save error. An
    /// older valid write must not erase a newer serialization/size error whose
    /// snapshot was withheld, and an older failure must not fail a newer
    /// snapshot that the writer still holds or has already saved.
    fn apply(&mut self, ack: SaveAck) {
        if ack.error.is_none() {
            self.saved_generation = self.saved_generation.max(ack.generation);
        }
        if ack.generation == self.generation {
            self.save_error = ack.error;
        }
    }
    pub fn dirty(&self) -> bool {
        self.generation > self.saved_generation
    }
    /// Wait until the latest generation is on disk or has failed. Without a
    /// save error, `changed` handed that generation to the writer, so its
    /// acknowledgment is still to come.
    pub fn flush(&mut self) -> Result<(), String> {
        while self.save_error.is_none() && self.dirty() {
            let ack = self
                .completed
                .recv()
                .map_err(|_| "Studio can no longer save the project".to_string())?;
            self.apply(ack);
        }
        match &self.save_error {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = self.flush();
        let (replacement, _) = mpsc::channel();
        drop(std::mem::replace(&mut self.signal, replacement));
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_recent_project_is_listed_by_its_own_name() {
        let directory = tempfile::tempdir().unwrap();
        assert_eq!(super::manifest_name(directory.path()), None);
        std::fs::write(
            directory.path().join(super::MANIFEST),
            r#"{"version":1,"name":"Shepp review"}"#,
        )
        .unwrap();
        assert_eq!(
            super::manifest_name(directory.path()).as_deref(),
            Some("Shepp review")
        );
    }

    use super::*;
    use serde_json::json;

    #[test]
    fn a_run_retried_submits_the_same_recipe_under_its_new_id() {
        let mut old = Job::new(crate::recipe::RUN, json!({}), vec![]);
        let id = old.id.clone();
        old.script = Some(script::Script {
            lines: vec![
                json!({"id": format!("{id}.open"), "command": {"type": "open", "path": "/scan.nxs"}}),
                json!({"id": format!("{id}.2-align"), "command": {"type": "run", "operation":
                    {"type": "align", "fit": "center", "source":
                        {"type": "member", "handle": format!("{id}.open"), "member": "self"}}}}),
                json!({"id": format!("{id}.3-reconstruct"), "publish": true, "command": {"type": "run",
                    "operation": {"type": "reconstruct", "path": "/results/Centre only.nxs",
                        "source": {"type": "member", "handle": format!("{id}.2-align"), "member": "scan"}}}}),
            ],
            resources: Some(Default::default()),
            seen: Some(4),
            ..Default::default()
        });
        old.planned = vec![crate::recipe::expand::Planned {
            line: format!("{id}.3-reconstruct"),
            key: "k".into(),
            name: "Centre only".into(),
            path: "/results/Centre only.nxs".into(),
            steps: vec![],
            extent: Default::default(),
            stopped_after: None,
            found_by: vec![format!("{id}.2-align")],
            asset: Some("made-before".into()),
        }];
        let new = old.resubmit();
        let script = new.script.as_ref().expect("the recipe's script comes back");
        let text = serde_json::to_string(&script.lines).unwrap();
        assert!(!text.contains(&id), "{text}");
        let same = serde_json::to_string(&old.script.as_ref().unwrap().lines)
            .unwrap()
            .replace(&id, &new.id);
        assert_eq!(text, same);
        assert!(script.resources.is_some() && script.seen.is_none());
        assert_eq!(new.planned[0].line, format!("{}.3-reconstruct", new.id));
        assert_eq!(new.planned[0].found_by, [format!("{}.2-align", new.id)]);
        assert_eq!(new.planned[0].asset, None);
    }

    #[test]
    fn a_file_that_records_no_geometry_keeps_saying_so() {
        let mut scan = Asset::input("raw.nxs".into(), false);
        scan.take_inspection(
            json!({"source": "header_only", "loading": {"geometry": "not_recorded"}}),
        );
        // TomoJAX's own inspection, run later in a session, leaves the question out.
        scan.take_inspection(
            json!({"geometry": {"type": "parallel"}, "loading": {"center": "detector"}}),
        );
        assert_eq!(scan.inspection["loading"]["geometry"], "not_recorded");
        assert_eq!(scan.inspection["loading"]["center"], "detector");
        // Nor does it place the flats and darks the header read found among the frames.
        let mut raw = Asset::input("raw.nxs".into(), false);
        let runs = json!([
            [0, 20, "flat"],
            [20, 1441, "projection"],
            [1461, 20, "dark"]
        ]);
        raw.take_inspection(json!({"flats_darks": {"first_sample": 20, "frame_runs": runs}}));
        raw.take_inspection(json!({"flats_darks": {"flat_count": 20, "dark_count": 20}}));
        assert_eq!(raw.inspection["flats_darks"]["frame_runs"], runs);
        assert_eq!(raw.inspection["flats_darks"]["first_sample"], 20);
        assert_eq!(raw.inspection["flats_darks"]["flat_count"], 20);
        // A file never found to lack one reads as it says.
        let mut saved = Asset::input("saved.nxs".into(), false);
        saved.take_inspection(json!({"geometry": {"type": "parallel"}}));
        assert!(saved.inspection.pointer("/loading/geometry").is_none());
    }

    #[test]
    fn oversized_history_keeps_memory_and_the_last_reopenable_manifest() {
        let directory = tempfile::tempdir().unwrap();
        let mut project = Project::open(directory.path(), true).unwrap();
        project.document.name = "Last valid checkpoint".into();
        project.changed().unwrap();
        let valid_generation = project.generation;
        let mut job = Job::new("align", json!({}), vec![]);
        job.telemetry.notes.push(crate::progress::JobNote {
            request: "alignment".into(),
            task: None,
            time: 1.,
            level: "warning".into(),
            message: "x".repeat(MAX_MANIFEST_BYTES as usize),
        });
        project.document.jobs.push(job);
        assert!(project.changed().unwrap_err().contains("32 MiB"));
        assert_eq!(
            project.document.jobs[0].telemetry.notes[0].message.len(),
            MAX_MANIFEST_BYTES as usize
        );
        let until = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while project.saved_generation < valid_generation {
            project.poll();
            assert!(std::time::Instant::now() < until);
            std::thread::yield_now();
        }
        assert!(
            project.save_error.as_deref().unwrap().contains("32 MiB"),
            "the older successful write must not hide the unsaved-history error"
        );
        assert!(project.dirty());
        assert!(project.flush().is_err());
        drop(project);
        let reopened = Project::open(directory.path(), false).unwrap();
        assert_eq!(reopened.document.name, "Last valid checkpoint");
        assert!(reopened.document.jobs.is_empty());
    }

    #[test]
    #[cfg(unix)]
    fn serialization_failure_cannot_leave_flush_waiting_for_an_unqueued_snapshot() {
        use std::os::unix::ffi::OsStringExt;
        let directory = tempfile::tempdir().unwrap();
        let mut project = Project::open(directory.path(), true).unwrap();
        let invalid_path = PathBuf::from(std::ffi::OsString::from_vec(vec![0xff]));
        project
            .document
            .assets
            .push(Asset::input(invalid_path, false));
        assert!(project.changed().is_err());
        assert!(project.save_error.is_some());
        assert!(project.flush().is_err());
    }

    /// A version 3 project as Studio 1.0.0rc15 wrote one: a raw scan with its own settings,
    /// one following a saved recipe, a variant of it, and a result its run made.
    fn version_three(dir: &Path) {
        let scan = |id: &str, recipe: serde_json::Value| {
            json!({"id": id, "name": id, "kind": "frames", "path": format!("/data/{id}.nxs"),
                   "managed": false, "parent": null, "created": 1, "simulated": false,
                   "method": null, "provenance": null, "recipe": recipe})
        };
        let edits = json!({"edits": {
            "correct": {"corrections": [{"type": "Rings", "geometry": null, "views": 512}],
                        "epsilon": 1e-6, "flat_weights": "views", "binning": 1},
            "reconstruct": {"method": "fourier"},
            "open": {"geometry": {"detector_center": [1.5, 0.0]}}}});
        let mut variant = scan(
            "variant",
            json!({"edits": {"reconstruct": {"method": "sirt"}}}),
        );
        variant["variant_of"] = json!("result-job-1");
        variant["parent"] = json!("b");
        let result = json!({"id": "result-job-1", "name": "a · Fourier", "kind": "reconstruction",
            "path": "jobs/job-1/result/result.nxs", "managed": true, "parent": "a", "created": 2,
            "simulated": false, "method": "fourier",
            "provenance": {"operation": "reconstruct", "parameters": {}, "inputs": []}});
        let from_variant = json!({"id": "result-job-2", "name": "variant · SIRT", "kind": "reconstruction",
            "path": "jobs/job-2/result/result.nxs", "managed": true, "parent": "variant", "created": 3,
            "simulated": false, "method": "sirt",
            "provenance": {"operation": "reconstruct", "parameters": {}, "inputs": []}});
        let job = json!({"id": "job-1", "name": "Run · a", "operation": "pipeline",
            "parameters": {"steps": [
                {"operation": "correct", "parameters": {"corrections": [{"type": "Rings", "views": 512}]}},
                {"operation": "align", "parameters": {"fit": "center"}},
                {"operation": "reconstruct", "parameters": {"method": "fourier"}}]},
            "inputs": [{"asset": "a", "name": "a", "path": "/data/a.nxs", "kind": "frames", "open_parameters": {}}],
            "recipe_name": "Defaults", "submitted": 1, "started": 10, "finished": 70,
            "status": "completed", "stage": "Done", "error": null, "result": "result-job-1",
            "destination": null, "kept_preview": {"request": "r", "revision": 3},
            "script": {"lines": [], "roles": null, "options": "", "resources": null, "intent": null,
                       "launcher": "slurm", "checkpoint": null, "seen": null, "devices": ["cuda:0"]}});
        let mut doc = serde_json::to_value(Document::new(dir)).unwrap();
        doc["version"] = json!(3);
        doc["assets"] = json!([
            scan("a", edits),
            scan("b", json!({"recipe": "recipe-saved"})),
            variant,
            result,
            from_variant
        ]);
        doc["jobs"] = json!([job]);
        doc["recipes"] = json!([
            {"id": "recipe-saved", "name": "Fast", "operation": "pipeline",
             "parameters": {"align": {"fit": "center"}, "reconstruct": {"method": "fbp"}}},
            {"id": "recipe-one", "name": "Old single", "operation": "reconstruct", "parameters": {}}]);
        doc.as_object_mut().unwrap().remove("runs");
        std::fs::write(dir.join(MANIFEST), doc.to_string()).unwrap();
    }

    #[test]
    fn a_version_three_project_keeps_its_settings_as_recipes() {
        let dir = tempfile::tempdir().unwrap();
        version_three(dir.path());
        let mut project = Project::open(dir.path(), false).unwrap();
        let doc = &project.document;
        assert_eq!(doc.version, 4);
        let recipe = |id: &str| doc.recipes.iter().find(|r| r.id == id).unwrap();
        // The scan's own settings became a recipe of their own; its Load settings stay with it.
        let a = doc.asset("a").unwrap();
        let own = recipe(a.recipe.as_deref().unwrap());
        assert_eq!(own.name, "As for a");
        let ops: Vec<&str> = own.steps.iter().map(|s| s.operation.as_str()).collect();
        assert_eq!(ops, ["flat_dark", "correct.Rings", "align", "reconstruct"]);
        assert_eq!(
            own.steps[0].ways[0].doing,
            crate::recipe::Doing::Settings(
                json!({"epsilon": 1e-6, "flat_weights": "views", "binning": 1})
            )
        );
        assert_eq!(
            own.steps[1].ways[0].doing,
            crate::recipe::Doing::Settings(json!({"geometry": null, "views": 512}))
        );
        assert_eq!(own.steps[3].ways[0].name, "Fourier");
        assert_eq!(a.load, json!({"geometry": {"detector_center": [1.5, 0.0]}}));
        // A scan that followed a saved recipe follows it still, under its old id.
        assert_eq!(
            doc.asset("b").unwrap().recipe.as_deref(),
            Some("recipe-saved")
        );
        assert_eq!(recipe("recipe-saved").name, "Fast");
        // Recipes for a single operation go.
        assert!(doc.recipes.iter().all(|r| r.name != "Old single"));
        // The variant is its scan plus a recipe; what it made belongs to its scan.
        assert!(doc.asset("variant").is_none());
        assert!(doc.recipes.iter().any(|r| r.name == "As for variant"));
        assert_eq!(
            doc.asset("result-job-2").unwrap().parent.as_deref(),
            Some("b")
        );
        // The run's result knows what made it.
        let made = doc.asset("result-job-1").unwrap().made.as_ref().unwrap();
        assert_eq!(made.run_id, "job-1");
        let steps: Vec<(&str, &str)> = made
            .steps
            .iter()
            .map(|s| (s.operation.as_str(), s.way.as_str()))
            .collect();
        assert_eq!(
            steps,
            [
                ("flat_dark", "Flats and darks"),
                ("correct.Rings", "Suppress rings"),
                ("align", "Centre only"),
                ("reconstruct", "Fourier")
            ]
        );
        assert_eq!(made.took, Some(60));
        assert_eq!(made.devices, ["cuda:0"]);
        assert_eq!(made.source.path, "/data/a.nxs");
        // Saved, it opens as version 4 with the same recipes.
        let recipes = doc.recipes.clone();
        project.changed().unwrap();
        project.flush().unwrap();
        drop(project);
        let reopened = Project::open(dir.path(), false).unwrap();
        assert_eq!(reopened.document.recipes, recipes);
    }

    #[test]
    fn an_unknown_version_does_not_open() {
        let dir = tempfile::tempdir().unwrap();
        let mut doc = serde_json::to_value(Document::new(dir.path())).unwrap();
        doc["version"] = json!(2);
        std::fs::write(dir.path().join(MANIFEST), doc.to_string()).unwrap();
        let error = Project::open(dir.path(), false).err().unwrap();
        assert_eq!(error, "This Studio can't open project version 2");
    }

    /// The writer's acknowledgments, as `tests/protocol_model.rs` found them:
    /// generation 1's write failed after generation 2 was queued.
    fn after_acknowledgments(directory: &Path, acks: [SaveAck; 2]) -> Project {
        let (signal, _work) = mpsc::channel();
        let (send, completed) = mpsc::channel();
        for ack in acks {
            send.send(ack).unwrap();
        }
        Project {
            root: directory.into(),
            document: Document::new(directory),
            generation: 2,
            saved_generation: 0,
            save_error: None,
            pending: Arc::default(),
            signal,
            completed,
            writer: None,
        }
    }

    #[test]
    fn an_older_failed_write_does_not_decide_a_newer_generation() {
        let directory = tempfile::tempdir().unwrap();
        let failed = |generation, error: &str| SaveAck {
            generation,
            error: Some(error.into()),
        };
        let saved = SaveAck {
            generation: 2,
            error: None,
        };
        let mut project = after_acknowledgments(directory.path(), [failed(1, "disk full"), saved]);
        assert_eq!(project.flush(), Ok(()));
        assert!(!project.dirty());

        let saved = SaveAck {
            generation: 2,
            error: None,
        };
        let mut project = after_acknowledgments(directory.path(), [failed(1, "disk full"), saved]);
        project.poll();
        assert_eq!(project.save_error, None);
        assert!(!project.dirty());

        let mut project = after_acknowledgments(
            directory.path(),
            [failed(1, "disk full"), failed(2, "read-only")],
        );
        assert_eq!(project.flush(), Err("read-only".into()));
        assert!(project.dirty());
    }

    #[test]
    fn array_paths_inside_the_project_are_stored_relative() {
        let mut descriptor: ArrayDescriptor = serde_json::from_value(json!({
            "shape":[2], "dtype":"<f4", "unit":"1", "domain":"attenuation",
            "storage":{"type":"hdf5","path":"/data/project/inputs/a/scan.h5","dataset":"/data"},
            "axes":[{"name":"z","frame":"sample","unit":"mm","coordinates":{
                "type":"coordinates","values":{"type":"npy","path":"/elsewhere/z.npy"}}}],
            "fixed":[],"columns":[]
        }))
        .unwrap();
        descriptor.relative_to(Path::new("/data/project"));
        let value = serde_json::to_value(&descriptor).unwrap();
        assert_eq!(value["storage"]["path"], "inputs/a/scan.h5");
        assert_eq!(
            value["axes"][0]["coordinates"]["values"]["path"],
            "/elsewhere/z.npy"
        );
    }

    #[test]
    fn saved_job_keeps_task_tree_metric_units_and_warning_notes() {
        let directory = tempfile::tempdir().unwrap();
        let mut project = Project::open(directory.path(), true).unwrap();
        let mut job = Job::new("align", json!({"method":"joint"}), vec![]);
        for value in [
            json!({"event":"started","schema":2,"task":1,"time":0.,"parent":null,"name":"align","label":"Alignment","total":2,"unit":"steps"}),
            json!({"event":"started","schema":2,"task":2,"time":0.1,"parent":1,"name":"joint","label":"Level 1","total":5,"unit":"iterations"}),
            json!({"event":"advanced","schema":2,"task":2,"time":1.,"done":1,"total":5,"metrics":{"objective":4.5,"pose_step_rms":0.25},"eta":4.}),
            json!({"event":"note","schema":2,"task":2,"time":1.1,"level":"warning","message":"Lengths are uncalibrated pixels"}),
        ] {
            job.telemetry
                .apply("alignment-request", &serde_json::from_value(value).unwrap());
        }
        project.document.jobs.push(job);
        project.changed().unwrap();
        project.flush().unwrap();
        drop(project);
        let reopened = Project::open(directory.path(), false).unwrap();
        let job = &reopened.document.jobs[0];
        assert_eq!(
            job.telemetry
                .tree()
                .iter()
                .map(|(depth, _)| *depth)
                .collect::<Vec<_>>(),
            [0, 1]
        );
        assert_eq!(
            job.telemetry.tasks[1].metrics["pose_step_rms"]
                .unit
                .as_deref(),
            Some("working pixels")
        );
        assert_eq!(
            job.telemetry.notes[0].message,
            "Lengths are uncalibrated pixels"
        );
    }

    #[test]
    fn autosave_reopen_retains_context_and_marks_unfinished_jobs() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("Copper corrosion");
        {
            let mut project = Project::open(&root, true).unwrap();
            project.document.workspace.indices = [7, 19, 31];
            project.document.workspace.window = Some([-0.1, 2.0]);
            project
                .document
                .jobs
                .push(Job::new("simulate", json!({"size":32}), vec![]));
            project.changed().unwrap();
            project.flush().unwrap();
            assert!(!project.dirty());
            assert!(
                Project::open(&root, false).is_err(),
                "another window must not race this writer"
            );
        }
        let mut project = Project::open(&root, false).unwrap();
        assert_eq!(project.document.workspace.indices, [7, 19, 31]);
        assert_eq!(project.document.jobs[0].status, JobStatus::Interrupted);
        project.flush().unwrap();
    }

    #[test]
    fn incompatible_and_escaping_manifests_are_rejected_without_rewrite() {
        let dir = tempfile::tempdir().unwrap();
        let mut document = Document::new(dir.path());
        document.version = 99;
        let original = serde_json::to_vec(&document).unwrap();
        fs::write(dir.path().join(MANIFEST), &original).unwrap();
        assert!(Project::open(dir.path(), false).is_err());
        assert_eq!(fs::read(dir.path().join(MANIFEST)).unwrap(), original);
        document.version = 1;
        let mut asset = Asset::input("../outside.nxs".into(), true);
        asset.id = "a".into();
        document.assets.push(asset);
        assert!(manifest::validate_document(&document).is_err());
    }
}
