//! Protocol 1 / progress 2: the official `tomojax serve` wire contract.
//!
//! Arrays remain registered storage references. These types deliberately preserve
//! their physical registration instead of turning results into anonymous pixels.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Time for an inline solve to reach its next boundary and publish its checkpoint.
pub const CHECKPOINT_GRACE: std::time::Duration = std::time::Duration::from_secs(120);

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Storage {
    Npy {
        path: String,
        #[serde(default)]
        artifact: Option<String>,
    },
    Hdf5 {
        path: String,
        dataset: String,
    },
    Member {
        handle: String,
        member: String,
    },
}

impl Storage {
    pub fn artifact(&self) -> Option<&str> {
        match self {
            Self::Npy { artifact, .. } => artifact.as_deref(),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Coordinates {
    Uniform { origin: f64, spacing: f64 },
    Coordinates { values: Storage },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Axis {
    pub name: String,
    pub frame: String,
    pub unit: String,
    pub coordinates: Coordinates,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Fixed {
    pub name: String,
    pub frame: String,
    pub unit: String,
    pub index: usize,
    pub coordinate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Column {
    pub name: String,
    pub unit: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArrayDescriptor {
    pub storage: Storage,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub axes: Vec<Axis>,
    pub unit: String,
    pub domain: String,
    #[serde(default)]
    pub fixed: Vec<Fixed>,
    #[serde(default)]
    pub columns: Vec<Column>,
}

impl ArrayDescriptor {
    /// A volume's (z, y, x) slice counts, by its axes' names.
    pub fn zyx_shape(&self) -> Option<[usize; 3]> {
        let mut shape = [0; 3];
        for (physical, name) in ["z", "y", "x"].iter().enumerate() {
            let stored = self.axes.iter().position(|axis| axis.name == *name)?;
            shape[physical] = *self.shape.get(stored)?;
        }
        Some(shape)
    }

    /// Calls `map` on each file path the array and its coordinates are stored in.
    pub fn map_paths(&mut self, mut map: impl FnMut(&mut String)) {
        let mut visit = |storage: &mut Storage| {
            if let Storage::Hdf5 { path, .. } | Storage::Npy { path, .. } = storage {
                map(path);
            }
        };
        visit(&mut self.storage);
        for axis in &mut self.axes {
            if let Coordinates::Coordinates { values } = &mut axis.coordinates {
                visit(values);
            }
        }
    }

    /// Stores file paths inside `root` relative to it.
    pub fn relative_to(&mut self, root: &std::path::Path) {
        self.map_paths(|path| {
            if let Ok(inside) = std::path::Path::new(path.as_str()).strip_prefix(root) {
                *path = inside.to_string_lossy().into();
            }
        });
    }
    pub fn artifacts(&self) -> impl Iterator<Item = &str> {
        self.storage
            .artifact()
            .into_iter()
            .chain(self.axes.iter().filter_map(|axis| match &axis.coordinates {
                Coordinates::Coordinates { values } => values.artifact(),
                Coordinates::Uniform { .. } => None,
            }))
    }
}

mod handshake;
pub use handshake::{Device, ExecutorState, Peer, Ready, Versions};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChannelRevision {
    pub name: String,
    pub revision: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Grid {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
    #[serde(default)]
    pub vol_origin: Option<[f64; 3]>,
    #[serde(default)]
    pub vol_center: Option<[f64; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Snapshot {
    pub time: f64,
    pub device: String,
    pub scope: String,
    pub used: Option<u64>,
    pub peak: Option<u64>,
    pub available: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Placement {
    pub devices: Vec<String>,
    pub strategy: String,
    pub host_bytes: u64,
    pub device_bytes: u64,
    pub snapshot: Vec<Snapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Level {
    pub grid: Grid,
    pub iterations: usize,
    pub image_iterations: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CenterRegistrationPlan {
    pub method: String,
    pub pairs: usize,
    pub reasons: Vec<String>,
    pub placement: Placement,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Info {
    pub summary: BTreeMap<String, Value>,
    pub arrays: BTreeMap<String, ArrayDescriptor>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Provenance {
    pub operation: String,
    pub parameters: Value,
    pub inputs: Vec<Provenance>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Product {
    Scan {
        handle: String,
        projections: ArrayDescriptor,
    },
    Frames {
        handle: String,
        counts: ArrayDescriptor,
    },
    Reconstruction {
        handle: String,
        volume: ArrayDescriptor,
        scan: Option<Storage>,
        method: String,
    },
    Alignment {
        handle: String,
        scan: Storage,
        poses: ArrayDescriptor,
        image: Option<ArrayDescriptor>,
    },
    Feature {
        handle: String,
        mask: ArrayDescriptor,
    },
    Simulation {
        handle: String,
        scan: Storage,
        phantom: ArrayDescriptor,
    },
    Plane {
        plane: ArrayDescriptor,
    },
    Projections {
        projections: ArrayDescriptor,
    },
    Volume {
        volume: ArrayDescriptor,
    },
    Sweep {
        planes: ArrayDescriptor,
    },
    Evaluation {
        scores: Vec<Value>,
    },
    CorrectionPreview {
        before: ArrayDescriptor,
        after: ArrayDescriptor,
        views: Option<ArrayDescriptor>,
    },
    /// A binned copy's plane before and after alignment, and what the fit found: `center`
    /// in input detector pixels from the middle, the largest `shift` and `rotation`.
    AlignPreview {
        before: ArrayDescriptor,
        after: ArrayDescriptor,
        fitted: BTreeMap<String, f64>,
    },
    Region {
        handle: String,
        grid: Grid,
        bounds: [[f64; 2]; 3],
        arrays: BTreeMap<String, ArrayDescriptor>,
    },
    Files {
        paths: Vec<String>,
    },
    Inspection {
        report: Value,
    },
    ReconstructionPlan {
        method: String,
        solver: String,
        reasons: Vec<String>,
        iterations: Option<usize>,
        grid: Grid,
        placement: Placement,
    },
    JointPlan {
        method: String,
        reasons: Vec<String>,
        levels: Vec<Level>,
        placement: Placement,
    },
    SinogramFocusPlan {
        views: usize,
        binning: usize,
        #[serde(flatten)]
        registration: CenterRegistrationPlan,
    },
    OppositeViewsPlan(CenterRegistrationPlan),
    /// Memory for several branches planned at once: each branch's, and the largest of each.
    Branches {
        host_bytes: u64,
        device_bytes: u64,
        branches: BTreeMap<String, Memory>,
    },
    Validated {
        #[serde(default)]
        details: Value,
    },
}

/// Working memory a branch needs: on the host, and on one of the devices it runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Memory {
    pub host_bytes: u64,
    pub device_bytes: u64,
}

impl Product {
    pub fn is_plan(&self) -> bool {
        matches!(
            self,
            Self::ReconstructionPlan { .. }
                | Self::JointPlan { .. }
                | Self::OppositeViewsPlan(_)
                | Self::SinogramFocusPlan { .. }
        )
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::Scan { .. } => "scan",
            Self::Frames { .. } => "frames",
            Self::Reconstruction { .. } => "reconstruction",
            Self::Alignment { .. } => "alignment",
            Self::Simulation { .. } => "simulation",
            Self::Feature { .. } => "feature",
            Self::Plane { .. } => "plane",
            Self::Projections { .. } => "projections",
            Self::Volume { .. } => "volume",
            Self::Sweep { .. } => "sweep",
            Self::CorrectionPreview { .. } => "correction_preview",
            Self::Evaluation { .. } => "evaluation",
            Self::AlignPreview { .. } => "align_preview",
            Self::Region { .. } => "region",
            Self::Files { .. } => "files",
            Self::Inspection { .. } => "inspection",
            Self::ReconstructionPlan { .. } => "reconstruction_plan",
            Self::JointPlan { .. } => "joint_plan",
            Self::SinogramFocusPlan { .. } => "sinogram_focus_plan",
            Self::OppositeViewsPlan(_) => "opposite_views_plan",
            Self::Branches { .. } => "branches",
            Self::Validated { .. } => "validated",
        }
    }

    /// The named scan member is reusable without copying its owning result.
    pub fn scan_source(&self) -> Option<Storage> {
        match self {
            Self::Scan { handle, .. } => Some(Storage::Member {
                handle: handle.clone(),
                member: "self".into(),
            }),
            Self::Simulation { scan, .. } | Self::Alignment { scan, .. } => Some(scan.clone()),
            Self::Reconstruction { scan, .. } => scan.clone(),
            _ => None,
        }
    }

    pub fn handle(&self) -> Option<&str> {
        match self {
            Self::Scan { handle, .. }
            | Self::Frames { handle, .. }
            | Self::Reconstruction { handle, .. }
            | Self::Alignment { handle, .. }
            | Self::Simulation { handle, .. }
            | Self::Feature { handle, .. }
            | Self::Region { handle, .. } => Some(handle),
            _ => None,
        }
    }

    pub fn primary_array(&self) -> Option<&ArrayDescriptor> {
        match self {
            Self::Scan { projections, .. } | Self::Projections { projections } => Some(projections),
            Self::Frames { counts, .. } => Some(counts),
            Self::Reconstruction { volume, .. } | Self::Volume { volume } => Some(volume),
            Self::Alignment { image, .. } => image.as_ref(),
            Self::Simulation { phantom, .. } => Some(phantom),
            Self::Feature { mask, .. } => Some(mask),
            Self::Plane { plane } => Some(plane),
            Self::Sweep { planes } => Some(planes),
            Self::CorrectionPreview { after, .. } | Self::AlignPreview { after, .. } => Some(after),
            _ => None,
        }
    }

    pub fn arrays(&self) -> Vec<&ArrayDescriptor> {
        match self {
            Self::Alignment { poses, image, .. } => {
                std::iter::once(poses).chain(image.iter()).collect()
            }
            Self::CorrectionPreview {
                before,
                after,
                views,
            } => [before, after].into_iter().chain(views).collect(),
            Self::AlignPreview { before, after, .. } => vec![before, after],
            Self::Region { arrays, .. } => arrays.values().collect(),
            _ => self.primary_array().into_iter().collect(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Output {
    pub value: Product,
    pub info: Info,
    pub manifest: Provenance,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Listing {
    pub path: crate::worker_path::WorkerPath,
    pub directory: bool,
    pub writable: bool,
    pub entries: Vec<FileEntry>,
    pub after: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileEntry {
    #[serde(default)]
    pub modified: Option<f64>,
    pub name: String,
    pub kind: String,
    pub size: u64,
    pub hdf5: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobEntry {
    pub directory: crate::worker_path::WorkerPath,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResultValue {
    SessionAllocation {
        resources: crate::resources::Resources,
        session: Vec<String>,
    },
    SiteResources {
        #[serde(default)]
        session: Vec<String>,
        site: crate::resources::Site,
        defaults: Vec<String>,
    },
    Job(Box<crate::project::receipt::Reading>),
    Jobs {
        jobs: Vec<JobEntry>,
    },
    ProjectResults {
        path: crate::worker_path::WorkerPath,
    },
    List(Listing),
    /// What a file holds without reading its data: the members that could not be opened,
    /// each with why (an external detector file still being written, say).
    Peek {
        #[serde(default)]
        unreadable: BTreeMap<String, String>,
    },
    Download {
        bytes: u64,
        sha256: String,
    },
    Stored {
        kind: Option<String>,
        arrays: BTreeMap<String, ArrayDescriptor>,
        report: Value,
    },
    Copy {
        path: String,
        bytes: u64,
    },
    Pixels(crate::pixels::Pixels),
    Output(Box<Output>),
    Description {
        parameters: Value,
    },
    Devices {
        devices: Vec<Device>,
    },
    Status {
        requests: BTreeMap<String, String>,
        handles: BTreeMap<String, u64>,
        allocators: Vec<Snapshot>,
    },
    Ack,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum Progress {
    Started {
        schema: u8,
        task: u64,
        time: f64,
        parent: Option<u64>,
        name: String,
        label: String,
        total: Option<u64>,
        unit: String,
    },
    Placed {
        schema: u8,
        task: u64,
        time: f64,
        devices: Vec<String>,
    },
    Advanced {
        schema: u8,
        task: u64,
        time: f64,
        done: u64,
        total: Option<u64>,
        metrics: BTreeMap<String, Value>,
        eta: Option<f64>,
    },
    Finished {
        schema: u8,
        task: u64,
        time: f64,
        status: String,
    },
    Note {
        schema: u8,
        task: Option<u64>,
        time: f64,
        level: String,
        message: String,
    },
    Paused {
        schema: u8,
        task: u64,
        time: f64,
    },
    Resumed {
        schema: u8,
        task: u64,
        time: f64,
    },
    Preview {
        schema: u8,
        task: u64,
        time: f64,
        arrays: BTreeMap<String, ArrayDescriptor>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    Input,
    InvalidParameter,
    Unavailable,
    OutOfMemory,
    Canceled,
    Superseded,
    Internal,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerError {
    pub schema: u8,
    pub event: String,
    pub kind: ErrorKind,
    pub message: String,
    #[serde(default)]
    pub path: Option<String>,
    /// The directory holding a stopped run's saved state, when the run had one.
    #[serde(default)]
    pub checkpoint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Response {
    Block {
        request: String,
        bytes: usize,
    },
    Ready(Ready),
    Executor(ExecutorState),
    Progress {
        request: String,
        channel: Option<ChannelRevision>,
        record: Progress,
    },
    Result {
        request: String,
        channel: Option<ChannelRevision>,
        result: ResultValue,
    },
    Error {
        request: String,
        channel: Option<ChannelRevision>,
        error: WorkerError,
    },
    ProtocolError {
        kind: String,
        message: String,
        request: Option<String>,
    },
}

impl Response {
    pub fn request(&self) -> Option<&str> {
        match self {
            Self::Progress { request, .. }
            | Self::Result { request, .. }
            | Self::Error { request, .. } => Some(request),
            Self::ProtocolError { request, .. } => request.as_deref(),
            Self::Block { request, .. } => Some(request),
            Self::Ready(_) | Self::Executor(_) => None,
        }
    }

    pub fn channel(&self) -> Option<&ChannelRevision> {
        match self {
            Self::Progress { channel, .. }
            | Self::Result { channel, .. }
            | Self::Error { channel, .. } => channel.as_ref(),
            _ => None,
        }
    }

    pub fn terminal(&self) -> bool {
        matches!(
            self,
            Self::Result { .. } | Self::Error { .. } | Self::ProtocolError { .. }
        )
    }
}

/// Live parameter metadata, sourced from `describe`, never a parallel option list.
#[derive(Debug, Clone)]
pub struct SchemaCatalog {
    document: Value,
    pub export_formats: Vec<ExportFormat>,
    reconstruction_configs: BTreeMap<String, String>,
}

/// One interchange destination advertised by the worker on Export.path.
#[derive(Debug, Clone, Deserialize)]
pub struct ExportFormat {
    pub name: String,
    pub suffixes: Vec<String>,
    pub layout: String,
    pub options: Vec<String>,
    pub spatial_only: bool,
}

impl ExportFormat {
    pub fn fields(&self, catalog: &SchemaCatalog, mask: bool) -> Vec<Parameter> {
        catalog
            .parameters("Export")
            .into_iter()
            .filter(|p| {
                self.options.contains(&p.name)
                    && !(mask && matches!(p.name.as_str(), "dtype" | "range" | "binning"))
            })
            .collect()
    }

    pub fn parameters<'a>(
        &self,
        catalog: &SchemaCatalog,
        mask: bool,
        path: &std::path::Path,
        text: impl Fn(&str) -> Option<&'a str>,
    ) -> Result<Value, InvalidOption> {
        let mut value = serde_json::json!({"path": path});
        for field in self.fields(catalog, mask) {
            let Some(input) = text(&field.name).map(str::trim).filter(|s| !s.is_empty()) else {
                continue;
            };
            let string = field.schema["type"] == "string"
                || field.choices.iter().any(Value::is_string)
                || field.schema["anyOf"]
                    .as_array()
                    .is_some_and(|types| types.iter().any(|t| t["type"] == "string"));
            value[&field.name] = if string {
                Value::String(input.into())
            } else {
                serde_json::from_str(input).map_err(|_| InvalidOption(field.name.clone()))?
            };
        }
        Ok(value)
    }
}

/// An export option whose text is not valid JSON; holds the option's name.
#[derive(Debug)]
pub struct InvalidOption(pub String);

#[derive(Debug, Clone)]
pub struct Parameter {
    pub name: String,
    pub description: String,
    pub unit: Option<String>,
    pub default: Option<Value>,
    pub choices: Vec<Value>,
    pub required: bool,
    pub schema: Value,
}

impl SchemaCatalog {
    pub fn new(document: Value) -> Result<Self, String> {
        let Some(definitions) = document.get("$defs").and_then(Value::as_object) else {
            return Err("The worker description has no parameter definitions".into());
        };
        let export_formats = document
            .pointer("/$defs/Export/properties/path/x-formats")
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()
            .map_err(|e| format!("Invalid export format table: {e}"))?
            .unwrap_or_default();
        let reconstruction_configs = match document.pointer("/$defs/Reconstruct/x-configs") {
            Some(mapping) => serde_json::from_value(mapping.clone())
                .map_err(|e| format!("Invalid reconstruction config table: {e}"))?,
            // Older workers used the method name with a Config suffix.
            None => definitions
                .keys()
                .filter_map(|name| {
                    Some((
                        name.strip_suffix("Config")?.to_ascii_lowercase(),
                        name.clone(),
                    ))
                })
                .collect(),
        };
        Ok(Self {
            document,
            export_formats,
            reconstruction_configs,
        })
    }

    /// The worker's configuration schema for an explicit reconstruction method.
    pub fn reconstruction_config(&self, method: &str) -> Option<&Value> {
        self.definition(self.reconstruction_configs.get(method)?)
    }

    pub fn document(&self) -> &Value {
        &self.document
    }

    pub fn definition(&self, name: &str) -> Option<&Value> {
        self.document.get("$defs")?.get(name)
    }

    pub fn parameters(&self, definition: &str) -> Vec<Parameter> {
        let Some(object) = self.definition(definition) else {
            return Vec::new();
        };
        let Some(properties) = object.get("properties").and_then(Value::as_object) else {
            return Vec::new();
        };
        let required = object.get("required").and_then(Value::as_array);
        properties
            .iter()
            .filter(|(name, _)| name.as_str() != "type")
            .map(|(name, schema)| {
                let choices = schema
                    .get("x-choices")
                    .or_else(|| schema.get("enum"))
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                Parameter {
                    name: name.clone(),
                    description: schema
                        .get("description")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .into(),
                    unit: schema
                        .get("x-unit")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    default: schema.get("default").cloned(),
                    choices,
                    required: required
                        .is_some_and(|items| items.iter().any(|v| v.as_str() == Some(name))),
                    schema: schema.clone(),
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn official_transcripts_preserve_registered_arrays() {
        for transcript in [
            include_str!("../../../../docs/protocol/transcripts/session.jsonl"),
            include_str!("../../../../docs/protocol/transcripts/simulation.jsonl"),
            include_str!("../../../../docs/protocol/transcripts/saved-volume.jsonl"),
            include_str!("../../../../docs/protocol/transcripts/alignment-scan.jsonl"),
            include_str!("../../../../docs/protocol/transcripts/band-reconstruction.jsonl"),
            include_str!("../../../../docs/protocol/transcripts/edit-combine.jsonl"),
        ] {
            for line in transcript.lines() {
                let json: Value = serde_json::from_str(line).unwrap();
                if json.get("type").is_none() {
                    continue;
                }
                let response: Response = serde_json::from_str(line).unwrap();
                if let Response::Result {
                    result: ResultValue::Output(output),
                    ..
                } = response
                {
                    for array in output.value.arrays() {
                        assert_eq!(array.shape.len(), array.axes.len());
                        assert!(!array.unit.is_empty());
                        assert!(!array.domain.is_empty());
                    }
                }
            }
        }
    }

    #[test]
    fn additional_export_format_drives_fields_and_operation() {
        let mut document: Value =
            serde_json::from_str(include_str!("../../../../src/tomojax/cli/parameters.json"))
                .unwrap();
        document["$defs"]["Export"]["properties"]["path"]["x-formats"]
            .as_array_mut()
            .unwrap()
            .push(
                serde_json::json!({"name":"Test volume", "suffixes":[".example"],"layout":"file",
                "spatial_only":false,"options":["crop","dtype"]}),
            );
        let catalog = SchemaCatalog::new(document).unwrap();
        let format = catalog
            .export_formats
            .iter()
            .find(|f| f.name == "Test volume")
            .unwrap();
        let path = std::path::Path::new("scan.example");
        let options = |key: &str| {
            Some(match key {
                "dtype" => "uint16",
                "crop" => "[[1,2],null,null]",
                _ => "unexpected",
            })
        };
        assert_eq!(
            format.parameters(&catalog, false, path, options).unwrap(),
            serde_json::json!({"path":path, "crop":[[1,2],null,null], "dtype":"uint16"})
        );
        assert_eq!(
            format.parameters(&catalog, true, path, options).unwrap(),
            serde_json::json!({"path":path, "crop":[[1,2],null,null]})
        );
        for format in &catalog.export_formats {
            assert_eq!(
                format.fields(&catalog, false).len(),
                format.options.len(),
                "{}",
                format.name
            );
        }
    }

    #[test]
    fn reconstruction_forms_follow_the_workers_config_table() {
        let mut document: Value =
            serde_json::from_str(include_str!("../../../../src/tomojax/cli/parameters.json"))
                .unwrap();
        let catalog = SchemaCatalog::new(document.clone()).unwrap();
        let method = catalog
            .parameters("Reconstruct")
            .into_iter()
            .find(|p| p.name == "method")
            .unwrap();
        for choice in &method.choices {
            let name = choice.as_str().unwrap();
            assert_eq!(
                catalog.reconstruction_config(name).is_some(),
                name != "auto",
                "{name}"
            );
        }
        // An unfamiliar name must work without the legacy naming convention.
        document["$defs"]["Reconstruct"]["x-configs"]["future"] = Value::from("CGLSConfig");
        let catalog = SchemaCatalog::new(document).unwrap();
        assert_eq!(
            catalog.reconstruction_config("future"),
            catalog.definition("CGLSConfig")
        );
    }

    #[test]
    fn scalar_form_metadata_comes_from_declared_schema() {
        let schema: Value = serde_json::from_str(include_str!(
            "../../../../docs/protocol/operations.schema.json"
        ))
        .unwrap();
        let catalog = SchemaCatalog::new(schema).unwrap();
        let parameters = catalog.parameters("Reconstruct");
        let method = parameters.iter().find(|p| p.name == "method").unwrap();
        assert_eq!(method.default, Some(Value::String("auto".into())));
        assert!(method.choices.iter().any(|v| v.as_str() == Some("fourier")));
        assert!(catalog.reconstruction_config("fourier").is_some());
        assert!(
            parameters
                .iter()
                .find(|p| p.name == "source")
                .unwrap()
                .required
        );
    }
}
