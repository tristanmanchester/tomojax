//! The native view contract: drafts belong to UiState; facts arrive in UiModel.
//! UiAction is the only route from a view to project, engine or filesystem effects.
use std::collections::{BTreeMap, BTreeSet};

use rune::TextEdit;

pub use super::activity::Activity;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Workspace {
    /// A scan, its run and what its runs made.
    #[default]
    Scans,
    /// The project's recipes, each a list of steps.
    Recipes,
    /// One operation on the selected items, set by its form.
    Reconstruct,
    /// A result's own page, or any item looked at closely.
    Explore,
    /// Ticked results side by side.
    Compare,
    /// Every scan and its results as a table.
    Overview,
    Jobs,
}
impl Workspace {
    pub const ALL: [Self; 7] = [
        Self::Scans,
        Self::Recipes,
        Self::Reconstruct,
        Self::Explore,
        Self::Compare,
        Self::Overview,
        Self::Jobs,
    ];
    pub fn title(self) -> &'static str {
        match self {
            Self::Scans => "Scans",
            Self::Recipes => "Recipes",
            Self::Reconstruct => "One operation",
            Self::Explore => "Data",
            Self::Compare => "Compare",
            Self::Overview => "Overview",
            Self::Jobs => "Activity",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InspectTool {
    #[default]
    Navigate,
    Distance,
    Region,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum PlaneKind {
    Axial,
    Coronal,
    Sagittal,
    Projection,
    Sinogram,
    #[default]
    Volume,
}
impl PlaneKind {
    pub fn title(self) -> &'static str {
        match self {
            Self::Axial => "Axial",
            Self::Coronal => "Coronal",
            Self::Sagittal => "Sagittal",
            Self::Projection => "Projection",
            Self::Sinogram => "Sinogram",
            Self::Volume => "3D volume",
        }
    }
    pub fn axis(self) -> Option<usize> {
        match self {
            Self::Axial => Some(0),
            Self::Coronal => Some(1),
            Self::Sagittal => Some(2),
            _ => None,
        }
    }
    /// Compositor marks 1–5 are reserved for the linked strip.
    pub fn mark(self) -> u32 {
        match self {
            Self::Axial => 1,
            Self::Coronal => 2,
            Self::Sagittal => 3,
            Self::Projection => 4,
            Self::Sinogram => 5,
            Self::Volume => 8,
        }
    }
}

/// How a volume is shown: three planes, the 3D view, or both.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum VolumeMode {
    #[default]
    Planes,
    ThreeD,
    Both,
}

impl VolumeMode {
    pub fn key(self) -> &'static str {
        match self {
            Self::Planes => "planes",
            Self::ThreeD => "3d",
            Self::Both => "both",
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum CompareMode {
    /// Every compared result at once, in a grid.
    #[default]
    SideBySide,
    /// One result at a time, stepped along a strip or played.
    Flip,
    /// One result minus another.
    Difference,
}

/// The most results compared at once.
pub const COMPARED: usize = 8;
/// The imaging slot of the large pane, which shows whichever plane is chosen.
pub const MAIN_SLOT: u32 = 9;
/// The imaging slot of one compared result minus another.
pub const DIFFERENCE_SLOT: u32 = 10;
/// The imaging slots of a running job's preview planes, by the axis each cuts.
pub const LIVE_SLOTS: [(&str, u32); 3] = [("z", 40), ("y", 41), ("x", 42)];
/// The imaging slot of the first compared result; the others follow it.
pub const COMPARE_SLOT: u32 = 20;

/// A scan's geometry as the Scans page edits it.
#[derive(Default)]
pub struct GeometryEdit {
    /// The scan the fields describe.
    pub scan: String,
    /// "parallel", "cone" or "lamino", as the person chose it; empty until they choose.
    pub kind: String,
    /// Tilt of the rotation axis in degrees, for laminography.
    pub tilt: TextEdit,
    /// Source distances to the rotation axis and the detector, for cone beam.
    pub source_to_axis: TextEdit,
    pub source_to_detector: TextEdit,
    /// The column typed to pin as the centre of rotation.
    pub centre: TextEdit,
}

impl GeometryEdit {
    /// The geometry the scan runs with: the person's choice, or else what its file records
    /// (`recorded`), or nothing when the file records none.
    pub fn shown<'a>(&'a self, recorded: Option<&'a str>) -> &'a str {
        if self.kind.is_empty() {
            recorded.unwrap_or_default()
        } else {
            &self.kind
        }
    }
}

pub struct UiState {
    pub(crate) stack: crate::app::stack::Draft,
    pub workspace: Workspace,
    pub main_view: PlaneKind,
    pub tree_open: bool,
    pub inspector_open: bool,
    pub activity: Activity,
    pub palette_open: bool,
    pub shortcuts_open: bool,
    pub advanced_open: bool,
    /// The Display section above a form's settings is open.
    pub display_open: bool,
    /// What describes the shown scan: its geometry and the values it needs.
    pub geometry: GeometryEdit,
    /// The Scans page's run sentence.
    pub run: crate::app::scans::RunDraft,
    /// The Recipes page's editor.
    pub recipe: crate::app::recipes::RecipeEditor,
    pub volume_mode: VolumeMode,
    pub import_copy: bool,
    pub compare_plane: PlaneKind,
    pub compare_mode: CompareMode,
    /// The compared result Flip through shows, by its place in the comparison.
    pub compare_flip: usize,
    /// Since when Flip through has been playing.
    pub compare_playing: Option<std::time::Instant>,
    /// The two results Difference subtracts, by their places: the first minus the second.
    pub compare_pair: [usize; 2],
    /// Across ticked scans, the name of each scan's result to compare.
    pub compare_name: Option<String>,
    /// Whether a result's page shows its whole record.
    pub result_record_open: bool,
    /// Where Overview runs everything not yet made.
    pub overview_place: studio_core::recipe::run::Where,
    pub probe: Option<(u32, [f32; 2])>,
    pub compare_cursor: [f32; 2],
    pub worker_trace: Option<String>,
    pub asset_query: TextEdit,
    pub rename_asset: Option<String>,
    pub rename_draft: TextEdit,
    /// The asset awaiting confirmation of its removal from the project.
    pub confirm_remove: Option<String>,
    pub command_query: TextEdit,
    pub shortcut_query: TextEdit,
    pub shortcut_binding: TextEdit,
    pub editing_shortcut: Option<String>,
    /// The shortcut editor is waiting for a key combination.
    pub recording_shortcut: bool,
    /// Keys are the schema's parameter names. Root initializes every visible edit.
    pub parameter_edits: BTreeMap<String, TextEdit>,
    pub parameter_choices: BTreeMap<String, String>,
    pub parameter_toggles: BTreeMap<String, bool>,
    pub corrections: super::corrections::CorrectionEditor,
    pub operation: String,
    pub operation_menu: bool,
    pub choice_menu: Option<String>,
    pub export_format: String,
    pub export_path: Option<std::path::PathBuf>,
    pub export_edits: BTreeMap<String, TextEdit>,
    pub selected_job: Option<String>,
    /// The palette's chosen row and the search it was chosen in: a new search starts at the top.
    pub command_choice: (String, usize),
    pub collapsed_assets: BTreeSet<String>,
    pub drag_last: [f32; 2],
    /// Wheel travel not yet turned into a whole image step, in images.
    pub wheel_travel: f32,
    pub inspect_tool: InspectTool,
    pub display: DisplayState,
}
impl Default for UiState {
    fn default() -> Self {
        Self {
            stack: Default::default(),
            workspace: Workspace::Explore,
            main_view: PlaneKind::Volume,
            tree_open: true,
            inspector_open: true,
            activity: Activity::Closed,
            palette_open: false,
            shortcuts_open: false,
            advanced_open: false,
            display_open: false,
            geometry: GeometryEdit::default(),
            run: Default::default(),
            recipe: Default::default(),
            volume_mode: VolumeMode::Planes,
            import_copy: false,
            compare_plane: PlaneKind::Axial,
            compare_mode: CompareMode::SideBySide,
            compare_flip: 0,
            compare_playing: None,
            compare_pair: [0, 1],
            compare_name: None,
            result_record_open: false,
            overview_place: studio_core::recipe::run::Where::Queue,
            probe: None,
            compare_cursor: [0.5; 2],
            worker_trace: None,
            asset_query: TextEdit::default(),
            rename_asset: None,
            rename_draft: TextEdit::default(),
            confirm_remove: None,
            command_query: TextEdit::default(),
            shortcut_query: TextEdit::default(),
            shortcut_binding: TextEdit::default(),
            editing_shortcut: None,
            recording_shortcut: false,
            parameter_edits: BTreeMap::new(),
            parameter_choices: BTreeMap::new(),
            parameter_toggles: BTreeMap::new(),
            corrections: super::corrections::CorrectionEditor::default(),
            operation: "reconstruct".into(),
            operation_menu: false,
            choice_menu: None,
            export_format: "nxs".into(),
            export_path: None,
            export_edits: BTreeMap::new(),
            selected_job: None,
            command_choice: Default::default(),
            collapsed_assets: BTreeSet::new(),
            drag_last: [0.; 2],
            wheel_travel: 0.,
            inspect_tool: InspectTool::Navigate,
            display: DisplayState::default(),
        }
    }
}

pub struct DisplayState {
    pub indices: [usize; 3],
    pub projection_index: usize,
    pub sinogram_row: usize,
    pub colormap: String,
    pub invert: bool,
    pub zoom: f32,
    pub pan: [f32; 2],
    pub azimuth: f32,
    pub elevation: f32,
    pub opacity_curve: Option<[f32; 3]>,
    pub brightest: bool,
    pub only_box: bool,
    pub density: f32,
    /// Opacity cutoff within the display window, normalized to 0–1.
    pub threshold: f32,
    pub lighting: f32,
    pub crosshair: bool,
}
impl Default for DisplayState {
    fn default() -> Self {
        Self {
            indices: [0; 3],
            projection_index: 0,
            sinogram_row: 0,
            colormap: "bone".into(),
            invert: false,
            zoom: 1.0,
            pan: [0.0; 2],
            azimuth: 35.0,
            elevation: 25.0,
            opacity_curve: None,
            brightest: false,
            only_box: false,
            density: 1.0,
            threshold: 0.08,
            lighting: 0.7,
            crosshair: true,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct UiModel {
    pub project: Option<ProjectView>,
    pub recent_projects: Vec<RecentProject>,
    pub assets: Vec<AssetView>,
    pub active_asset: Option<String>,
    pub selected_assets: BTreeSet<String>,
    pub jobs: Vec<JobView>,
    pub parameters: Vec<ParameterView>,
    pub validation: crate::app::validation::ValidationView,
    pub backend: BackendView,
    pub planes: BTreeMap<PlaneKind, PlaneView>,
    /// The results compared, in order: at most `COMPARED`.
    pub compared: Vec<String>,
    pub comparison_note: Option<String>,
    pub comparison_count: usize,
    pub comparison_index: usize,
    /// Each compared result's shown slice, in the same order.
    pub comparison_planes: Vec<Option<PlaneView>>,
    pub commands: Vec<CommandView>,
    pub shortcuts: Vec<ShortcutView>,
    pub shortcut_error: Option<String>,
    pub status: String,
    pub error: Option<String>,
    pub can_undo: bool,
    pub can_redo: bool,
    pub render_loading: bool,
    pub measurements: Vec<MeasurementView>,
    /// A close waiting for a running solve to save its checkpoint.
    pub closing: Option<ClosingView>,
}
#[derive(Clone, Debug, Default)]
pub struct ClosingView {
    /// The running solves, by name.
    pub jobs: Vec<String>,
    /// The worker has said a checkpoint is being saved.
    pub saving: bool,
    pub seconds: u64,
}
impl UiModel {
    pub fn active(&self) -> Option<&AssetView> {
        self.assets
            .iter()
            .find(|asset| Some(&asset.id) == self.active_asset.as_ref())
    }
    pub fn selection_count(&self) -> usize {
        self.selected_assets
            .len()
            .max(usize::from(self.active_asset.is_some()))
    }
    pub fn active_jobs(&self) -> usize {
        self.jobs
            .iter()
            .filter(|job| {
                !job.unconfirmed
                    && matches!(
                        job.status,
                        JobStatus::Queued | JobStatus::Running | JobStatus::Paused
                    )
            })
            .count()
    }
}

#[derive(Clone, Debug, Default)]
pub struct ProjectView {
    pub name: String,
    pub path: String,
    pub dirty: bool,
    pub saving: bool,
    pub save_error: Option<String>,
}
#[derive(Clone, Debug, Default)]
pub struct RecentProject {
    pub name: String,
    pub path: String,
    pub available: bool,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AssetKind {
    #[default]
    Scan,
    Volume,
    Mask,
    Other,
}
impl AssetKind {
    pub fn title(self) -> &'static str {
        match self {
            Self::Scan => "Scan",
            Self::Volume => "Volume",
            Self::Mask => "Mask",
            Self::Other => "Result",
        }
    }
}
/// What Explore can export a result as.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Export {
    /// A scan or alignment with measured projections.
    #[default]
    Dataset,
    /// A result containing a spatial volume.
    Volume,
    /// An array-only result: a registered NPY bundle.
    Array,
    /// Raw frames, which are saved once corrected.
    Unavailable,
}
#[derive(Clone, Debug, Default)]
pub struct AssetView {
    pub export: Export,
    pub mask: bool,
    pub id: String,
    pub name: String,
    pub kind: AssetKind,
    pub parent: Option<String>,
    pub path: String,
    pub shape: Vec<usize>,
    pub voxel_pitch: Option<[f64; 3]>,
    pub units: String,
    pub missing: bool,
    pub status: String,
    pub description: String,
    pub method: Option<String>,
    pub simulated: bool,
    pub operation: Option<String>,
    /// What the item holds, in words: "Raw projections", "Volume".
    pub content: &'static str,
    /// The file format it was read from: "NeXus", "TIFF stack".
    pub format: &'static str,
    /// The latest job that took this item as input, while it still needs watching.
    pub activity: Option<ItemActivity>,
}
pub use crate::project::JobStatus;

#[derive(Clone, Debug, Default)]
pub struct JobView {
    pub id: String,
    pub name: String,
    pub inputs: String,
    pub operation: String,
    pub status: JobStatus,
    pub state_label: &'static str,
    pub resources: String,
    pub devices: String,
    pub stage: String,
    pub progress: Option<f32>,
    pub error: Option<String>,
    pub settings: Vec<(String, String)>,
    pub elapsed: Option<String>,
    pub result_asset: Option<String>,
    pub can_pause: bool,
    pub pause_requested: bool,
    pub can_resume: bool,
    pub waiting: bool,
    /// Studio has not heard of this live job since it opened the project or lost the
    /// connection, so its state is the one last seen.
    pub unconfirmed: bool,
    /// Why the job will not finish within the time limit it asked the scheduler for.
    pub over_time_limit: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct BackendView {
    pub ready: bool,
    pub device: String,
    pub status: String,
    pub capabilities: Vec<String>,
}

impl BackendView {
    /// Whether the executor offers this capability.
    pub fn can(&self, capability: &str) -> bool {
        self.capabilities.iter().any(|c| c == capability)
    }
}

impl From<crate::protocol::Ready> for BackendView {
    fn from(ready: crate::protocol::Ready) -> Self {
        let (device, status) = match ready.peer {
            crate::protocol::Peer::Executor {
                devices, versions, ..
            } => (
                devices
                    .iter()
                    .map(|d| {
                        if d.platform == "cpu" {
                            "CPU"
                        } else {
                            d.name.as_str()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" · "),
                format!("TomoJAX {}", versions.tomojax),
            ),
            crate::protocol::Peer::Worker { host, .. } => (String::new(), host),
        };
        Self {
            ready: true,
            device,
            status,
            capabilities: ready.capabilities,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct PlaneView {
    pub reversed: [bool; 2],
    pub available: bool,
    pub pixel_shape: [usize; 2],
    pub spacing: [f64; 2],
    pub axes: [String; 2],
    pub units: String,
    pub index: usize,
    pub count: usize,
    /// What the values are ("attenuation"), which the main pane's line leads with.
    pub domain: String,
    /// Where the slice sits and how much of it shows.
    pub quality: String,
    pub histogram: Vec<u64>,
    pub histogram_edges: Vec<f64>,
    pub statistics: Option<Statistics>,
}
impl PlaneView {
    /// Width over height of the image as drawn, with its physical pixel spacing.
    pub fn aspect(&self) -> f32 {
        if self.pixel_shape[0] == 0 || self.pixel_shape[1] == 0 {
            return 1.;
        }
        let pixel = if self.spacing[0] <= 0. {
            1.
        } else {
            self.spacing[1] / self.spacing[0]
        };
        self.pixel_shape[1] as f32 / self.pixel_shape[0] as f32 * pixel as f32
    }
}
#[derive(Clone, Debug, Default)]
pub struct Statistics {
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub std: f64,
    pub sampled_pixels: usize,
}
#[derive(Clone, Debug, Default)]
pub struct MeasurementView {
    pub id: String,
    pub name: String,
    pub asset: String,
    pub index: usize,
    pub plane: PlaneKind,
    pub tool: InspectTool,
    /// Original-data UV coordinates, before the GPU display's zoom and pan.
    pub points: [[f32; 2]; 2],
    pub value: String,
    pub detail: String,
}
#[derive(Clone, Debug, Default)]
pub struct ParameterView {
    pub name: String,
    pub label: String,
    pub help: String,
    pub unit: String,
    pub kind: ParameterKind,
    pub advanced: bool,
    pub required: bool,
    pub choices: Vec<Choice>,
    /// Shown in an empty field: what the worker uses when the field is left blank.
    pub placeholder: String,
    /// The configuration value a blank field takes, when the schema states it (`x-default`;
    /// null when the configuration's own default is None).
    /// The form's own `config` overrides it; see [`crate::forms::default_label`].
    pub inherited: Option<serde_json::Value>,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ParameterKind {
    #[default]
    Number,
    Integer,
    Text,
    Boolean,
    Choice,
    Path,
}
#[derive(Clone, Debug, Default)]
pub struct Choice {
    pub value: String,
    pub label: String,
}
#[derive(Clone, Debug, Default)]
pub struct CommandView {
    pub id: String,
    pub title: String,
    pub category: String,
    pub binding: String,
    pub enabled: bool,
}
#[derive(Clone, Debug, Default)]
pub struct ShortcutView {
    pub id: String,
    pub title: String,
    pub category: String,
    pub binding: String,
    pub default_binding: String,
}

#[derive(Clone, Debug)]
pub enum UiAction {
    Files(crate::app::files::Action),
    NewProject,
    OpenProject,
    CloseProject,
    ProjectSettings,
    OpenDemo,
    OpenRecent(String),
    ImportFiles,
    ImportFolder,
    SelectAsset {
        id: String,
        extend: bool,
    },
    RelinkAsset(String),
    RenameResult,
    RemoveAsset(String),
    SetWorkspace(Workspace),
    SetMainView(PlaneKind),
    Simulate,
    SetOperation(String),
    QueueOperation(String),
    CancelFileTask(String),
    CancelImageRead(u32),
    SessionStartup(bool),
    OpenStack,
    StackRole(bool),
    /// Something done on the Scans page: the run sentence, Run, a result.
    Run(crate::app::scans::RunAction),
    /// An edit on the Recipes page.
    Recipe(crate::app::recipes::RecipeAction),
    /// Make this column the scan's centre of rotation, which runs then do not fit.
    PinCentre(Option<f64>),
    /// Show the volume as planes, in 3D, both, or checked against its data.
    SetVolumeMode(VolumeMode),
    /// Load the scan as parallel beam, cone beam or laminography.
    SetGeometryKind(String),
    PauseJob(String),
    ResumeJob(String),
    AbandonJob(String),
    CancelJob(String),
    RetryJob(String),
    MoveJob {
        id: String,
        delta: i32,
    },
    Export(String),
    ShowPalette,
    RunCommand(String),
    ShowShortcuts,
    BeginShortcutEdit(String),
    SaveShortcut {
        command: String,
        binding: String,
    },
    ResetShortcut(String),
    ApplyWindow,
    AutoWindow,
    SetColormap(String),
    SetInvert(bool),
    SetSlice {
        axis: usize,
        index: usize,
    },
    /// Moves `delta` images through what `view` shows: slices, projections or sinogram rows.
    StepImage {
        view: PlaneKind,
        delta: i32,
    },
    SetProjectionIndex(usize),
    SetSinogramRow(usize),
    SetCrosshair {
        plane: PlaneKind,
        position: [f32; 2],
    },
    Pan {
        delta: [f32; 2],
    },
    /// Zooms by `factor`, keeping the point at `at` (fractions of the pane, from its
    /// top-left) where it is.
    Zoom {
        factor: f32,
        at: [f32; 2],
    },
    FitView,
    /// The pointer travelled `travel` points (right and down positive) across a 3D view of
    /// `view` points.
    CameraDrag {
        travel: [f32; 2],
        view: [f32; 2],
    },
    SetOpacityCurve(Option<[f32; 3]>),
    SetBrightest(bool),
    SetOnlyBox(bool),
    SetDensity(f32),
    SetLighting(f32),
    ComparePlane(PlaneKind),
    CompareMode(CompareMode),
    /// Show this compared result in Flip through.
    CompareFlip(usize),
    /// Play Flip through, or stop it.
    ComparePlay(bool),
    /// Subtract the second of these compared results from the first.
    CompareDifference([usize; 2]),
    /// Across ticked scans, compare each scan's result of this name.
    CompareName(String),
    /// Untick everything.
    ClearTicks,
    /// Run everything Overview shows as not yet made.
    OverviewRun,
    SetExportFormat(String),
    QueueExport,
    RemoveMeasurement(String),
    SetInspectTool(InspectTool),
    /// Pointer positions within the fitted unzoomed image extent; root inverts display zoom/pan.
    MeasureDrag {
        plane: PlaneKind,
        start: [f32; 2],
        end: [f32; 2],
        finished: bool,
    },
    CancelMeasurement,
    ClearMeasurements,
    Undo,
    Redo,
    DismissError,
    /// Close without waiting for a solve's checkpoint.
    QuitNow,
}

impl UiState {
    /// The palette row that is chosen, counted in the commands the search matches.
    pub fn command_index(&self) -> usize {
        let (query, index) = &self.command_choice;
        if *query == self.command_query.text {
            *index
        } else {
            0
        }
    }

    pub fn choose_command(&mut self, index: usize) {
        self.command_choice = (self.command_query.text.clone(), index);
    }
}

/// The latest job that took a project item as input: how far it is, and whether it only reads
/// the item's file, which the scan list says as "Reading".
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ItemActivity {
    pub status: JobStatus,
    pub progress: Option<f32>,
    pub reading: bool,
}
