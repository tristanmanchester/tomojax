//! Named states for headless captures (`--scene NAME`), so each screen stays checked by eye.
//!
//! `tools/verify_studio.py` opens a saved verification project and applies one of these
//! before frame zero. Scenes only set view state or add in-memory records; nothing here is
//! saved back to the project except by `project-closed`, which closes it as a person would.
use rune::Tx;
use studio_core::project::script::Script;
use studio_core::project::{Asset, CapturedInput, Job, JobStatus};
use studio_core::recipe::{RUN, Step, default_settings, run_parameters, steps_to_run};
use studio_core::series::{Member, Series};

use crate::AppState;
use crate::ui::model::{PlaneKind, UiAction, VolumeMode, Workspace};

pub type Scene = (&'static str, fn(&mut AppState));

pub const SCENES: &[Scene] = &[
    ("prepare", |s| s.set_workspace(Workspace::Prepare)),
    ("reconstruct", |s| s.set_workspace(Workspace::Reconstruct)),
    ("explore", |s| s.ui.workspace = Workspace::Explore),
    ("compare", |s| s.ui.workspace = Workspace::Compare),
    ("jobs", |s| s.ui.workspace = Workspace::Jobs),
    ("palette", |s| s.ui.palette_open = true),
    ("project-menu", |s| {
        s.ui.choice_menu = Some(crate::ui::topbar::PROJECT_MENU.into())
    }),
    ("project-settings", |s| {
        s.dispatch(UiAction::ProjectSettings, &mut Tx::default())
    }),
    ("location-menu", |s| {
        s.ui.choice_menu = Some(crate::ui::topbar::LOCATION_MENU.into())
    }),
    ("activity", |s| s.show_activity()),
    ("new-project", |s| {
        s.files.creating = true;
        s.files.panel = crate::app::files::Panel::Connections;
    }),
    ("load-step", |s| {
        step(s, Step::Load);
        s.ui.geometry.kind = "lamino".into();
    }),
    ("load-cone", |s| {
        step(s, Step::Load);
        s.ui.geometry.kind = "cone".into();
    }),
    ("correct-slice", |s| correct(s, PlaneKind::Axial)),
    ("correct-frames", |s| correct(s, PlaneKind::Projection)),
    ("correct-sinogram", |s| correct(s, PlaneKind::Sinogram)),
    ("recipe-menu", |s| {
        step(s, Step::Correct);
        s.ui.choice_menu = Some(crate::ui::steps::RECIPE_MENU.into());
    }),
    ("align-step", |s| {
        step(s, Step::Align);
        s.set_align_fit(&["center".into(), "translations".into()]);
    }),
    ("align-customise", |s| {
        step(s, Step::Align);
        s.set_align_fit(&["center".into(), "translations".into()]);
        s.ui.customise_open = true;
    }),
    ("align-stale", |s| {
        step(s, Step::Align);
        let scan = s.recipe_scan().map(|a| a.id.clone()).unwrap_or_default();
        s.ui.binned_preview = Some((scan, serde_json::json!({"fit":"center"})));
        s.set_align_fit(&["center".into(), "translations".into()]);
    }),
    ("run-timed", |s| {
        step(s, Step::Reconstruct);
        timed_run(s);
    }),
    ("project-closed", |s| {
        s.dispatch(UiAction::CloseProject, &mut Tx::default())
    }),
    ("volume-planes", |s| volume(s, VolumeMode::Planes)),
    ("volume-3d", |s| volume(s, VolumeMode::ThreeD)),
    ("volume-both", |s| volume(s, VolumeMode::Both)),
    ("volume-variant", |s| {
        volume(s, VolumeMode::Planes);
        s.dispatch(UiAction::EditResultStep(Step::Align), &mut Tx::default());
    }),
    ("tiff", |s| {
        if let Some(asset) = s
            .project
            .as_mut()
            .and_then(|p| p.document.assets.first_mut())
        {
            asset.kind = "image_stack".into();
            asset.inspection = serde_json::json!({"image_stack": true, "image_count": 512});
        }
        s.set_workspace(Workspace::Prepare);
        s.ui.inspector_open = true;
    }),
    ("series", |s| {
        let id = series(s);
        s.show_series(&id);
    }),
    ("series-review", |s| {
        let id = series(s);
        s.show_series(&id);
        s.review_next();
    }),
    ("shortcuts", |s| s.ui.shortcuts_open = true),
    ("ask-agent", |s| {
        use studio_core::agents::{Agent, Readiness};
        s.asking.open = Some(s.situation());
        s.asking.readiness.insert(Agent::Claude, Readiness::Ready);
        s.asking.readiness.insert(
            Agent::Codex,
            Readiness::NotReady(
                "Codex is not signed in. Run `codex login` in a terminal, then try again.",
            ),
        );
    }),
    ("closing", |s| {
        s.model.closing = Some(crate::ui::model::ClosingView {
            jobs: vec!["Reconstruct · SIRT".into()],
            saving: true,
            seconds: 12,
        })
    }),
    ("axial", |s| {
        s.ui.workspace = Workspace::Explore;
        s.ui.main_view = PlaneKind::Axial;
    }),
    ("projection", |s| {
        s.ui.workspace = Workspace::Explore;
        s.ui.main_view = PlaneKind::Projection;
    }),
];

fn step(s: &mut AppState, step: Step) {
    s.set_workspace(Workspace::Prepare);
    s.show_step(step);
}

fn correct(s: &mut AppState, view: PlaneKind) {
    step(s, Step::Correct);
    s.ui.main_view = view;
}

/// A finished twelve-minute run of the scan's current recipe, so the run summary can say
/// how long the next one takes.
fn timed_run(s: &mut AppState) {
    let Some(scan) = s.recipe_scan().cloned() else {
        return;
    };
    let steps = steps_to_run(&scan.kind, |step| s.step_settings(&scan, step));
    let resources = s.job_resources(RUN).ok().flatten();
    let Some(project) = s.project.as_mut() else {
        return;
    };
    let input = CapturedInput::from_asset(&scan, project.data_root());
    let mut job = Job::new(RUN, run_parameters(&steps), vec![input]);
    job.inputs[0].open_parameters = crate::app::recipe::effective_open(&scan);
    if let Ok(mut script) = Script::build(&job, false, String::new(), None) {
        script.resources = resources;
        job.script = Some(script);
    }
    job.status = JobStatus::Completed;
    job.started = Some(1_764_400_000_000);
    job.finished = Some(1_764_400_720_000);
    project.document.jobs.push(job);
}

/// The project's first volume, made by a recorded recipe run so its provenance shows.
fn volume(s: &mut AppState, mode: VolumeMode) {
    let Some(project) = s.project.as_mut() else {
        return;
    };
    let doc = &mut project.document;
    let scan = doc.assets.iter().find(|a| a.id == "scan").cloned();
    let result = doc
        .assets
        .iter()
        .find(|a| a.id == "ramp")
        .map(|a| a.id.clone());
    if let (Some(scan), Some(result)) = (scan, result) {
        let input = CapturedInput::from_asset(&scan, project.data_root());
        let mut job = Job::new(
            RUN,
            run_parameters(&steps_to_run(&scan.kind, default_settings)),
            vec![input],
        );
        job.status = JobStatus::Completed;
        job.result = Some(result.clone());
        job.recipe_name = Some("Defaults".into());
        job.finished = Some(1_764_400_000_000);
        project.document.jobs.push(job);
        s.ui.workspace = Workspace::Explore;
        let select = UiAction::SelectAsset {
            id: result,
            extend: false,
        };
        s.dispatch(select, &mut Tx::default());
    }
    s.ui.workspace = Workspace::Explore;
    s.ui.volume_mode = mode;
    s.ui.main_view = if mode == VolumeMode::ThreeD {
        PlaneKind::Volume
    } else {
        PlaneKind::Axial
    };
}

/// Seven scans of one series, one centre far from its neighbours and one partial scan.
fn series(s: &mut AppState) -> String {
    let Some(project) = s.project.as_mut() else {
        return String::new();
    };
    let root = project.data_root().to_path_buf();
    let mut series = Series::new("/dls/k11/data/2026/cuo-flow".into(), None);
    let columns = [1279.6, 1279.9, 1280.1, 1291.4, 1280.4, 1280.2, 1280.6];
    for (i, column) in columns.into_iter().enumerate() {
        let asset = Asset::input(root.join(format!("k11-{}.nxs", 54013 + i)), false);
        let mut job = Job::new(
            RUN,
            run_parameters(&steps_to_run("scan", default_settings)),
            vec![CapturedInput::from_asset(&asset, &root)],
        );
        let views = if i == 5 { 2400 } else { 3600 };
        job.found
            .observe(&serde_json::json!({"value":{"type":"scan","projections":{
            "shape":[views,2160,2560],"axes":[{"coordinates":{"spacing":0.05}}]}},
            "info":{"summary":{"geometry":{"center_uv":[0.,0.]}}}}));
        job.found.column = Some(column);
        job.found.partial = i == 5;
        job.series = Some(series.id.clone());
        job.status = if i == 6 {
            JobStatus::Running
        } else {
            JobStatus::Completed
        };
        series.members.push(Member {
            scan: asset.id.clone(),
            ..Default::default()
        });
        project.document.assets.push(asset);
        project.document.jobs.push(job);
    }
    let id = series.id.clone();
    project.document.series.push(series);
    id
}
