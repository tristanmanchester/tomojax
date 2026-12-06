//! Named states for headless captures (`--scene NAME`), so each screen stays checked by eye.
//!
//! `tools/verify_studio.py` opens a fresh copy of a saved verification project for each
//! capture and applies one of these before frame zero. A scene changes the open project as a
//! person would, and Studio autosaves what it changed, so no two captures share a folder.
use rune::Tx;
use studio_core::project::{Asset, CapturedInput, Job, JobStatus};
use studio_core::recipe::run::{Extent, Where};
use studio_core::recipe::{Doing, RUN, Way};
use studio_core::series::{Member, Series};

use crate::AppState;
use crate::app::scans::Amount;
use crate::ui::model::{PlaneKind, UiAction, VolumeMode, Workspace};

pub type Scene = (&'static str, fn(&mut AppState));

pub const SCENES: &[Scene] = &[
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
        s.files.dialog = crate::app::files::ProjectDialog::New;
        s.files.panel = crate::app::files::Panel::Connections;
        // A typed name shows the results folder a blank field stands for.
        s.files.project_name = rune::TextEdit::new("Walnut");
    }),
    ("scans", |s| scans(s)),
    ("scans-recipe", |s| {
        scans(s);
        s.ui.choice_menu = Some(crate::ui::scans::RECIPE_DIAL.into());
    }),
    ("scans-stop", |s| {
        scans(s);
        let align = s
            .page_scan()
            .and_then(|scan| s.scan_recipe(scan))
            .and_then(|r| r.steps.iter().find(|step| step.operation == "align"))
            .map(|step| step.id.clone());
        s.ui.run.stop_after = align;
        s.ui.choice_menu = Some(crate::ui::scans::STOP_DIAL.into());
    }),
    ("scans-queue", |s| {
        scans(s);
        s.ui.run.place = Where::Queue;
        s.ui.run.amount = Amount::Range;
    }),
    ("scans-results", |s| {
        scans(s);
        run_results(s);
    }),
    ("result", |s| {
        let made = made_results(s);
        if let Some(id) = made.first() {
            s.show_result(id.clone());
        }
    }),
    ("result-record", |s| {
        let made = made_results(s);
        if let Some(id) = made.first() {
            s.show_result(id.clone());
        }
        s.ui.result_record_open = true;
    }),
    ("compare-results", |s| {
        let made = made_results(s);
        let compared = s.compare_results(made);
        set_up(s, compared);
    }),
    ("compare-flip", |s| {
        let made = made_results(s);
        let compared = s.compare_results(made);
        set_up(s, compared);
        s.ui.compare_mode = crate::ui::model::CompareMode::Flip;
        s.ui.compare_flip = 1;
    }),
    ("compare-difference", |s| {
        let made = made_results(s);
        let compared = s.compare_results(made);
        set_up(s, compared);
        s.ui.compare_mode = crate::ui::model::CompareMode::Difference;
    }),
    ("overview", |s| {
        series(s);
        made_results(s);
        s.set_workspace(Workspace::Overview);
    }),
    ("scans-lamino", |s| {
        scans(s);
        s.ui.geometry.scan = "scan".into();
        s.ui.geometry.kind = "lamino".into();
    }),
    ("scans-cone", |s| {
        scans(s);
        s.ui.geometry.scan = "scan".into();
        s.ui.geometry.kind = "cone".into();
    }),
    ("recipes", |s| s.set_workspace(Workspace::Recipes)),
    ("recipe-ways", |s| {
        branches(s);
        let align = s
            .shown_recipe()
            .and_then(|r| r.steps.iter().find(|step| step.operation == "align"))
            .map(|step| step.id.clone());
        s.ui.recipe.open_step = align;
    }),
    ("recipe-four-ways", |s| {
        branches(s);
        let Some(recipe) = s
            .project
            .as_mut()
            .and_then(|p| p.document.recipes.first_mut())
        else {
            return;
        };
        let Some(align) = recipe
            .steps
            .iter_mut()
            .find(|step| step.operation == "align")
        else {
            return;
        };
        align.ways.push(Way::new(
            "Everything",
            Doing::Settings(serde_json::json!({
                "fit": ["center", "tilt", "roll", "translations", "rotations"],
                "motion": "smooth", "iterations": 40})),
        ));
        align.ways.push(Way::new(
            "Opposite views",
            Doing::Settings(serde_json::json!({"fit": "center", "method": "opposite-views"})),
        ));
        s.ui.recipe.open_step = Some(align.id.clone());
    }),
    ("recipe-vary", |s| {
        branches(s);
        let reconstruct = s.shown_recipe().and_then(|r| {
            let step = r
                .steps
                .iter()
                .find(|step| step.operation == "reconstruct")?;
            Some((step.id.clone(), step.ways[0].id.clone()))
        });
        if let Some((step, way)) = reconstruct {
            s.ui.recipe.open_step = Some(step.clone());
            s.ui.recipe.varying = Some((step, way, "iterations".into()));
            s.ui.recipe.vary_values = rune::TextEdit::new("20, 50, 100");
        }
    }),
    ("recipe-removed", |s| {
        branches(s);
        let align = s
            .shown_recipe()
            .and_then(|r| r.steps.iter().find(|step| step.operation == "align"))
            .map(|step| step.id.clone());
        if let Some(align) = align {
            let removed = s.recipe_edit(crate::app::recipes::RecipeAction::Remove(align));
            set_up(s, removed);
        }
    }),
    ("recipe-add", |s| {
        s.set_workspace(Workspace::Recipes);
        s.ui.recipe.adding = true;
    }),
    ("project-closed", |s| {
        s.dispatch(UiAction::CloseProject, &mut Tx::default())
    }),
    ("volume-planes", |s| volume(s, VolumeMode::Planes)),
    ("volume-3d", |s| volume(s, VolumeMode::ThreeD)),
    ("volume-both", |s| volume(s, VolumeMode::Both)),
    ("tiff", |s| {
        if let Some(asset) = s
            .project
            .as_mut()
            .and_then(|p| p.document.assets.first_mut())
        {
            asset.kind = "image_stack".into();
            asset.inspection = serde_json::json!({"image_stack": true, "image_count": 512});
        }
        s.set_workspace(Workspace::Scans);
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
    ("agent-start", |s| {
        use studio_core::agents::{Agent, Readiness};
        s.switch_agent_panel();
        s.agent_panel.open = true;
        s.agent_panel.agent = Some(Agent::Claude);
        s.agent_panel
            .readiness
            .insert(Agent::Claude, Readiness::Ready);
        s.agent_panel.readiness.insert(
            Agent::Codex,
            Readiness::NotReady(
                "Codex is not signed in. Run `codex login` in a terminal, then try again.",
            ),
        );
    }),
    ("agent-panel", |s| agent_conversation(s, false)),
    ("agent-approval", |s| agent_conversation(s, true)),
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

/// A step of a scene that fails shows its error in the banner, so the capture shows the
/// scene isn't the screen it names.
fn set_up(s: &mut AppState, step: Result<(), String>) {
    if let Err(error) = step {
        s.model.error = Some(format!("The scene couldn't be set up: {error}"));
    }
}

/// The Scans page on the project's scan.
fn scans(s: &mut AppState) {
    let select = UiAction::SelectAsset {
        id: "scan".into(),
        extend: false,
    };
    s.dispatch(select, &mut Tx::default());
    s.set_workspace(Workspace::Scans);
}

/// A run of the middle slices through the recipe, as if it had made all but its last
/// result, which is still being made.
fn run_results(s: &mut AppState) {
    branches(s);
    s.set_workspace(Workspace::Scans);
    let Ok(mut run) = s.whole_run("scan") else {
        return;
    };
    run.extent = Extent::Middle { count: 20 };
    run.place = Where::Session;
    let Ok((run, mut jobs)) = s.run_jobs(run) else {
        return;
    };
    let Some(project) = s.project.as_mut() else {
        return;
    };
    let volume = project
        .document
        .assets
        .iter()
        .find(|a| a.id == "ramp")
        .cloned();
    for job in &mut jobs {
        job.status = JobStatus::Running;
        job.started = Some(1_796_130_000_000);
        job.progress = Some(0.4);
        let count = job.planned.len().saturating_sub(1);
        let mut made = vec![];
        for (index, planned) in job.planned.iter_mut().take(count).enumerate() {
            let Some(mut asset) = volume.clone() else {
                break;
            };
            asset.id = format!("result-{}-{index}", job.id);
            asset.name.clone_from(&planned.name);
            asset.parent = Some("scan".into());
            asset.created = 1_796_130_060_000 + index as u64 * 60_000;
            planned.asset = Some(asset.id.clone());
            made.push(asset);
        }
        for (asset, planned) in made.iter_mut().zip(&job.planned) {
            let mut record = job.record(planned);
            // Each branch took the time up to when it was made.
            record.took = job.started.map(|s| asset.created - s);
            asset.made = Some(record);
        }
        project.document.assets.extend(made);
    }
    project.document.runs.push(run);
    project.document.jobs.extend(jobs);
    s.refresh_model();
}

/// The results a run of the middle slices made, as `run_results` leaves them.
fn made_results(s: &mut AppState) -> Vec<String> {
    scans(s);
    run_results(s);
    s.project
        .as_ref()
        .map(|p| {
            p.document
                .assets
                .iter()
                .filter(|a| a.made.is_some())
                .map(|a| a.id.clone())
                .collect()
        })
        .unwrap_or_default()
}

/// The project's first recipe given two ways to align and two to reconstruct, which makes
/// four results.
fn branches(s: &mut AppState) {
    s.set_workspace(Workspace::Recipes);
    let Some(recipe) = s
        .project
        .as_mut()
        .and_then(|p| p.document.recipes.first_mut())
    else {
        return;
    };
    for step in &mut recipe.steps {
        match step.operation.as_str() {
            "align" => step.ways.push(Way::new(
                "Drift and tilt",
                Doing::Settings(serde_json::json!({"fit": ["center", "translations", "tilt"]})),
            )),
            "reconstruct" => {
                step.ways[0].name = "FBP".into();
                step.ways[0].doing = Doing::Settings(serde_json::json!({"method": "fbp"}));
                step.ways.push(Way::new(
                    "FISTA-TV",
                    Doing::Settings(serde_json::json!({"method": "fista", "iterations": 50})),
                ));
            }
            _ => {}
        }
    }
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
        let mut job = Job::new(RUN, serde_json::json!({}), vec![input]);
        job.status = JobStatus::Completed;
        job.result = Some(result.clone());
        job.recipe_name = Some("Defaults".into());
        job.finished = Some(1_796_130_000_000);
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
            serde_json::json!({}),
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

/// A conversation in the agent panel about two results of the scan's run, the agent having
/// listed and opened them; with `asking`, it waits for the person to approve a click.
fn agent_conversation(s: &mut AppState, asking: bool) {
    use crate::app::links::{Target, View};
    use serde_json::json;
    use studio_core::agents::panel::{Conversation, Item, ToolStatus};
    let made = made_results(s);
    let Some(first) = made.first().cloned() else {
        return;
    };
    s.show_result(first.clone());
    let links: Vec<String> = made
        .iter()
        .take(2)
        .filter_map(|id| {
            let asset = s.project.as_ref()?.document.asset(id)?;
            s.result_link(asset, View::default())
        })
        .collect();
    let scan = s.link(&Target::Scan("scan".into())).unwrap_or_default();
    let items = crate::agent::items::items(s);
    let at = |link: &String| format!("{link}?plane=axial&slice=10");
    let mut conversation = vec![
        Item::Person {
            text: format!(
                "Which of these looks sharper at the edge of the skull?\nAbout result: {}",
                links.first().map(at).unwrap_or_default()
            ),
        },
        Item::Tool {
            id: "t1".into(),
            name: "studio_items".into(),
            input: json!({}),
            status: ToolStatus::Done,
            result: items,
            images: vec![],
        },
        Item::Tool {
            id: "t2".into(),
            name: "studio_open".into(),
            input: json!({"link": links.get(1).cloned().unwrap_or_default()}),
            status: ToolStatus::Done,
            result: "Showing the result.".into(),
            images: vec![],
        },
        Item::Agent {
            text: format!(
                "Both come from {scan}. The edge is cleaner in {}: the ring around the skull is a pixel narrower, and the noise inside it is lower.\n\nI can put them side by side at slice 10 so you can flip between them.",
                links.get(1).map(at).unwrap_or_default()
            ),
        },
    ];
    if asking {
        conversation.push(Item::Tool {
            id: "t3".into(),
            name: "studio_act".into(),
            input: json!({"action": "click", "key": "compare-ticked"}),
            status: ToolStatus::Running,
            result: String::new(),
            images: vec![],
        });
        s.agent_panel.ask(1, "Click \u{201c}Compare\u{201d}".into());
        s.agent_panel.working = true;
    }
    s.agent_panel.conversation = Conversation {
        agent: Some("Claude".into()),
        session: Some("scene".into()),
        items: conversation,
        cost_usd: 0.0412,
        tokens: 0,
    };
    s.agent_panel.agent = Some(studio_core::agents::Agent::Claude);
    s.agent_panel.expanded.insert("t1".into());
    s.agent_panel.open = true;
}
