//! Exercise native layout and event routing with the real application state.
use rune::{Env, Runtime, TextEdit, runtime::ElementInfo};
use tempfile::TempDir;

use super::{model::*, view};
use crate::{
    AppState,
    project::{Asset, Project},
};

pub(super) fn runtime(state: AppState, size: (f32, f32)) -> Runtime<AppState> {
    let mut runtime = Runtime::new(state, view, size, Env::new(false, 1.));
    runtime.frame(0.);
    runtime.frame(1. / 60.);
    runtime
}

pub(super) fn find(runtime: &Runtime<AppState>, key: &str) -> ElementInfo {
    runtime
        .elements()
        .into_iter()
        .find(|element| element.key.as_deref() == Some(key))
        .unwrap_or_else(|| panic!("missing native element: {key}"))
}

pub(super) fn click(runtime: &mut Runtime<AppState>, key: &str) {
    let rect = find(runtime, key).rect;
    let (x, y) = (rect[0] + rect[2] / 2., rect[1] + rect[3] / 2.);
    runtime.pointer_move(x, y);
    runtime.pointer_down(x, y);
    runtime.pointer_up(x, y);
    runtime.frame(1. / 60.);
}

pub(super) fn project_state() -> (TempDir, AppState) {
    let directory = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(directory.path(), true).unwrap());
    state.model.project = Some(ProjectView {
        name: "Layout test project".into(),
        path: directory.path().display().to_string(),
        ..Default::default()
    });
    state.model.error = None;
    (directory, state)
}

/// Test presentation metadata only: no fixture image enters production code.
pub(super) fn viewing_state() -> (TempDir, AppState) {
    let (directory, mut state) = project_state();
    let path = directory.path().join("specimen.nxs");
    std::fs::write(&path, []).unwrap();
    let mut asset = Asset::input(path.clone(), false);
    asset.name = "Registered test volume".into();
    state.model.active_asset = Some(asset.id.clone());
    state.model.selected_assets.insert(asset.id.clone());
    state.model.assets.push(AssetView {
        id: asset.id.clone(),
        name: asset.name.clone(),
        kind: AssetKind::Volume,
        path: path.display().to_string(),
        shape: vec![32, 40, 48],
        ..Default::default()
    });
    state.project.as_mut().unwrap().document.assets.push(asset);
    for (kind, count, axes) in [
        (PlaneKind::Axial, 32, ["y", "x"]),
        (PlaneKind::Coronal, 40, ["z", "x"]),
        (PlaneKind::Sagittal, 48, ["z", "y"]),
        (PlaneKind::Sinogram, 40, ["view", "u"]),
        (PlaneKind::Volume, 1, ["", " "]),
    ] {
        state.model.planes.insert(
            kind,
            PlaneView {
                available: true,
                pixel_shape: [40, 48],
                spacing: [1., 1.],
                axes: axes.map(str::to_owned),
                count,
                index: count / 2,
                ..Default::default()
            },
        );
    }
    state.ui.display.indices = [16, 20, 24];
    (directory, state)
}

#[test]
fn minimum_window_keeps_canvas_inputs_and_export_action_usable() {
    let (_directory, state) = viewing_state();
    let runtime = runtime(state, (1180., 780.));
    let canvas = find(&runtime, "canvas-area-8");
    assert!(canvas.rect[2] > 500. && canvas.rect[3] > 270., "{canvas:?}");
    let inspector = find(&runtime, "inspector").rect;
    let low = find(&runtime, "window-low").rect;
    let high = find(&runtime, "window-high").rect;
    for rect in [low, high] {
        assert!(
            rect[2] > 70. && rect[3] >= 20.,
            "unusable numeric input: {rect:?}"
        );
        assert!(rect[0] >= inspector[0] && rect[0] + rect[2] <= inspector[0] + inspector[2]);
    }
    assert!(low[0] + low[2] <= high[0], "window inputs overlap");
    let export = find(&runtime, "export-result");
    assert!(
        export.visible[3] >= 39. && export.visible[1] + export.visible[3] <= 780.,
        "export footer is hidden"
    );
    for key in [
        "colormap-gray",
        "colormap-bone",
        "colormap-viridis",
        "colormap-magma",
    ] {
        assert!(find(&runtime, key).rect[2] > 40., "{key} is compressed");
    }
}

#[test]
fn long_processing_forms_scroll_without_shrinking_the_queue_action() {
    let (_directory, mut state) = viewing_state();
    state.ui.workspace = Workspace::Reconstruct;
    state.ui.advanced_open = true;
    state.model.backend.ready = true;
    let runtime = runtime(state, (1180., 780.));
    let scroll = find(&runtime, "inspector-scroll").rect;
    // A scan's reconstruction is a step of its recipe, which runs from the run panel.
    let queue = find(&runtime, "run-recipe");
    assert!(scroll[3] > 350.);
    assert!(queue.focusable && queue.visible[3] >= 39.);
    assert!(
        queue.rect[1] >= scroll[1] + scroll[3],
        "queue action overlaps its scroll region"
    );
    let iterations = find(&runtime, "parameter-iterations");
    assert!(iterations.rect[2] > 180. && iterations.rect[3] >= 20.);
}

#[test]
fn enlarging_a_side_plane_makes_it_the_large_one() {
    let (_directory, mut state) = viewing_state();
    state.ui.workspace = Workspace::Explore;
    state.ui.main_view = PlaneKind::Axial;
    let mut runtime = runtime(state, (1540., 980.));
    click(&mut runtime, "enlarge-coronal");
    assert_eq!(runtime.state.ui.main_view, PlaneKind::Coronal);
    assert!(runtime.state.model.error.is_none());
}

#[test]
fn command_search_runs_the_visible_action_and_closes_the_palette() {
    let mut state = AppState::init();
    state.ui.palette_open = true;
    state.ui.command_query = TextEdit::new("Fit image");
    state.ui.display.zoom = 3.;
    let mut runtime = runtime(state, (1180., 780.));
    assert!(
        find(&runtime, "command-search").focused,
        "palette must focus search on open"
    );
    let options = runtime
        .elements()
        .into_iter()
        .filter(|e| e.role == "option")
        .collect::<Vec<_>>();
    assert_eq!(options.len(), 1);
    assert_eq!(options[0].label.as_deref(), Some("Fit image"));
    click(&mut runtime, "command-fit");
    assert_eq!(runtime.state.ui.display.zoom, 1.);
    assert!(!runtime.state.ui.palette_open);
}

#[test]
fn dropping_on_welcome_explains_the_required_project() {
    let mut runtime = runtime(AppState::init(), (1180., 780.));
    runtime.drop_files(vec!["/tmp/specimen.nxs".into()], Some((400., 300.)));
    runtime.frame(1. / 60.);
    assert!(
        runtime
            .state
            .model
            .error
            .as_deref()
            .is_some_and(|e| e.contains("Create or open a project"))
    );
    assert!(find(&runtime, "error-banner").visible[3] > 0.);
}

#[test]
fn dropping_multiple_files_keeps_each_path_and_original() {
    let (directory, state) = project_state();
    let paths = ["first specimen; (a).nxs", "second specimen [b].nxs"]
        .map(|name| directory.path().join(name));
    for path in &paths {
        std::fs::write(path, b"test source retained").unwrap();
    }
    let mut runtime = runtime(state, (1180., 780.));
    runtime.drop_files(paths.to_vec(), Some((500., 300.)));
    runtime.frame(1. / 60.);
    let project = runtime.state.project.as_ref().unwrap();
    assert_eq!(project.document.assets.len(), 2);
    for path in paths {
        // The project's root is canonical: macOS's temporary folder sits behind /var -> /private/var.
        let canonical = path.canonicalize().unwrap();
        assert!(
            project
                .document
                .assets
                .iter()
                .any(|asset| project.resolve(&asset.path).lexical() == canonical)
        );
        assert_eq!(std::fs::read(path).unwrap(), b"test source retained");
    }
    assert_eq!(runtime.state.ui.workspace, Workspace::Prepare);
    assert_eq!(runtime.state.ui.operation, "open");
}

#[test]
fn comparison_uses_each_result_grid_when_the_active_asset_has_no_plane() {
    let (_directory, mut state) = viewing_state();
    state.ui.workspace = Workspace::Compare;
    let mut second = state.model.assets[0].clone();
    second.id = "second-result".into();
    second.name = "Other registered result".into();
    state.model.compare_left = Some(state.model.assets[0].id.clone());
    state.model.compare_right = Some(second.id.clone());
    state.model.assets.push(second);
    state.model.planes.clear();
    state.model.comparison_count = 32;
    state.model.comparison_index = 16;
    state.model.comparison_planes = [
        Some(PlaneView {
            available: true,
            pixel_shape: [20, 40],
            spacing: [2., 1.],
            axes: ["y".into(), "x".into()],
            index: 16,
            count: 32,
            ..Default::default()
        }),
        Some(PlaneView {
            available: true,
            pixel_shape: [40, 20],
            spacing: [1., 3.],
            axes: ["y".into(), "x".into()],
            index: 16,
            count: 48,
            ..Default::default()
        }),
    ];
    let runtime = runtime(state, (1180., 780.));
    for (mark, aspect) in [(6, 1.), (7, 1.5)] {
        let canvas = find(&runtime, &format!("scientific-canvas-{mark}"));
        let side = runtime.state.model.comparison_planes[usize::from(mark == 7)]
            .as_ref()
            .unwrap();
        assert!((side.aspect() - aspect).abs() < 0.01, "{canvas:?}");
        let drawn = crate::imaging::image_rect(
            canvas.rect,
            side.aspect(),
            &crate::imaging::DisplaySettings::default(),
        );
        assert!((drawn[2] / drawn[3] - aspect).abs() < 0.01, "{drawn:?}");
        assert!(canvas.visible[2] > 200. && canvas.visible[3] > 150.);
    }
    assert!(
        find(&runtime, "image-index").focusable,
        "comparison slice navigation must remain available"
    );
}

#[test]
fn fixed_region_planes_do_not_claim_a_one_voxel_volume() {
    let (_directory, mut state) = viewing_state();
    state.model.assets[0].kind = AssetKind::Other;
    state.model.assets[0].shape = vec![12, 18];
    state.ui.main_view = PlaneKind::Axial;
    state.model.planes.remove(&PlaneKind::Volume);
    for plane in state.model.planes.values_mut() {
        plane.count = 1;
        plane.index = 0;
    }
    let runtime = runtime(state, (1180., 780.));
    let text = runtime
        .elements()
        .into_iter()
        .filter_map(|element| element.text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("12 × 18"));
    assert!(
        !text.contains("1 × 1 × 1"),
        "fixed previews are not a reconstructed volume"
    );
    assert!(!text.contains("Drag to place the linked crosshair"));
}

#[test]
fn derived_sidebar_label_names_the_operation_even_for_simulated_inputs() {
    let (_directory, mut state) = viewing_state();
    state.model.assets[0].simulated = true;
    state.model.assets[0].operation = Some("reconstruct".into());
    let runtime = runtime(state, (1440., 900.));
    let text = runtime
        .elements()
        .into_iter()
        .filter_map(|element| element.text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("Reconstruction"));
    assert!(!text.contains("Simulated volume"));
}

#[test]
fn welcome_and_empty_states_show_only_the_project_actions() {
    let welcome = runtime(AppState::init(), (1440., 900.));
    let text = welcome
        .elements()
        .into_iter()
        .filter_map(|element| element.text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("Create a project"));
    assert!(text.contains("Open project"));
    assert!(!text.contains("Projects contain"));
    assert!(!text.contains("make the data your own"));
    assert!(find(&welcome, "new-project").focusable);
    let (_directory, state) = project_state();
    let empty = runtime(state, (1440., 900.));
    let text = empty
        .elements()
        .into_iter()
        .filter_map(|element| element.text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("No scans in this project"));
    assert!(!text.contains("referenced in place"));
    assert!(find(&empty, "empty-add-scans").focusable);
    assert!(find(&empty, "empty-add-folder").focusable);
}

#[test]
fn native_job_record_keeps_nested_progress_units_plots_and_critical_notes() {
    use crate::protocol::Progress;
    use serde_json::json;
    let (_directory, mut state) = project_state();
    let mut job = crate::project::Job::new("align", json!({}), vec![]);
    for (task, parent, name, total, unit) in [
        (1, None, "align", Some(2), "levels"),
        (2, Some(1), "level", Some(12), "steps"),
        (3, Some(2), "step", Some(3), "iterations"),
    ] {
        job.telemetry.apply(
            "run-1",
            &Progress::Started {
                schema: 2,
                task,
                time: 0.,
                parent,
                name: name.into(),
                label: name.into(),
                total,
                unit: unit.into(),
            },
        );
    }
    for step in 1..=2 {
        job.telemetry.apply(
            "run-1",
            &Progress::Advanced {
                schema: 2,
                task: 2,
                time: step as f64,
                done: step,
                total: Some(12),
                eta: Some(30.),
                metrics: [
                    ("objective".into(), json!(1. / step as f64)),
                    ("pose_step_rms".into(), json!(0.01 * step as f64)),
                ]
                .into_iter()
                .collect(),
            },
        );
    }
    job.telemetry.apply(
        "run-1",
        &Progress::Paused {
            schema: 2,
            task: 2,
            time: 2.,
        },
    );
    job.telemetry.apply(
        "run-1",
        &Progress::Note {
            schema: 2,
            task: Some(2),
            time: 2.,
            level: "critical".into(),
            message: "Recorded numerical warning".into(),
        },
    );
    state.model.jobs.push(JobView {
        id: job.id.clone(),
        name: "Alignment".into(),
        operation: "align".into(),
        status: JobStatus::Paused,
        ..Default::default()
    });
    state.ui.selected_job = Some(job.id.clone());
    state.project.as_mut().unwrap().document.jobs.push(job);
    state.ui.workspace = Workspace::Jobs;
    let runtime = runtime(state, (1440., 900.));
    let elements = runtime.elements();
    let text = elements
        .iter()
        .filter_map(|element| element.text.as_deref())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("2 / 12 steps · paused"), "{text}");
    assert!(text.contains("About 30 s left · paused"));
    assert!(text.contains("Recorded numerical warning"));
    for task in 1..=3 {
        find(&runtime, &format!("task-run-1-{task}"));
    }
    for (metric, title) in [("objective", "Fit error"), ("pose_step_rms", "Pose change")] {
        let plot = find(&runtime, &format!("metric-plot-{metric}"));
        let unit = &crate::progress::metric_registry()[metric].unit;
        assert_eq!(
            plot.label.as_deref(),
            Some(format!("{title} against step number, {unit}").as_str())
        );
    }
}

#[test]
fn job_controls_stay_visible_above_a_long_expanded_history() {
    use crate::protocol::Progress;
    use serde_json::json;
    let (_directory, mut state) = project_state();
    let mut job = crate::project::Job::new("align", json!({}), vec![]);
    for task in 1..=40 {
        job.telemetry.apply(
            "run",
            &Progress::Started {
                schema: 2,
                task,
                time: task as f64,
                parent: (task > 1).then_some(1),
                name: if task == 1 { "align" } else { "step" }.into(),
                label: format!("task {task}"),
                total: Some(40),
                unit: "steps".into(),
            },
        );
    }
    let id = job.id.clone();
    state.model.jobs.push(JobView {
        id: id.clone(),
        name: "Alignment".into(),
        operation: "align".into(),
        status: JobStatus::Paused,
        can_pause: true,
        ..Default::default()
    });
    state.project.as_mut().unwrap().document.jobs.push(job);
    state.ui.workspace = Workspace::Jobs;
    state.ui.selected_job = Some(id.clone());
    let mut runtime = runtime(state, (1440., 900.));
    for key in [format!("resume-job-{id}"), format!("cancel-job-{id}")] {
        let button = find(&runtime, &key);
        assert!(
            button.visible[3] >= 29. && button.rect[1] < 450.,
            "{button:?}"
        );
    }
    click(&mut runtime, &format!("job-details-{id}"));
    assert!(runtime.state.ui.selected_job.is_none());
}

#[test]
fn processing_menu_routes_each_operation_to_one_workspace() {
    let (_dir, mut state) = project_state();
    // An empty project's Process asks for a scan; another operation, chosen from the
    // commands, shows the operation menu.
    state.set_operation("correct", None);
    let mut rt = runtime(state, (1540., 980.));
    let mut seen = std::collections::BTreeSet::new();
    for (tab, mandatory, excluded) in [("process", ["correct", "slice"], "explore")] {
        click(&mut rt, &format!("workspace-{tab}"));
        click(&mut rt, "operation-selector");
        let keys = rt
            .elements()
            .into_iter()
            .filter(|e| !e.exiting)
            .filter_map(|e| e.key)
            .collect::<Vec<_>>();
        for mandatory in mandatory {
            assert!(keys.contains(&format!("operation-{mandatory}")));
        }
        assert!(
            !keys.contains(&format!("operation-{excluded}")),
            "{tab}: {keys:?}"
        );
        for key in keys
            .iter()
            .filter_map(|k| k.strip_prefix("operation-"))
            .filter(|key| !matches!(*key, "menu" | "selector"))
        {
            assert!(seen.insert(key.to_owned()), "duplicate operation {key}");
        }
    }
    assert_eq!(
        seen.len(),
        crate::operations::GROUPS
            .iter()
            .map(|g| g.operations.len())
            .sum::<usize>()
    );
}

#[test]
fn filter_picker_and_solver_fields_follow_the_submitted_method() {
    let (_dir, mut state) = project_state();
    state.set_workspace(Workspace::Reconstruct);
    state.set_operation(
        "reconstruct",
        Some(&serde_json::json!({"method":"fbp","filter":"hann","iterations":12})),
    );
    let mut rt = runtime(state, (1540., 980.));
    click(&mut rt, "parameter-filter");
    find(&rt, "parameter-filter-shepp-logan");
    assert!(
        !rt.elements()
            .iter()
            .any(|e| e.key.as_deref() == Some("parameter-iterations"))
    );
    let parameters =
        |state: &AppState| crate::forms::parameters(&state.ui, &state.catalog).unwrap();
    assert_eq!(parameters(&rt.state)["filter"], "hann");
    assert!(parameters(&rt.state).get("iterations").is_none());
    rt.state
        .ui
        .parameter_choices
        .insert("method".into(), "fista".into());
    rt.invalidate();
    rt.frame(0.1);
    find(&rt, "parameter-iterations");
    find(&rt, "parameter-tv_weight");
    assert!(
        !rt.elements()
            .iter()
            .any(|e| !e.exiting && e.key.as_deref() == Some("parameter-filter"))
    );
    assert_eq!(parameters(&rt.state)["iterations"], 12);
    assert!(parameters(&rt.state).get("filter").is_none());
}

#[test]
fn navigator_rename_survives_reopen_without_changing_the_job_or_provenance() {
    let (dir, mut state) = viewing_state();
    let doc = &mut state.project.as_mut().unwrap().document;
    let asset = &mut doc.assets[0];
    let id = asset.id.clone();
    let provenance = crate::protocol::Provenance {
        operation: "simulate".into(),
        parameters: serde_json::json!({"phantom":"cube"}),
        inputs: vec![],
    };
    asset.provenance = Some(provenance);
    let before = serde_json::to_value(&asset.provenance).unwrap();
    let mut job =
        crate::project::Job::new("simulate", serde_json::json!({"phantom":"cube"}), vec![]);
    job.result = Some(id.clone());
    job.status = crate::project::JobStatus::Completed;
    doc.jobs.push(job);
    let jobs = serde_json::to_value(&doc.jobs).unwrap();
    state.model.assets[0].operation = Some("simulate".into());
    let mut rt = runtime(state, (1180., 780.));
    click(&mut rt, "rename-result");
    rt.state
        .ui
        .rename_draft
        .replace_text(" Calibration sphere ");
    rt.frame(0.1);
    click(&mut rt, "save-result-name");
    rt.state.shutdown();
    drop(rt);
    let project = Project::open(dir.path(), false).unwrap();
    let result = project.document.asset(&id).unwrap();
    assert_eq!(result.name, "Calibration sphere");
    assert_eq!(serde_json::to_value(&result.provenance).unwrap(), before);
    assert_eq!(serde_json::to_value(&project.document.jobs).unwrap(), jobs);
}

#[test]
fn contextual_tools_and_named_toolbar_controls_fit_the_workspace() {
    for (kind, control) in [
        (PlaneKind::Volume, "render-brightest"),
        (PlaneKind::Axial, "tool-distance"),
    ] {
        let (_dir, mut state) = viewing_state();
        state.ui.main_view = kind;
        let rt = runtime(state, (1180., 780.));
        let element = find(&rt, control);
        assert!(element.visible[3] >= 24., "{control} {:?}", element.visible);
        for (key, name) in [
            ("toggle-inspector", "Inspector"),
            ("toggle-jobs", "Activity"),
            ("shortcut-settings", "Keyboard shortcuts"),
        ] {
            let e = find(&rt, key);
            assert_eq!(e.label.as_deref(), Some(name));
            assert!(e.visible[0] + e.visible[2] <= 1180. && e.visible[3] >= 32.);
        }
        find(&rt, "export-result");
    }
}

#[test]
fn explorer_labels_physical_pitch_and_keeps_one_save_status() {
    let (_dir, mut state) = viewing_state();
    state.model.assets[0].voxel_pitch = Some([0.5, 0.75, 2.]);
    state.model.assets[0].units = "mm".into();
    let rt = runtime(state, (1540., 980.));
    let elements = rt.elements();
    assert!(
        elements
            .iter()
            .filter_map(|e| e.text.as_deref())
            .any(|text| text.contains("voxels of 0.5 × 0.75 × 2 mm"))
    );
    let saved = elements
        .iter()
        .filter(|e| e.text.as_deref() == Some("Project saved"))
        .collect::<Vec<_>>();
    assert_eq!(saved.len(), 1);
    assert!(saved[0].rect[1] >= 950.);
    assert!(
        elements
            .iter()
            .any(|e| e.text.as_deref() == Some("Explore") && e.path.contains("inspector"))
    );
}

#[test]
fn job_row_shows_one_status_and_preserves_stage_detail() {
    let (_dir, mut state) = project_state();
    state.ui.workspace = Workspace::Jobs;
    state.model.jobs.push(JobView {
        id: "result-job".into(),
        name: "Specimen · FBP".into(),
        operation: "Reconstruction".into(),
        status: JobStatus::Completed,
        stage: "Complete".into(),
        ..Default::default()
    });
    let mut rt = runtime(state, (1540., 980.));
    assert_eq!(
        rt.elements()
            .iter()
            .filter(|e| e.text.as_deref() == Some("Complete"))
            .count(),
        1
    );
    rt.update(|s, _| s.model.jobs[0].stage = "Plan ready".into());
    rt.frame(0.1);
    assert!(
        rt.elements()
            .iter()
            .any(|e| e.text.as_deref() == Some("Plan ready"))
    );
}

fn comparison_state(note: Option<&str>) -> (TempDir, AppState) {
    let (directory, mut state) = viewing_state();
    state.ui.workspace = Workspace::Compare;
    let mut second = state.model.assets[0].clone();
    second.id = "second-result".into();
    second.name = "Other registered result".into();
    state.model.compare_left = Some(state.model.assets[0].id.clone());
    state.model.compare_right = Some(second.id.clone());
    state.model.assets.push(second);
    state.model.comparison_note = note.map(str::to_owned);
    (directory, state)
}

#[test]
fn compare_switches_planes_and_modes_and_offers_no_export() {
    let (_directory, state) = comparison_state(None);
    let rt = runtime(state, (1540., 980.));
    for key in [
        "compare-plane-axial",
        "compare-plane-coronal",
        "compare-plane-sagittal",
        "compare-mode-side-by-side",
        "compare-mode-split",
        "compare-mode-difference",
        "swap-comparison",
    ] {
        assert!(find(&rt, key).focusable, "{key}");
    }
    assert!(
        rt.elements()
            .iter()
            .all(|e| e.key.as_deref() != Some("export-result"))
    );
}

#[test]
fn split_and_difference_need_one_shared_grid() {
    let (_directory, state) = comparison_state(Some(
        "The volumes have different grids, so slices are paired by number, not by position",
    ));
    let rt = runtime(state, (1540., 980.));
    assert!(find(&rt, "compare-mode-side-by-side").focusable);
    for key in ["compare-mode-split", "compare-mode-difference"] {
        assert!(!find(&rt, key).focusable, "{key}");
    }
}

#[test]
fn result_picker_lists_volumes_in_place_and_closes_on_choice() {
    let (_directory, state) = comparison_state(None);
    let mut rt = runtime(state, (1540., 980.));
    click(&mut rt, "compare-right");
    assert_eq!(rt.state.ui.compare_menu, Some(1));
    rt.frame(0.5); // let the list finish appearing before pressing an option
    let left_id = rt.state.model.compare_left.clone().unwrap();
    click(&mut rt, &format!("compare-right-{left_id}"));
    assert_eq!(
        rt.state.model.compare_right.as_deref(),
        Some(left_id.as_str())
    );
    assert_eq!(rt.state.ui.compare_menu, None);
}

#[test]
fn child_results_drop_the_parent_prefix_and_custom_names_stay_whole() {
    let (_directory, mut state) = viewing_state();
    let parent = state.model.assets[0].clone();
    for (id, name) in [
        ("derived", format!("{} · FBP", parent.name)),
        ("custom", "Best slice set".into()),
    ] {
        state.model.assets.push(AssetView {
            id: id.into(),
            name,
            kind: AssetKind::Volume,
            parent: Some(parent.id.clone()),
            operation: Some("reconstruct".into()),
            ..Default::default()
        });
    }
    let rt = runtime(state, (1540., 980.));
    let texts: Vec<String> = rt.elements().into_iter().filter_map(|e| e.text).collect();
    assert!(texts.iter().any(|t| t == "FBP"));
    assert!(texts.iter().any(|t| t == "Best slice set"));
}

#[test]
fn the_top_bar_names_the_project_only_while_the_navigator_is_hidden() {
    for tree_open in [true, false] {
        let (_directory, mut state) = viewing_state();
        state.ui.tree_open = tree_open;
        let name = state.model.project.as_ref().unwrap().name.clone();
        let rt = runtime(state, (1540., 980.));
        let shown = rt
            .elements()
            .iter()
            .filter(|e| e.text.as_deref() == Some(name.as_str()))
            .count();
        assert_eq!(shown, 1, "tree_open={tree_open}");
    }
}

#[test]
fn removing_an_asset_needs_confirmation_and_leaves_its_file_on_disk() {
    let (_directory, state) = viewing_state();
    let id = state.model.assets[0].id.clone();
    let path = state
        .project
        .as_ref()
        .unwrap()
        .resolve(&state.project.as_ref().unwrap().document.assets[0].path);
    let mut rt = runtime(state, (1540., 980.));
    click(&mut rt, "remove-asset");
    assert_eq!(rt.state.ui.confirm_remove.as_deref(), Some(id.as_str()));
    assert!(
        rt.state
            .project
            .as_ref()
            .unwrap()
            .document
            .asset(&id)
            .is_some()
    );
    rt.frame(0.5);
    click(&mut rt, "confirm-remove-asset");
    assert!(
        rt.state
            .project
            .as_ref()
            .unwrap()
            .document
            .asset(&id)
            .is_none()
    );
    assert!(path.lexical().exists());
}

#[test]
fn an_asset_used_by_a_queued_job_cannot_be_removed() {
    let (_directory, mut state) = viewing_state();
    let id = state.model.assets[0].id.clone();
    let project = state.project.as_mut().unwrap();
    let input = project.capture(&id).unwrap();
    project.document.jobs.push(crate::project::Job::new(
        "reconstruct",
        serde_json::json!({}),
        vec![input],
    ));
    state.ui.confirm_remove = Some(id.clone());
    let mut rt = runtime(state, (1540., 980.));
    click(&mut rt, "confirm-remove-asset");
    assert!(
        rt.state
            .project
            .as_ref()
            .unwrap()
            .document
            .asset(&id)
            .is_some()
    );
    assert!(
        rt.state
            .model
            .error
            .as_deref()
            .is_some_and(|e| e.contains("Cancel the job first"))
    );
}

#[test]
fn the_active_asset_stays_in_the_selection() {
    let (directory, state) = viewing_state();
    let mut rt = runtime(state, (1180., 780.));
    let first = rt.state.model.active_asset.clone().unwrap();
    let path = directory.path().join("second.nxs");
    std::fs::write(&path, []).unwrap();
    let second = Asset::input(path, false);
    let second_id = second.id.clone();
    rt.update(|s, _| s.project.as_mut().unwrap().document.assets.push(second));
    let select = |rt: &mut Runtime<AppState>, id: &str| {
        let id = id.to_owned();
        rt.update(move |s, tx| s.dispatch(UiAction::SelectAsset { id, extend: true }, tx));
    };
    select(&mut rt, &second_id);
    assert_eq!(
        rt.state.model.active_asset.as_deref(),
        Some(second_id.as_str())
    );
    // Taking the active asset out of the selection activates what remains.
    select(&mut rt, &second_id);
    assert_eq!(rt.state.model.selected_assets.len(), 1);
    assert_eq!(rt.state.model.active_asset.as_deref(), Some(first.as_str()));
    // Deselecting the last one leaves nothing to process.
    select(&mut rt, &first);
    assert!(rt.state.model.selected_assets.is_empty());
    assert_eq!(rt.state.model.active_asset, None);
    // Removing the active asset from the project activates what stays selected.
    select(&mut rt, &first);
    select(&mut rt, &second_id);
    let removed = second_id.clone();
    rt.update(move |s, tx| s.dispatch(UiAction::RemoveAsset(removed), tx));
    assert_eq!(rt.state.model.active_asset.as_deref(), Some(first.as_str()));
}

#[test]
fn a_close_waiting_for_a_checkpoint_says_so_and_offers_quit_now() {
    let (_directory, mut state) = viewing_state();
    state.model.closing = Some(ClosingView {
        jobs: vec!["Reconstruct · SIRT".into()],
        saving: false,
        seconds: 0,
    });
    let quiet = runtime(state, (1440., 900.));
    assert!(
        !quiet
            .elements()
            .iter()
            .any(|e| e.key.as_deref() == Some("closing-dialog")),
        "a close that needs no wait does not flash the panel"
    );
    let mut state = quiet.state;
    state.model.closing = Some(ClosingView {
        jobs: vec!["Reconstruct · SIRT".into()],
        saving: true,
        seconds: 72,
    });
    let saving = runtime(state, (1440., 900.));
    let dialog = find(&saving, "closing-dialog");
    assert!(dialog.visible[2] > 300., "{dialog:?}");
    assert_eq!(
        dialog.label.as_deref(),
        Some("Saving progress before closing")
    );
    assert!(find(&saving, "quit-now").focusable);
    assert!(
        saving
            .elements()
            .iter()
            .any(|e| e.text.as_deref() == Some("Waiting 1:12"))
    );
    // Without word of a checkpoint after a moment, the job has none: it is being stopped.
    let mut state = saving.state;
    state.model.closing = Some(ClosingView {
        jobs: vec!["Reconstruct · SIRT".into()],
        saving: false,
        seconds: 2,
    });
    let stopping = runtime(state, (1440., 900.));
    assert_eq!(
        find(&stopping, "closing-dialog").label.as_deref(),
        Some("Stopping a running job before closing")
    );
    assert!(find(&stopping, "quit-now").focusable);
}

/// Export options whose values are a known set are picked from a menu that names each
/// value; the chosen value is what the export receives.
#[test]
fn export_options_with_known_values_are_picked_by_name() {
    let (_directory, mut state) = viewing_state();
    state.model.assets[0].export = Export::Volume;
    state.ui.export_format = "ImageJ TIFF".into();
    let mut rt = runtime(state, (1440., 1600.));
    for (key, value, name) in [
        ("dtype", "uint16", "16-bit integer"),
        ("axis", "y", "Coronal (y)"),
        ("compress", "false", "Off"),
    ] {
        let menu = format!("export-{key}");
        assert_eq!(find(&rt, &menu).label.as_deref(), Some("Automatic"));
        click(&mut rt, &menu);
        rt.frame(1.);
        click(&mut rt, &format!("{menu}-{value}"));
        rt.frame(1.);
        assert_eq!(find(&rt, &menu).label.as_deref(), Some(name));
        assert_eq!(rt.state.ui.export_edits[key].text, value);
    }
}

#[test]
fn closing_a_banner_moves_the_page_up_at_once() {
    let (_directory, mut state) = viewing_state();
    state.model.error = Some("Could not read scan.nxs".into());
    let mut runtime = runtime(state, (1440., 900.));
    let settled = find(&runtime, "image-workspace").rect;
    click(&mut runtime, "dismiss-error");
    // The very next frame has the page in its new place, not sliding or fading into it.
    let page = find(&runtime, "image-workspace");
    assert!(!page.moving, "the page animates into place");
    assert_eq!(page.opacity, 1.);
    assert!(page.rect[1] < settled[1], "{:?} → {:?}", settled, page.rect);
    for _ in 0..60 {
        runtime.frame(1. / 60.);
    }
    assert_eq!(find(&runtime, "image-workspace").rect, page.rect);
}

#[test]
fn project_menu_and_location_panel_open_below_their_triggers() {
    let (_dir, state) = viewing_state();
    let mut rt = runtime(state, (1540., 980.));
    click(&mut rt, "project-button");
    rt.frame(0.5);
    let trigger = find(&rt, "project-button").rect;
    let menu = find(&rt, "project-menu").rect;
    assert!(
        menu[1] >= trigger[1] + trigger[3],
        "the menu opens below its trigger"
    );
    find(&rt, "menu-new-project");
    find(&rt, "menu-open-project");
    find(&rt, "menu-show-project-folder");
    // A click outside closes the menu, as a native menu does; the next opens the panel.
    click(&mut rt, "location-chip");
    rt.frame(1.);
    assert_eq!(
        rt.state.ui.choice_menu, None,
        "a click outside closes the menu"
    );
    // A local project runs on this computer, and the panel says so.
    click(&mut rt, "location-chip");
    rt.frame(2.);
    let panel = find(&rt, "location-menu");
    assert_eq!(panel.label.as_deref(), Some("Where this project runs"));
    find(&rt, "location-session");
    assert!(
        rt.elements()
            .iter()
            .all(|e| e.key.as_deref() != Some("menu-browse-files")),
        "a project on this computer has no remote files to browse"
    );
}

#[test]
fn a_step_edit_stays_on_the_scan_and_the_run_carries_every_step() {
    use studio_core::recipe::{RUN, Step};
    let (_dir, mut state) = viewing_state();
    state.ui.workspace = Workspace::Prepare;
    state.model.backend.ready = true;
    let mut rt = runtime(state, (1540., 980.));
    click(&mut rt, "step-reconstruct");
    assert_eq!(rt.state.ui.operation, "reconstruct");
    assert_eq!(rt.state.current_step(), Some(Step::Reconstruct));
    rt.state
        .ui
        .parameter_choices
        .insert("method".into(), "sirt".into());
    // Leaving the step keeps its settings on the scan as an edit of its recipe.
    click(&mut rt, "step-align");
    assert_eq!(rt.state.ui.operation, "align");
    assert_eq!(rt.state.edited_steps(), [Step::Reconstruct]);
    let scan = rt.state.recipe_scan().unwrap();
    assert_eq!(
        rt.state.step_settings(scan, Step::Reconstruct)["method"],
        "sirt"
    );
    assert_eq!(rt.state.step_settings(scan, Step::Align)["fit"], "center");
    rt.frame(1.);
    let reconstruct = rt
        .elements()
        .into_iter()
        .filter(|e| e.path.contains("step-reconstruct"))
        .filter_map(|e| e.text)
        .collect::<Vec<_>>();
    assert!(
        reconstruct.iter().any(|t| t.starts_with("Edited")),
        "{reconstruct:?}"
    );
    click(&mut rt, "run-recipe");
    let job = rt
        .state
        .project
        .as_ref()
        .unwrap()
        .document
        .jobs
        .last()
        .unwrap()
        .clone();
    assert_eq!(job.operation, RUN);
    let steps: Vec<_> = job.parameters["steps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["operation"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(steps.last().map(String::as_str), Some("reconstruct"));
    assert!(steps.contains(&"align".to_owned()));
    let last = &job.parameters["steps"].as_array().unwrap().last().unwrap()["parameters"];
    assert_eq!(last["method"], "sirt");
    assert!(job.script.is_some(), "the run is captured as one script");
}

#[test]
fn a_recipe_step_switches_views_in_place_of_thumbnails_and_keeps_its_run() {
    let (_dir, mut state) = viewing_state();
    state.ui.workspace = Workspace::Reconstruct;
    state.ui.main_view = PlaneKind::Axial;
    state.model.backend.ready = true;
    state.model.preview = Some(PreviewView {
        operation: "slice".into(),
        phase: crate::previews::PreviewPhase::Ready,
        has_image: true,
        ..Default::default()
    });
    let mut rt = runtime(state, (1540., 980.));
    let keys: Vec<_> = rt.elements().into_iter().filter_map(|e| e.key).collect();
    assert!(
        !keys.iter().any(|k| k == "linked-views"),
        "no thumbnail strip"
    );
    assert!(keys.iter().any(|k| k == "view-slice"));
    assert!(
        keys.iter().any(|k| k == "run-recipe"),
        "a preview keeps the run"
    );
    assert!(!keys.iter().any(|k| k == "keep-preview"));
    click(&mut rt, "view-sinogram");
    assert_eq!(rt.state.ui.main_view, PlaneKind::Sinogram);
    click(&mut rt, "display-toggle");
    assert!(rt.state.ui.display_open);
}

#[test]
fn align_presets_set_what_the_step_fits_and_keep_it_on_the_scan() {
    use studio_core::recipe::Step;
    let (_dir, mut state) = viewing_state();
    state.ui.workspace = Workspace::Prepare;
    // Tall enough that the Customise list fits without scrolling the inspector.
    let mut rt = runtime(state, (1540., 1600.));
    click(&mut rt, "step-align");
    assert_eq!(rt.state.align_fit(), ["center"]);
    find(&rt, "align-preset-centre-only");
    click(&mut rt, "align-preset-centre-and-drift");
    assert_eq!(rt.state.align_fit(), ["center", "translations"]);
    assert_eq!(rt.state.ui.parameter_choices["motion"], "smooth");
    assert_eq!(rt.state.edited_steps(), [Step::Align]);
    rt.frame(2.);
    // A fit beyond the centre offers its binned preview.
    find(&rt, "preview-binned");
    click(&mut rt, "customise-toggle");
    click(&mut rt, "fit-translations");
    assert_eq!(rt.state.align_fit(), ["center"]);
    // Back to the default fit: the scan no longer differs from its recipe there.
    assert!(rt.state.edited_steps().is_empty());
}

#[test]
fn the_load_step_asks_for_nothing_the_scan_already_answers() {
    let (_dir, mut state) = viewing_state();
    state.ui.workspace = Workspace::Prepare;
    state.model.backend.ready = true;
    let mut rt = runtime(state, (1540., 1100.));
    click(&mut rt, "step-open");
    // What the file contains is the scan's own kind: Load has no control for it.
    assert_eq!(
        crate::forms::parameters(&rt.state.ui, &rt.state.catalog).err(),
        None
    );
}

#[test]
fn an_unset_geometry_is_left_to_the_file() {
    let (_dir, mut state) = viewing_state();
    state.ui.workspace = Workspace::Prepare;
    state.model.backend.ready = true;
    let mut rt = runtime(state, (1540., 1100.));
    click(&mut rt, "step-open");
    // The inspector before it has read this scan's geometry.
    rt.state.ui.geometry = Default::default();
    click(&mut rt, "step-reconstruct");
    let scan = rt.state.recipe_scan().unwrap();
    assert!(crate::app::recipe::load_settings(scan)["geometry"].is_null());
    assert!(rt.state.edited_steps().is_empty());
    // A project saved with an empty geometry opens the scan as the file records it.
    let id = scan.id.clone();
    let asset = rt
        .state
        .project
        .as_mut()
        .unwrap()
        .document
        .asset_mut(&id)
        .unwrap();
    asset
        .recipe
        .edits
        .insert("open".into(), serde_json::json!({"geometry": {"kind": ""}}));
    let scan = rt.state.recipe_scan().unwrap();
    assert!(crate::app::recipe::effective_open(scan)["geometry"].is_null());
}

#[test]
fn previews_of_raw_frames_carry_the_correct_steps_corrections() {
    let (_dir, mut state) = viewing_state();
    state.ui.workspace = Workspace::Prepare;
    state.model.backend.ready = true;
    let id = state.model.active_asset.clone().unwrap();
    let asset = state
        .project
        .as_mut()
        .unwrap()
        .document
        .asset_mut(&id)
        .unwrap();
    asset.kind = "frames".into();
    asset.recipe.edits.insert(
        "correct".into(),
        serde_json::json!({"corrections": [{"type": "Rings"}], "epsilon": 1e-5}),
    );
    let mut rt = runtime(state, (1540., 1100.));
    for step in ["step-reconstruct", "step-align"] {
        click(&mut rt, step);
        let (_, settings) = rt.state.step_preview().expect(step);
        let settings = settings.unwrap();
        assert_eq!(
            settings["corrections"],
            serde_json::json!([{"type": "Rings"}]),
            "{step}: {settings}"
        );
        assert_eq!(settings["epsilon"], 1e-5, "{step}: {settings}");
        assert_eq!(settings["axis"], "z", "{step}: {settings}");
    }
    // A corrected scan's preview takes no corrections.
    let id = rt.state.model.active_asset.clone().unwrap();
    rt.state
        .project
        .as_mut()
        .unwrap()
        .document
        .asset_mut(&id)
        .unwrap()
        .kind = "scan".into();
    let (_, settings) = rt.state.step_preview().unwrap();
    assert!(settings.unwrap().get("corrections").is_none());
}

#[test]
fn the_run_panels_resources_run_the_whole_recipe() {
    let (_dir, mut state) = viewing_state();
    state.ui.workspace = Workspace::Prepare;
    state.model.backend.ready = true;
    let mut rt = runtime(state, (1540., 1100.));
    // Changing the run's resources from Load runs the recipe, not Load's own form.
    click(&mut rt, "step-open");
    let (base, ready, action) = rt.state.queue_action(studio_core::recipe::RUN);
    assert!(matches!(action, UiAction::RunRecipe), "{action:?}");
    assert!(ready);
    let r = studio_core::resources::Resources {
        partition: Some("k11".into()),
        gpus: Some(4),
        ..Default::default()
    };
    assert_eq!(
        super::resources::queue_label(base, &action, Some(&r)),
        "Run on k11 · 4 GPUs"
    );
}

#[test]
fn process_without_a_scan_asks_for_one_and_a_result_opens_in_explore() {
    let (_dir, mut state) = viewing_state();
    let id = state.model.active_asset.clone().unwrap();
    let asset = state
        .project
        .as_mut()
        .unwrap()
        .document
        .asset_mut(&id)
        .unwrap();
    asset.kind = "reconstruction".into();
    state.model.active_asset = None;
    state.model.selected_assets.clear();
    state.ui.workspace = Workspace::Prepare;
    state.set_operation("open", None);
    let mut rt = runtime(state, (1540., 1100.));
    rt.frame(1.);
    // No scan selected: no form to open files with, and no queue button.
    find(&rt, "process-empty");
    find(&rt, "inspector-add-scans");
    assert!(
        rt.elements()
            .iter()
            .all(|e| e.key.as_deref() != Some("queue-operation")),
        "the old open form's queue button is shown"
    );
    // The fixture's asset is a volume: selecting it opens Explore.
    rt.update(move |s, tx| s.dispatch(UiAction::SelectAsset { id, extend: false }, tx));
    assert_eq!(rt.state.ui.workspace, Workspace::Explore);
}

#[test]
fn resources_before_the_worker_reports_come_from_the_saved_connection() {
    let (_dir, mut state) = viewing_state();
    let k11 = studio_core::resources::Partition {
        name: "k11".into(),
        cpu: true,
        gpu: true,
        max_minutes: Some(11520),
        nodes: vec![studio_core::resources::Capacity {
            cores: 40,
            memory_mib: 366_000,
            gpus: 4,
        }],
        ..Default::default()
    };
    state.resources.site = Some(studio_core::resources::Site {
        checked_at: 1,
        partitions: Some(vec![k11]),
        devices: vec![],
    });
    state.resources.defaults = ["-p", "k11", "-c", "4", "--mem=16G", "-t", "0:30:00"]
        .map(String::from)
        .to_vec();
    // Not connected yet: the saved connection runs jobs with Slurm.
    assert_eq!(state.launcher(), None);
    state.resources.launcher = Some("slurm");
    let r = state
        .job_resources(studio_core::recipe::RUN)
        .unwrap()
        .expect("the run's resources");
    assert_eq!(r.partition.as_deref(), Some("k11"));
    assert_eq!(r.cores, Some(4));
    assert_eq!(r.time_minutes, Some(30));
    // And the session dialog starts from the session the connection starts.
    state.resources.session = [
        "srun",
        "-p",
        "k11",
        "-c",
        "4",
        "--mem=16G",
        "-t",
        "2:00:00",
        "-J",
        "tj-session",
        "-u",
    ]
    .map(String::from)
    .to_vec();
    state.edit_session_resources();
    let form = &state.resources.editor;
    assert_eq!(form.fields[1].text, "4");
    assert_eq!(form.fields[3].text, "120");
}

#[test]
fn load_counts_a_raw_stacks_flats_and_darks_apart_from_its_views() {
    let (_dir, mut state) = viewing_state();
    state.ui.workspace = Workspace::Prepare;
    state.model.backend.ready = true;
    // What the header reader reports for a DIAD stack: 1400 stored frames, of which
    // the image key marks 1000 sample views, 200 flats and 200 darks.
    let id = state.model.active_asset.clone().unwrap();
    state
        .project
        .as_mut()
        .unwrap()
        .document
        .asset_mut(&id)
        .unwrap()
        .inspection = serde_json::json!({
        "source": "header_only",
        "projection": {"found": true, "n_views": 1400},
        "flats_darks": {"image_key_found": true, "sample_count": 1000, "first_sample": 200,
            "flat_count": 200, "dark_count": 200, "flats_present": true, "darks_present": true},
    });
    let mut rt = runtime(state, (1540., 1100.));
    click(&mut rt, "step-open");
    let texts: Vec<_> = rt
        .elements()
        .iter()
        .filter_map(|e| e.text.clone())
        .collect();
    let after = |label: &str| {
        texts
            .iter()
            .position(|t| t == label)
            .and_then(|i| texts.get(i + 1))
            .cloned()
            .unwrap_or_default()
    };
    assert_eq!(after("Projections"), "1000", "{texts:?}");
    assert_eq!(after("Flat fields"), "200", "{texts:?}");
    assert_eq!(after("Dark fields"), "200", "{texts:?}");
    assert!(texts.iter().any(|t| t == "1000 views read"), "{texts:?}");
}

#[test]
fn a_laminography_scan_needs_its_tilt_before_it_runs() {
    use studio_core::recipe::Step;
    let (_dir, mut state) = viewing_state();
    state.ui.workspace = Workspace::Prepare;
    state.model.backend.ready = true;
    let mut rt = runtime(state, (1540., 1100.));
    click(&mut rt, "step-open");
    find(&rt, "load-facts");
    assert_eq!(rt.state.ui.geometry.kind, "parallel");
    click(&mut rt, "geometry-lamino");
    let scan = rt.state.recipe_scan().unwrap().clone();
    assert!(rt.state.geometry_missing(&scan).is_some());
    assert_eq!(
        rt.state.step_state(Step::Load),
        crate::app::recipe::StepState::NeedsInput
    );
    rt.frame(2.);
    find(&rt, "geometry-tilt");
    assert!(
        find(&rt, "run-unavailable")
            .text
            .is_some_and(|t| t.contains("laminography tilt"))
    );
    rt.state.ui.geometry.tilt = rune::TextEdit::new("30");
    assert!(rt.state.geometry_missing(&scan).is_none());
    // Leaving Load keeps the geometry on the scan, and its runs open the scan with it.
    click(&mut rt, "step-reconstruct");
    let scan = rt.state.recipe_scan().unwrap();
    assert_eq!(
        crate::app::recipe::load_settings(scan)["geometry"],
        serde_json::json!({"kind": "lamino", "tilt": 30.0})
    );
    assert_eq!(rt.state.edited_steps(), [Step::Load]);
    click(&mut rt, "step-open");
    assert_eq!(rt.state.ui.geometry.tilt.text, "30");
    // Back to the file's geometry: nothing is kept.
    click(&mut rt, "geometry-parallel");
    click(&mut rt, "step-reconstruct");
    assert!(rt.state.edited_steps().is_empty());
}

#[test]
fn a_queued_run_reads_as_waiting_not_running() {
    use crate::app::recipe::StepState;
    use studio_core::project::JobStatus as Status;
    use studio_core::recipe::{RUN, Step};
    let (_dir, mut state) = viewing_state();
    let project = state.project.as_mut().unwrap();
    let scan = project.document.assets[0].clone();
    let steps = studio_core::recipe::steps_to_run(&scan.kind, |_| serde_json::json!({}));
    let mut job = crate::project::Job::new(
        RUN,
        studio_core::recipe::run_parameters(&steps),
        vec![project.capture(&scan.id).unwrap()],
    );
    job.status = Status::Queued;
    project.document.jobs.push(job);
    assert_eq!(state.step_state(Step::Reconstruct), StepState::Queued);
    state.show_activity();
    state.dispatch(
        UiAction::SetWorkspace(Workspace::Prepare),
        &mut rune::Tx::default(),
    );
    let rt = runtime(state, (1540., 980.));
    let tree = rt.accessibility_json().to_string();
    assert!(tree.contains("Activity · 1 queued"), "{tree}");
    assert!(
        tree.contains("Waiting to start") && !tree.contains("Running now"),
        "{tree}"
    );
    assert!(tree.contains("Queued · "), "{tree}");
}
