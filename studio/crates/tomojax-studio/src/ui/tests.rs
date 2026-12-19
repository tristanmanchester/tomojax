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
    let queue = find(&runtime, "queue-operation");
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
    assert_eq!(runtime.state.ui.workspace, Workspace::Scans);
}

#[test]
fn comparison_uses_each_result_grid_when_the_active_asset_has_no_plane() {
    let (_directory, mut state) = comparison_state(2);
    state.model.planes.clear();
    state.model.comparison_count = 32;
    state.model.comparison_index = 16;
    state.model.comparison_planes = vec![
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
    for (place, aspect) in [(0, 1.), (1, 1.5)] {
        let mark = AppState::compare_slot(place);
        let canvas = find(&runtime, &format!("scientific-canvas-{mark}"));
        let side = runtime.state.model.comparison_planes[place]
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
    // Two seconds a step since the first: nine steps to go are 18 s.
    for step in 1..=3 {
        job.telemetry.apply(
            "run-1",
            &Progress::Advanced {
                schema: 2,
                task: 2,
                time: 2. * step as f64,
                done: step,
                total: Some(12),
                eta: None,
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
            time: 6.,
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
    assert!(text.contains("3 / 12 steps · paused"), "{text}");
    assert!(text.contains("About 18 s left · paused"), "{text}");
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
    // One operation's form, reached from the commands, lists every operation once.
    state.set_operation("correct", None);
    state.set_workspace(Workspace::Reconstruct);
    let mut rt = runtime(state, (1540., 980.));
    let mut seen = std::collections::BTreeSet::new();
    for (tab, mandatory, excluded) in [("reconstruct", ["correct", "reconstruct"], "explore")] {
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
            .any(|e| e.text.as_deref() == Some("Data") && e.path.contains("inspector"))
    );
}

#[test]
fn a_volume_without_a_pixel_size_does_not_claim_one() {
    let (_dir, mut state) = viewing_state();
    state.model.assets[0].voxel_pitch = Some([1.; 3]);
    state.model.assets[0].units = "pixel".into();
    let rt = runtime(state, (1540., 980.));
    let texts: Vec<_> = rt.elements().into_iter().filter_map(|e| e.text).collect();
    assert!(
        texts.iter().any(|t| t == "48 × 40 × 32 voxels"),
        "{texts:?}"
    );
    assert!(!texts.iter().any(|t| t.contains("voxels of")), "{texts:?}");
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

/// `count` results of the viewed volume, compared.
pub(super) fn comparison_state(count: usize) -> (TempDir, AppState) {
    let (directory, mut state) = viewing_state();
    state.ui.workspace = Workspace::Compare;
    let asset = state.project.as_ref().unwrap().document.assets[0].clone();
    let view = state.model.assets[0].clone();
    for place in 0..count {
        let mut result = asset.clone();
        result.id = format!("result-{place}");
        result.name = format!("Result {place}");
        let mut row = view.clone();
        row.id.clone_from(&result.id);
        row.name.clone_from(&result.name);
        state.model.compared.push(result.id.clone());
        state.model.assets.push(row);
        state.project.as_mut().unwrap().document.assets.push(result);
    }
    (directory, state)
}

#[test]
fn compare_switches_planes_and_modes_and_offers_no_export() {
    let (_directory, state) = comparison_state(2);
    let rt = runtime(state, (1540., 980.));
    for key in [
        "compare-plane-axial",
        "compare-plane-coronal",
        "compare-plane-sagittal",
        "compare-mode-side-by-side",
        "compare-mode-flip-through",
        "compare-mode-difference",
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
fn eight_results_sit_side_by_side_in_two_rows_of_four() {
    let (_directory, state) = comparison_state(8);
    let rt = runtime(state, (1540., 980.));
    let panes: Vec<_> = (0..8)
        .map(|place| find(&rt, &format!("compare-pane-{place}")).rect)
        .collect();
    let rows: std::collections::BTreeSet<_> = panes.iter().map(|r| r[1] as i32).collect();
    assert_eq!(rows.len(), 2, "{panes:?}");
    for pane in &panes {
        assert!(pane[2] > 150. && pane[3] > 150., "{pane:?}");
    }
    assert_eq!(
        find(&rt, "compare-title").text.as_deref(),
        Some("8 results")
    );
}

#[test]
fn flip_through_steps_along_its_strip_and_plays() {
    let (_directory, mut state) = comparison_state(3);
    state.ui.compare_mode = CompareMode::Flip;
    let mut rt = runtime(state, (1540., 980.));
    click(&mut rt, "compare-flip-2");
    assert_eq!(rt.state.ui.compare_flip, 2);
    let caption = rt.accessibility_json().to_string();
    assert!(caption.contains("3 of 3"), "{caption}");
    click(&mut rt, "compare-play");
    assert!(rt.state.ui.compare_playing.is_some());
    rt.update(|s, _| {
        s.ui.compare_playing = Some(std::time::Instant::now() - crate::app::compare::FLIP_EVERY);
        assert!(s.step_flip());
    });
    assert_eq!(rt.state.ui.compare_flip, 0, "playing wraps to the first");
    click(&mut rt, "compare-flip-1");
    assert_eq!(
        rt.state.ui.compare_playing, None,
        "choosing one stops playing"
    );
}

#[test]
fn difference_takes_one_chosen_result_from_another() {
    let (_directory, mut state) = comparison_state(3);
    state.ui.compare_mode = CompareMode::Difference;
    let mut rt = runtime(state, (1540., 980.));
    assert_eq!(rt.state.ui.compare_pair, [0, 1]);
    click(&mut rt, "difference-take-2");
    assert_eq!(rt.state.ui.compare_pair, [0, 2]);
    // Choosing the result already taken away swaps the two.
    click(&mut rt, "difference-from-2");
    assert_eq!(rt.state.ui.compare_pair, [2, 0]);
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
            .is_some_and(|e| e.contains("Cancel that run first"))
    );
}

#[test]
fn ticking_the_open_item_then_another_ticks_both() {
    let (directory, state) = viewing_state();
    let mut rt = runtime(state, (1180., 780.));
    let first = rt.state.model.active_asset.clone().unwrap();
    let path = directory.path().join("second.nxs");
    std::fs::write(&path, []).unwrap();
    let second = Asset::input(path, false);
    let second_id = second.id.clone();
    rt.update(|s, _| {
        s.project.as_mut().unwrap().document.assets.push(second);
        s.refresh_model();
    });
    settle(&mut rt);
    click(&mut rt, &format!("tick-{first}"));
    assert_eq!(rt.state.model.active_asset.as_deref(), Some(first.as_str()));
    click(&mut rt, &format!("tick-{second_id}"));
    let selected = &rt.state.model.selected_assets;
    assert!(
        selected.contains(&first) && selected.contains(&second_id),
        "{selected:?}"
    );
}

#[test]
fn a_result_chosen_in_the_scan_list_opens_its_own_page() {
    let (_dir, mut state) = scans_state();
    let scan = state.model.active_asset.clone().unwrap();
    let doc = &mut state.project.as_mut().unwrap().document;
    let mut result = doc.asset(&scan).unwrap().clone();
    (result.id, result.name, result.kind) = ("fbp".into(), "FBP".into(), "volume".into());
    result.parent = Some(scan.clone());
    doc.assets.push(result);
    let mut rt = runtime(state, (1540., 1100.));
    let select = |rt: &mut Runtime<AppState>, id: &str| {
        let id = id.to_owned();
        rt.update(move |s, tx| s.dispatch(UiAction::SelectAsset { id, extend: false }, tx));
    };
    select(&mut rt, "fbp");
    assert_eq!(rt.state.ui.workspace, Workspace::Explore);
    select(&mut rt, &scan);
    assert_eq!(rt.state.ui.workspace, Workspace::Scans);
}

#[test]
fn a_scans_results_from_outside_its_recipe_are_listed_on_its_page() {
    let (_dir, mut state) = scans_state();
    let scan = state.model.active_asset.clone().unwrap();
    let doc = &mut state.project.as_mut().unwrap().document;
    let mut result = doc.asset(&scan).unwrap().clone();
    (result.id, result.name, result.kind) = ("fbp".into(), "FBP · Ramp".into(), "volume".into());
    result.parent = Some(scan.clone());
    doc.assets.push(result);
    state.refresh_model();
    let mut rt = runtime(state, (1540., 1100.));
    rt.frame(1. / 60.);
    let texts: Vec<_> = rt
        .elements()
        .iter()
        .filter_map(|e| e.text.clone())
        .collect();
    // The page lists what the scan list holds under the scan.
    assert!(
        !texts.iter().any(|t| t.starts_with("None yet")),
        "{texts:?}"
    );
    find(&rt, "other-result-fbp");
    click(&mut rt, "open-other-fbp");
    assert_eq!(rt.state.model.active_asset.as_deref(), Some("fbp"));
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

/// The Scans page on the fixture's scan, with the session ready.
pub(super) fn scans_state() -> (TempDir, AppState) {
    let (dir, mut state) = viewing_state();
    state.model.backend.ready = true;
    state.ui.workspace = Workspace::Scans;
    (dir, state)
}

/// Let layout animations finish, so a click lands where the element ends up.
fn settle(rt: &mut Runtime<AppState>) {
    for _ in 0..4 {
        rt.frame(0.25);
    }
}

pub(super) fn last_job(rt: &Runtime<AppState>) -> crate::project::Job {
    rt.state
        .project
        .as_ref()
        .unwrap()
        .document
        .jobs
        .last()
        .cloned()
        .expect("a job was asked for")
}

#[test]
fn the_queue_choice_explains_the_connections_job_lifetime() {
    for (launcher, words) in [
        (None, "Keep Studio connected"),
        (Some("inline"), "Keep Studio connected"),
        (Some("process"), "keeps running"),
        (Some("slurm"), "keeps running"),
    ] {
        let (_dir, mut state) = scans_state();
        state.resources.launcher = launcher;
        let mut rt = runtime(state, (1540., 980.));
        click(&mut rt, crate::ui::scans::PLACE_DIAL);
        settle(&mut rt);
        assert!(
            rt.accessibility_json().to_string().contains(words),
            "{launcher:?}"
        );
    }
}

#[test]
fn run_makes_one_job_through_every_step_of_the_recipe() {
    use studio_core::recipe::RUN;
    let (_dir, mut state) = scans_state();
    // Raw frames, which the recipe's first step brings to transmission with flats and darks.
    let id = state.model.active_asset.clone().unwrap();
    state
        .project
        .as_mut()
        .unwrap()
        .document
        .asset_mut(&id)
        .unwrap()
        .kind = "frames".into();
    let mut rt = runtime(state, (1540., 980.));
    let summary = find(&rt, "run-summary").text.unwrap_or_default();
    assert!(summary.starts_with("Makes 1 result."), "{summary}");
    settle(&mut rt);
    click(&mut rt, "run-start");
    assert_eq!(rt.state.model.error, None);
    let job = last_job(&rt);
    assert_eq!(job.operation, RUN);
    let script = job
        .script
        .as_ref()
        .expect("the run is captured as one script");
    assert!(script.session, "a run in the session is not queued");
    let kinds: Vec<String> = script
        .lines
        .iter()
        .map(|l| {
            let command = &l["command"];
            if command["type"] == "open" {
                "open".into()
            } else {
                command["operation"]["type"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned()
            }
        })
        .collect();
    assert_eq!(
        kinds,
        ["open", "correct", "align", "reconstruct"],
        "{kinds:?}"
    );
    let reconstruct = &script.lines[3]["command"]["operation"];
    assert_eq!(
        reconstruct["slices"],
        serde_json::json!({"type": "middle", "count": 20})
    );
    assert_eq!(job.planned.len(), 1);
    let doc = &rt.state.project.as_ref().unwrap().document;
    assert_eq!(doc.runs.len(), 1);
    assert_eq!(doc.runs[0].jobs, std::slice::from_ref(&job.id));
    // The result is on its way: the table says so and Run has nothing new to make.
    let row = find(
        &rt,
        &format!(
            "result-row-{}",
            crate::app::scans::slug(&job.planned[0].name)
        ),
    );
    assert!(row.rect[2] > 0.);
    let summary = find(&rt, "run-summary").text.unwrap_or_default();
    assert!(
        summary.starts_with("Nothing new to make. 1 is being made."),
        "{summary}"
    );
}

#[test]
fn the_sentence_chooses_how_much_how_far_and_where() {
    let (_dir, state) = scans_state();
    let mut rt = runtime(state, (1540., 980.));
    click(&mut rt, crate::ui::scans::AMOUNT_DIAL);
    settle(&mut rt);
    click(&mut rt, "run-amount-range");
    settle(&mut rt);
    assert_eq!(rt.state.ui.run.amount, crate::app::scans::Amount::Range);
    rt.state.ui.run.first = rune::TextEdit::new("12");
    rt.state.ui.run.last = rune::TextEdit::new("31");
    // A step's chip stops the run after it.
    let align = rt
        .state
        .page_scan()
        .and_then(|scan| rt.state.scan_recipe(scan))
        .and_then(|r| r.steps.iter().find(|s| s.operation == "align"))
        .map(|s| s.id.clone())
        .unwrap();
    rt.invalidate();
    rt.frame(1. / 60.);
    settle(&mut rt);
    click(&mut rt, &format!("run-step-{align}"));
    assert_eq!(rt.state.ui.run.stop_after.as_deref(), Some(align.as_str()));
    let preview = rt.state.run_preview().unwrap();
    assert_eq!(preview.planned[0].stopped_after.as_deref(), Some("Align"));
    click(&mut rt, crate::ui::scans::PLACE_DIAL);
    settle(&mut rt);
    click(&mut rt, "run-place-queue");
    settle(&mut rt);
    assert_eq!(
        rt.state.ui.run.place,
        studio_core::recipe::run::Where::Queue
    );
    settle(&mut rt);
    click(&mut rt, "run-start");
    assert_eq!(rt.state.model.error, None);
    let job = last_job(&rt);
    let script = job.script.unwrap();
    assert!(!script.session, "a queued run is a job of its own");
    let last = &script.lines.last().unwrap()["command"]["operation"];
    assert_eq!(
        last["type"], "reconstruct",
        "stopping at Align shows what it found"
    );
    assert_eq!(last["method"], "fbp");
    assert_eq!(
        last["slices"],
        serde_json::json!({"type": "range", "start": 12, "stop": 32})
    );
}

#[test]
fn the_run_panels_resources_run_the_sentence() {
    let (_dir, state) = scans_state();
    let rt = runtime(state, (1540., 1100.));
    let (base, ready, action) = rt.state.queue_action(studio_core::recipe::RUN);
    assert!(matches!(action, UiAction::Run(_)), "{action:?}");
    assert!(ready);
    let r = studio_core::resources::Resources {
        partition: Some("k11".into()),
        gpus: Some(4),
        ..Default::default()
    };
    assert_eq!(
        super::resources::queue_label(base, &action, Some(&r)),
        "Run on the k11 partition · 4 GPUs"
    );
}

#[test]
fn scans_without_a_scan_ask_for_one_and_a_volume_opens_in_explore() {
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
    state.ui.workspace = Workspace::Scans;
    let mut rt = runtime(state, (1540., 1100.));
    rt.frame(1.);
    let texts: Vec<_> = rt
        .elements()
        .iter()
        .filter_map(|e| e.text.clone())
        .collect();
    // A project with no scan says how to add one, there on the page.
    assert!(
        texts.iter().any(|t| t.starts_with("Add a scan to start")),
        "{texts:?}"
    );
    assert!(find(&rt, "start-import-files").focusable);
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
    assert_eq!(form.fields[3].text, "2");
}

#[test]
fn what_was_read_counts_a_raw_stacks_flats_and_darks_apart_from_its_views() {
    let (_dir, mut state) = scans_state();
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
    let rt = runtime(state, (1540., 1100.));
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
}

/// What was read shows the pixel size the file records in a length people read, and says
/// plainly when the file records none.
#[test]
fn what_was_read_shows_the_recorded_pixel_size_or_says_there_is_none() {
    for (unit, spacing, shown) in [
        ("mm", 0.00054, "0.54 µm"),
        ("pixel", 1., "Not recorded in the file"),
    ] {
        let (_dir, mut state) = scans_state();
        let id = state.model.active_asset.clone().unwrap();
        let asset = state
            .project
            .as_mut()
            .unwrap()
            .document
            .asset_mut(&id)
            .unwrap();
        // The frames as the header reader registers them: views, then detector rows and
        // columns in the file's length unit.
        use crate::protocol::{ArrayDescriptor, Axis, Coordinates, Storage};
        let axis = |name: &str, unit: &str, spacing: f64| Axis {
            name: name.into(),
            frame: if name == "view" {
                "acquisition"
            } else {
                "detector"
            }
            .into(),
            unit: unit.into(),
            coordinates: Coordinates::Uniform {
                origin: 0.,
                spacing,
            },
        };
        asset.arrays.insert(
            "projections".into(),
            ArrayDescriptor {
                storage: Storage::Hdf5 {
                    path: asset.path.to_string(),
                    dataset: "/entry/data/data".into(),
                },
                shape: vec![4, 3, 5],
                dtype: "<u2".into(),
                axes: vec![
                    axis("view", "index", 1.),
                    axis("v", unit, spacing),
                    axis("u", unit, spacing),
                ],
                unit: "counts".into(),
                domain: "counts".into(),
                fixed: vec![],
                columns: vec![],
            },
        );
        let rt = runtime(state, (1540., 1100.));
        let texts: Vec<_> = rt
            .elements()
            .iter()
            .filter_map(|e| e.text.clone())
            .collect();
        let at = texts.iter().position(|t| t == "Pixel size");
        assert_eq!(
            at.and_then(|i| texts.get(i + 1)).map(String::as_str),
            Some(shown),
            "{texts:?}"
        );
    }
}

#[test]
fn a_cone_scan_uses_the_files_distances_until_both_are_overridden() {
    use crate::app::scan_facts::geometry_missing;
    let (_dir, mut state) = scans_state();
    let id = state.model.active_asset.clone().unwrap();
    let doc = &mut state.project.as_mut().unwrap().document;
    let asset = doc.asset_mut(&id).unwrap();
    asset.inspection = serde_json::json!({"geometry": {"type": "cone"},
        "loading": {"message": "Missing source distances"}});
    assert!(geometry_missing(asset).is_some());
    asset.inspection["loading"]["message"] = serde_json::Value::Null;
    let mut rt = runtime(state, (1540., 1100.));
    let scan = |rt: &Runtime<AppState>| rt.state.page_scan().unwrap().clone();
    rt.update(|s, _| {
        s.poll();
    });
    rt.frame(1. / 60.);
    assert!(geometry_missing(&scan(&rt)).is_none());
    assert!(scan(&rt).opened()["geometry"].is_null());
    click(&mut rt, "geometry-cone");
    rt.state.ui.geometry.source_to_axis = rune::TextEdit::new("50");
    rt.update(|s, _| {
        s.poll();
    });
    assert!(geometry_missing(&scan(&rt)).is_some());
    rt.state.ui.geometry.source_to_detector = rune::TextEdit::new("310");
    rt.update(|s, _| {
        s.poll();
    });
    assert!(geometry_missing(&scan(&rt)).is_none());
    assert_eq!(
        scan(&rt).opened()["geometry"],
        serde_json::json!({"kind":"cone", "source_to_axis":50.0, "source_to_detector":310.0})
    );
    rt.state.ui.geometry.source_to_axis = rune::TextEdit::default();
    rt.state.ui.geometry.source_to_detector = rune::TextEdit::default();
    rt.update(|s, _| {
        s.poll();
    });
    assert!(geometry_missing(&scan(&rt)).is_none());
    assert!(scan(&rt).opened()["geometry"].is_null());
}

#[test]
fn a_laminography_scan_needs_its_tilt_before_it_runs() {
    use crate::app::scan_facts::geometry_missing;
    let (_dir, mut state) = scans_state();
    let id = state.model.active_asset.clone().unwrap();
    let doc = &mut state.project.as_mut().unwrap().document;
    doc.asset_mut(&id).unwrap().inspection = serde_json::json!({"geometry": {"type": "parallel"}});
    let mut rt = runtime(state, (1540., 1100.));
    let scan = |rt: &Runtime<AppState>| rt.state.page_scan().unwrap().clone();
    rt.update(|s, _| {
        s.poll();
    });
    rt.frame(1. / 60.);
    find(&rt, "load-facts");
    // The file's Parallel is shown, not chosen.
    assert_eq!(rt.state.ui.geometry.kind, "");
    let recorded = crate::app::scan_facts::recorded_geometry(&scan(&rt)).map(str::to_owned);
    assert_eq!(rt.state.ui.geometry.shown(recorded.as_deref()), "parallel");
    click(&mut rt, "geometry-lamino");
    rt.update(|s, _| {
        s.poll();
    });
    assert!(geometry_missing(&scan(&rt)).is_some());
    rt.frame(2.);
    find(&rt, "geometry-tilt");
    let summary = find(&rt, "run-summary").text.unwrap_or_default();
    assert!(summary.contains("laminography tilt"), "{summary}");
    assert!(!find(&rt, "run-start").focusable);
    rt.state.ui.geometry.tilt = rune::TextEdit::new("30");
    rt.update(|s, _| {
        s.poll();
    });
    // The geometry belongs to the scan, and its runs open the scan with it.
    assert!(geometry_missing(&scan(&rt)).is_none());
    assert_eq!(
        scan(&rt).load_settings()["geometry"],
        serde_json::json!({"kind": "lamino", "tilt": 30.0})
    );
    assert_eq!(scan(&rt).opened()["geometry"]["tilt"], 30.0);
    // Back to the file's geometry: nothing is kept.
    rt.frame(1. / 60.);
    click(&mut rt, "geometry-parallel");
    rt.update(|s, _| {
        s.poll();
    });
    assert!(scan(&rt).load.is_null(), "{:?}", scan(&rt).load);
}

#[test]
fn a_scan_whose_file_records_no_geometry_runs_once_one_is_chosen() {
    use crate::app::scan_facts::geometry_missing;
    let (_dir, mut state) = scans_state();
    // What TomoJAX reports for raw frames that record no rotation axis or pixel scale.
    let id = state.model.active_asset.clone().unwrap();
    state
        .project
        .as_mut()
        .unwrap()
        .document
        .asset_mut(&id)
        .unwrap()
        .inspection = serde_json::json!({
        "geometry": {"found": false, "type": null},
        "loading": {"geometry": "not_recorded"},
    });
    let mut rt = runtime(state, (1540., 1100.));
    let scan = |rt: &Runtime<AppState>| rt.state.page_scan().unwrap().clone();
    rt.update(|s, _| {
        s.poll();
    });
    rt.frame(1. / 60.);
    let texts: Vec<_> = rt
        .elements()
        .iter()
        .filter_map(|e| e.text.clone())
        .collect();
    let read = texts
        .iter()
        .position(|t| t == "Geometry in the file")
        .unwrap();
    assert_eq!(texts[read + 1], "Not recorded");
    // Nothing is chosen for the user, and Run says what it needs.
    assert_eq!(rt.state.ui.geometry.kind, "");
    assert!(geometry_missing(&scan(&rt)).is_some());
    let summary = find(&rt, "run-summary").text.unwrap_or_default();
    // On the scan's own page the message does not name the scan again.
    assert!(
        summary.starts_with("Choose the scan's geometry under Geometry"),
        "{summary}"
    );
    assert!(!find(&rt, "run-start").focusable);
    click(&mut rt, "geometry-parallel");
    rt.update(|s, _| {
        s.poll();
    });
    // The choice is the scan's, and its runs open the file with it.
    assert!(geometry_missing(&scan(&rt)).is_none());
    assert_eq!(scan(&rt).opened()["geometry"]["kind"], "parallel");
}

#[test]
fn a_pinned_centre_is_the_scans_own_until_it_is_fitted_again() {
    let (_dir, mut state) = scans_state();
    // A detector 101 columns wide with 0.5 mm pixels.
    let id = state.model.active_asset.clone().unwrap();
    let asset = state
        .project
        .as_mut()
        .unwrap()
        .document
        .asset_mut(&id)
        .unwrap();
    asset.arrays.insert(
        "projections".into(),
        serde_json::from_value(serde_json::json!({
            "shape": [8, 4, 101], "dtype": "float32", "unit": "1", "domain": "line_integrals",
            "axes": [{"name": "view", "frame": "detector", "unit": "deg", "coordinates": {"type": "uniform", "origin": 0, "spacing": 1}},
                     {"name": "v", "frame": "detector", "unit": "mm", "coordinates": {"type": "uniform", "origin": 0, "spacing": 0.5}},
                     {"name": "u", "frame": "detector", "unit": "mm", "coordinates": {"type": "uniform", "origin": 0, "spacing": 0.5}}],
            "storage": {"type": "hdf5", "path": "specimen.nxs", "dataset": "/entry/projections"}})).unwrap(),
    );
    let mut rt = runtime(state, (1540., 1100.));
    rt.state.ui.geometry.centre = rune::TextEdit::new("48");
    rt.invalidate();
    rt.frame(1. / 60.);
    click(&mut rt, "pin-centre-column");
    let scan = rt.state.page_scan().unwrap().clone();
    assert_eq!(crate::app::scan_facts::pinned_column(&scan), Some(48.));
    // Two columns left of the middle, 1 mm, is where the detector's centre sits.
    assert_eq!(scan.load_settings()["geometry"]["detector_center"][0], 1.0);
    let preview = rt.state.run_preview().unwrap();
    assert!(
        preview.planned[0]
            .steps
            .iter()
            .all(|s| s.operation != "align" || s.settings.is_null()),
        "a pinned centre leaves Align nothing to fit"
    );
    rt.frame(1. / 60.);
    click(&mut rt, "unpin-centre");
    let scan = rt.state.page_scan().unwrap().clone();
    assert_eq!(crate::app::scan_facts::pinned_column(&scan), None);
}

/// Reopening a project whose remote run Studio last saw running: until TomoJAX answers,
/// Activity says what Studio knows, with no group, stage or progress from before.
#[test]
fn activity_tells_one_story_for_a_run_not_yet_confirmed() {
    let (_dir, state) = scans_state();
    let mut rt = runtime(state, (1540., 980.));
    click(&mut rt, crate::ui::scans::PLACE_DIAL);
    settle(&mut rt);
    click(&mut rt, "run-place-queue");
    settle(&mut rt);
    settle(&mut rt);
    click(&mut rt, "run-start");
    let id = last_job(&rt).id;
    rt.update(|s, _| {
        let document = &mut s.project.as_mut().unwrap().document;
        document.connection = Some("Diamond".into());
        let job = document.job_mut(&id).unwrap();
        job.status = crate::project::JobStatus::Running;
        job.stage = "Opening the scan · Running on cs05r-sc-gpu04-06".into();
        job.progress = Some(0.07);
        job.script.as_mut().unwrap().seen = Some(1);
        s.refresh_model();
        s.show_activity();
    });
    rt.frame(1. / 60.);
    let tree = rt.accessibility_json().to_string();
    assert!(tree.contains("Last seen running"), "{tree}");
    assert!(!tree.contains("Running now"), "{tree}");
    assert!(!tree.contains("Opening the scan"), "{tree}");
    assert!(!tree.contains("7%"), "{tree}");
}

#[test]
fn a_queued_run_reads_as_waiting_not_running() {
    let (_dir, state) = scans_state();
    let mut rt = runtime(state, (1540., 980.));
    click(&mut rt, crate::ui::scans::PLACE_DIAL);
    settle(&mut rt);
    click(&mut rt, "run-place-queue");
    settle(&mut rt);
    settle(&mut rt);
    click(&mut rt, "run-start");
    assert_eq!(rt.state.model.error, None);
    let id = last_job(&rt).id;
    rt.update(|s, _| {
        let job = s.project.as_mut().unwrap().document.job_mut(&id).unwrap();
        job.status = crate::project::JobStatus::Queued;
        s.refresh_model();
        s.show_activity();
    });
    rt.frame(1. / 60.);
    let tree = rt.accessibility_json().to_string();
    assert!(tree.contains("Activity · 1 queued"), "{tree}");
    assert!(
        tree.contains("Waiting to start") && !tree.contains("Running now"),
        "{tree}"
    );
    let name = last_job(&rt).planned[0].name.clone();
    let row = find(
        &rt,
        &format!("result-row-{}", crate::app::scans::slug(&name)),
    );
    assert!(row.rect[2] > 0.);
}

/// Ask the window's agent tools one thing, answered within a frame or two.
fn ask(
    rt: &mut Runtime<AppState>,
    bridge: &mut crate::agent::Bridge,
    send: &std::sync::mpsc::Sender<crate::agent::Request>,
    call: crate::agent::Call,
) -> Result<String, String> {
    let (reply, answer) = std::sync::mpsc::channel();
    send.send(crate::agent::Request {
        call,
        holder: crate::agent::Holder::Outside,
        reply,
    })
    .unwrap();
    for _ in 0..4 {
        rt.frame(1. / 60.);
        bridge.serve(rt);
        if let Ok(answer) = answer.try_recv() {
            return answer.map(|r| match r {
                crate::agent::Reply::Text(text) => text,
                crate::agent::Reply::Png(_) => "a picture".into(),
            });
        }
    }
    panic!("the window did not answer");
}

#[test]
fn an_agent_finds_a_result_by_its_name_and_opens_its_link() {
    use crate::agent::Call;
    let (_dir, state) = scans_state();
    let mut rt = runtime(state, (1540., 980.));
    click(&mut rt, "run-start");
    assert_eq!(rt.state.model.error, None);
    let job = last_job(&rt);
    let planned = &job.planned[0];
    // The job makes its result.
    rt.update(|s, _| {
        let doc = &mut s.project.as_mut().unwrap().document;
        let scan = doc.assets[0].clone();
        let mut made = scan.clone();
        made.id = "made-1".into();
        made.name.clone_from(&planned.name);
        made.parent = Some(scan.id.clone());
        made.made = Some(job.record(planned));
        doc.job_mut(&job.id).unwrap().planned[0].asset = Some(made.id.clone());
        doc.assets.push(made);
        s.refresh_model();
    });
    rt.frame(1. / 60.);
    let key = crate::app::scans::slug(&planned.name);
    find(&rt, &format!("open-result-{key}"));

    let (send, requests) = std::sync::mpsc::channel();
    let mut bridge = crate::agent::Bridge::new(requests);
    let items = ask(&mut rt, &mut bridge, &send, Call::Items).unwrap();
    assert!(items.contains(&planned.name), "{items}");
    let link = items
        .split_whitespace()
        .find(|w| w.starts_with("tomojax-studio://") && w.contains("/result/"))
        .unwrap_or_else(|| panic!("no result link in {items}"))
        .to_owned();
    // A wait scoped to a key looks for the text in that control only.
    let wait = |text: &str, key: &str| Call::Wait {
        text: Some(text.into()),
        key: Some(key.into()),
        gone: false,
        timeout: std::time::Duration::ZERO,
    };
    assert!(
        ask(
            &mut rt,
            &mut bridge,
            &send,
            wait("Open", &format!("result-row-{key}"))
        )
        .is_ok()
    );
    assert!(ask(&mut rt, &mut bridge, &send, wait("Open", "run-summary")).is_err());
    let part = ask(
        &mut rt,
        &mut bridge,
        &send,
        Call::Snapshot {
            under: Some("scan-results".into()),
            full: true,
        },
    )
    .unwrap();
    assert!(part.contains(&format!("[result-row-{key}]")), "{part}");
    assert!(!part.contains("[run-start]"), "{part}");

    let opened = ask(&mut rt, &mut bridge, &send, Call::Open(link.clone())).unwrap();
    assert_eq!(opened, format!("Showing {}.", planned.name));
    assert_eq!(rt.state.ui.workspace, Workspace::Explore);
    assert_eq!(rt.state.model.active_asset.as_deref(), Some("made-1"));
    rt.update(|s, _| {
        s.project
            .as_mut()
            .unwrap()
            .document
            .assets
            .retain(|a| a.id != "made-1");
    });
    let gone = ask(&mut rt, &mut bridge, &send, Call::Open(link)).unwrap_err();
    assert_eq!(gone, "That result has been deleted.");
}

#[test]
fn a_new_way_is_named_by_what_it_does_until_its_name_is_typed() {
    use crate::app::recipes::RecipeAction;
    let (_dir, mut state) = scans_state();
    state.ui.workspace = Workspace::Recipes;
    let mut rt = runtime(state, (1540., 1100.));
    let step = |rt: &Runtime<AppState>| rt.state.shown_recipe().unwrap().steps[2].clone();
    assert_eq!(step(&rt).operation, "reconstruct");
    let id = step(&rt).id;
    rt.update(|s, tx| s.dispatch(UiAction::Recipe(RecipeAction::Open(Some(id.clone()))), tx));
    settle(&mut rt);
    click(&mut rt, &format!("add-way-{id}"));
    settle(&mut rt);
    let way = step(&rt).ways[1].id.clone();
    assert_eq!(step(&rt).ways[1].name, "Way 2");
    click(&mut rt, &format!("{way}-method-fista"));
    settle(&mut rt);
    // Picking a method names the way, and so the result it makes, after the method.
    assert_eq!(step(&rt).ways[1].name, "FISTA");
    let names: Vec<_> = rt
        .state
        .shown_recipe()
        .unwrap()
        .combinations()
        .iter()
        .map(|c| rt.state.shown_recipe().unwrap().name(c))
        .collect();
    assert!(names.iter().any(|n| n == "FISTA"), "{names:?}");
    // A name the user typed stays.
    rt.update(|s, _| {
        s.ui.recipe
            .way_names
            .insert(way.clone(), rune::TextEdit::new("Smooth"));
        s.poll();
    });
    settle(&mut rt);
    click(&mut rt, &format!("{way}-method-sirt"));
    settle(&mut rt);
    assert_eq!(step(&rt).ways[1].name, "Smooth");
}

#[test]
fn a_recipe_is_built_from_the_catalogue_and_varied_into_ways() {
    let (_dir, mut state) = scans_state();
    state.ui.workspace = Workspace::Recipes;
    let mut rt = runtime(state, (1540., 1100.));
    let recipe = |rt: &Runtime<AppState>| rt.state.shown_recipe().unwrap().clone();
    let operations = |rt: &Runtime<AppState>| -> Vec<String> {
        recipe(rt)
            .steps
            .iter()
            .map(|s| s.operation.clone())
            .collect()
    };
    assert_eq!(operations(&rt), ["flat_dark", "align", "reconstruct"]);
    // A correction joins its group: after flats and darks, before Align.
    click(&mut rt, "add-step");
    settle(&mut rt);
    click(&mut rt, "add-correct.Rings");
    settle(&mut rt);
    assert_eq!(
        operations(&rt),
        ["flat_dark", "correct.Rings", "align", "reconstruct"]
    );
    let rings = recipe(&rt).steps[1].id.clone();
    assert!(!find(&rt, &format!("step-up-{rings}")).focusable);
    // Vary the reconstruction's iterations: one way per value, each named by its value.
    let reconstruct = recipe(&rt).steps[3].clone();
    let way = reconstruct.ways[0].id.clone();
    rt.update(|s, tx| {
        s.dispatch(
            UiAction::Recipe(crate::app::recipes::RecipeAction::Open(Some(
                reconstruct.id.clone(),
            ))),
            tx,
        )
    });
    settle(&mut rt);
    // Settings no way uses yet are asked for first.
    click(&mut rt, &format!("all-settings-{}", reconstruct.id));
    settle(&mut rt);
    click(&mut rt, &format!("vary-{way}-iterations"));
    settle(&mut rt);
    rt.state.ui.recipe.vary_values = rune::TextEdit::new("20, 50");
    rt.invalidate();
    rt.frame(1. / 60.);
    settle(&mut rt);
    click(&mut rt, "vary-apply");
    settle(&mut rt);
    assert_eq!(rt.state.model.error, None);
    let ways: Vec<_> = recipe(&rt).steps[3]
        .ways
        .iter()
        .map(|w| (w.name.clone(), w.doing.clone()))
        .collect();
    assert_eq!(ways.len(), 2, "{ways:?}");
    assert!(
        ways[0].0.ends_with(" 20") && ways[1].0.ends_with(" 50"),
        "{ways:?}"
    );
    assert_eq!(recipe(&rt).combinations().len(), 2);
    // Leaving a combination out leaves one result.
    let left = recipe(&rt).identity(&recipe(&rt).all_combinations()[1]);
    click(&mut rt, &format!("combination-{}", left.join("-")));
    settle(&mut rt);
    assert_eq!(recipe(&rt).combinations().len(), 1);
    // A recipe's name is typed in place, and Duplicate makes a copy to change.
    rt.state.ui.recipe.name = rune::TextEdit::new("Rings off and on");
    rt.state.ui.recipe.named = Some(recipe(&rt).id);
    rt.update(|s, _| {
        s.poll();
    });
    assert_eq!(recipe(&rt).name, "Rings off and on");
    settle(&mut rt);
    click(&mut rt, "duplicate-recipe");
    assert_eq!(recipe(&rt).name, "Rings off and on copy");
    assert_eq!(rt.state.project.as_ref().unwrap().document.recipes.len(), 2);
    assert_eq!(rt.state.ui.workspace, Workspace::Recipes);
}

#[test]
fn a_new_recipe_from_the_scans_menu_is_a_copy_the_scan_uses() {
    let (_dir, state) = scans_state();
    let mut rt = runtime(state, (1540., 1100.));
    let usual = rt.state.shown_recipe().unwrap().clone();
    click(&mut rt, crate::ui::scans::RECIPE_DIAL);
    settle(&mut rt);
    click(&mut rt, "run-recipe-new");
    settle(&mut rt);
    let document = &rt.state.project.as_ref().unwrap().document;
    assert_eq!(document.recipes.len(), 2);
    let copy = rt.state.shown_recipe().unwrap();
    assert_ne!(copy.id, usual.id);
    assert_eq!(copy.name, format!("{} copy", usual.name));
    assert_eq!(copy.steps.len(), usual.steps.len());
    assert_eq!(document.assets[0].recipe.as_deref(), Some(copy.id.as_str()));
    assert_eq!(rt.state.ui.workspace, Workspace::Recipes);
}

#[test]
fn the_add_a_step_menu_opens_in_view() {
    let (_dir, mut state) = scans_state();
    state.ui.workspace = Workspace::Recipes;
    // An open step's settings push the menu below the fold of a short window.
    let reconstruct = state.shown_recipe().unwrap().steps[2].id.clone();
    state.ui.recipe.open_step = Some(reconstruct.clone());
    state.ui.recipe.all_settings.insert(reconstruct);
    let mut rt = runtime(state, (1440., 640.));
    rt.update(|s, tx| {
        s.dispatch(
            UiAction::Recipe(crate::app::recipes::RecipeAction::ToggleAdding),
            tx,
        )
    });
    settle(&mut rt);
    let first = find(&rt, &format!("add-{}", rt.state.step_catalogue()[0]));
    assert!(first.focused, "the menu's first step takes focus");
    let menu = find(&rt, "add-step-menu").rect;
    assert!(
        menu[1] + menu[3] <= 640.,
        "menu ends at {}",
        menu[1] + menu[3]
    );
}

#[test]
fn a_removal_can_be_undone_until_the_next_edit() {
    let (_dir, mut state) = scans_state();
    state.ui.workspace = Workspace::Recipes;
    let mut rt = runtime(state, (1540., 1100.));
    let recipe = |rt: &Runtime<AppState>| rt.state.shown_recipe().unwrap().clone();
    let operations = |rt: &Runtime<AppState>| -> Vec<String> {
        recipe(rt)
            .steps
            .iter()
            .map(|s| s.operation.clone())
            .collect()
    };
    let keys = |rt: &Runtime<AppState>| -> Vec<String> {
        rt.elements().into_iter().filter_map(|e| e.key).collect()
    };
    // Add a step offers only the steps the recipe does not have yet.
    click(&mut rt, "add-step");
    settle(&mut rt);
    let offered = keys(&rt);
    for has in ["add-flat_dark", "add-align", "add-reconstruct"] {
        assert!(!offered.iter().any(|k| k == has), "{has} offered again");
    }
    assert!(offered.iter().any(|k| k == "add-export"), "{offered:?}");
    click(&mut rt, "add-step");
    settle(&mut rt);

    // Removing a step says what went and puts it back, ways and place included, on Undo.
    let before = recipe(&rt);
    let align = before.steps[1].id.clone();
    click(&mut rt, &format!("step-remove-{align}"));
    settle(&mut rt);
    assert_eq!(operations(&rt), ["flat_dark", "reconstruct"]);
    let texts: Vec<_> = rt.elements().into_iter().filter_map(|e| e.text).collect();
    assert!(
        texts.iter().any(|t| t == "Removed the Align step."),
        "{texts:?}"
    );
    click(&mut rt, "undo-removal");
    settle(&mut rt);
    assert_eq!(recipe(&rt), before);
    assert!(!keys(&rt).iter().any(|k| k == "recipe-removed"));

    // Another edit keeps the removal: Undo goes rather than undoing that edit too.
    click(&mut rt, &format!("step-remove-{align}"));
    settle(&mut rt);
    let reconstruct = recipe(&rt).steps[1].id.clone();
    click(&mut rt, &format!("step-on-{reconstruct}"));
    settle(&mut rt);
    assert!(!keys(&rt).iter().any(|k| k == "undo-removal"));
    assert_eq!(operations(&rt), ["flat_dark", "reconstruct"]);

    // Deleting a recipe a scan picked: Undo gives the scan its pick back.
    click(&mut rt, "duplicate-recipe");
    settle(&mut rt);
    let copy = recipe(&rt).id;
    let scan = rt.state.project.as_ref().unwrap().document.assets[0]
        .id
        .clone();
    let pick = |rt: &Runtime<AppState>| {
        let document = &rt.state.project.as_ref().unwrap().document;
        document.asset(&scan).unwrap().recipe.clone()
    };
    rt.update(|s, _| {
        let document = &mut s.project.as_mut().unwrap().document;
        document.asset_mut(&scan).unwrap().recipe = Some(copy.clone());
    });
    click(&mut rt, "delete-recipe");
    settle(&mut rt);
    assert_eq!(pick(&rt), None);
    assert_eq!(rt.state.project.as_ref().unwrap().document.recipes.len(), 1);
    click(&mut rt, "undo-removal");
    settle(&mut rt);
    assert_eq!(pick(&rt), Some(copy.clone()));
    assert_eq!(recipe(&rt).id, copy);
}

#[test]
fn a_failed_run_says_why_on_the_scan_and_counts_as_no_result() {
    let (_dir, mut state) = scans_state();
    state
        .run_action(crate::app::scans::RunAction::Start)
        .unwrap();
    // The page follows its own run: Activity does not open over the sentence and results.
    assert!(!state.ui.activity.is_open());
    let job = state
        .project
        .as_mut()
        .unwrap()
        .document
        .jobs
        .last_mut()
        .unwrap();
    assert!(!job.planned.is_empty());
    job.status = crate::project::JobStatus::Failed;
    job.error = Some("the detector rows could not be read".into());
    let id = job.id.clone();
    let mut rt = runtime(state, (1540., 1100.));
    rt.frame(1. / 60.);
    let scan = rt.state.page_scan().unwrap().clone();
    assert!(rt.state.scan_results(&scan).is_empty());
    let texts: Vec<_> = rt
        .elements()
        .iter()
        .filter_map(|e| e.text.clone())
        .collect();
    assert!(
        texts
            .iter()
            .any(|t| t == "None yet. Run the recipe to make some."),
        "{texts:?}"
    );
    assert!(
        texts
            .iter()
            .any(|t| t == "The last run failed: the detector rows could not be read"),
        "{texts:?}"
    );
    click(&mut rt, "run-failed-details");
    assert!(rt.state.ui.activity.tracks(&id));
}

#[test]
fn shortening_only_the_time_limit_keeps_the_estimate_and_warns() {
    use studio_core::resources::Resources;
    let (_dir, mut state) = scans_state();
    state
        .run_action(crate::app::scans::RunAction::Start)
        .unwrap();
    let asked = |minutes| Resources {
        gpus: Some(1),
        cores: Some(8),
        time_minutes: Some(minutes),
        ..Default::default()
    };
    let job = state
        .project
        .as_mut()
        .unwrap()
        .document
        .jobs
        .last_mut()
        .unwrap();
    job.script.as_mut().unwrap().resources = Some(asked(60));
    job.status = crate::project::JobStatus::Completed;
    job.started = Some(0);
    job.finished = Some(3 * 60 * 1000);
    // A run like that one, asked again with a one-minute limit, would be stopped.
    let one_minute = asked(1);
    assert_eq!(state.last_run_ms(Some(&one_minute)), Some(180_000));
    let warning =
        crate::app::scans::over_time_limit(state.last_run_ms(Some(&one_minute)), Some(&one_minute))
            .unwrap();
    assert!(warning.contains("about 3 min"), "{warning}");
    assert_eq!(
        crate::app::scans::over_time_limit(Some(180_000), Some(&asked(60))),
        None
    );
    // Another size of request, or another run, is not a run like it.
    let other = Resources {
        cores: Some(16),
        ..asked(1)
    };
    assert_eq!(state.last_run_ms(Some(&other)), None);
    state.ui.run.first = rune::TextEdit::new("5");
    assert_eq!(state.last_run_ms(Some(&one_minute)), None);
}

#[test]
fn a_trial_result_runs_the_whole_scan_like_it_lends_its_settings_and_deletes_with_its_file() {
    let (dir, mut state) = scans_state();
    let trial_open = serde_json::json!({"geometry": {"kind": "parallel", "detector_center": [2.5, 0.25]}, "data_path": "/original"});
    state.project.as_mut().unwrap().document.assets[0].load = trial_open.clone();
    let mut rt = runtime(state, (1540., 980.));
    click(&mut rt, "run-start");
    assert_eq!(rt.state.model.error, None);
    let job = last_job(&rt);
    let planned = job.planned[0].clone();
    assert!(
        !planned.extent.is_whole(),
        "the Scans page starts with a trial"
    );
    // The job makes its result, a file in the project.
    let file = rt
        .state
        .project
        .as_ref()
        .unwrap()
        .data_root()
        .join("trial.nxs");
    std::fs::write(&file, b"result").unwrap();
    rt.update(|s, _| {
        let doc = &mut s.project.as_mut().unwrap().document;
        let scan = doc.assets[0].clone();
        let mut made = scan.clone();
        made.id = "made-1".into();
        made.name = format!("{} · {}", scan.name, planned.name);
        made.path = file.clone().into();
        made.parent = Some(scan.id.clone());
        made.made = Some(job.record(&planned));
        doc.job_mut(&job.id).unwrap().planned[0].asset = Some(made.id.clone());
        doc.assets.push(made);
        doc.assets[0].load = serde_json::json!({"geometry": {"kind": "cone", "detector_center": [-1., 0.]}, "data_path": "/changed"});
        let project = s.project.as_mut().unwrap();
        project.changed().unwrap();
        project.flush().unwrap();
        drop(s.project.take());
        s.project = Some(Project::open(dir.path(), false).unwrap());
        s.refresh_model();
        s.show_result("made-1".into());
    });
    settle(&mut rt);
    let panel = rt.accessibility_json().to_string();
    assert!(panel.contains("Settings that made it"), "{panel}");
    assert!(panel.contains(&planned.extent.words(false)), "{panel}");

    // The whole scan like it: one more job, of the whole scan, through the same steps.
    click(&mut rt, "run-whole-like");
    assert_eq!(rt.state.model.error, None);
    let whole = last_job(&rt);
    assert_ne!(whole.id, job.id);
    assert!(whole.planned[0].extent.is_whole());
    assert_eq!(whole.planned[0].steps, planned.steps);

    assert_eq!(whole.inputs[0].open_parameters, trial_open);
    let open = &whole.script.as_ref().unwrap().lines[0]["command"];
    assert_eq!(open["geometry"], trial_open["geometry"]);
    assert_eq!(open["data_path"], "/original");
    assert_eq!(whole.record(&whole.planned[0]).source.open, trial_open);
    assert_eq!(
        rt.state.project.as_ref().unwrap().document.assets[0].load["data_path"],
        "/changed"
    );

    // Its settings as the recipe: the same steps as the scan's recipe, so that one.
    click(&mut rt, "adopt-settings");
    assert_eq!(rt.state.model.error, None);
    assert!(
        rt.state.model.status.contains("now runs the recipe"),
        "{}",
        rt.state.model.status
    );

    // Deleted after a second look, with its file.
    click(&mut rt, "ask-delete-result");
    settle(&mut rt);
    find(&rt, "confirm-delete");
    click(&mut rt, "delete-result");
    assert_eq!(rt.state.model.error, None);
    assert!(!file.exists());
    let doc = &rt.state.project.as_ref().unwrap().document;
    assert!(doc.asset("made-1").is_none());
}

#[test]
fn arrow_keys_choose_a_command_while_the_search_keeps_focus() {
    let mut state = AppState::init();
    state.ui.palette_open = true;
    let mut runtime = runtime(state, (1180., 780.));
    let press = |runtime: &mut Runtime<AppState>, key| {
        runtime.key(rune::KeyEvent {
            key,
            mods: rune::Mods::default(),
        });
        runtime.frame(1. / 60.);
    };
    let options = |runtime: &Runtime<AppState>| {
        runtime
            .elements()
            .into_iter()
            .filter(|e| e.role == "option")
            .count()
    };
    assert!(
        options(&runtime) >= 3,
        "the palette must list several commands"
    );
    press(&mut runtime, rune::Key::Down);
    press(&mut runtime, rune::Key::Down);
    assert_eq!(runtime.state.ui.command_index(), 2);
    assert!(find(&runtime, "command-search").focused);
    press(&mut runtime, rune::Key::Up);
    assert_eq!(runtime.state.ui.command_index(), 1);
    let count = options(&runtime);
    for _ in 0..count + 5 {
        press(&mut runtime, rune::Key::Down);
    }
    assert_eq!(runtime.state.ui.command_index(), count - 1);
    // A new search starts again at its first match.
    runtime.paste("image");
    runtime.frame(1. / 60.);
    assert_eq!(runtime.state.ui.command_query.text, "image");
    assert_eq!(runtime.state.ui.command_index(), 0);
}

#[test]
fn a_raw_frame_is_counted_among_frames_of_its_kind() {
    use super::viewer::footer::frame_role;
    // Flats, then projections split by a mid-scan flat, then darks.
    let runs = serde_json::json!([
        [0, 3, "flat"],
        [3, 4, "projection"],
        [7, 2, "flat"],
        [9, 5, "projection"],
        [14, 2, "dark"]
    ]);
    let at = |index| frame_role(&runs, index).unwrap();
    assert_eq!(at(0), ("Flat".into(), 1, 5));
    assert_eq!(at(3), ("Projection".into(), 1, 9));
    assert_eq!(at(8), ("Flat".into(), 5, 5));
    assert_eq!(at(9), ("Projection".into(), 5, 9));
    assert_eq!(at(15), ("Dark".into(), 2, 2));
    assert_eq!(frame_role(&runs, 16), None);
    assert_eq!(frame_role(&serde_json::Value::Null, 0), None);
}

#[test]
fn a_result_record_tells_the_centre_it_found_as_a_column() {
    use super::result::found_lines;
    // A fit 13.5 detector units left of the middle of 11 columns 0.5 units apart: column 32.
    let found = serde_json::json!({"job:2": {
        "calibration": {"center": {"value": -13.5, "change": -13.5}},
        "pixels_without_light": 4,
    }});
    assert_eq!(
        found_lines(&found, Some((11, 0.5))),
        [
            ("Centre of rotation".to_owned(), "column 32".to_owned()),
            ("Pixels without light".to_owned(), "4".to_owned()),
        ]
    );
    assert_eq!(found_lines(&serde_json::Value::Null, None), []);
}

#[test]
fn the_compare_toolbar_keeps_fit_at_the_smallest_window() {
    use crate::ui::model::CompareMode;
    for mode in [CompareMode::Difference, CompareMode::Flip] {
        let (_dir, mut state) = comparison_state(2);
        state.ui.compare_mode = mode;
        let rt = runtime(state, (1180., 780.));
        let fit = find(&rt, "fit-image");
        assert!(
            fit.visible[2] >= 32.,
            "{mode:?}: Fit is cut off: {:?}",
            fit.visible
        );
        let zoom_in = find(&rt, "zoom-in").rect;
        assert!(
            zoom_in[0] + zoom_in[2] <= fit.rect[0],
            "zoom controls overlap"
        );
    }
}

/// With the agent beside it the results table is too narrow for every column; each result's
/// name keeps room to be read, with how much and how far under it.
#[test]
fn a_narrow_results_table_keeps_each_name_readable() {
    let (_dir, state) = scans_state();
    let mut rt = runtime(state, (1440., 900.));
    click(&mut rt, crate::ui::scans::PLACE_DIAL);
    settle(&mut rt);
    click(&mut rt, "run-place-queue");
    settle(&mut rt);
    click(&mut rt, "run-start");
    assert_eq!(rt.state.model.error, None);
    rt.update(|s, _| {
        s.switch_agent_panel();
        s.agent_panel.open = true;
    });
    settle(&mut rt);
    assert!(find(&rt, "scan-results").rect[2] < 560.);
    let name = last_job(&rt).planned[0].name.clone();
    let row = find(
        &rt,
        &format!("result-row-{}", crate::app::scans::slug(&name)),
    )
    .rect;
    let inside =
        |e: &ElementInfo| e.rect[1] >= row[1] && e.rect[1] + e.rect[3] <= row[1] + row[3] + 0.5;
    let texts: Vec<_> = rt.elements().into_iter().filter(inside).collect();
    let shown = |words: &str| {
        texts
            .iter()
            .find(|e| e.text.as_deref() == Some(words))
            .map(|e| e.rect[2])
            .unwrap_or_else(|| panic!("{words} is not in the row"))
    };
    assert!(shown(&name) > 120., "{name} is cut to {}", shown(&name));
    let much = last_job(&rt).planned[0].extent.words(false);
    assert!(shown(&much) > 40., "{much} is cut to {}", shown(&much));
    assert!(shown(crate::app::scans::WHOLE_RECIPE) > 40.);
}
