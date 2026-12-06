//! Menu, keyboard and image role choices through Rune's normal event routes.
use super::tests::{click, find, runtime, viewing_state};
use crate::project::Asset;
use rune::{Key, KeyEvent, Mods, TextEdit};

#[test]
fn project_dialog_creates_the_named_project_at_its_location() {
    let (temp, state) = viewing_state();
    let mut rt = runtime(state, (1540., 980.));
    click(&mut rt, "project-button");
    rt.frame(0.5);
    click(&mut rt, "menu-new-project");
    find(&rt, "new-project-dialog");
    find(&rt, "project-location-0");
    find(&rt, "add-project-connection");
    click(&mut rt, "project-name");
    rt.key(KeyEvent {
        key: Key::Text("Foam series".into()),
        mods: Mods::default(),
    });
    let dest = temp.path().join("results");
    rt.state.files.results_path = TextEdit::new(dest.display().to_string());
    rt.invalidate();
    rt.frame(0.6);
    assert_eq!(rt.state.files.project_name.text, "Foam series");
    click(&mut rt, "create-project");
    let project = rt.state.project.as_ref().unwrap();
    assert_eq!(project.document.name, "Foam series");
    // macOS reaches its temporary folder through a symlink (/var to /private/var).
    assert_eq!(
        project.data_root().canonicalize().unwrap(),
        dest.canonicalize().unwrap()
    );
}

#[test]
fn stack_question_changes_from_rotation_angles_to_slice_settings() {
    let (_temp, mut state) = viewing_state();
    let asset = &mut state.project.as_mut().unwrap().document.assets[0];
    asset.kind = "image_stack".into();
    asset.inspection = serde_json::json!({"image_stack":true});
    state.ui.inspector_open = true;
    let mut rt = runtime(state, (1540., 980.));
    find(&rt, "stack-angles");
    click(&mut rt, "stack-volume");
    find(&rt, "stack-pitch");
    find(&rt, "stack-unit");
    click(&mut rt, "slice-order-top");
    assert!(rt.state.ui.stack.reverse);
    click(&mut rt, "stack-projections");
    find(&rt, "stack-flats");
    find(&rt, "stack-darks");
}

/// Scans is where an import lands: a TIFF stack there asks its question beside its images,
/// instead of the page offering to add a first scan.
#[test]
fn a_tiff_stack_asks_its_question_on_the_scans_page() {
    let (_temp, mut state) = viewing_state();
    let asset = &mut state.project.as_mut().unwrap().document.assets[0];
    asset.kind = "image_stack".into();
    asset.inspection = serde_json::json!({"image_stack": true, "image_count": 512});
    state.ui.inspector_open = true;
    state.set_workspace(super::model::Workspace::Scans);
    let rt = runtime(state, (1540., 980.));
    find(&rt, "stack-angles");
    let tree = rt.accessibility_json().to_string();
    assert!(tree.contains("Image 257 of 512"), "{tree}");
    assert!(!tree.contains("Add a scan to start"), "{tree}");
}

#[test]
fn keyboard_moves_through_scans_and_runs_the_one_shown() {
    let (temp, mut state) = viewing_state();
    let mut second = Asset::input(temp.path().join("second.nxs"), false);
    second.kind = "scan".into();
    let id = second.id.clone();
    state.project.as_mut().unwrap().document.assets.push(second);
    state.model.backend.ready = true;
    state.dispatch(
        super::model::UiAction::SetWorkspace(super::model::Workspace::Scans),
        &mut rune::Tx::default(),
    );
    state.refresh_model();
    let mut rt = runtime(state, (1540., 980.));
    rt.on_key = Some(crate::key);
    rt.key(KeyEvent {
        key: Key::Text("]".into()),
        mods: Default::default(),
    });
    rt.frame(1. / 60.);
    assert_eq!(rt.state.model.active_asset.as_ref(), Some(&id));
    assert_eq!(rt.state.page_scan().map(|s| s.id.clone()), Some(id.clone()));
    rt.key(KeyEvent {
        key: Key::Enter,
        mods: Mods {
            cmd: true,
            ctrl: !cfg!(target_os = "macos"),
            logo: cfg!(target_os = "macos"),
            ..Default::default()
        },
    });
    rt.frame(1. / 60.);
    assert_eq!(rt.state.model.error, None);
    let doc = &rt.state.project.as_ref().unwrap().document;
    assert_eq!(doc.jobs.last().unwrap().inputs[0].asset, id);
}

#[test]
fn keyboard_edits_project_settings_and_closes_the_saved_project() {
    let (temp, state) = viewing_state();
    let folder = temp.path().join("results");
    let mut rt = runtime(state, (1540., 980.));
    rt.on_key = Some(crate::key);
    let press = |rt: &mut rune::Runtime<crate::AppState>, key| {
        rt.key(KeyEvent {
            key,
            mods: Default::default(),
        });
        rt.frame(0.5);
    };
    rt.update(|_, tx| tx.focus("project-button", true));
    rt.frame(0.5);
    assert!(find(&rt, "project-button").focused);
    press(&mut rt, Key::Enter);
    let item = find(&rt, "menu-project-settings");
    assert!(item.focusable);
    assert_eq!(
        (item.role, item.label.as_deref()),
        ("menuitem", Some("Project settings…"))
    );
    press(&mut rt, Key::Escape);
    assert!(rt.state.ui.choice_menu.is_none());
    click(&mut rt, "project-button");
    rt.frame(0.5);
    click(&mut rt, "menu-project-settings");
    assert_eq!(
        find(&rt, "new-project-dialog").label.as_deref(),
        Some("Project settings")
    );
    rt.state.files.project_name = TextEdit::new("Revised project");
    rt.state.files.results_path = TextEdit::new(folder.display().to_string());
    rt.invalidate();
    rt.frame(0.5);
    click(&mut rt, "create-project");
    click(&mut rt, "project-button");
    rt.frame(0.5);
    click(&mut rt, "menu-close-project");
    assert!(rt.state.project.is_none(), "{:?}", rt.state.model.error);
    let project = crate::project::Project::open(temp.path(), false).unwrap();
    assert_eq!(project.document.name, "Revised project");
    assert_eq!(project.data_root(), folder);
}

#[test]
fn a_steps_switch_and_a_fit_checkbox_report_their_keyboard_changes() {
    let (_temp, mut state) = viewing_state();
    state.ui.workspace = super::model::Workspace::Recipes;
    let align = state
        .shown_recipe()
        .and_then(|r| r.steps.iter().find(|s| s.operation == "align"))
        .cloned()
        .unwrap();
    state.ui.recipe.open_step = Some(align.id.clone());
    let mut rt = runtime(state, (1540., 1100.));
    for (key, title, role) in [
        (format!("step-on-{}", align.id), "Use Align", "switch"),
        (
            format!("fit-{}-roll", align.ways[0].id),
            "Axis roll",
            "checkbox",
        ),
    ] {
        let control = find(&rt, &key);
        assert!(control.focusable);
        assert_eq!(
            (control.role, control.label.as_deref()),
            (role, Some(title))
        );
        let toggled = |rt: &rune::Runtime<crate::AppState>| {
            rt.accessibility_tree()
                .nodes
                .into_iter()
                .find(|(_, n)| n.label() == Some(title) && n.toggled().is_some())
                .unwrap()
                .1
                .toggled()
        };
        let before = toggled(&rt);
        rt.update(|_, tx| tx.focus(&key, true));
        rt.key(KeyEvent {
            key: Key::Text(" ".into()),
            mods: Default::default(),
        });
        rt.frame(0.5);
        assert_ne!(toggled(&rt), before);
    }
}
