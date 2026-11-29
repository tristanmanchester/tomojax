//! Menu, keyboard and image role choices through Rune's normal event routes.
use super::tests::{click, find, runtime, viewing_state};
use crate::project::Asset;
use rune::{Key, KeyEvent, Mods, TextEdit};
use studio_core::recipe::Step;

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
    assert_eq!(project.data_root(), dest);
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

#[test]
fn keyboard_selects_steps_and_rows_and_runs_the_selected_recipe() {
    let (temp, mut state) = viewing_state();
    let second = Asset::input(temp.path().join("second.tif"), false);
    let id = second.id.clone();
    state.project.as_mut().unwrap().document.assets.push(second);
    state.model.backend.ready = true;
    state.dispatch(
        super::model::UiAction::SetWorkspace(super::model::Workspace::Prepare),
        &mut rune::Tx::default(),
    );
    let mut rt = runtime(state, (1540., 980.));
    rt.on_key = Some(crate::key);
    for (i, step) in Step::ALL.into_iter().enumerate() {
        rt.key(KeyEvent {
            key: Key::Text((i + 1).to_string()),
            mods: Default::default(),
        });
        rt.frame(1. / 60.);
        assert_eq!(rt.state.current_step(), Some(step));
    }
    rt.key(KeyEvent {
        key: Key::Text("]".into()),
        mods: Default::default(),
    });
    rt.frame(1. / 60.);
    assert_eq!(rt.state.model.active_asset.as_ref(), Some(&id));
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
    let doc = &rt.state.project.as_ref().unwrap().document;
    assert_eq!(doc.jobs.last().unwrap().inputs[0].asset, id);
}
