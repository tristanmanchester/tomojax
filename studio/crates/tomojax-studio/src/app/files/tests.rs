use super::*;

#[test]
fn correcting_a_browser_path_clears_its_error_and_preserves_other_messages() {
    let dir = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.engine = session::Session::local(
        Engine::spawn_through("/bin/false", &[], std::sync::Arc::new(|| {})).unwrap(),
    );
    state.files.panel = Panel::Browser(Purpose::Import);
    state.model.error = Some("A job failed".into());
    let mut tx = Tx::default();
    let mut list = |state: &mut AppState, path: &Path| {
        state.files.path = TextEdit::new(path.to_string_lossy());
        state.dispatch_file_action(Action::EnterPath, &mut tx);
        let reply = state
            .local_receive
            .recv_timeout(Duration::from_secs(10))
            .unwrap();
        state.finish_local(&reply.task);
        state.local_event(reply.event);
    };
    list(&mut state, &dir.path().join("missing"));
    assert!(
        state
            .files
            .error
            .as_deref()
            .is_some_and(|e| e.contains("No such file"))
    );
    let old = state.files.revision;
    list(&mut state, dir.path());
    assert!(state.files.listing.as_ref().unwrap().directory);
    state.file_reply(FileReply::Listed(old, false, Err("Late reply".into())));
    assert!(state.files.error.is_none());
    assert_eq!(state.model.error.as_deref(), Some("A job failed"));
}

#[test]
fn project_settings_errors_leave_with_the_corrected_dialog() {
    let dir = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(dir.path(), true).unwrap());
    let mut tx = Tx::default();
    state.project_dialog(true, &mut tx).unwrap();
    state.files.project_name = TextEdit::new("");
    state.dispatch_file_action(Action::CreateProject, &mut tx);
    assert_eq!(state.files.error.as_deref(), Some("Enter a project name"));
    state.files.project_name = TextEdit::new("Renamed");
    state.dispatch_file_action(Action::CreateProject, &mut tx);
    assert!(matches!(state.files.panel, Panel::Closed));
    assert_eq!(state.project.as_ref().unwrap().document.name, "Renamed");
    assert!(state.files.error.is_none() && state.model.error.is_none());
}

#[test]
fn a_new_project_left_without_a_results_folder_goes_in_one_named_after_it() {
    let mut state = AppState::init();
    let mut tx = Tx::default();
    state.project_dialog(false, &mut tx).unwrap();
    assert_eq!(state.files.results_path.text, "", "the field starts blank");
    state.files.project_name = TextEdit::new("Blank results folder");
    state.dispatch_file_action(Action::CreateProject, &mut tx);
    assert!(state.files.error.is_none(), "{:?}", state.files.error);
    let expected = crate::preferences::Preferences::data_dir()
        .join("projects")
        .join("Blank results folder");
    let root = state.project.as_ref().unwrap().root.clone();
    assert_eq!(root, std::fs::canonicalize(&expected).unwrap());
    drop(state);
    std::fs::remove_dir_all(expected).unwrap();
}

#[test]
fn a_path_typed_while_a_folder_loads_stays_and_is_where_open_goes() {
    let dir = tempfile::tempdir().unwrap();
    let inner = dir.path().join("scans");
    std::fs::create_dir(&inner).unwrap();
    let mut state = AppState::init();
    state.engine = session::Session::local(
        Engine::spawn_through("/bin/false", &[], std::sync::Arc::new(|| {})).unwrap(),
    );
    state.files.panel = Panel::Browser(Purpose::Import);
    let mut tx = Tx::default();
    let answer = |state: &mut AppState| {
        let reply = state
            .local_receive
            .recv_timeout(Duration::from_secs(10))
            .unwrap();
        state.finish_local(&reply.task);
        state.local_event(reply.event);
    };
    state.files.path = TextEdit::new(dir.path().to_string_lossy());
    state.dispatch_file_action(Action::EnterPath, &mut tx);
    // The person types another path before the first folder's listing comes back.
    let typed = inner.to_string_lossy().into_owned();
    state.files.path = TextEdit::new(&typed);
    answer(&mut state);
    assert_eq!(state.files.path.text, typed);
    // Open goes to what was typed, not the folder listed. macOS reaches its temporary
    // folder through a link (/var to /private/var), which the listing resolves.
    state.dispatch_file_action(Action::Accept, &mut tx);
    answer(&mut state);
    let listed = state
        .files
        .listing
        .as_ref()
        .unwrap()
        .path
        .lexical()
        .canonicalize();
    assert_eq!(listed.unwrap(), inner.canonicalize().unwrap());
}

#[test]
fn adding_scans_takes_every_file_picked_and_a_second_click_drops_one() {
    let dir = tempfile::tempdir().unwrap();
    let mut state = AppState::init();
    state.project = Some(Project::open(dir.path(), true).unwrap());
    state.files.panel = Panel::Browser(Purpose::Import);
    state.files.listing = Some(crate::protocol::Listing {
        path: dir.path().into(),
        directory: true,
        writable: true,
        entries: vec![],
        after: None,
    });
    let mut tx = Tx::default();
    let file = |name: &str| WorkerPath::from(dir.path().join(name));
    for name in ["a.nxs", "b.nxs", "c.nxs", "b.nxs"] {
        state.dispatch_file_action(Action::Select(file(name), 8), &mut tx);
    }
    assert_eq!(state.files.picked, [file("a.nxs"), file("c.nxs")]);
    state.dispatch_file_action(Action::Accept, &mut tx);
    let assets = &state.project.as_ref().unwrap().document.assets;
    let paths: Vec<_> = assets.iter().map(|a| a.path.to_string()).collect();
    assert_eq!(paths.len(), 2, "{paths:?}");
    assert!(paths.iter().all(|p| !p.contains("b.nxs")), "{paths:?}");
    assert!(matches!(state.files.panel, Panel::Closed));
}
