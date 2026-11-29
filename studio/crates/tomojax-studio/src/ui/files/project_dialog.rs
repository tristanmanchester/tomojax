use super::*;

pub(in crate::ui) fn dialog(state: &AppState) -> El {
    let panel = &state.files;
    let machine = panel.new_connection.as_deref().unwrap_or("this computer");
    let mut locations = col().gap(5.);
    for (i, name) in std::iter::once(None)
        .chain(panel.names.iter().map(Some))
        .enumerate()
    {
        locations = locations.child(choice(
            &format!("project-location-{i}"),
            name.map_or("This computer", String::as_str),
            name == panel.new_connection.as_ref(),
            true,
            UiAction::Files(Action::Choose(name.cloned())),
        ));
    }
    let mut form = col()
        .key("new-project-dialog")
        .role("dialog")
        .label("New project")
        .modal(true, |s: &mut AppState| s.files.close_browser())
        .w(540.)
        .max_h(700.)
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .padding(24.)
        .gap(14.)
        .radius(12.)
        .fill(paper())
        .child(strong("New project", 22., ink()))
        .child(help(
            "A project keeps your scans, recipes and results together.",
        ))
        .child(field_hint(
            "project-name",
            &panel.project_name,
            "Name",
            "",
            "Project name",
            |s| &mut s.files.project_name,
        ))
        .child(strong("Where the data lives and jobs run", 13., ink()))
        .child(locations)
        .child(action(
            "add-project-connection",
            "Add a connection…",
            false,
            true,
            Action::Edit(None),
        ))
        .child(field_hint(
            "project-results",
            &panel.results_path,
            &format!("Results folder on {machine}"),
            "",
            "Full path to a new results folder",
            |s| &mut s.files.results_path,
        ));
    if let Some(error) = panel
        .connection_error
        .as_ref()
        .or(state.model.error.as_ref())
    {
        form = form.child(problem("project-dialog-error", error));
    }
    col()
        .absolute(0., 0.)
        .w_full()
        .h_full()
        .fill(ink().alpha(0.16))
        .items_center()
        .justify_center()
        .child(
            form.child(
                row()
                    .gap(8.)
                    .child(action(
                        "cancel-project",
                        "Cancel",
                        false,
                        true,
                        Action::Close,
                    ))
                    .child(action(
                        "create-project",
                        "Create project",
                        true,
                        !panel.project_name.text.trim().is_empty()
                            && !panel.results_path.text.trim().is_empty(),
                        Action::CreateProject,
                    )),
            ),
        )
}
