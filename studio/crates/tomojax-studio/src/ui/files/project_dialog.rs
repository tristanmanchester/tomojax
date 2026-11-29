use super::*;

pub(in crate::ui) fn dialog(state: &AppState) -> El {
    let panel = &state.files;
    let editing = panel.editing_project;
    let title = if editing {
        "Project settings"
    } else {
        "New project"
    };
    let machine = panel.new_connection.as_deref().unwrap_or("this computer");
    let locations = locations(panel);
    let mut form = col()
        .key("new-project-dialog")
        .role("dialog")
        .label(title)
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
        .child(strong(title, 22., ink()))
        .child(help(
            "A project keeps your scans, recipes and results together. Its data stays where \
             it lives; this computer keeps the list.",
        ))
        .child(field_hint(
            "project-name",
            &panel.project_name,
            "Name",
            "",
            "Project name",
            |s| &mut s.files.project_name,
        ))
        .child(
            col()
                .gap(7.)
                .w_full()
                .child(label("Where the data lives and jobs run", 11., muted()))
                .child(locations),
        )
        .child(field_hint(
            "project-results",
            &panel.results_path,
            &format!("Results folder on {machine}"),
            "",
            "Full path to a new results folder",
            |s| &mut s.files.results_path,
        ))
        .child(if editing { help("Changing the location points Studio at the files you have placed there. Use the folder containing this project’s scans and jobs.") } else { stays_note() });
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
                    .w_full()
                    .child(spacer())
                    .child(action(
                        "cancel-project",
                        "Cancel",
                        false,
                        true,
                        Action::Close,
                    ))
                    .child(action(
                        "create-project",
                        if editing {
                            "Save settings"
                        } else {
                            "Create project"
                        },
                        true,
                        !panel.project_name.text.trim().is_empty()
                            && (editing || !panel.results_path.text.trim().is_empty()),
                        Action::CreateProject,
                    )),
            ),
        )
}

/// This computer, each saved connection, and a way to add one.
fn locations(panel: &crate::app::files::FilePanel) -> El {
    let mut locations = col()
        .role("radiogroup")
        .label("Where the data lives and jobs run")
        .gap(6.)
        .w_full();
    for (i, name) in std::iter::once(None)
        .chain(panel.names.iter().map(Some))
        .enumerate()
    {
        let chosen = name.cloned();
        locations = locations.child(radio_card(
            &format!("project-location-{i}"),
            name.map_or("This computer", String::as_str),
            "",
            &name.map_or_else(
                || "For scans on this computer or its drives. Jobs run here.".to_owned(),
                |n| format!("Saved connection. Scans stay on {n} and jobs run there."),
            ),
            name == panel.new_connection.as_ref(),
            move |s, tx| s.dispatch(UiAction::Files(Action::Choose(chosen.clone())), tx),
        ));
    }
    locations.child(
        row()
            .key("add-project-connection")
            .role("button")
            .label("Add a connection…")
            .focusable(true)
            .w_full()
            .px(12.)
            .py(10.)
            .gap(10.)
            .items_center()
            .radius(8.)
            .border(1., line())
            .hover(forest().alpha(0.05))
            .focus_ring(2., 0., forest())
            .on_press_tx(|s: &mut AppState, tx| s.dispatch(UiAction::Files(Action::Edit(None)), tx))
            .child(icon(Icon::Add, 14., forest()))
            .child(
                col()
                    .gap(3.)
                    .grow(1.)
                    .min_w(0.)
                    .child(strong("Add a connection…", 12.5, ink()))
                    .child(label(
                        "Another workstation or cluster you reach over SSH.",
                        11.5,
                        muted(),
                    )),
            ),
    )
}

/// Why the choice of machine is for good.
fn stays_note() -> El {
    row()
        .gap(8.)
        .items_start()
        .w_full()
        .child(icon(Icon::Info, 13., muted()))
        .child(
            label(
                "Scans and jobs use paths on the machine you pick. This computer keeps the project file.",
                11.5,
                muted(),
            )
            .wrap()
            .grow(1.)
            .min_w(0.),
        )
}
