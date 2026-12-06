use super::*;
use crate::app::files::ProjectDialog;

pub(in crate::ui) fn dialog(state: &AppState) -> El {
    let panel = &state.files;
    let Words {
        title,
        intro,
        hint,
        note,
        submit,
    } = words(
        panel.dialog == ProjectDialog::Settings,
        panel.new_connection.is_some(),
    );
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
        .child(help(intro))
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
        .child(results_field(state, machine, hint));
    if let Some(note) = note {
        form = form.child(info_note(note));
    }
    if let Some(error) = &panel.error {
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
                        submit,
                        true,
                        !panel.project_name.text.trim().is_empty()
                            && !(panel.results_path.text.trim().is_empty()
                                && (panel.new_connection.is_some()
                                    || state.default_results_folder().is_empty())),
                        Action::CreateProject,
                    )),
            ),
        )
}

/// The results folder field. A blank field on this computer stands for a folder named after the
/// project, which the placeholder shows; Choose… opens the system's folder dialog.
fn results_field(state: &AppState, machine: &str, hint: &str) -> El {
    let panel = &state.files;
    let local = panel.new_connection.is_none();
    let suggested = if local && panel.dialog != ProjectDialog::Settings {
        state.default_results_folder()
    } else {
        String::new()
    };
    let placeholder = if suggested.is_empty() {
        hint.to_owned()
    } else {
        suggested
    };
    let title = format!("Results folder on {machine}");
    let field = field_hint(
        "project-results",
        &panel.results_path,
        &title,
        "",
        &placeholder,
        |s| &mut s.files.results_path,
    );
    if !local {
        return field;
    }
    row()
        .gap(8.)
        .items_end()
        .w_full()
        .child(field.grow(1.).min_w(0.))
        .child(action(
            "choose-project-folder",
            "Choose…",
            false,
            true,
            Action::ChooseProjectFolder,
        ))
}

/// The dialog's words for making a project, or for changing the open one.
struct Words {
    title: &'static str,
    intro: &'static str,
    hint: &'static str,
    /// What the folder choice means, when the intro has not said it.
    note: Option<&'static str>,
    submit: &'static str,
}

fn words(editing: bool, remote: bool) -> Words {
    if editing {
        Words {
            title: "Project settings",
            intro: "Rename the project, or tell Studio where its results folder is now.",
            hint: "Full path to the results folder",
            note: Some(
                "Studio does not move or copy files. If you moved the results folder, enter \
                 where it is now.",
            ),
            submit: "Save settings",
        }
    } else {
        Words {
            title: "New project",
            intro: "A project keeps your scans, recipes and results together. Its data stays \
                    where it lives; this computer keeps the list.",
            hint: if remote {
                "Full path to an existing folder"
            } else {
                "Full path to a new results folder"
            },
            // The intro already says where the project file is kept.
            note: remote.then_some(
                "Studio creates a folder with the project name inside the folder you choose.",
            ),
            submit: "Create project",
        }
    }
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

/// What the machine and folder choice means for the project's files.
fn info_note(text: &str) -> El {
    row()
        .gap(8.)
        .items_start()
        .w_full()
        .child(icon(Icon::Info, 13., muted()))
        .child(label(text, 11.5, muted()).wrap().grow(1.).min_w(0.))
}
