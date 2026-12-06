//! The connection catalog and the file browser occupy the central workspace.
mod connect;
mod project_dialog;
pub(super) use project_dialog::dialog as new_project;
mod login;
use super::{controls::*, model::UiAction, tokens::*};
use crate::{
    AppState,
    app::files::{Action, Panel, Purpose},
};
use rune::{El, ScrollSpec, col, el, row};
use studio_core::connection::State;

fn action(key: &str, title: &str, primary: bool, enabled: bool, act: Action) -> El {
    action_button(key, title, primary, enabled, UiAction::Files(act))
}

pub(super) fn connection_banner(state: &AppState) -> Option<El> {
    if !matches!(state.files.panel, Panel::Closed) {
        return None;
    }
    let (key, title, act) = next_step(state)?;
    let connection = state.connection_state()?;
    let name = state.remote_project().unwrap_or("the computer");
    let fault = matches!(connection, State::Blocked | State::WrongTomojax);
    let problem = state.connection_problem();
    // Something went wrong (a refusal, a lost connection) is a failure and an alert; a login
    // that expired, a closed connection or a results folder to choose is only the next step.
    let (bar, role) = if fault || problem.is_some() {
        ("failure", "alert")
    } else {
        ("next", "status")
    };
    let words = problem.unwrap_or_else(|| match connection {
        State::LoginNeeded => format!("Log in to {name} to use this project's scans."),
        State::Closed => format!("Studio is not connected to {name}."),
        _ => format!("Choose where {name} saves this project's results."),
    });
    let tone = if fault { error() } else { ink() };
    Some(
        row()
            .key(format!("connection-{bar}"))
            .role(role)
            .w_full()
            .px(20.)
            .py(10.)
            .gap(12.)
            .items_center()
            .fill(if fault { error_tint() } else { panel() })
            .child(icon(
                Icon::Alert,
                16.,
                if fault { error() } else { warning() },
            ))
            .child(label(words, 12., tone).wrap().grow(1.).min_w(0.))
            .children(fault.then(|| {
                super::asking::ask_button("failure-ask-agent", crate::app::asking::Ask::Open)
            }))
            .child(action(&format!("{bar}-{key}"), title, true, true, act)),
    )
}

/// The one thing the project's connection needs before the project can use its data:
/// a key word, the button's words and what it does.
pub(super) fn next_step(state: &AppState) -> Option<(&'static str, &'static str, Action)> {
    Some(match state.connection_state()? {
        State::LoginNeeded => ("login", "Log in…", Action::Login),
        State::WrongTomojax => ("tomojax", "Set up TomoJAX…", Action::SetUpTomojax),
        State::Blocked | State::Waiting(_) | State::Closed => ("retry", "Retry now", Action::Retry),
        State::Connected(_)
            if matches!(
                state.results_folder_needed(),
                Some(ResultsFolder::Choose | ResultsFolder::Unusable)
            ) =>
        {
            (
                "results",
                "Choose results folder…",
                Action::Browse(Purpose::Results),
            )
        }
        _ => return None,
    })
}

pub fn view(state: &AppState) -> El {
    let panel = &state.files;
    let (title, body) = match &panel.panel {
        Panel::Connections if state.connection_state() == Some(State::LoggingIn) => (
            "Connect to a computer".to_owned(),
            login::screen(state, state.remote_project().unwrap_or("computer")),
        ),
        Panel::Connections => ("Connections".into(), catalog(state)),
        Panel::Editor => (
            match &panel.original {
                Some(_) if !panel.editor[0].text.is_empty() => {
                    format!("Edit {}", panel.editor[0].text)
                }
                _ => "Connect to a computer".to_owned(),
            },
            connect::editor(state),
        ),
        Panel::Browser(purpose) => {
            let title = match purpose {
                Purpose::Results => "Where should this project save results?",
                Purpose::FirstScan => "Choose the first scan",
                Purpose::Import => "Add scans",
                Purpose::Series => "Add a folder as a series",
                Purpose::Folder => "Import an acquisition folder",
                Purpose::Relink(..) => "Find the scan's file",
                Purpose::Browse => "Files",
                Purpose::Export { .. } => "Choose an output folder",
            };
            (title.to_owned(), browser(state, purpose))
        }
        Panel::Closed => return col(),
    };
    // Setting up a connection is where an agent helps most: it can look at the hosts itself.
    // While SSH asks its own questions, Cancel is the only other way out.
    let asking_ssh = panel.setup.is_some() || state.connection_state() == Some(State::LoggingIn);
    let ask = (matches!(panel.panel, Panel::Connections | Panel::Editor) && !asking_ssh)
        .then(|| super::asking::ask_button("connection-ask-agent", crate::app::asking::Ask::Open));
    col()
        .padding(24.)
        .gap(18.)
        .grow(1.)
        .min_h(0.)
        .min_w(0.)
        .child(
            row()
                .w_full()
                .items_center()
                .gap(12.)
                .child(strong(title, 23., ink()).grow(1.))
                .children(ask)
                .child(
                    action(
                        "close-files",
                        if panel.setup.is_some()
                            || panel.login_needed.is_some()
                            || state.connection_state() == Some(State::LoggingIn)
                        {
                            "Cancel"
                        } else {
                            "Close"
                        },
                        false,
                        true,
                        Action::Close,
                    )
                    .press_on_return(),
                ),
        )
        .child(body.min_h(0.).grow(1.).scroll(ScrollSpec {
            stick_bottom: false,
        }))
        .children(match &panel.panel {
            Panel::Editor => connect::footer(state),
            Panel::Browser(purpose) => browser_footer(state, purpose),
            _ => None,
        })
}

/// One machine in the catalog: its name, what Studio knows about it, and what can be done next.
fn machine(key: &str, name: &str, status: Option<(String, rune::Color)>, actions: El) -> El {
    let mut text = col()
        .grow(1.)
        .min_w(0.)
        .gap(5.)
        .child(strong(name, 13., ink()).truncate().help(name));
    if let Some((status, tone)) = status {
        text = text.child(
            row()
                .gap(7.)
                .items_center()
                .child(status_dot(tone))
                .child(label(status, 12., muted()).wrap()),
        );
    }
    row()
        .key(key)
        .w_full()
        .min_h(56.)
        .py(10.)
        .gap(12.)
        .items_center()
        .child(text)
        .child(actions)
}

fn catalog_intro(current: Option<&str>) -> El {
    help(if let Some(name) = current {
        format!("This project’s scans are on {name}. Studio reaches it over SSH.")
    } else {
        "This project’s scans are on this computer.".to_owned()
    })
    .pb(12.)
}

fn catalog(state: &AppState) -> El {
    let panel = &state.files;
    let mut list = col().gap(0.).max_w(740.).w_full();
    let current = state.remote_project();
    list = list.child(catalog_intro(current));
    if let Some(error_message) = &panel.error {
        list = list.child(
            col()
                .w_full()
                .pb(12.)
                .child(problem("ssh-form-error", error_message)),
        );
    }
    for (i, name) in panel.names.iter().enumerate() {
        let pick = state.data_offline();
        let mut actions = row().gap(8.).items_center().child(action(
            &format!("profile-edit-{i}"),
            "Edit",
            false,
            true,
            Action::Edit(Some(name.clone())),
        ));
        let mut status = None;
        if current == Some(name.as_str()) {
            if state.launcher() == Some("slurm") && state.resources.site.is_some() {
                actions = actions.child(button(
                    "session-resources",
                    "Session resources…",
                    false,
                    true,
                    |s, _| s.edit_session_resources(),
                ));
            }
            let connection = state.connection_state();
            status = Some((
                state.connection_words(None),
                super::topbar::location_tone(state).0,
            ));
            if let Some(next) = connection_action(state, connection) {
                actions = actions.child(next);
            }
        } else if pick {
            actions = actions.child(action(
                &format!("profile-use-{i}"),
                "Use connection",
                false,
                true,
                Action::Choose(Some(name.clone())),
            ));
        }
        list =
            list.child(separator())
                .child(machine(&format!("machine-{i}"), name, status, actions));
        if current == Some(name.as_str())
            && let Some(problem) = state.connection_problem()
        {
            list = list.child(
                col()
                    .key("connection-problem")
                    .role("status")
                    .w_full()
                    .gap(4.)
                    .pb(12.)
                    .child(label(problem, 12., error()).wrap().w_full()),
            );
        }
    }
    list.child(separator()).child(row().pt(14.).child(action(
        "profile-add",
        "Connect to a computer",
        false,
        true,
        Action::Edit(None),
    )))
}

use crate::app::session::ResultsFolder;

/// The next step for the project's own connection, else browsing its files.
fn connection_action(state: &AppState, connection: Option<State>) -> Option<El> {
    if let Some((key, title, act)) = next_step(state) {
        return Some(action(key, title, true, true, act));
    }
    (matches!(connection, Some(State::Connected(_))) && !state.data_offline()).then(|| {
        action(
            "browse",
            "Browse files…",
            true,
            true,
            Action::Browse(Purpose::Browse),
        )
    })
}

fn browser(state: &AppState, purpose: &Purpose) -> El {
    let panel = &state.files;
    let mut content = col().gap(12.).w_full();
    let name = state.remote_project().unwrap_or("This computer");
    // Which computer's files these are: a caption, not a link.
    content = content.child(strong(name, 13., muted()));
    if *purpose == Purpose::Results {
        let project = state
            .project
            .as_ref()
            .map(|p| p.document.name.as_str())
            .unwrap_or("");
        content = content
            .child(help(format!(
                "Studio creates a folder named {project} in the folder you choose, for this project’s inputs and results. To start from a scan, choose it first and Studio suggests its folder."
            )))
            .child(row().child(action(
                "first-scan",
                "Choose first scan…",
                false,
                !panel.loading,
                Action::Browse(Purpose::FirstScan),
            )));
    }
    if matches!(
        purpose,
        Purpose::FirstScan | Purpose::Import | Purpose::Folder
    ) {
        content = content.child(toggle(
            "copy-selected-source",
            "Copy the scan files into the project",
            state.ui.import_copy,
            true,
            |s, _| s.ui.import_copy = !s.ui.import_copy,
        ));
    }
    content = content.child(
        row()
            .w_full()
            .gap(8.)
            .items_center()
            .child(
                submit_input(
                    "worker-path",
                    &panel.path,
                    "Path",
                    UiAction::Files(Action::EnterPath),
                    |s| &mut s.files.path,
                )
                .grow(1.),
            )
            .child(action("list-path", "Go", false, true, Action::EnterPath)),
    );
    if let Some(error) = &panel.error {
        content = content.child(problem("browser-error", error));
    }
    content = folder_links(state, content);
    let Some(list) = &panel.listing else {
        return content.child(help(if panel.loading {
            "Reading folder…"
        } else {
            "Enter a path to browse."
        }));
    };
    let selected = panel.selected.as_ref();
    let enabled = !panel.loading;
    if let Some(warning) = unreadable(state) {
        content = content.child(warning);
    }
    content = content.child(separator());
    let adding = matches!(purpose, Purpose::FirstScan | Purpose::Import);
    content = file_rows(content, list, selected, &panel.picked, adding);
    if list.after.is_some() {
        content = content.child(action(
            "more-files",
            "More files",
            false,
            enabled,
            Action::More,
        ));
    }
    content
}

/// The folder's entries. While `adding` scans, files that are not scans read quieter.
fn file_rows(
    mut content: El,
    list: &crate::protocol::Listing,
    selected: Option<&(studio_core::worker_path::WorkerPath, u64)>,
    picked: &[studio_core::worker_path::WorkerPath],
    adding: bool,
) -> El {
    // Hidden files and folders stay out of the way; a typed path still opens one.
    let shown = list
        .entries
        .iter()
        .filter(|item| !(list.directory && item.name.starts_with('.')));
    for (i, item) in shown.enumerate() {
        let path = if list.directory {
            list.path.join(&item.name)
        } else {
            list.path.clone()
        };
        let open = item.kind == "directory" || item.kind == "symlink";
        let chosen = picked.contains(&path) || selected.is_some_and(|(p, _)| p == &path);
        let act = if open {
            Action::List(Some(path))
        } else {
            Action::Select(path, item.size)
        };
        // A scan's own file (a Nikon .xtekct, a Zeiss .txrm) is named by its format and
        // marked like an HDF5 scan; other files stay plain.
        let format = crate::app::describing::file_format(&item.name, false);
        let scan = item.hdf5 || (!open && !format.is_empty());
        let kind = match item.kind.as_str() {
            _ if item.hdf5 => "HDF5",
            _ if scan => format,
            "directory" => "Folder",
            "symlink" => "Link",
            "file" => "File",
            other => other,
        };
        let detail = if open {
            kind.to_string()
        } else {
            format!("{kind} · {}", file_size(item.size))
        };
        content = content.child(
            row()
                .key(format!("file-{i}"))
                .role("option")
                .label(&item.name)
                .checked(chosen)
                .focusable(true)
                .w_full()
                .h(32.)
                .px(8.)
                .gap(10.)
                .items_center()
                .radius(4.)
                .fill(if chosen {
                    sage()
                } else {
                    rune::Color::TRANSPARENT
                })
                .hover(forest().alpha(0.06))
                .focus_ring(1.5, 0., forest())
                .on_press_tx(move |s: &mut AppState, tx| {
                    s.dispatch(UiAction::Files(act.clone()), tx)
                })
                .child(if open || scan {
                    icon(
                        if open { Icon::Folder } else { Icon::Layers },
                        15.,
                        forest(),
                    )
                } else {
                    // Plain files carry no glyph, so folders and scans stand out.
                    el().size(15., 15.)
                })
                .child(
                    strong(
                        &item.name,
                        12.,
                        if adding && !open && !scan {
                            muted()
                        } else {
                            ink()
                        },
                    )
                    .grow(1.)
                    .min_w(0.)
                    .truncate(),
                )
                .child(number(detail, 12., muted())),
        );
    }
    content
}

/// The browser's actions below its list, kept in view: what the purpose accepts, copies
/// between the computers, and how the last copy went.
fn browser_footer(state: &AppState, purpose: &Purpose) -> Option<El> {
    let panel = &state.files;
    let list = panel.listing.as_ref()?;
    let mut footer = col().w_full().gap(10.);
    if let Some(result) = &panel.transfer {
        footer = footer.child(match result {
            Ok((message, local)) => row()
                .w_full()
                .gap(12.)
                .items_center()
                .child(
                    label(message, 12., forest())
                        .role("status")
                        .wrap()
                        .grow(1.)
                        .min_w(0.),
                )
                .children(local.clone().map(|file| {
                    action(
                        "show-copied",
                        "Show in folder",
                        false,
                        true,
                        Action::ShowLocal(file),
                    )
                })),
            Err(error) => problem("transfer-error", error),
        });
    }
    Some(footer.child(file_actions(state, purpose, list)))
}

/// A file size in the units people read: `386 KB`, `1.2 GB`.
/// The parts of the selected file that cannot be opened, named before it is added.
fn unreadable(state: &AppState) -> Option<El> {
    let (path, members) = state.files.unreadable.as_ref()?;
    if members.is_empty() || state.files.selected.as_ref().map(|(p, _)| p) != Some(path) {
        return None;
    }
    let mut list = col().gap(4.).w_full().child(
        label(
            "Parts of this file cannot be opened yet. A detector file still being written is one cause: add the scan once it has finished.",
            12.,
            warning(),
        )
        .wrap()
        .w_full(),
    );
    for (member, why) in members {
        list = list.child(
            row()
                .gap(8.)
                .w_full()
                .child(
                    number(member, 11., ink())
                        .truncate()
                        .help(member.clone())
                        .max_w(260.),
                )
                .child(label(why, 11., muted()).wrap().grow(1.).min_w(0.)),
        );
    }
    Some(
        list.key("file-unreadable")
            .role("alert")
            .padding(10.)
            .radius(6.)
            .border(1., warning().alpha(0.5)),
    )
}

pub(crate) fn file_size(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["KB", "MB", "GB", "TB"];
    if bytes < 1000 {
        return format!("{bytes} byte{}", if bytes == 1 { "" } else { "s" });
    }
    let mut value = bytes as f64;
    let mut unit = "";
    for name in UNITS {
        value /= 1000.;
        unit = name;
        if value < 1000. {
            break;
        }
    }
    if value < 10. {
        format!("{value:.1} {unit}")
    } else {
        format!("{value:.0} {unit}")
    }
}

fn folder_links(state: &AppState, content: El) -> El {
    let panel = &state.files;
    let mut links = row().gap(6.).items_center().child(action(
        "worker-home",
        "Home",
        false,
        true,
        Action::List(None),
    ));
    if let Some(results) = state
        .project
        .as_ref()
        .and_then(|p| p.document.results.as_ref())
        && state.remote_project().is_some()
    {
        links = links.child(action(
            "worker-results",
            "Results folder",
            false,
            true,
            Action::List(Some(results.clone())),
        ));
    }
    if let Some(parent) = panel.listing.as_ref().and_then(|l| l.path.parent()) {
        links = links.child(action(
            "worker-up",
            "Parent folder",
            false,
            true,
            Action::List(Some(parent)),
        ));
    }
    if let Some(recent) = state
        .preferences
        .recent_folders
        .get(state.remote_project().unwrap_or("local"))
        .filter(|recent| !recent.is_empty())
    {
        // Recent folders get a row of their own, named, rather than a label among buttons.
        let mut recents = row()
            .gap(6.)
            .items_center()
            .child(label("Recent folders", 12., muted()).mr(4.));
        for (i, path) in recent.iter().take(3).enumerate() {
            recents = recents.child(
                action(
                    &format!("recent-folder-{i}"),
                    path.name(),
                    false,
                    true,
                    Action::List(Some(path.clone())),
                )
                .help(path.to_string()),
            );
        }
        return content.child(links).child(recents);
    }
    content.child(links)
}
fn file_actions(state: &AppState, purpose: &Purpose, list: &crate::protocol::Listing) -> El {
    let panel = &state.files;
    let selected = panel.selected.as_ref();
    let enabled = !panel.loading;
    // Adding takes the files picked, or with none picked the folder shown.
    let import = match panel.picked.as_slice() {
        [] => "Add this folder".to_owned(),
        [one] => format!("Add {}", one.name()),
        many => format!("Add {} scans", many.len()),
    };
    let accept = match purpose {
        Purpose::Results | Purpose::Export { .. } => Some("Use this folder"),
        Purpose::Series => Some("Add series"),
        Purpose::FirstScan => Some("Use this scan"),
        Purpose::Relink(..) => Some("Reconnect"),
        Purpose::Import => Some(import.as_str()),
        Purpose::Folder => Some("Import"),
        // Browsing ends with Close; there is nothing to accept.
        Purpose::Browse => None,
    };
    let mut actions = row().gap(8.);
    if let Some(accept) = accept {
        // Importing the folder on screen is a choice to make, not the default: it leads only
        // once something in it is chosen.
        let lead = *purpose != Purpose::Import || !panel.picked.is_empty();
        actions = actions.child(action(
            "choose-worker-path",
            accept,
            lead,
            enabled && (*purpose != Purpose::Results || (list.writable && selected.is_none())),
            Action::Accept,
        ));
    }
    if state.remote_project().is_some() && !state.data_offline() {
        actions = actions
            .child(action(
                "download",
                "Copy to this computer…",
                false,
                selected.is_some(),
                Action::Download,
            ))
            .child(action(
                "upload",
                "Copy from this computer…",
                false,
                list.directory && list.writable,
                Action::Upload,
            ));
    }
    actions
}
