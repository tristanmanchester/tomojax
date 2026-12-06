//! The bar above everything: the project and where it runs, the workspaces and the global
//! actions. The project menu and the location panel open below their triggers.
use rune::{Align, Color, El, Side, col, el, row};

use super::{
    controls::*,
    model::{UiAction, Workspace},
    tokens::*,
};
use crate::AppState;
use crate::app::files::{Action, Purpose};
use crate::app::session::{ResultsFolder, SessionWait};
use studio_core::connection::State;

pub const PROJECT_MENU: &str = "project-menu";
pub const LOCATION_MENU: &str = "location-menu";

/// The bar with its brand. `leading` is what the macOS window buttons take at its start.
fn frame(leading: f32) -> El {
    let bar = row()
        .key("topbar")
        .h(56.)
        .w_full()
        .pr(16.)
        .pl(if leading > 0. { leading + 12. } else { 16. })
        .gap(10.)
        .items_center()
        .fill(paper())
        .child(brand());
    // Where the content runs under the macOS title bar, the whole bar moves the window.
    if leading > 0. { bar.window_drag() } else { bar }
}

/// The sliced-volume mark and the wordmark in the logo's face: Medium "Tomo", SemiBold "JAX".
fn brand() -> El {
    row()
        .gap(8.)
        .items_center()
        .label("TomoJAX")
        .child(brand_mark(24.))
        .child(
            row()
                .child(
                    rune::text("Tomo")
                        .font(mono_style(17., 500.).tracking(-0.6))
                        .color(color([0x20, 0x3C, 0x31])),
                )
                .child(
                    rune::text("JAX")
                        .font(mono_style(17., 600.).tracking(-0.6))
                        .color(color([0x20, 0x3C, 0x31])),
                ),
        )
}

pub fn view(state: &AppState, narrow: bool, leading: f32) -> El {
    let mut bar = frame(leading);
    if state.model.project.is_some() {
        bar = bar.child(icon_button(
            "toggle-tree",
            "Show or hide the scan list",
            Icon::Tree,
            true,
            |s, _| s.ui.tree_open = !s.ui.tree_open,
        ));
    }
    bar = bar.child(project_button(state, narrow));
    if state.model.project.is_some() {
        bar = bar.child(location_chip(state, narrow));
    }
    bar = bar.child(workspaces(state, narrow)).child(spacer());
    bar = bar
        .child(
            button(
                "command-palette",
                if narrow { "Search" } else { "Search commands" },
                false,
                true,
                |s, tx| s.dispatch(UiAction::ShowPalette, tx),
            )
            .h(32.)
            .help("Search commands"),
        )
        .child(icon_button(
            "shortcut-settings",
            "Keyboard shortcuts",
            Icon::Keyboard,
            true,
            |s, tx| s.dispatch(UiAction::ShowShortcuts, tx),
        ));
    if state.model.project.is_some() {
        bar = bar.child(
            quiet_button(
                "ask-about-this",
                if narrow { "Ask" } else { "Ask about this" },
                state.agent_panel.open,
                |s, tx| s.panel(crate::app::agent_panel::PanelAction::AskAboutThis, tx),
            )
            .help("Ask your own Claude Code or Codex about what this page shows"),
        );
    }
    if state.model.project.is_some() && state.ui.workspace != Workspace::Jobs {
        let title = activity_title(state);
        bar = bar
            .child(
                quiet_button(
                    "toggle-jobs",
                    &title,
                    state.ui.activity.is_open(),
                    |s, _| {
                        if s.ui.activity.is_open() {
                            s.ui.activity.close();
                        } else {
                            s.show_activity();
                        }
                    },
                )
                .label("Activity"),
            )
            .child(icon_button(
                "toggle-inspector",
                "Inspector",
                Icon::Inspector,
                true,
                |s, _| s.ui.inspector_open = !s.ui.inspector_open,
            ));
    }
    bar
}

fn workspaces(state: &AppState, narrow: bool) -> El {
    let mut navigation = row()
        .gap(if narrow { 1. } else { 4. })
        .h_full()
        .items_center()
        .pl(6.);
    let tabs = [Workspace::Scans, Workspace::Recipes, Workspace::Overview];
    for workspace in tabs {
        let title = workspace.title();
        // A scan's operations, its results and comparisons of them are under Scans.
        let selected = state.ui.workspace == workspace
            || (workspace == Workspace::Scans
                && matches!(
                    state.ui.workspace,
                    Workspace::Reconstruct | Workspace::Explore | Workspace::Compare
                ));
        let available = state.model.project.is_some();
        let mut tab = el()
            .key(format!("workspace-{}", title.to_lowercase()))
            .role("tab")
            .label(title)
            .focus_selected(selected)
            .focusable(available)
            .disabled(!available)
            .h_full()
            .px(if narrow { 8. } else { 11. })
            .center()
            .hover(forest().alpha(0.04))
            .focus_ring(2., -3., forest())
            .opacity(if available { 1. } else { 0.45 })
            .on_press_tx(move |s: &mut AppState, tx| {
                if !available {
                    return;
                }
                s.dispatch(UiAction::SetWorkspace(workspace), tx)
            })
            .child(strong(
                title,
                12.5,
                if selected { forest() } else { muted() },
            ));
        if selected && available {
            tab = tab.child(el().h(3.).radius(1.5).fill(color([0x68, 0x8E, 0x6E])).pin(
                Some(9.),
                None,
                Some(9.),
                Some(0.),
            ));
        }
        navigation = navigation.child(tab);
    }
    navigation
}

/// A borderless trigger in the bar that opens a menu below it.
fn trigger(key: &str, label_text: &str, open: bool, f: impl Fn(&mut AppState) + 'static) -> El {
    row()
        .key(key)
        .role("button")
        .label(label_text)
        .focusable(true)
        .expanded(open)
        .h(32.)
        .px(9.)
        .gap(7.)
        .items_center()
        .radius(6.)
        .fill(if open { panel() } else { Color::TRANSPARENT })
        .hover(forest().alpha(0.05))
        .press(ink().alpha(0.08))
        .focus_ring(2., 2., forest())
        .on_press(f)
}

fn toggle_menu(s: &mut AppState, menu: &str) {
    s.ui.choice_menu = (s.ui.choice_menu.as_deref() != Some(menu)).then(|| menu.to_owned());
}

fn project_button(state: &AppState, narrow: bool) -> El {
    let open = state.ui.choice_menu.as_deref() == Some(PROJECT_MENU);
    let name = state
        .model
        .project
        .as_ref()
        .map_or("Open a project", |p| p.name.as_str());
    trigger("project-button", "Project", open, |s| {
        toggle_menu(s, PROJECT_MENU)
    })
    .help(
        state
            .model
            .project
            .as_ref()
            .map_or("Create or open a project", |p| p.path.as_str()),
    )
    .child(icon(Icon::Folder, 16., forest()))
    .child(
        strong(name, 13., ink())
            .min_w(0.)
            .max_w(if narrow { 150. } else { 240. })
            .truncate(),
    )
    .child(icon(Icon::Down, 14., muted()))
}

/// The machine the project's data and jobs are on, coloured by how the connection stands.
fn location_chip(state: &AppState, narrow: bool) -> El {
    let open = state.ui.choice_menu.as_deref() == Some(LOCATION_MENU);
    let (tone, attention) = location_tone(state);
    let name = state.remote_project().unwrap_or("This computer");
    let detail = location_detail(state);
    let mut chip = row()
        .key("location-chip")
        .role("button")
        .label(format!("Where this project runs: {name}"))
        .focusable(true)
        .expanded(open)
        .h(28.)
        // As wide whatever it says, so the workspaces beside it stay put as the device
        // and the connection's state come and go.
        .w(if narrow { 150. } else { 320. })
        .pl(10.)
        .pr(8.)
        .gap(7.)
        .items_center()
        .radius(14.)
        .fill(if open { panel() } else { paper() })
        .border(1., if attention { tone } else { line() })
        .hover(forest().alpha(0.05))
        .press(ink().alpha(0.08))
        .focus_ring(2., 2., forest())
        .on_press(|s: &mut AppState| toggle_menu(s, LOCATION_MENU))
        .help(state.connection_status())
        .child(status_dot(tone))
        .child(strong(name, 12., ink()).min_w(0.).max_w(140.).truncate());
    if !narrow && let Some(detail) = detail {
        chip = chip.child(
            label(detail.clone(), 11.5, if attention { tone } else { muted() })
                .min_w(0.)
                .shrink()
                .truncate()
                .help(detail),
        );
    }
    chip.child(spacer()).child(icon(Icon::Down, 13., muted()))
}

/// "Activity", with how many jobs run and how many wait in the queue.
fn activity_title(state: &AppState) -> String {
    let queued = state
        .model
        .jobs
        .iter()
        .filter(|j| !j.unconfirmed && j.status == crate::ui::model::JobStatus::Queued)
        .count();
    let running = state.model.active_jobs() - queued;
    let checking = state.model.jobs.iter().any(|j| j.unconfirmed);
    match (running, queued) {
        (0, 0) if checking => "Activity · checking".into(),
        (0, 0) => "Activity".into(),
        (running, 0) => format!("Activity · {running} running"),
        (0, queued) => format!("Activity · {queued} queued"),
        (running, queued) => format!("Activity · {running} running, {queued} queued"),
    }
}

/// The chip's colour, and whether the connection needs the user. The Connections row uses the
/// same colour, so the two never disagree.
pub(crate) fn location_tone(state: &AppState) -> (Color, bool) {
    match state.connection_state() {
        None => (forest(), false),
        Some(State::Connected(_)) if state.results_folder_needed().is_some() => (warning(), true),
        Some(State::Connected(_)) if state.session_failed.is_some() => (warning(), true),
        Some(State::Connected(_)) if state.session_waiting().is_some() => (muted(), false),
        Some(State::Connected(_)) => (forest(), false),
        Some(State::LoginNeeded | State::Blocked | State::WrongTomojax) => (warning(), true),
        Some(_) => (muted(), false),
    }
}

/// A few words after the machine's name: what still needs doing, else what the session runs on.
fn location_detail(state: &AppState) -> Option<String> {
    match state.connection_state() {
        Some(State::Connecting) => return Some("connecting".into()),
        Some(State::LoggingIn) => return Some("logging in".into()),
        Some(State::LoginNeeded) => return Some("login needed".into()),
        Some(State::Blocked) => return Some("can't connect".into()),
        Some(State::WrongTomojax) => {
            return Some(format!("needs TomoJAX {}", studio_core::TOMOJAX_VERSION));
        }
        Some(State::Waiting(_)) => return Some("reconnecting".into()),
        Some(State::Closed) => return Some("not connected".into()),
        _ => {}
    }
    match state.results_folder_needed() {
        Some(ResultsFolder::Choose | ResultsFolder::Unusable) => {
            return Some("choose a results folder".into());
        }
        Some(ResultsFolder::Checking) => return Some("checking results folder".into()),
        None => {}
    }
    match state.session_waiting() {
        Some(SessionWait::Restarting) => return Some("restarting session".into()),
        Some(SessionWait::Queued(_)) => return Some("session queued".into()),
        Some(SessionWait::Starting) => return Some("starting session".into()),
        // The next run that needs a session starts one, so none yet is not a fault.
        Some(SessionWait::Idle) => return Some("ready".into()),
        Some(SessionWait::Stopped) => return Some("session stopped".into()),
        Some(SessionWait::Failed(_)) => return Some("session did not start".into()),
        None => {}
    }
    state.session_partition().or_else(|| {
        (!state.model.backend.device.is_empty()).then(|| state.model.backend.device.clone())
    })
}

/// A menu below its trigger; a click outside or Escape closes it.
pub(crate) fn popover(
    key: &str,
    anchor: &str,
    width: f32,
    role: &'static str,
    label_text: &str,
) -> El {
    col()
        .key(key)
        .role(role)
        .label(label_text)
        .w(width)
        .padding(6.)
        .gap(1.)
        .radius(10.)
        .fill(paper())
        .border(1., line())
        .shadow(10., 32., ink().alpha(0.16))
        .anchored(anchor, Side::Bottom, Align::Start, 6.)
        .modal(true, |s: &mut AppState| s.ui.choice_menu = None)
}

/// One action in a menu: a title and, below it, what it does.
pub(crate) fn menu_item(
    key: &str,
    title: &str,
    detail: Option<&str>,
    action: impl Fn(&mut AppState, &mut rune::Tx) + 'static,
) -> El {
    let mut item = col()
        .key(key)
        .role("menuitem")
        .label(title)
        .focusable(true)
        .w_full()
        .px(10.)
        .py(8.)
        .gap(2.)
        .radius(6.)
        .hover(forest().alpha(0.06))
        .press(ink().alpha(0.08))
        .focus_ring(1.5, 0., forest())
        .on_press_tx(move |s: &mut AppState, tx| {
            s.ui.choice_menu = None;
            action(s, tx)
        })
        .child(strong(title, 12.5, ink()));
    if let Some(detail) = detail {
        item = item.child(label(detail, 11.5, muted()).wrap().w_full());
    }
    item
}

fn menu_heading(text: &str) -> El {
    strong(text, 11.5, muted()).px(10.).pt(8.).pb(3.)
}

pub fn project_menu(state: &AppState) -> El {
    let mut menu = popover(PROJECT_MENU, "project-button", 330., "menu", "Project")
        .child(menu_item(
            "menu-new-project",
            "New project…",
            Some("Choose where its data lives and its jobs run"),
            |s, tx| s.dispatch(UiAction::NewProject, tx),
        ))
        .child(menu_item(
            "menu-open-project",
            "Open project…",
            None,
            |s, tx| s.dispatch(UiAction::OpenProject, tx),
        ));
    let current = state.model.project.as_ref().map(|p| p.path.as_str());
    let recent: Vec<_> = state
        .model
        .recent_projects
        .iter()
        .filter(|p| Some(p.path.as_str()) != current)
        .take(6)
        .collect();
    if !recent.is_empty() {
        menu = menu.child(separator().my(4.)).child(menu_heading("Recent"));
        for (i, project) in recent.into_iter().enumerate() {
            let path = project.path.clone();
            let item = menu_item(
                &format!("menu-recent-{i}"),
                &project.name,
                None,
                move |s, tx| s.dispatch(UiAction::OpenRecent(path.clone()), tx),
            )
            .child(
                label(&project.path, 11., muted())
                    .w_full()
                    .min_w(0.)
                    .truncate_middle(),
            )
            .opacity(if project.available { 1. } else { 0.55 })
            .help(&project.path);
            menu = menu.child(item);
        }
    }
    if let Some(project) = &state.model.project {
        let path = project.path.clone();
        menu = menu
            .child(separator().my(4.))
            .child(menu_item(
                "menu-project-settings",
                "Project settings…",
                Some("Name, location, results folder"),
                |s, tx| s.dispatch(UiAction::ProjectSettings, tx),
            ))
            .child(
                menu_item(
                    "menu-show-project-folder",
                    "Show project folder",
                    None,
                    move |s, tx| {
                        if let Err(e) = tx.open_path(&path) {
                            s.model.error = Some(format!("Couldn't open the project folder: {e}"));
                        }
                    },
                )
                .child(
                    number(&project.path, 11., muted())
                        .w_full()
                        .min_w(0.)
                        .truncate_middle(),
                )
                .help(&project.path),
            )
            .child(menu_item(
                "menu-close-project",
                "Close project",
                None,
                |s, tx| s.dispatch(UiAction::CloseProject, tx),
            ));
    }
    menu
}

/// Where the project's data and jobs are, the interactive session that runs previews, and
/// what the connection still needs.
pub fn location_menu(state: &AppState) -> El {
    let name = state.remote_project();
    let (tone, _) = location_tone(state);
    let mut menu = popover(
        LOCATION_MENU,
        "location-chip",
        370.,
        "dialog",
        "Where this project runs",
    );
    let (title, body) = match name {
        Some(name) => (
            state.connection_status(),
            format!("This project's scans and results are on {name}. Its jobs run there too."),
        ),
        None => (
            "This computer".into(),
            "This project's scans and results are on this computer, and its jobs run here.".into(),
        ),
    };
    menu = menu.child(
        row()
            .key("location-summary")
            .role("status")
            .px(10.)
            .py(9.)
            .gap(10.)
            .items_start()
            .child(status_dot(tone).mt(5.))
            .child(
                col()
                    .gap(3.)
                    .grow(1.)
                    .min_w(0.)
                    .child(strong(&title, 12.5, ink()).wrap().w_full())
                    .child(label(body, 11.5, muted()).wrap().w_full()),
            ),
    );
    if let Some(problem) = state.connection_problem() {
        menu = menu.child(label(problem, 11.5, error()).wrap().w_full().px(10.).pb(6.));
    }
    if let Some(next) = needed_action(state) {
        menu = menu.child(next.mx(10.).mb(6.));
    }
    menu = menu.child(session_section(state));
    if name.is_some() {
        if !state.data_offline() {
            menu = menu.child(menu_item(
                "menu-browse-files",
                "Browse files…",
                Some("Copy files between this computer and the data"),
                |s, tx| s.dispatch(UiAction::Files(Action::Browse(Purpose::Browse)), tx),
            ));
        }
        if !matches!(state.connection_state(), Some(State::LoginNeeded)) {
            menu = menu.child(menu_item("menu-log-in", "Log in again", None, |s, tx| {
                s.dispatch(UiAction::Files(Action::Login), tx)
            }));
        }
    }
    menu.child(menu_item(
        "menu-connections",
        "Connections…",
        Some("SSH profiles for the machines Studio can use"),
        |s, tx| s.dispatch(UiAction::Files(Action::Connections(false)), tx),
    ))
}

/// The one thing the connection needs before the project can use its data, as a button.
fn needed_action(state: &AppState) -> Option<El> {
    let (key, title, action) = match state.connection_state()? {
        State::LoginNeeded => ("location-login", "Log in…", Action::Login),
        State::WrongTomojax => ("location-tomojax", "Set up TomoJAX…", Action::SetUpTomojax),
        State::Blocked | State::Waiting(_) | State::Closed => {
            ("location-retry", "Retry now", Action::Retry)
        }
        State::Connected(_)
            if matches!(
                state.results_folder_needed(),
                Some(ResultsFolder::Choose | ResultsFolder::Unusable)
            ) =>
        {
            (
                "location-results",
                "Choose results folder…",
                Action::Browse(Purpose::Results),
            )
        }
        _ => return None,
    };
    Some(
        button(key, title, true, true, move |s, tx| {
            s.ui.choice_menu = None;
            s.dispatch(UiAction::Files(action.clone()), tx)
        })
        .w_full(),
    )
}

/// What the session is doing, in words, and for one that did not start, what to do.
fn session_state(state: &AppState, wait: &Option<SessionWait>) -> El {
    let text = match wait {
        Some(SessionWait::Idle) => "No session runs now. Studio starts one when you run in the session or open One operation, and it ends when you press Stop or its time limit is reached.".to_owned(),
        Some(SessionWait::Stopped) if state.model.backend.status.ends_with("startup canceled") => {
            "Session startup was canceled. Studio starts one again when a setting or preview needs it.".to_owned()
        }
        Some(SessionWait::Stopped) => format!(
            "{}. Studio starts a new session when a setting or preview needs one.",
            state.model.backend.status.replacen(super::super::app::session::STOPPED, "The session ended", 1)
        ),
        Some(SessionWait::Failed(why)) => format!(
            "The session stopped before TomoJAX was ready, so Studio is not starting it again: {why}"
        ),
        Some(SessionWait::Queued(job)) => format!("Waiting in the Slurm queue as job {job}. Files and queued jobs are available meanwhile."),
        Some(_) => "Starting. Files and queued jobs are available meanwhile.".to_owned(),
        None => "Running.".to_owned(),
    };
    let mut words = col()
        .gap(6.)
        .w_full()
        .child(label(text, 11.5, muted()).wrap().w_full());
    if matches!(wait, Some(SessionWait::Failed(_))) {
        words = words
            .child(
                label(
                    "Check the connection's Python environment, then start the session.",
                    11.5,
                    muted(),
                )
                .wrap()
                .w_full(),
            )
            .child(button(
                "session-set-up-tomojax",
                "Set up TomoJAX…",
                false,
                true,
                |s, tx| {
                    s.ui.choice_menu = None;
                    s.dispatch(UiAction::Files(Action::SetUpTomojax), tx)
                },
            ));
    }
    words
}

/// The interactive session: previews and file reads run there while you work.
fn session_section(state: &AppState) -> El {
    let remote = state.remote_project().is_some();
    let resources = state.session_summary().or_else(|| {
        (!state.model.backend.device.is_empty()).then(|| state.model.backend.device.clone())
    });
    let mut section = col()
        .key("location-session")
        .mx(4.)
        .my(4.)
        .px(10.)
        .py(10.)
        .gap(6.)
        .radius(7.)
        .fill(background())
        .border(1., line())
        .child(
            row()
                .gap(8.)
                .items_center()
                .child(strong("Interactive session", 12., ink()))
                .child(spacer())
                .child(match &resources {
                    Some(r) => number(r, 11.5, muted()).min_w(0.).max_w(200.).truncate(),
                    None => el(),
                }),
        )
        .child(
            label(
                if remote {
                    "Previews and file reads run here while you work. Queued jobs get their own resources."
                } else {
                    "Previews and file reads run on this computer while you work."
                },
                11.5,
                muted(),
            )
            .wrap()
            .w_full(),
        );
    let wait = state.session_waiting();
    section = section.child(session_state(state, &wait));
    if state.can_control_startup() {
        let running = !matches!(
            wait,
            Some(SessionWait::Idle | SessionWait::Stopped | SessionWait::Failed(_))
        );
        section = section.child(
            button(
                "session-start-stop",
                if running {
                    "Stop session"
                } else {
                    "Start session"
                },
                false,
                true,
                move |s, tx| {
                    s.ui.choice_menu = None;
                    s.dispatch(UiAction::SessionStartup(!running), tx)
                },
            )
            .h(32.)
            .w_full(),
        );
    }
    if state.launcher() == Some("slurm") && state.resources.site.is_some() {
        section = section.child(
            button(
                "session-resources",
                "Session resources…",
                false,
                true,
                |s, _| {
                    s.ui.choice_menu = None;
                    s.edit_session_resources()
                },
            )
            .h(32.)
            .w_full(),
        );
    }
    section
}
