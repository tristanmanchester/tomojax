//! TomoJAX Studio: native project, processing and scientific viewing workspace.
#![deny(
    clippy::dbg_macro,
    clippy::expect_used,
    clippy::todo,
    clippy::unused_self,
    clippy::unwrap_used
)]
mod app;
mod forms;
mod latency;
mod preferences;
mod ui;
mod wording;

pub use app::AppState;
use rune::{AppSpec, Key, KeyEvent, Tx};
use studio_core::{engine, operations, previews, progress, project, protocol};
use tomojax_studio::{imaging, live, volume};
use ui::model::{PlaneKind, UiAction, Workspace};

fn setup(state: &mut AppState, wake: rune::Waker) {
    state.setup(wake);
}
fn poll(state: &mut AppState, _: f64, tx: &mut Tx) -> bool {
    let banners = state.banners();
    let changed = state.poll()
        | state.step_closing(tx)
        | state.poll_connection_form(tx)
        | state.poll_ssh_prompt(tx);
    state.move_for_banners(banners, tx);
    if state.project.as_ref().is_some_and(|p| p.dirty()) || state.has_pending_work() {
        tx.wake_after(std::time::Duration::from_millis(16));
    } else if state.project.is_some() {
        tx.wake_after(std::time::Duration::from_millis(450));
    }
    changed
}
fn key(state: &mut AppState, event: &KeyEvent, tx: &mut Tx) -> bool {
    if state.ui.recording_shortcut {
        if event.key == Key::Escape {
            state.ui.recording_shortcut = false;
        } else if let Some(chord) = preferences::chord_text(event) {
            state.ui.shortcut_binding = rune::TextEdit::new(&chord);
            state.ui.recording_shortcut = false;
        }
        return true;
    }
    if event.key == Key::Escape {
        return escape(state, tx);
    }
    if state.ui.palette_open {
        let query = state.ui.command_query.text.to_lowercase();
        let commands: Vec<_> = state
            .model
            .commands
            .iter()
            .filter(|c| {
                c.enabled
                    && format!("{} {}", c.category, c.title)
                        .to_lowercase()
                        .contains(&query)
            })
            .collect();
        match event.key {
            Key::Down => {
                state.ui.command_index =
                    (state.ui.command_index + 1).min(commands.len().saturating_sub(1));
                if let Some(command) = commands.get(state.ui.command_index) {
                    tx.scroll_into_view(format!("command-{}", command.id));
                }
                return true;
            }
            Key::Up => {
                state.ui.command_index = state.ui.command_index.saturating_sub(1);
                if let Some(command) = commands.get(state.ui.command_index) {
                    tx.scroll_into_view(format!("command-{}", command.id));
                }
                return true;
            }
            Key::Enter => {
                if let Some(command) = commands.get(state.ui.command_index) {
                    let id = command.id.clone();
                    state.dispatch(UiAction::RunCommand(id), tx);
                }
                return true;
            }
            _ => {}
        }
    }
    // A key without Cmd, Ctrl or Alt belongs to the control that has focus: it drives the view
    // only while nothing has focus or the image or its slider has it. A field keeps every key,
    // Page Up and Down included, so typing or scrolling a form never moves the view.
    let plain = !(event.mods.cmd || event.mods.ctrl || event.mods.alt || event.mods.logo);
    let workspace_navigation =
        tx.focus_within("asset-list") || tx.focused().is_some_and(|key| key.starts_with("step-"));
    if plain
        && !workspace_navigation
        && tx
            .focused()
            .is_some_and(|key| !key.starts_with("scientific-canvas-") && key != "image-index")
    {
        return false;
    }
    for (id, _, _, default) in preferences::COMMANDS {
        if rune::Chord::parse(state.preferences.binding(id, default))
            .is_ok_and(|c| c.matches_tx(event, tx))
        {
            if (*id == "run-recipe" || id.starts_with("step-") || id.ends_with("-row"))
                && (state.ui.palette_open
                    || state.ui.shortcuts_open
                    || state.ui.choice_menu.is_some()
                    || !matches!(state.files.panel, app::files::Panel::Closed)
                    || state.resources.editor.target.is_some())
            {
                return false;
            }
            if *id == "run-recipe" && tx.key_repeat() {
                return true;
            }
            state.dispatch(UiAction::RunCommand((*id).into()), tx);
            latency::input("key", tx.input_time(), || {
                latency::image(state, state.shown_view())
            });
            return true;
        }
    }
    false
}
/// Escape closes the topmost layer: the resource choices, a file panel, dialogs, open
/// menus, then Activity.
fn escape(state: &mut AppState, tx: &mut Tx) -> bool {
    // The resource choices cover the whole workspace, a file panel included.
    if state.resources.editor.target.is_some() {
        state.resources.editor.target = None;
        return true;
    }
    if !matches!(state.files.panel, app::files::Panel::Closed) {
        state.close_file_panel(tx);
        return true;
    }
    if state.ui.palette_open || state.ui.shortcuts_open {
        state.ui.palette_open = false;
        state.ui.shortcuts_open = false;
        return true;
    }
    if state.ui.operation_menu || state.ui.choice_menu.is_some() {
        state.ui.operation_menu = false;
        state.ui.choice_menu = None;
        return true;
    }
    if state.ui.rename_asset.take().is_some() {
        return true;
    }
    if state.ui.activity.is_open() {
        state.ui.activity.close();
        return true;
    }
    false
}

fn app_spec() -> AppSpec<AppState> {
    AppSpec {
        min_size: Some((1180., 780.)),
        setup: Some(setup),
        poll: Some(poll),
        on_key: Some(key),
        scenes: &[
            ("prepare", |s| s.set_workspace(Workspace::Prepare)),
            ("reconstruct", |s| s.set_workspace(Workspace::Reconstruct)),
            ("explore", |s| s.ui.workspace = Workspace::Explore),
            ("compare", |s| s.ui.workspace = Workspace::Compare),
            ("jobs", |s| s.ui.workspace = Workspace::Jobs),
            ("palette", |s| s.ui.palette_open = true),
            ("project-menu", |s| {
                s.ui.choice_menu = Some(ui::topbar::PROJECT_MENU.into())
            }),
            ("location-menu", |s| {
                s.ui.choice_menu = Some(ui::topbar::LOCATION_MENU.into())
            }),
            ("load-step", |s| {
                s.set_workspace(Workspace::Prepare);
                s.show_step(studio_core::recipe::Step::Load);
                s.ui.geometry.kind = "lamino".into();
            }),
            ("align-step", |s| {
                s.set_workspace(Workspace::Prepare);
                s.show_step(studio_core::recipe::Step::Align);
                s.set_align_fit(&["center".into(), "translations".into()]);
            }),
            ("shortcuts", |s| s.ui.shortcuts_open = true),
            ("closing", |s| {
                s.model.closing = Some(ui::model::ClosingView {
                    jobs: vec!["Reconstruct · SIRT".into()],
                    saving: true,
                    seconds: 12,
                })
            }),
            ("axial", |s| {
                s.ui.workspace = Workspace::Explore;
                s.ui.main_view = PlaneKind::Axial;
            }),
            ("projection", |s| {
                s.ui.workspace = Workspace::Explore;
                s.ui.main_view = PlaneKind::Projection;
            }),
        ],
        fonts: ui::tokens::FONTS,
        families: ui::tokens::FAMILIES,
        ..AppSpec::new("TomoJAX Studio", (1540., 980.), AppState::init, ui::view)
    }
}

fn main() {
    rune::tooling::set_app_id("org.tomojax.studio");
    let app = rune::App::new(app_spec())
        .compositor(volume::ScientificCompositor::new(AppState::render_panes))
        .on_close_request(|s, tx| {
            if s.request_close(false, tx) {
                rune::CloseResponse::Defer
            } else {
                rune::CloseResponse::Close
            }
        })
        .on_quit_request(|s, tx| {
            if s.request_close(true, tx) {
                rune::QuitResponse::Defer
            } else {
                rune::QuitResponse::Quit
            }
        })
        .on_close(|s, _| s.shutdown())
        .on_quit(|s, _| s.shutdown());
    latency::install(app).run();
}

#[test]
fn native_window_uses_the_product_name() {
    assert_eq!(app_spec().title, "TomoJAX Studio");
}

#[test]
fn escape_closes_the_resource_choices_before_the_panel_under_them() {
    let mut state = AppState::init();
    state.files.panel = app::files::Panel::Connections;
    state.resources.editor.target = Some(app::resources::Target::Session);
    let escape = KeyEvent {
        key: Key::Escape,
        mods: Default::default(),
    };
    assert!(key(&mut state, &escape, &mut Tx::default()));
    assert!(state.resources.editor.target.is_none());
    assert!(matches!(state.files.panel, app::files::Panel::Connections));
}
