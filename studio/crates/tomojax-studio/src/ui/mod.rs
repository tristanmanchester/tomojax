//! Terrarium: a persistent project around a live scientific image workspace.
mod activity;
mod agent_panel;
#[cfg(test)]
mod agent_panel_tests;
mod asking;
mod carbon;
mod chip;
mod closing;
pub(crate) mod compare;
#[cfg(test)]
mod control_keys_tests;
mod controls;
pub mod corrections;
mod export;
#[cfg(test)]
mod failure_tests;
pub(crate) mod files;
mod format;
#[cfg(test)]
mod format_tests;
mod forms;
#[cfg(test)]
mod input_tests;
mod inspector;
#[cfg(test)]
mod memory_and_record_tests;
#[cfg(test)]
mod milestone_tests;
pub mod model;
mod overlays;
mod overview;
#[cfg(test)]
mod overview_tests;
mod plane_inspector;
mod progress;
pub(crate) mod recipes;
mod resources;
pub(crate) mod result;
#[cfg(test)]
mod runs_and_saving_tests;
pub(crate) mod scans;
mod series;
mod shortcuts;
mod stack;
mod status;
#[cfg(test)]
mod tests;
pub mod tokens;
pub mod topbar;
mod viewer;
mod welcome;

use crate::AppState;
use controls::*;
pub(crate) use format::{
    column, compact_number, coordinate, count, device_name, left_words, length, time_left,
    unit_name, when,
};
use model::*;
use rune::{Cx, El, ScrollSpec, col, el, row};
use tokens::*;
pub(crate) use viewer::{fit::keep_in_view, shows_volume, wheel::ZOOM_STEP};

pub fn view(state: &AppState, cx: &mut Cx<AppState>) -> El {
    cx.web_focus();
    let narrow = cx
        .layout_with("studio-root", |r| r[2] < 1320.)
        .unwrap_or(false);
    let mut body = row().grow(1.).min_h(0.).min_w(0.).w_full();
    let recipes = state.model.project.is_some()
        && state.ui.workspace == Workspace::Recipes
        && matches!(state.files.panel, crate::app::files::Panel::Closed)
        && state.resources.editor.target.is_none();
    if recipes {
        body = body.child(recipes::page(state));
    } else if state.model.project.is_some() && state.ui.tree_open {
        body = body
            .child(project_tree(state))
            .child(el().w(1.).h_full().fill(line()));
    }
    if !recipes {
        body = body.child(main_area(state).grow(1.).min_w(0.).min_h(0.));
    }
    // The New project dialog floats over the workspace, which keeps its inspector.
    let creating = state.files.dialog.is_open()
        && matches!(state.files.panel, crate::app::files::Panel::Connections);
    if state.model.project.is_some()
        && (creating || matches!(state.files.panel, crate::app::files::Panel::Closed))
        && state.resources.editor.target.is_none()
        && state.ui.inspector_open
        // Where the window is narrow, the agent panel takes the inspector's place.
        && !(narrow && state.agent_panel.open)
        && !matches!(
            state.ui.workspace,
            Workspace::Jobs | Workspace::Recipes | Workspace::Overview
        )
    {
        body = body.child(el().w(1.).h_full().fill(line())).child(
            if let Some(series) = state.active_series() {
                series::inspector(state, series)
            } else if state.ui.workspace == Workspace::Scans && !state.stack_question() {
                scans::read_panel(state)
            } else {
                inspector::view(state)
            },
        );
    }
    if state.model.project.is_some() && state.agent_panel.open {
        body = body
            .child(el().w(1.).h_full().fill(line()))
            .child(agent_panel::view(state));
    }
    let mut result = col()
        .key("studio-root")
        .w_full()
        .h_full()
        .fill(background())
        .on_drop_files(|s: &mut AppState, files, _| s.import_paths(files.to_vec()))
        .child(topbar::view(state, narrow, cx.chrome_insets().leading))
        .child(separator());
    if let Some(error) = &state.model.error {
        result = result.child(error_banner(error));
    }
    if let Some(banner) = files::connection_banner(state) {
        result = result.child(banner);
    }
    result = result
        .child(body)
        .child(separator())
        .child(status::statusbar(state));
    if state.files.dialog.is_open()
        && matches!(state.files.panel, crate::app::files::Panel::Connections)
    {
        return result.child(files::new_project(state));
    }
    if state.ui.activity.is_open() && state.ui.workspace != Workspace::Jobs {
        result = result.child(overlays::jobs_drawer(state));
    }
    result = result.children(open_menu(state));
    if state.ui.palette_open {
        result = result.child(overlays::command_palette(state));
    }
    if state.ui.shortcuts_open {
        result = result.child(shortcuts::shortcuts(state));
    }
    if let Some(dialog) = asking::dialog(state) {
        result = result.child(dialog);
    }
    if let Some(panel) = closing::panel(state) {
        result = result.child(panel);
    }
    result
}

/// The menu open over the window, if any.
fn open_menu(state: &AppState) -> Vec<El> {
    let project = state.model.project.is_some();
    match state.ui.choice_menu.as_deref() {
        Some(topbar::PROJECT_MENU) => vec![topbar::project_menu(state)],
        Some(topbar::LOCATION_MENU) if project => vec![topbar::location_menu(state)],
        Some(export::FORMAT_MENU) if project => vec![export::format_menu(state)],
        Some(_) if project => scans::dial_menu(state).into_iter().collect(),
        _ => vec![],
    }
}

/// What fills the middle: a settings panel, the file browser, the welcome page, jobs, a
/// series, or the viewer.
fn main_area(state: &AppState) -> El {
    if state.resources.editor.target.is_some() {
        resources::panel(state, &state.resources.editor)
    } else if !matches!(state.files.panel, crate::app::files::Panel::Closed)
        && !(state.files.dialog.is_open()
            && matches!(state.files.panel, crate::app::files::Panel::Connections))
    {
        files::view(state)
    } else if state.model.project.is_none() {
        welcome::welcome(state)
    } else if state.ui.workspace == Workspace::Jobs {
        overlays::jobs_workspace(state)
    } else if state.ui.workspace == Workspace::Overview {
        overview::page(state)
    } else if let Some(series) = state.active_series() {
        series::view(state, series)
    } else if state.ui.workspace == Workspace::Scans && !state.stack_question() {
        scans::page(state)
    } else {
        // A TIFF stack waiting for its question shows its images beside it, on every page.
        viewer::workspace(state)
    }
}

/// The last error, across the top until dismissed.
fn error_banner(error: &str) -> El {
    row()
        .key("error-banner")
        .role("alert")
        .px(20.)
        .py(10.)
        .gap(12.)
        .items_center()
        .fill(tokens::error_tint())
        .child(icon(Icon::Alert, 16., tokens::error()))
        .child(label(error, 12., tokens::error()).wrap().grow(1.).min_w(0.))
        .child(icon_button(
            "dismiss-error",
            "Dismiss message",
            Icon::Close,
            true,
            |s, tx| s.dispatch(UiAction::DismissError, tx),
        ))
}

fn tree_header(state: &AppState) -> El {
    col()
        .padding(18.)
        .gap(12.)
        .child(search_input(
            "asset-search",
            &state.ui.asset_query,
            "Find data",
            |s| &mut s.ui.asset_query,
        ))
        .child(
            row()
                .gap(7.)
                .child(
                    action_button_icon(
                        "import-files",
                        "Add scans",
                        Icon::Add,
                        false,
                        true,
                        UiAction::ImportFiles,
                    )
                    .grow(1.),
                )
                .child(icon_button(
                    "import-folder",
                    "Add a folder as a series",
                    Icon::Folder,
                    true,
                    |s, tx| {
                        s.dispatch(
                            UiAction::Files(crate::app::files::Action::Browse(
                                crate::app::files::Purpose::Series,
                            )),
                            tx,
                        )
                    },
                )),
        )
}
fn project_tree(state: &AppState) -> El {
    let mut tree = col()
        .key("project-tree")
        .w(256.)
        .h_full()
        .min_h(0.)
        .fill(paper());
    tree = tree.child(tree_header(state));
    let mut listing = col()
        .key("asset-list")
        .role("tree")
        .label("Project scans and results")
        .px(10.)
        .gap(3.)
        .w_full();
    let grouped = series::grouped(state);
    listing = series::folders(state, listing);
    // An empty project says so in the main area.
    if !(state.model.assets.is_empty() && grouped.is_empty()) {
        let rows = asset_rows(state);
        if rows.is_empty() {
            listing = listing.child(help("No matching scans or results.").padding(8.));
        }
        for (asset, depth, children) in rows {
            listing = listing.child(asset_row(state, asset, depth, children));
        }
    }
    tree = tree.child(
        col()
            .key("project-scroll")
            .grow(1.)
            .min_h(0.)
            .w_full()
            .scroll(ScrollSpec {
                stick_bottom: false,
            })
            .child(listing),
    );
    tree.child(ticks_footer(state))
}

/// What the ticks do: compare the ticked results, or the same result across ticked scans.
fn ticks_footer(state: &AppState) -> El {
    use crate::app::compare::Ticked;
    let footer = col().key("ticks").padding(14.).gap(8.).w_full();
    let (title, detail) = match state.ticked() {
        Ticked::Nothing if state.model.assets.len() > 1 => {
            return footer.child(help("Tick scans or results to compare them."));
        }
        Ticked::Nothing => return el(),
        Ticked::Results(ids) => (format!("Comparing {} results", ids.len()), None),
        Ticked::Scans(ids) => {
            let shown = match &state.ui.compare_name {
                _ if state.ui.workspace == Workspace::Overview => {
                    Some("Overview shows these scans only.".to_owned())
                }
                Some(name) if state.ui.workspace == Workspace::Compare => {
                    Some(format!("Showing each scan's {name}."))
                }
                _ => Some("None of them has a result to compare yet.".to_owned()),
            };
            (format!("{} scans ticked", ids.len()), shown)
        }
    };
    let mut footer = footer.fill(sage()).child(
        row()
            .gap(8.)
            .items_center()
            .child(strong(title, 12., forest()).grow(1.).min_w(0.))
            .child(
                quiet_button("clear-ticks", "Clear ticks", false, |s, tx| {
                    s.dispatch(UiAction::ClearTicks, tx)
                })
                .h(28.),
            ),
    );
    if let Some(detail) = detail {
        footer = footer.child(label(detail, 11.5, ink()).wrap());
    }
    footer
}

/// A row's tick: ticked rows are compared.
fn tick_box(state: &AppState, asset: &AssetView) -> El {
    let ticked =
        state.model.selection_count() > 1 && state.model.selected_assets.contains(&asset.id);
    let id = asset.id.clone();
    el().key(format!("tick-{}", asset.id))
        .role("checkBox")
        .label(format!("Tick {}", asset.name))
        .checked(ticked)
        .focusable(true)
        .focus_ring(1.5, 1., forest())
        .size(18., 18.)
        .radius(4.)
        .center()
        .fill(if ticked { forest() } else { paper() })
        .border(1., if ticked { forest() } else { line() })
        .hover(forest().alpha(0.1))
        .on_press_tx(move |s: &mut AppState, tx| {
            // The open scan or result is in the comparison already: its tick keeps it, so
            // ticking it and then another compares the two.
            if s.model.selected_assets.len() == 1 && s.model.selected_assets.contains(&id) {
                return;
            }
            s.dispatch(
                UiAction::SelectAsset {
                    id: id.clone(),
                    extend: true,
                },
                tx,
            )
        })
        .child(if ticked {
            icon(Icon::Check, 13., paper())
        } else {
            el()
        })
}

fn asset_subtitle(state: &AppState, asset: &AssetView) -> String {
    if asset.missing {
        "Scan file missing".to_owned()
    } else if !asset.status.is_empty() {
        asset.status.clone()
    } else if asset.operation.is_none()
        && let Some(scan) = state
            .project
            .as_ref()
            .and_then(|p| p.document.asset(&asset.id))
            .filter(|a| crate::app::scan_runs_recipe(a))
    {
        // A scan says what its runs have made.
        match state.scan_results(scan).len() + state.other_results(scan).len() {
            0 => format!("{} · not run yet", asset.content),
            1 => "1 result".to_owned(),
            n => format!("{n} results"),
        }
    } else if let Some(made) = state
        .project
        .as_ref()
        .and_then(|p| p.document.asset(&asset.id))
        .and_then(|a| a.made.as_ref())
    {
        // A run's result says how much of its scan it is.
        let rows = made
            .steps
            .iter()
            .rev()
            .find(|s| !s.settings.is_null())
            .is_some_and(|s| studio_core::recipe::Group::of(&s.operation).corrects());
        format!("{} · {}", asset.content, made.extent.words(rows))
    } else if let Some(operation) = &asset.operation {
        format!(
            "{} · {}",
            asset.content,
            crate::operations::title(operation)
        )
    } else if asset.format.is_empty() {
        asset.content.to_owned()
    } else {
        format!("{} · {}", asset.content, asset.format)
    }
}
/// A scan and, unless folded, the results under it.
fn asset_branch(state: &AppState, asset: &AssetView, depth: usize) -> El {
    let children: Vec<_> = state
        .model
        .assets
        .iter()
        .filter(|a| a.parent.as_deref() == Some(&asset.id))
        .collect();
    let mut branch =
        col()
            .w_full()
            .gap(3.)
            .child(asset_row(state, asset, depth, !children.is_empty()));
    if !state.ui.collapsed_assets.contains(&asset.id) && depth < 12 {
        for child in children {
            branch = branch.child(asset_branch(state, child, depth + 1));
        }
    }
    branch
}

pub(crate) fn asset_rows(state: &AppState) -> Vec<(&AssetView, usize, bool)> {
    let assets = &state.model.assets;
    let query = state.ui.asset_query.text.trim().to_lowercase();
    if !query.is_empty() {
        return assets
            .iter()
            .filter(|a| a.name.to_lowercase().contains(&query))
            .map(|a| (a, 0, false))
            .collect();
    }
    let mut rows = Vec::new();
    // A series lists its scans in its own folder.
    let grouped = series::grouped(state);
    let mut pending: Vec<_> = assets
        .iter()
        .rev()
        .filter(|a| {
            !grouped.contains(a.id.as_str())
                && a.parent
                    .as_ref()
                    .is_none_or(|id| !assets.iter().any(|p| &p.id == id))
        })
        .map(|a| (a, 0))
        .collect();
    while let Some((asset, depth)) = pending.pop() {
        let mut children = assets
            .iter()
            .rev()
            .filter(|a| a.parent.as_deref() == Some(&asset.id))
            .peekable();
        rows.push((asset, depth, children.peek().is_some()));
        if depth < 12 && !state.ui.collapsed_assets.contains(&asset.id) {
            pending.extend(children.map(|a| (a, depth + 1)));
        }
    }
    rows
}

/// Folds or unfolds the results listed under a scan.
fn expand_toggle(state: &AppState, asset: &AssetView) -> El {
    let expanded = !state.ui.collapsed_assets.contains(&asset.id);
    let toggle_id = asset.id.clone();
    icon_button(
        &format!("expand-{}", asset.id),
        if expanded {
            "Collapse scan results"
        } else {
            "Expand scan results"
        },
        if expanded { Icon::Down } else { Icon::Right },
        true,
        move |s, _| {
            if !s.ui.collapsed_assets.remove(&toggle_id) {
                s.ui.collapsed_assets.insert(toggle_id.clone());
            }
        },
    )
    .size(18., 24.)
}

/// Whether a scan's row is the active one and whether it is selected. While a series fills
/// the workspace, its folder is the one selected row.
fn tree_selection(state: &AppState, id: &str) -> (bool, bool) {
    let scans = state.series.active.is_none();
    (
        scans && state.model.active_asset.as_deref() == Some(id),
        scans && state.model.selected_assets.contains(id),
    )
}

fn asset_row(state: &AppState, asset: &AssetView, depth: usize, has_children: bool) -> El {
    let (active, selected) = tree_selection(state, &asset.id);
    let id = asset.id.clone();
    let mut name = row()
        .gap(7.)
        .items_center()
        .w_full()
        .child(tick_box(state, asset));
    if has_children {
        name = name.child(expand_toggle(state, asset));
    }
    name = name.child(icon(
        if asset.kind == AssetKind::Volume {
            Icon::Cube
        } else {
            Icon::Layers
        },
        15.,
        if active { forest() } else { muted() },
    ));
    if active && state.answered_stack() {
        name = name.child(icon_button(
            "change-stack",
            "Change what these images hold",
            Icon::Edit,
            true,
            |s, _| s.edit_stack(),
        ));
    }
    let renaming = state.ui.rename_asset.as_ref() == Some(&asset.id);
    if renaming {
        name = name.child(
            submit_input(
                "result-name",
                &state.ui.rename_draft,
                "Result name",
                UiAction::RenameResult,
                |s| &mut s.ui.rename_draft,
            )
            .grow(1.),
        );
    } else {
        let title = tree_label(state, asset);
        // Scan IDs and file names read as data; names people typed read as text.
        name = name.child(
            if title.contains(' ') || asset.parent.is_some() {
                strong(title, 12.5, ink())
            } else {
                mono_strong(title, 12., ink())
            }
            .grow(1.)
            .min_w(0.)
            .truncate()
            .help(&asset.name),
        );
        if let Some(word) = status_word(asset) {
            name = name.child(word.key(format!("asset-status-{}", asset.id)));
        }
    }
    let confirming = state.ui.confirm_remove.as_deref() == Some(asset.id.as_str());
    if active && !renaming && !confirming {
        if asset.operation.is_some() {
            let (id, current) = (asset.id.clone(), asset.name.clone());
            name = name.child(icon_button(
                "rename-result",
                "Rename result",
                Icon::Edit,
                true,
                move |s, tx| {
                    s.ui.rename_asset = Some(id.clone());
                    s.ui.rename_draft = rune::TextEdit::new(&current);
                    tx.focus("result-name", true);
                },
            ));
        }
        let id = asset.id.clone();
        name = name.child(icon_button(
            "remove-asset",
            "Remove from project",
            Icon::Remove,
            true,
            move |s, _| s.ui.confirm_remove = Some(id.clone()),
        ));
    }
    let subtitle = asset_subtitle(state, asset);
    let item = col()
        .key(format!("asset-{}", asset.id))
        .role("treeitem")
        .label(&asset.name)
        .level((depth + 1) as u32)
        .focus_selected(active)
        .checked(selected)
        .focusable(true)
        .w_full()
        .min_w(0.)
        .pl(8. + depth.min(3) as f32 * 12.)
        .pr(8.)
        .py(9.)
        .gap(4.)
        .radius(6.)
        .fill(if active {
            sage()
        } else if selected {
            color([0xED, 0xF2, 0xE8])
        } else {
            paper()
        })
        .hover(forest().alpha(0.045))
        .focus_ring(1.5, 0., forest())
        .help(&asset.path)
        .on_press_tx(move |s: &mut AppState, tx| {
            s.dispatch(
                UiAction::SelectAsset {
                    id: id.clone(),
                    extend: tx.mods().cmd || tx.mods().shift,
                },
                tx,
            )
        })
        .child(name)
        .child(
            label(subtitle, 11., if asset.missing { error() } else { muted() })
                .min_w(0.)
                .truncate()
                .pl(if has_children { 72. } else { 47. }),
        );
    if confirming {
        return item.child(confirm_removal(asset));
    }
    if renaming {
        let valid = !state.ui.rename_draft.text.trim().is_empty();
        return item.child(
            row()
                .gap(6.)
                .pl(22.)
                .child(
                    action_button(
                        "save-result-name",
                        "Save",
                        true,
                        valid,
                        UiAction::RenameResult,
                    )
                    .h(30.),
                )
                .child(
                    quiet_button("cancel-result-name", "Cancel", false, |s, _| {
                        s.ui.rename_asset = None
                    })
                    .h(30.),
                ),
        );
    }
    item
}

/// Remove a row's item from the project, or keep it.
fn confirm_removal(asset: &AssetView) -> El {
    row()
        .gap(6.)
        .pl(22.)
        .child(
            action_button(
                "confirm-remove-asset",
                "Remove from project",
                true,
                true,
                UiAction::RemoveAsset(asset.id.clone()),
            )
            .h(30.),
        )
        .child(
            quiet_button("cancel-remove-asset", "Cancel", false, |s, _| {
                s.ui.confirm_remove = None
            })
            .h(30.),
        )
}

/// One word on the right of a tree row for what needs watching: a running job's progress, a
/// queued or failed job, or a missing file.
fn status_word(asset: &AssetView) -> Option<El> {
    if asset.missing {
        return Some(strong("Missing", 11.5, error()));
    }
    let ItemActivity {
        status,
        progress,
        reading,
    } = asset.activity?;
    Some(match status {
        JobStatus::Running => match progress {
            Some(p) => number(format!("{:.0}%", p * 100.), 11.5, forest()),
            None if reading => strong("Reading", 11.5, forest()),
            None => strong("Running", 11.5, forest()),
        },
        JobStatus::Queued => strong("Queued", 11.5, muted()),
        JobStatus::Paused => strong("Paused", 11.5, muted()),
        JobStatus::Failed => strong("Failed", 11.5, error()),
        JobStatus::Interrupted => strong("Stopped", 11.5, warning()),
        JobStatus::Completed | JobStatus::Canceled | JobStatus::Unknown => return None,
    })
}

/// A child result is listed under its parent, so the parent's name prefix is dropped there.
/// The full name stays in the header and the tooltip; a custom name is shown as typed.
fn tree_label<'a>(state: &AppState, asset: &'a AssetView) -> &'a str {
    asset
        .parent
        .as_ref()
        .and_then(|parent| state.model.assets.iter().find(|a| &a.id == parent))
        .and_then(|parent| asset.name.strip_prefix(parent.name.as_str()))
        .and_then(|rest| rest.strip_prefix(" · "))
        .filter(|rest| !rest.is_empty())
        .unwrap_or(&asset.name)
}
