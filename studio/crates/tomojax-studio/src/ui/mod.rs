//! Terrarium: a persistent project around a live scientific image workspace.
mod activity;
mod carbon;
mod closing;
mod controls;
pub mod corrections;
mod export;
mod files;
mod format;
#[cfg(test)]
mod format_tests;
mod forms;
#[cfg(test)]
mod input_tests;
mod inspector;
#[cfg(test)]
mod milestone_tests;
pub mod model;
mod overlays;
mod plane_inspector;
mod preview;
mod progress;
mod resources;
mod series;
mod shortcuts;
mod stack;
pub mod steps;
#[cfg(test)]
mod tests;
pub mod tokens;
pub mod topbar;
mod viewer;
mod welcome;

use crate::AppState;
use controls::*;
pub(crate) use format::{compact_number, coordinate, time_left, unit_name};
use model::*;
use rune::{Cx, El, ScrollSpec, col, el, row};
use tokens::*;
pub(crate) use viewer::{fit::keep_in_view, wheel::ZOOM_STEP};

pub fn view(state: &AppState, cx: &mut Cx<AppState>) -> El {
    cx.web_focus();
    let narrow = cx
        .layout_with("studio-root", |r| r[2] < 1320.)
        .unwrap_or(false);
    let mut body = row().grow(1.).min_h(0.).min_w(0.).w_full();
    if state.model.project.is_some() && state.ui.tree_open {
        body = body
            .child(project_tree(state))
            .child(el().w(1.).h_full().fill(line()));
    }
    body = body.child(main_area(state).grow(1.).min_w(0.).min_h(0.));
    // The New project dialog floats over the workspace, which keeps its inspector.
    let creating =
        state.files.creating && matches!(state.files.panel, crate::app::files::Panel::Connections);
    if state.model.project.is_some()
        && (creating || matches!(state.files.panel, crate::app::files::Panel::Closed))
        && state.resources.editor.target.is_none()
        && state.ui.inspector_open
        && state.ui.workspace != Workspace::Jobs
    {
        body = body.child(el().w(1.).h_full().fill(line())).child(
            if let Some(series) = state.active_series() {
                series::inspector(state, series)
            } else {
                inspector::view(state)
            },
        );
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
    if let Some(failure) = files::failure_banner(state) {
        result = result.child(failure);
    }
    result = result
        .child(body)
        .child(separator())
        .child(statusbar(state));
    if state.files.creating && matches!(state.files.panel, crate::app::files::Panel::Connections) {
        return result.child(files::new_project(state));
    }
    if state.ui.activity.is_open() && state.ui.workspace != Workspace::Jobs {
        result = result.child(overlays::jobs_drawer(state));
    }
    match state.ui.choice_menu.as_deref() {
        Some(topbar::PROJECT_MENU) => result = result.child(topbar::project_menu(state)),
        Some(topbar::LOCATION_MENU) if state.model.project.is_some() => {
            result = result.child(topbar::location_menu(state))
        }
        Some(steps::RECIPE_MENU) if steps::shows_recipe(state) => {
            result = result.child(steps::recipe_menu(state))
        }
        _ => {}
    }
    if state.ui.palette_open {
        result = result.child(overlays::command_palette(state));
    }
    if state.ui.shortcuts_open {
        result = result.child(shortcuts::shortcuts(state));
    }
    if let Some(panel) = closing::panel(state) {
        result = result.child(panel);
    }
    result
}

/// What fills the middle: a settings panel, the file browser, the welcome page, jobs, a
/// series, or the viewer.
fn main_area(state: &AppState) -> El {
    if state.resources.editor.target.is_some() {
        resources::panel(state, &state.resources.editor)
    } else if !matches!(state.files.panel, crate::app::files::Panel::Closed)
        && !(state.files.creating
            && matches!(state.files.panel, crate::app::files::Panel::Connections))
    {
        files::view(state)
    } else if state.model.project.is_none() {
        welcome::welcome(state)
    } else if state.ui.workspace == Workspace::Jobs {
        overlays::jobs_workspace(state)
    } else if let Some(series) = state.active_series() {
        series::view(state, series)
    } else {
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
        .fill(color([0xFA, 0xEA, 0xE4]))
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
        .w(228.)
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
    if state.model.assets.is_empty() && grouped.is_empty() {
        listing = listing.child(help("No scans").padding(8.));
    } else {
        let rows = asset_rows(state);
        if rows.is_empty() {
            listing = listing.child(help("No matching scans or results.").padding(8.));
        }
        for (asset, depth, children) in rows {
            listing = listing.child(asset_row(state, asset, depth, children));
        }
    }
    if !state.model.recipes.is_empty() {
        listing = listing
            .child(separator().mt(18.))
            .child(strong("Recipes", 11., muted()).px(8.).pt(15.).pb(8.));
        for recipe in &state.model.recipes {
            let (apply, remove) = (recipe.id.clone(), recipe.id.clone());
            listing = listing.child(
                row()
                    .gap(4.)
                    .w_full()
                    .items_center()
                    .child(
                        button(
                            &format!("recipe-{}", recipe.id),
                            &recipe.name,
                            false,
                            true,
                            move |s, tx| s.dispatch(UiAction::ApplyRecipe(apply.clone()), tx),
                        )
                        .grow(1.)
                        .min_w(0.)
                        .justify_start()
                        .help(&recipe.summary),
                    )
                    .child(icon_button(
                        &format!("remove-recipe-{}", recipe.id),
                        "Remove recipe",
                        Icon::Remove,
                        true,
                        move |s, tx| s.dispatch(UiAction::RemoveRecipe(remove.clone()), tx),
                    )),
            );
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
    if state.model.selection_count() > 1 {
        tree = tree.child(
            col()
                .padding(14.)
                .gap(8.)
                .fill(sage())
                .child(strong(
                    format!("{} items selected", state.model.selection_count()),
                    12.,
                    forest(),
                ))
                .child(
                    action_button(
                        "batch-reconstruct",
                        "Prepare batch",
                        false,
                        true,
                        UiAction::SetWorkspace(Workspace::Reconstruct),
                    )
                    .w_full(),
                ),
        );
    }
    tree
}

fn asset_subtitle(asset: &AssetView) -> String {
    if asset.missing {
        "Scan file missing".to_owned()
    } else if !asset.status.is_empty() {
        asset.status.clone()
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
    let mut name = row().gap(7.).items_center().w_full();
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
            if title.contains(' ') {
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
    } else if selected && !renaming && !confirming {
        name = name.child(icon(Icon::Check, 13., forest()));
    }
    let subtitle = asset_subtitle(asset);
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
                .pl(if has_children { 47. } else { 22. }),
        );
    if confirming {
        return item.child(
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
                ),
        );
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

/// One word on the right of a tree row for what needs watching: a running job's progress, a
/// queued or failed job, or a missing file.
fn status_word(asset: &AssetView) -> Option<El> {
    if asset.missing {
        return Some(strong("Missing", 11.5, error()));
    }
    let (status, progress) = asset.activity?;
    Some(match status {
        JobStatus::Running => match progress {
            Some(p) => number(format!("{:.0}%", p * 100.), 11.5, forest()),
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

fn statusbar(state: &AppState) -> El {
    let status = if state.model.status.is_empty() {
        "Create or open a project"
    } else {
        &state.model.status
    };
    let mut bar = row()
        .key("statusbar")
        .role("status")
        .h(28.)
        .w_full()
        .px(16.)
        .gap(8.)
        .items_center()
        .fill(paper())
        .child(status_dot(if state.model.backend.ready {
            forest()
        } else {
            muted()
        }))
        .child(label(status, 11., muted()).shrink().min_w(0.).truncate())
        .child(spacer());
    if state.copying > 0 {
        bar = bar
            .child(label(
                format!(
                    "Copying {} scan file{} into the project",
                    state.copying,
                    if state.copying == 1 { "" } else { "s" }
                ),
                11.,
                muted(),
            ))
            .child(
                quiet_button("cancel-copy", "Cancel copy", false, |s, tx| {
                    s.dispatch(UiAction::CancelCopies, tx)
                })
                .h(24.),
            );
    }
    if let Some(project) = &state.model.project {
        let (text, tone) = if project.save_error.is_some() {
            ("Autosave failed", error())
        } else if project.saving {
            ("Saving project…", muted())
        } else if project.dirty {
            ("Changes pending", muted())
        } else {
            ("Project saved", muted())
        };
        bar = bar.child(
            label(text, 11., tone).help(project.save_error.as_deref().unwrap_or(&project.path)),
        );
    }
    bar
}
