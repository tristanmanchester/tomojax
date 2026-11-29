//! The recipe chip's menu: revert, save, share and switch recipes.
use rune::{Align, El, Side, col, row};
use studio_core::recipe::RUN;

use super::super::{controls::*, model::*, tokens::*};
use super::RECIPE_MENU;
use crate::AppState;

fn menu_action(key: &str, title: &str, detail: &str, enabled: bool, action: UiAction) -> El {
    col()
        .key(key)
        .role("menuitem")
        .label(title)
        .focusable(enabled)
        .disabled(!enabled)
        .opacity(if enabled { 1. } else { 0.45 })
        .w_full()
        .px(10.)
        .py(8.)
        .gap(2.)
        .radius(6.)
        .hover(forest().alpha(0.06))
        .press(ink().alpha(0.08))
        .focus_ring(1.5, 0., forest())
        .on_press_tx(move |s: &mut AppState, tx| {
            if enabled {
                s.ui.choice_menu = None;
                s.dispatch(action.clone(), tx)
            }
        })
        .child(strong(title, 12.5, ink()))
        .child(label(detail, 11.5, muted()).wrap().w_full())
}

/// Revert, save as a new recipe, update the shared one, or follow another.
pub fn recipe_menu(state: &AppState) -> El {
    let edits = state.edited_steps();
    let scan = state.recipe_scan();
    let scan_name = scan.map_or("this scan", |s| s.name.as_str());
    let followed = scan.and_then(|s| s.recipe.recipe.clone());
    let name = state
        .recipe_name()
        .unwrap_or_else(|| "the defaults".to_owned());
    let changed: Vec<_> = edits.iter().map(|s| s.title().to_lowercase()).collect();
    let summary = if changed.is_empty() {
        format!("{scan_name} follows {name}.")
    } else {
        format!(
            "{scan_name} follows {name}, with its own {}. Edits stay with this scan until you save them.",
            changed.join(" and ")
        )
    };
    let mut menu = col()
        .key(RECIPE_MENU)
        .role("menu")
        .label("Recipe")
        .w(340.)
        .padding(6.)
        .gap(1.)
        .radius(10.)
        .fill(paper())
        .border(1., line())
        .shadow(10., 32., ink().alpha(0.16))
        .anchored("recipe-chip", Side::Bottom, Align::End, 6.)
        .modal(true, |s: &mut AppState| s.ui.choice_menu = None)
        .child(label(summary, 11.5, muted()).wrap().w_full().px(10.).py(8.));
    menu = menu.child(menu_action(
        "recipe-revert",
        "Revert to the recipe",
        "Undo this scan's own settings",
        !edits.is_empty(),
        UiAction::RevertRecipe,
    ));
    if let Some(id) = &followed {
        let others = state.recipe_users(id).saturating_sub(1);
        menu = menu.child(menu_action(
            "recipe-update",
            &format!("Update {name}"),
            &match others {
                0 => "Only this scan uses it".to_owned(),
                1 => "Also changes the other scan that uses it".to_owned(),
                n => format!("Also changes the {n} other scans that use it"),
            },
            !edits.is_empty(),
            UiAction::UpdateRecipe,
        ));
    }
    menu = menu.child(save_as(state));
    let recipes: Vec<_> = state
        .project
        .as_ref()
        .map(|p| {
            p.document
                .recipes
                .iter()
                .filter(|r| r.operation == RUN && Some(&r.id) != followed.as_ref())
                .map(|r| (r.id.clone(), r.name.clone()))
                .collect()
        })
        .unwrap_or_default();
    menu = menu.child(separator().my(4.)).child(
        strong("Use another recipe", 11.5, muted())
            .px(10.)
            .pt(6.)
            .pb(2.),
    );
    if recipes.is_empty() && followed.is_none() {
        menu = menu.child(no_recipes());
    }
    for (id, title) in recipes {
        let users = state.recipe_users(&id);
        menu = menu.child(menu_action(
            &format!("recipe-use-{id}"),
            &title,
            &match users {
                0 => "Not used yet".to_owned(),
                1 => "1 scan".to_owned(),
                n => format!("{n} scans"),
            },
            true,
            UiAction::UseRecipe(Some(id.clone())),
        ));
    }
    if followed.is_some() {
        menu = menu.child(menu_action(
            "recipe-use-defaults",
            "Defaults",
            "Flat and dark only, centre found, automatic reconstruction",
            true,
            UiAction::UseRecipe(None),
        ));
    }
    menu
}

/// A name field and Save, to keep the scan's settings as a recipe of their own.
fn save_as(state: &AppState) -> El {
    col()
        .px(10.)
        .py(8.)
        .gap(6.)
        .child(strong("Save as a new recipe", 12.5, ink()))
        .child(
            row()
                .gap(6.)
                .w_full()
                .child(
                    submit_input(
                        "recipe-new-name",
                        &state.ui.recipe_name,
                        "Recipe name",
                        UiAction::SaveRecipeAs,
                        |s| &mut s.ui.recipe_name,
                    )
                    .grow(1.)
                    .min_w(0.),
                )
                .child(
                    button(
                        "recipe-save-as",
                        "Save",
                        false,
                        !state.ui.recipe_name.text.trim().is_empty(),
                        |s, tx| {
                            s.ui.choice_menu = None;
                            s.dispatch(UiAction::SaveRecipeAs, tx)
                        },
                    )
                    .h(36.),
                ),
        )
}

fn no_recipes() -> El {
    label(
        "None saved in this project yet. Save this scan's settings above to reuse them.",
        11.5,
        muted(),
    )
    .wrap()
    .px(10.)
    .pb(6.)
}
