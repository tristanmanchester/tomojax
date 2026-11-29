//! The active scan's recipe: the step strip above the image, the recipe chip beside its name,
//! and the run summary under the inspector.
use rune::{Align, Color, El, Side, col, el, row};
use serde_json::Value;
use studio_core::recipe::{RUN, Step};

use super::{controls::*, model::*, tokens::*};
use crate::AppState;
use crate::app::recipe::StepState;

pub const RECIPE_MENU: &str = "recipe-menu";

/// Whether the processing workspace shows a scan's recipe.
pub fn shows_recipe(state: &AppState) -> bool {
    matches!(
        state.ui.workspace,
        Workspace::Prepare | Workspace::Reconstruct
    ) && state.recipe_scan().is_some()
}

/// Five cards, Load to Export. The selected card is the step the inspector shows; each says
/// in words how it stands.
pub fn strip(state: &AppState) -> El {
    let current = state.current_step();
    let mut strip = row()
        .key("step-strip")
        .role("tablist")
        .label("Recipe steps")
        .w_full()
        .padding(4.)
        .gap(2.)
        .items_stretch()
        .radius(10.)
        .fill(paper())
        .border(1., line());
    for (i, step) in Step::ALL.into_iter().enumerate() {
        if i > 0 {
            strip = strip.child(el().w(12.).center().child(icon(
                Icon::Right,
                12.,
                color([0xC9, 0xD3, 0xC5]),
            )));
        }
        strip = strip.child(card(state, step, current == Some(step)));
    }
    strip
}

fn card(state: &AppState, step: Step, selected: bool) -> El {
    let stand = state.step_state(step);
    let summary = summary(state, step);
    let (marker, subtitle): (El, String) = match stand {
        StepState::Done => (
            el().size(18., 18.)
                .radius(9.)
                .fill(forest())
                .center()
                .child(icon(Icon::Check, 12., paper())),
            summary,
        ),
        StepState::Running => (
            el().size(18., 18.)
                .center()
                .child(icon(Icon::Time, 17., forest())),
            format!("Running · {summary}"),
        ),
        StepState::Edited => (ring(), format!("Edited · {summary}")),
        StepState::NotRun => (ring(), summary),
    };
    let edited = stand == StepState::Edited;
    row()
        .key(format!("step-{}", step.operation()))
        .role("tab")
        .label(step.title())
        .focus_selected(selected)
        .focusable(true)
        .grow(1.)
        .min_w(0.)
        .px(9.)
        .py(8.)
        .gap(9.)
        .items_center()
        .radius(7.)
        .fill(if selected { sage() } else { Color::TRANSPARENT })
        .border(if selected { 1. } else { 0. }, color([0xBC, 0xCD, 0xB7]))
        .hover(forest().alpha(0.05))
        .press(ink().alpha(0.08))
        .focus_ring(2., 0., forest())
        .on_press_tx(move |s: &mut AppState, tx| s.dispatch(UiAction::ShowStep(step), tx))
        .child(marker)
        .child(
            col()
                .gap(2.)
                .min_w(0.)
                .grow(1.)
                .child(strong(
                    step.title(),
                    12.5,
                    if selected { forest() } else { ink() },
                ))
                .child(
                    label(&subtitle, 11., if edited { forest() } else { muted() })
                        .min_w(0.)
                        .truncate()
                        .help(&subtitle),
                ),
        )
}

fn ring() -> El {
    el().size(18., 18.)
        .radius(9.)
        .border(1.5, color([0xC9, 0xD3, 0xC5]))
}

/// What a step will do for the active scan, in a few words.
fn summary(state: &AppState, step: Step) -> String {
    let Some(scan) = state.recipe_scan() else {
        return String::new();
    };
    let settings = state.step_settings(scan, step);
    match step {
        Step::Load => match state.model.active().map(|a| a.shape.clone()) {
            Some(shape) if !shape.is_empty() => format!("{} views read", shape[0]),
            _ => "Reading the file".into(),
        },
        Step::Correct => {
            let names: Vec<_> = settings["corrections"]
                .as_array()
                .map(|steps| {
                    steps
                        .iter()
                        .filter_map(|s| s["type"].as_str())
                        .map(|t| crate::ui::corrections::step_name(t).to_lowercase())
                        .collect()
                })
                .unwrap_or_default();
            let base = if scan.kind == "frames" {
                "Flat and dark"
            } else if names.is_empty() {
                "Already corrected"
            } else {
                "Corrected"
            };
            if names.is_empty() {
                base.into()
            } else {
                format!("{base}, {}", names.join(", "))
            }
        }
        Step::Align => fit_words(&settings["fit"]),
        Step::Reconstruct => {
            crate::operations::method_name(settings["method"].as_str().unwrap_or("auto"))
        }
        Step::Export => "NeXus, in the results folder".into(),
    }
}

/// An alignment's fit in words: "Centre only", "Centre and shifts".
pub fn fit_words(fit: &Value) -> String {
    let parts: Vec<&str> = match fit {
        Value::String(s) if !s.is_empty() => vec![s.as_str()],
        Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
        _ => return "Off".into(),
    };
    fn word(p: &str) -> &str {
        match p {
            "center" => "centre",
            "translations" => "shifts",
            "rotations" => "wobble",
            other => other,
        }
    }
    let words: Vec<_> = parts.into_iter().map(word).collect();
    let text = match words.as_slice() {
        [one] if *one == "centre" => return "Centre only".into(),
        [one] => (*one).to_owned(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
        [] => return "Off".into(),
    };
    let mut chars = text.chars();
    chars
        .next()
        .map(|c| c.to_uppercase().collect::<String>() + chars.as_str())
        .unwrap_or_default()
}

/// The recipe the active scan follows, beside its name; it opens the recipe menu.
pub fn recipe_chip(state: &AppState) -> El {
    let open = state.ui.choice_menu.as_deref() == Some(RECIPE_MENU);
    let name = state.recipe_name().unwrap_or_else(|| "Defaults".to_owned());
    let edited = !state.edited_steps().is_empty();
    let mut chip = row()
        .key("recipe-chip")
        .role("button")
        .label(format!("Recipe: {name}"))
        .focusable(true)
        .expanded(open)
        .h(32.)
        .px(10.)
        .gap(8.)
        .items_center()
        .radius(6.)
        .fill(if open { panel() } else { paper() })
        .border(1., line())
        .hover(forest().alpha(0.05))
        .press(ink().alpha(0.08))
        .focus_ring(2., 2., forest())
        .on_press(|s: &mut AppState| {
            s.ui.choice_menu =
                (s.ui.choice_menu.as_deref() != Some(RECIPE_MENU)).then(|| RECIPE_MENU.into())
        })
        .child(icon(Icon::Recipe, 15., muted()))
        .child(label("Recipe", 12., muted()))
        .child(strong(&name, 12., ink()).max_w(180.).truncate());
    if edited {
        chip = chip.child(
            label("edited", 11., forest())
                .px(6.)
                .radius(8.)
                .fill(sage()),
        );
    }
    chip.child(icon(Icon::Down, 13., muted()))
}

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
    menu = menu.child(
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
            ),
    );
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

/// What a run of the active scan will do, then its resources and the Run button.
pub fn run_panel(state: &AppState) -> El {
    let Some(scan) = state.recipe_scan() else {
        return el();
    };
    let steps = studio_core::recipe::steps_to_run(&scan.kind, |s| state.step_settings(scan, s));
    let ran: Vec<_> = steps.iter().map(|(s, _)| s.title()).collect();
    let edits = state.edited_steps();
    let changed = if edits.is_empty() {
        "Nothing; the recipe as saved".to_owned()
    } else {
        edits
            .iter()
            .map(|s| s.title())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let align = steps
        .iter()
        .find(|(s, _)| *s == Step::Align)
        .map_or_else(|| "Off".to_owned(), |(_, v)| fit_words(&v["fit"]));
    let writes = match state.remote_project() {
        Some(name) => format!("A new volume under this scan, in the results folder on {name}"),
        None => "A new volume under this scan, in the project's results folder".to_owned(),
    };
    let rows = [
        ("Runs", ran.join(", then ")),
        ("Changed", changed),
        ("Align", align),
        ("Writes", writes),
    ];
    let mut summary = col().key("run-summary").gap(5.).w_full();
    for (k, v) in rows {
        summary = summary.child(
            row()
                .gap(10.)
                .w_full()
                .items_start()
                .child(label(k, 11.5, muted()).w(60.))
                .child(label(v, 11.5, ink()).wrap().grow(1.).min_w(0.)),
        );
    }
    let resources = state.job_resources(RUN);
    let ready = !state.data_offline()
        && (state.model.backend.ready || state.detached_jobs())
        && !state.model.active().is_some_and(|a| a.missing)
        && resources.is_ok();
    let title = match resources.as_ref().ok().and_then(Option::as_ref) {
        Some(r) if r.partition.is_some() => format!(
            "Run {} on {}",
            scan.name,
            r.partition.as_deref().unwrap_or_default()
        ),
        _ => format!("Run {}", scan.name),
    };
    let mut panel = col()
        .gap(9.)
        .w_full()
        .child(summary)
        .child(crate::ui::resources::queue(state, RUN));
    if !ready {
        let reason = if state.data_offline() {
            "Not connected".to_owned()
        } else if !state.model.backend.ready {
            "Waiting for TomoJAX".to_owned()
        } else if let Err(problem) = &resources {
            problem.clone()
        } else {
            "Reconnect the scan's file to run it.".to_owned()
        };
        panel = panel.child(help(reason).key("run-unavailable").role("status"));
    }
    panel.child(
        action_button_icon(
            "run-recipe",
            &title,
            Icon::Play,
            true,
            ready,
            UiAction::RunRecipe,
        )
        .w_full()
        .h(40.),
    )
}
