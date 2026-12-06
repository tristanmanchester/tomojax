//! The Recipes page: the project's recipes on the left, the shown one as a list of steps in
//! the middle, and what a run of it makes on the right.
use rune::{El, ScrollSpec, TextEdit, col, el, row};
use serde_json::Value;
use studio_core::recipe::expand::operation_title;
use studio_core::recipe::{Doing, Recipe, RecipeStep, Way};

use super::{
    chip::{bare_switch, chip},
    controls::*,
    model::*,
    tokens::*,
};
use crate::AppState;
use crate::app::recipes::{RecipeAction, definition, set_by_run, text_of};

pub(crate) mod ways;

fn act(action: RecipeAction) -> UiAction {
    UiAction::Recipe(action)
}

pub fn page(state: &AppState) -> El {
    let Some(recipe) = state.shown_recipe() else {
        return row().grow(1.).h_full().child(list(state));
    };
    row()
        .key("recipes-page")
        .grow(1.)
        .min_w(0.)
        .min_h(0.)
        .h_full()
        .child(list(state))
        .child(el().w(1.).h_full().fill(line()))
        .child(editor(state, recipe).grow(1.).min_w(0.))
        .child(el().w(1.).h_full().fill(line()))
        .child(makes(recipe))
}

/// The project's recipes, each with how many scans pick it.
fn list(state: &AppState) -> El {
    let shown = state.shown_recipe().map(|r| r.id.clone());
    let query = state.ui.recipe.query.text.trim().to_lowercase();
    let mut items = col()
        .key("recipe-list")
        .role("listbox")
        .label("Recipes")
        .gap(3.)
        .px(10.)
        .w_full();
    let recipes = state
        .project
        .as_ref()
        .map_or(&[][..], |p| &p.document.recipes[..]);
    for recipe in recipes
        .iter()
        .filter(|r| query.is_empty() || r.name.to_lowercase().contains(&query))
    {
        let selected = shown.as_deref() == Some(recipe.id.as_str());
        let users = state.recipe_users(&recipe.id);
        let id = recipe.id.clone();
        items = items.child(
            col()
                .key(format!("recipe-{}", recipe.id))
                .role("option")
                .label(&recipe.name)
                .checked(selected)
                .focusable(true)
                .focus_ring(1.5, 0., forest())
                .w_full()
                .px(10.)
                .py(9.)
                .gap(3.)
                .radius(6.)
                .fill(if selected { sage() } else { paper() })
                .hover(forest().alpha(0.045))
                .on_press_tx(move |s: &mut AppState, tx| {
                    s.dispatch(act(RecipeAction::Show(id.clone())), tx)
                })
                .child(strong(&recipe.name, 12.5, ink()).truncate())
                .child(label(
                    match users {
                        1 => "1 scan".to_owned(),
                        n => format!("{n} scans"),
                    },
                    11.,
                    muted(),
                )),
        );
    }
    col()
        .key("recipes-sidebar")
        .w(256.)
        .h_full()
        .min_h(0.)
        .fill(paper())
        .child(
            col()
                .padding(18.)
                .gap(12.)
                .child(search_input(
                    "recipe-search",
                    &state.ui.recipe.query,
                    "Find a recipe",
                    |s| &mut s.ui.recipe.query,
                ))
                .child(
                    action_button_icon(
                        "new-recipe",
                        "New recipe",
                        Icon::Add,
                        false,
                        state.project.is_some(),
                        act(RecipeAction::New),
                    )
                    .w_full(),
                ),
        )
        .child(
            col()
                .grow(1.)
                .min_h(0.)
                .w_full()
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .child(items),
        )
}

/// The recipe as a list of steps.
fn editor(state: &AppState, recipe: &Recipe) -> El {
    let (id, recipe_name) = (recipe.id.clone(), recipe.name.clone());
    let name = if state.ui.recipe.named.as_deref() == Some(recipe.id.as_str()) {
        state.ui.recipe.name.clone()
    } else {
        TextEdit::new(&recipe.name)
    };
    let off = recipe.steps.iter().filter(|s| !s.on).count();
    let results = recipe.combinations().len();
    let mut summary = match recipe.steps.len() {
        1 => "1 step".to_owned(),
        n => format!("{n} steps"),
    };
    if off > 0 {
        summary.push_str(&format!(" · {off} switched off"));
    }
    summary.push_str(&match results {
        1 => " · makes 1 result".to_owned(),
        n => format!(" · makes {n} results"),
    });
    let mut body = col()
        .key("recipe-editor")
        .padding(24.)
        .gap(14.)
        .w_full()
        .child(
            row()
                .gap(10.)
                .items_end()
                .w_full()
                .child(
                    col()
                        .gap(6.)
                        .grow(1.)
                        .min_w(0.)
                        .child(
                            input("recipe-name", &name, "Recipe name", "", move |s| {
                                // Typing starts from the shown recipe's own name.
                                if s.ui.recipe.named.as_deref() != Some(id.as_str()) {
                                    s.ui.recipe.name = TextEdit::new(&recipe_name);
                                    s.ui.recipe.named = Some(id.clone());
                                }
                                &mut s.ui.recipe.name
                            })
                            .w(320.),
                        )
                        .child(label(summary, 12., muted()).key("recipe-summary")),
                )
                .child(action_button(
                    "duplicate-recipe",
                    "Duplicate",
                    false,
                    true,
                    act(RecipeAction::Duplicate),
                ))
                .child(action_button(
                    "delete-recipe",
                    "Delete",
                    false,
                    state
                        .project
                        .as_ref()
                        .is_some_and(|p| p.document.recipes.len() > 1),
                    act(RecipeAction::Delete),
                )),
        );
    if let Some(removed) = &state.ui.recipe.removed {
        body = body.child(
            row()
                .key("recipe-removed")
                .role("status")
                .gap(10.)
                .items_center()
                .w_full()
                .px(12.)
                .py(6.)
                .radius(8.)
                .fill(panel())
                .child(icon(Icon::Undo, 14., muted()))
                .child(label(&removed.words, 12.5, ink()).grow(1.).min_w(0.).wrap())
                .child(action_button(
                    "undo-removal",
                    "Undo",
                    false,
                    true,
                    act(RecipeAction::Undo),
                )),
        );
    }
    for (index, step) in recipe.steps.iter().enumerate() {
        let open = state.ui.recipe.open_step.as_deref() == Some(step.id.as_str());
        body = body.child(step_row(state, recipe, index, step, open));
    }
    body = body.child(adding(state));
    col()
        .h_full()
        .min_h(0.)
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(body)
}

/// One step: its switch, title, what it does, its ways, Keep output, and moving it.
fn step_row(state: &AppState, recipe: &Recipe, index: usize, step: &RecipeStep, open: bool) -> El {
    let id = step.id.clone();
    let ways_on = step.ways_on().count();
    let first = index == 0 || recipe.steps[index - 1].group() != step.group();
    let last = index + 1 == recipe.steps.len() || recipe.steps[index + 1].group() != step.group();
    let toggle_id = id.clone();
    let mut head = row()
        .gap(10.)
        .items_center()
        .w_full()
        .child(bare_switch(
            &format!("step-on-{id}"),
            &format!("Use {}", operation_title(&step.operation)),
            step.on,
            {
                let id = id.clone();
                let on = !step.on;
                move |s, tx| s.dispatch(act(RecipeAction::Switch(id.clone(), on)), tx)
            },
        ))
        .child(number((index + 1).to_string(), 12., muted()).w(18.))
        .child(
            col()
                .key(format!("step-open-{id}"))
                .role("button")
                .label(format!("Settings of {}", operation_title(&step.operation)))
                .expanded(open)
                .focusable(true)
                .focus_ring(1.5, 0., forest())
                .grow(1.)
                .min_w(0.)
                .gap(3.)
                .on_press_tx(move |s: &mut AppState, tx| {
                    let open = (s.ui.recipe.open_step.as_deref() != Some(toggle_id.as_str()))
                        .then(|| toggle_id.clone());
                    s.dispatch(act(RecipeAction::Open(open)), tx)
                })
                .child(strong(
                    operation_title(&step.operation),
                    13.,
                    if step.on { ink() } else { muted() },
                ))
                .child(label(step_words(step), 11.5, muted()).truncate().min_w(0.)),
        );
    if ways_on > 1 {
        head = head.child(
            label(format!("{ways_on} ways"), 11., forest())
                .key(format!("step-ways-{id}"))
                .px(8.)
                .py(3.)
                .radius(10.)
                .fill(sage()),
        );
    }
    head = head.child(step_controls(step, first, last));
    let mut card = col()
        .key(format!("step-{}", step.id))
        .w_full()
        .gap(12.)
        .padding(12.)
        .radius(8.)
        .fill(paper())
        .border(1., if open { forest().alpha(0.4) } else { line() })
        .child(head);
    if open {
        card = card.child(ways::ways(state, step));
    }
    card
}

/// What a step does, in a line: its way's settings, or its ways' names.
fn step_words(step: &RecipeStep) -> String {
    let ways: Vec<&Way> = step.ways.iter().filter(|w| w.on).collect();
    match ways.as_slice() {
        [] => "Every way is switched off".into(),
        [way] => settings_words(&step.operation, way),
        many => many
            .iter()
            .map(|w| w.name.as_str())
            .collect::<Vec<_>>()
            .join(" · "),
    }
}

/// A setting's name and value as a person reads them; a switch that is on is its name alone.
pub(crate) fn setting_words(operation: &str, field: &str, value: &Value) -> (String, String) {
    let name = crate::wording::label(definition(operation), field);
    let value = match value {
        Value::Bool(_) => String::new(),
        Value::String(v) => {
            crate::wording::choice(field, v).map_or_else(|| v.clone(), str::to_owned)
        }
        Value::Array(items) => items
            .iter()
            .map(|i| {
                let v = text_of(i);
                crate::wording::choice(field, &v).map_or(v, str::to_owned)
            })
            .collect::<Vec<_>>()
            .join(", "),
        other => text_of(other),
    };
    (name, value)
}

/// A way's settings as a person reads them; the defaults when it sets none.
fn settings_words(operation: &str, way: &Way) -> String {
    let Doing::Settings(settings) = &way.doing else {
        return "Skipped".into();
    };
    let words: Vec<String> = settings
        .as_object()
        .into_iter()
        .flatten()
        // A switch reads as its name when on and is left out when off.
        .filter(|(field, value)| {
            !value.is_null() && *value != &Value::Bool(false) && !set_by_run(operation, field)
        })
        .map(|(field, value)| {
            let (name, value) = setting_words(operation, field, value);
            if value.is_empty() {
                name
            } else {
                format!("{name}: {value}")
            }
        })
        .collect();
    if words.is_empty() {
        "TomoJAX's defaults".into()
    } else {
        words.join(" · ")
    }
}

/// Add a step from the worker's catalogue.
fn adding(state: &AppState) -> El {
    let catalogue = state.step_catalogue();
    if catalogue.is_empty() {
        return help("The recipe has every step Studio offers.");
    }
    let mut body = col().key("adding-steps").gap(8.).w_full().child(
        action_button_icon(
            "add-step",
            "Add a step",
            Icon::Add,
            false,
            true,
            act(RecipeAction::ToggleAdding),
        )
        .w(160.),
    );
    if state.ui.recipe.adding {
        let mut menu = row()
            .key("add-step-menu")
            .role("menu")
            .gap(6.)
            .flex_wrap()
            .w_full();
        for operation in catalogue {
            let title = operation_title(&operation);
            menu = menu.child(chip(
                &format!("add-{operation}"),
                &title,
                false,
                move |s, tx| s.dispatch(act(RecipeAction::Add(operation.clone())), tx),
            ));
        }
        body = body.child(menu);
    }
    body
}

/// Every combination of the ways that are on: what a run of the recipe makes, with ticks to
/// leave combinations out.
fn makes(recipe: &Recipe) -> El {
    let all = recipe.all_combinations();
    let made = recipe.combinations().len();
    let mut body = col()
        .key("recipe-makes")
        .gap(10.)
        .w_full()
        .px(22.)
        .py(20.)
        .child(strong("What a run makes", 15., ink()))
        .child(help(match (made, all.len()) {
            (1, 1) => "One result for each scan, named after the recipe.".to_owned(),
            (m, n) if m == n => {
                format!("{m} results for each scan, one for each combination of ways.")
            }
            (m, n) => format!("{m} of {n} combinations, for each scan."),
        }));
    if all.len() > 1 {
        for combination in &all {
            let identity = recipe.identity(combination);
            let left_out = recipe.left_out.contains(&identity);
            let name = recipe.name(combination);
            body = body.child(toggle(
                &format!("combination-{}", identity.join("-")),
                &name,
                !left_out,
                true,
                move |s, tx| {
                    s.dispatch(act(RecipeAction::LeaveOut(identity.clone(), !left_out)), tx)
                },
            ));
        }
    }
    body = body.child(separator()).child(help(
        "Each scan's recipe is chosen on the Scans page, where a run says how much of each scan to \
         make and how far through the recipe to go.",
    ));
    col()
        .w(300.)
        .h_full()
        .min_h(0.)
        .fill(paper())
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(body)
}

/// A step's Keep output, moves and removal.
fn step_controls(step: &RecipeStep, first: bool, last: bool) -> El {
    let id = step.id.clone();
    row()
        .gap(4.)
        .items_center()
        .child(
            toggle(
                &format!("step-keep-{id}"),
                "Keep output",
                step.keep,
                true,
                {
                    let id = id.clone();
                    let keep = !step.keep;
                    move |s, tx| s.dispatch(act(RecipeAction::Keep(id.clone(), keep)), tx)
                },
            )
            .w(118.),
        )
        .child(icon_button(
            &format!("step-up-{id}"),
            "Move up",
            Icon::Up,
            !first,
            {
                let id = id.clone();
                move |s, tx| s.dispatch(act(RecipeAction::Move(id.clone(), true)), tx)
            },
        ))
        .child(icon_button(
            &format!("step-down-{id}"),
            "Move down",
            Icon::Down,
            !last,
            {
                let id = id.clone();
                move |s, tx| s.dispatch(act(RecipeAction::Move(id.clone(), false)), tx)
            },
        ))
        .child(icon_button(
            &format!("step-remove-{id}"),
            "Remove step",
            Icon::Remove,
            true,
            move |s, tx| s.dispatch(act(RecipeAction::Remove(id.clone())), tx),
        ))
}
