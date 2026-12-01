//! A step's ways, side by side: each with its switch, name and settings, and the controls to
//! add a way, add Skip, or give one setting several values.
use rune::{El, TextEdit, col, row};
use serde_json::{Value, json};
use studio_core::recipe::{Doing, RecipeStep, Way};

use super::super::{
    chip::{bare_switch, chip},
    controls::*,
    model::UiAction,
    tokens::*,
};
use super::act;
use crate::AppState;
use crate::app::recipes::{RecipeAction, definition, set_by_run, text_of};

pub(super) fn ways(state: &AppState, step: &RecipeStep) -> El {
    let mut ways = row()
        .key(format!("ways-{}", step.id))
        .gap(10.)
        .flex_wrap()
        .w_full();
    for way in &step.ways {
        ways = ways.child(way_card(state, step, way));
    }
    let skip = step.ways.iter().any(|w| w.doing == Doing::Skip);
    let id = step.id.clone();
    col().gap(10.).w_full().child(ways).child(
        row()
            .gap(8.)
            .child(action_button_icon(
                &format!("add-way-{id}"),
                "Add another way",
                Icon::Add,
                false,
                true,
                act(RecipeAction::AddWay(id.clone())),
            ))
            .child(action_button(
                &format!("add-skip-{id}"),
                "Add skipping it as a way",
                false,
                !skip,
                act(RecipeAction::AddSkip(id.clone())),
            )),
    )
}

fn way_card(state: &AppState, step: &RecipeStep, way: &Way) -> El {
    let (step_id, way_id) = (step.id.clone(), way.id.clone());
    let several = step.ways.len() > 1;
    let mut head = row().gap(8.).items_center().w_full();
    if several {
        head = head.child(bare_switch(
            &format!("way-on-{way_id}"),
            "Use this way",
            way.on,
            {
                let (s_id, w_id, on) = (step_id.clone(), way_id.clone(), !way.on);
                move |s, tx| {
                    s.dispatch(
                        act(RecipeAction::SwitchWay(s_id.clone(), w_id.clone(), on)),
                        tx,
                    )
                }
            },
        ));
    }
    let shown = state
        .ui
        .recipe
        .way_names
        .get(&way.id)
        .cloned()
        .unwrap_or_else(|| TextEdit::new(&way.name));
    let name = way.name.clone();
    let key = way.id.clone();
    head = head.child(
        input(
            &format!("way-name-{way_id}"),
            &shown,
            "Way name",
            "",
            move |s| {
                s.ui.recipe
                    .way_names
                    .entry(key.clone())
                    .or_insert_with(|| TextEdit::new(&name))
            },
        )
        .grow(1.)
        .min_w(0.),
    );
    if several {
        head = head.child(icon_button(
            &format!("way-remove-{way_id}"),
            "Remove this way",
            Icon::Remove,
            true,
            {
                let (s_id, w_id) = (step_id.clone(), way_id.clone());
                move |s, tx| {
                    s.dispatch(act(RecipeAction::RemoveWay(s_id.clone(), w_id.clone())), tx)
                }
            },
        ));
    }
    let mut card = col()
        .key(format!("way-{way_id}"))
        .gap(10.)
        .padding(12.)
        .radius(8.)
        .w(330.)
        .fill(if way.on { background() } else { panel() })
        .border(1., line())
        .child(head);
    match &way.doing {
        Doing::Skip => {
            card = card.child(help("The step is left out of the results made this way."));
        }
        Doing::Settings(settings) => {
            for field in fields(state, &step.operation) {
                card = card.child(setting(state, step, way, settings, &field));
            }
        }
    }
    card
}

/// The settings a way shows: the step's schema fields that are a single value, without
/// those a run sets itself or a form keeps among its advanced settings.
fn fields(state: &AppState, operation: &str) -> Vec<String> {
    state
        .catalog
        .parameters(definition(operation))
        .into_iter()
        .filter(|p| !set_by_run(operation, &p.name) && !crate::forms::advanced(&p.name))
        .filter(|p| {
            let schema = crate::forms::scalar_schema(&p.schema);
            p.name == "fit"
                || !p.choices.is_empty()
                || schema.get("enum").is_some()
                || matches!(
                    schema.get("type").and_then(Value::as_str),
                    Some("integer" | "number" | "string" | "boolean")
                )
        })
        .map(|p| p.name)
        .collect()
}

/// One setting of one way, and the action that sets it.
struct Setting<'a> {
    step: &'a RecipeStep,
    way: &'a Way,
    field: &'a str,
    current: Value,
}

impl Setting<'_> {
    fn set(&self, value: Value) -> UiAction {
        act(RecipeAction::Set {
            step: self.step.id.clone(),
            way: self.way.id.clone(),
            field: self.field.to_owned(),
            value,
        })
    }

    fn key(&self, part: &str) -> String {
        format!("{}-{}{part}", self.way.id, self.field)
    }
}

fn setting(state: &AppState, step: &RecipeStep, way: &Way, settings: &Value, field: &str) -> El {
    let operation = &step.operation;
    let title = crate::wording::label(definition(operation), field);
    let schema = state.field_schema(operation, field);
    let scalar = crate::forms::scalar_schema(&schema);
    let setting = Setting {
        step,
        way,
        field,
        current: settings.get(field).cloned().unwrap_or(Value::Null),
    };
    let body = col().gap(6.).w_full().child(label(&title, 11.5, muted()));
    if field == "fit" {
        return body.child(fit_parts(&setting));
    }
    let mut options: Vec<Value> = schema
        .get("x-choices")
        .or_else(|| scalar.get("enum"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if scalar.get("type").and_then(Value::as_str) == Some("boolean") {
        options = vec![json!(true), json!(false)];
    }
    if !options.is_empty() {
        return body.child(choices(&setting, options));
    }
    let numeric = matches!(
        scalar.get("type").and_then(Value::as_str),
        Some("integer" | "number")
    );
    let unit =
        crate::ui::unit_name(schema.get("x-unit").and_then(Value::as_str).unwrap_or("")).to_owned();
    typed(state, &setting, body, &title, &unit, numeric)
}

/// What Align fits: any of the named parts; none leaves the geometry as read.
fn fit_parts(setting: &Setting<'_>) -> El {
    let parts: Vec<String> = match &setting.current {
        Value::String(one) => vec![one.clone()],
        Value::Array(many) => many.iter().map(text_of).collect(),
        _ => vec![],
    };
    let mut choices = col().gap(2.).w_full();
    for (value, name) in crate::wording::choices("fit") {
        let on = parts.iter().any(|p| p == value);
        let mut next: Vec<String> = parts.iter().filter(|p| *p != value).cloned().collect();
        if !on {
            next.push(value.to_owned());
        }
        let action = setting.set(match next.as_slice() {
            [] => json!([]),
            [one] => json!(one),
            many => json!(many),
        });
        choices = choices.child(toggle(
            &format!("fit-{}-{value}", setting.way.id),
            name,
            on,
            true,
            move |s, tx| s.dispatch(action.clone(), tx),
        ));
    }
    choices
}

/// A setting with named values: the default, then each value.
fn choices(setting: &Setting<'_>, options: Vec<Value>) -> El {
    let default = setting.set(Value::Null);
    let mut choices = row().gap(4.).flex_wrap().w_full().child(chip(
        &setting.key("-default"),
        "Default",
        setting.current.is_null(),
        move |s, tx| s.dispatch(default.clone(), tx),
    ));
    for option in options {
        let text = text_of(&option);
        let name = match &option {
            Value::Bool(true) => "Yes".to_owned(),
            Value::Bool(false) => "No".to_owned(),
            _ => crate::wording::choice(setting.field, &text)
                .map_or_else(|| text.clone(), str::to_owned),
        };
        let action = setting.set(option.clone());
        choices = choices.child(chip(
            &setting.key(&format!("-{text}")),
            &name,
            setting.current == option,
            move |s, tx| s.dispatch(action.clone(), tx),
        ));
    }
    choices
}

/// A typed setting, and for a number, Vary to give it several values.
fn typed(
    state: &AppState,
    setting: &Setting<'_>,
    mut body: El,
    title: &str,
    unit: &str,
    numeric: bool,
) -> El {
    let (way, field) = (setting.way, setting.field);
    let key = (way.id.clone(), field.to_owned());
    let initial = text_of(&setting.current);
    let shown = state
        .ui
        .recipe
        .fields
        .get(&key)
        .cloned()
        .unwrap_or_else(|| TextEdit::new(&initial));
    let mut line = row().gap(6.).items_center().w_full().child(
        input_hint(&setting.key(""), &shown, title, unit, "Default", move |s| {
            s.ui.recipe
                .fields
                .entry(key.clone())
                .or_insert_with(|| TextEdit::new(&initial))
        })
        .grow(1.)
        .min_w(0.),
    );
    let varying = state
        .ui
        .recipe
        .varying
        .as_ref()
        .is_some_and(|(s, w, f)| *s == setting.step.id && *w == way.id && f == field);
    if !varying && numeric {
        let vary = act(RecipeAction::Vary(
            setting.step.id.clone(),
            way.id.clone(),
            field.to_owned(),
        ));
        line = line.child(button(
            &format!("vary-{}-{field}", way.id),
            "Vary",
            false,
            true,
            move |s, tx| s.dispatch(vary.clone(), tx),
        ));
    }
    body = body.child(line);
    if varying {
        body = body
            .child(
                input(
                    "vary-values",
                    &state.ui.recipe.vary_values,
                    "Values, separated by commas",
                    "",
                    |s| &mut s.ui.recipe.vary_values,
                )
                .w_full(),
            )
            .child(
                row()
                    .gap(6.)
                    .child(action_button(
                        "vary-apply",
                        "Make one way per value",
                        true,
                        true,
                        act(RecipeAction::ApplyVary),
                    ))
                    .child(quiet_button("vary-cancel", "Cancel", false, |s, _| {
                        s.ui.recipe.varying = None
                    })),
            );
    }
    body
}
