//! A step's ways as a table to compare them: a column for each way, a row for each setting,
//! and the controls to add a way, add Skip, or give one setting several values.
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

/// The width of the column that names each setting.
const LABELS: f32 = 128.;

/// A step's ways as a table to compare: a column for each way, a row for each setting. Only
/// the settings some way sets are shown until all are asked for; a row whose ways differ is
/// marked, as that is where the results will differ.
pub(super) fn ways(state: &AppState, step: &RecipeStep) -> El {
    let all = fields(state, &step.operation);
    let showing_all = state.ui.recipe.all_settings.contains(&step.id);
    let set = |field: &str| {
        step.ways.iter().any(|w| match &w.doing {
            Doing::Settings(v) => v.get(field).is_some_and(|v| !v.is_null()),
            Doing::Skip => false,
        })
    };
    // The step's main choice stays in view even at its default.
    let main = ["fit", "method"];
    let shown: Vec<&String> = all
        .iter()
        .filter(|f| showing_all || set(f) || main.contains(&f.as_str()))
        .collect();
    let mut table = col()
        .key(format!("ways-{}", step.id))
        .w_full()
        .radius(8.)
        .border(1., line())
        .fill(background())
        .child(header(state, step));
    for field in &shown {
        table = table
            .child(separator())
            .child(setting_row(state, step, field));
    }
    let id = step.id.clone();
    let hidden = all.len() - shown.len();
    let more = if showing_all {
        "Show only the settings in use".to_owned()
    } else if all.len() == 1 {
        "Show its setting".to_owned()
    } else {
        format!("Show all {} settings", all.len())
    };
    let skip = step.ways.iter().any(|w| w.doing == Doing::Skip);
    let mut actions = row().gap(8.).items_center().w_full();
    if hidden > 0 || showing_all {
        let toggle_id = id.clone();
        actions = actions.child(quiet_button(
            &format!("all-settings-{id}"),
            &more,
            false,
            move |s, _| {
                if !s.ui.recipe.all_settings.remove(&toggle_id) {
                    s.ui.recipe.all_settings.insert(toggle_id.clone());
                }
            },
        ));
    }
    actions = actions
        .child(rune::el().grow(1.))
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
            "Add a way that skips it",
            false,
            !skip,
            act(RecipeAction::AddSkip(id.clone())),
        ));
    let mut body = col().gap(10.).w_full();
    if let Some(note) = state
        .shown_recipe()
        .and_then(|r| same_ways_note(r, Some(&step.id)))
    {
        body = body.child(note);
    }
    body.child(table).child(actions)
}

/// Ways that do the same, which a run would make the same result from twice, in words.
pub(crate) fn same_ways_note(
    recipe: &studio_core::recipe::Recipe,
    step: Option<&str>,
) -> Option<El> {
    let same = recipe.same_ways();
    let (_, a, b) = same
        .iter()
        .find(|(s, _, _)| step.is_none_or(|id| s.id == id))?;
    Some(
        row()
            .key("same-ways")
            .role("alert")
            .gap(7.)
            .items_start()
            .w_full()
            .child(icon(Icon::Alert, 14., warning()).mt(1.))
            .child(
                label(
                    format!(
                        "{a} and {b} do the same, so a run would make the same result twice. Change one, or switch one off."
                    ),
                    11.5,
                    warning(),
                )
                .wrap()
                .grow(1.)
                .min_w(0.),
            ),
    )
}

/// The row of way names: each way's switch, name and removal.
fn header(state: &AppState, step: &RecipeStep) -> El {
    let mut head = row()
        .gap(10.)
        .items_center()
        .w_full()
        .px(12.)
        .py(10.)
        .fill(panel())
        .child(label("Ways", 11.5, muted()).w(LABELS));
    for way in &step.ways {
        head = head.child(way_head(state, step, way).w(0.).grow(1.).min_w(0.));
    }
    head
}

fn way_head(state: &AppState, step: &RecipeStep, way: &Way) -> El {
    let (step_id, way_id) = (step.id.clone(), way.id.clone());
    let several = step.ways.len() > 1;
    let mut head = row().key(format!("way-{way_id}")).gap(4.).items_center();
    if several {
        let (s_id, w_id, on) = (step_id.clone(), way_id.clone(), !way.on);
        head = head.child(bare_switch(
            &format!("way-on-{way_id}"),
            &format!("Use {}", way.name),
            way.on,
            move |s, tx| {
                s.dispatch(
                    act(RecipeAction::SwitchWay(s_id.clone(), w_id.clone(), on)),
                    tx,
                )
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
    let (name, key) = (way.name.clone(), way.id.clone());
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
        let (s_id, w_id) = (step_id, way_id.clone());
        head = head.child(
            icon_button(
                &format!("way-remove-{way_id}"),
                &format!("Remove {}", way.name),
                Icon::Remove,
                true,
                move |s, tx| {
                    s.dispatch(act(RecipeAction::RemoveWay(s_id.clone(), w_id.clone())), tx)
                },
            )
            .size(24., 28.),
        );
    }
    head
}

/// One setting across the ways: its name, marked where the ways differ, and each way's value.
fn setting_row(state: &AppState, step: &RecipeStep, field: &str) -> El {
    let values: Vec<Option<&Value>> = step
        .ways
        .iter()
        .filter(|w| w.on)
        .filter_map(|w| match &w.doing {
            Doing::Settings(v) => Some(v.get(field).filter(|v| !v.is_null())),
            Doing::Skip => None,
        })
        .collect();
    let differs = values.windows(2).any(|pair| pair[0] != pair[1]);
    let title = crate::wording::label(definition(&step.operation), field);
    let mut name = row().gap(6.).items_center().w(LABELS).pt(6.).items_start();
    if differs {
        name = name.child(status_dot(forest()).mt(5.));
    }
    name = name.child(
        if differs {
            strong(&title, 11.5, ink())
        } else {
            label(&title, 11.5, muted())
        }
        .wrap()
        .grow(1.)
        .min_w(0.),
    );
    let mut line = row()
        .key(format!("setting-{}-{field}", step.id))
        .label(if differs {
            format!("{title}, different between ways")
        } else {
            title.clone()
        })
        .gap(10.)
        .items_start()
        .w_full()
        .px(12.)
        .py(8.)
        .fill(if differs {
            sage().alpha(0.35)
        } else {
            background()
        })
        .child(name);
    for way in &step.ways {
        let cell = match &way.doing {
            Doing::Skip => label("Skipped", 11.5, muted()).pt(6.),
            Doing::Settings(settings) => setting(state, step, way, settings, field),
        };
        line = line.child(
            col()
                .grow(1.)
                .w(0.)
                .min_w(0.)
                .opacity(if way.on { 1. } else { 0.5 })
                .child(cell),
        );
    }
    line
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
    let body = col().gap(6.).w_full();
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
        let default = schema
            .get("default")
            .filter(|d| options.contains(d))
            .cloned();
        return body.child(choices(&setting, options, default));
    }
    let numeric = matches!(
        scalar.get("type").and_then(Value::as_str),
        Some("integer" | "number")
    );
    let unit =
        crate::ui::unit_name(schema.get("x-unit").and_then(Value::as_str).unwrap_or("")).to_owned();
    // The hint names what a blank setting does: the schema's default, or TomoJAX's own.
    let blank = schema
        .get("default")
        .filter(|d| !d.is_null())
        .map(text_of)
        .or_else(|| crate::wording::blank_number(definition(operation), field).map(str::to_owned))
        .map_or_else(|| "Default".to_owned(), |value| format!("Default {value}"));
    typed(state, &setting, body, &title, &unit, &blank, numeric)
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

/// A setting with named values. When TomoJAX's default is one of them, that one stands for
/// leaving the setting to TomoJAX; otherwise Default comes first.
fn choices(setting: &Setting<'_>, options: Vec<Value>, default: Option<Value>) -> El {
    let mut choices = row().gap(4.).flex_wrap().w_full();
    let chosen = if setting.current.is_null() {
        default.as_ref()
    } else {
        Some(&setting.current)
    };
    let meaning = chosen.and_then(|c| crate::wording::choice_meaning(setting.field, &text_of(c)));
    if default.is_none() {
        let unset = setting.set(Value::Null);
        choices = choices.child(chip(
            &setting.key("-default"),
            "Default",
            setting.current.is_null(),
            move |s, tx| s.dispatch(unset.clone(), tx),
        ));
    }
    for option in options {
        let is_default = default.as_ref() == Some(&option);
        let text = text_of(&option);
        let name = match &option {
            Value::Bool(true) => "Yes".to_owned(),
            Value::Bool(false) => "No".to_owned(),
            _ => crate::wording::choice(setting.field, &text)
                .map_or_else(|| text.clone(), str::to_owned),
        };
        let action = setting.set(if is_default {
            Value::Null
        } else {
            option.clone()
        });
        let chosen = setting.current == option || (is_default && setting.current.is_null());
        choices = choices.child(chip(
            &setting.key(&format!("-{text}")),
            &name,
            chosen,
            move |s, tx| s.dispatch(action.clone(), tx),
        ));
    }
    match meaning {
        Some(meaning) => col()
            .gap(6.)
            .w_full()
            .child(choices)
            .child(help(meaning).key(setting.key("-meaning"))),
        None => choices,
    }
}

/// A typed setting, and for a number, Vary to give it several values.
fn typed(
    state: &AppState,
    setting: &Setting<'_>,
    mut body: El,
    title: &str,
    unit: &str,
    blank: &str,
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
        input_hint(&setting.key(""), &shown, title, unit, blank, move |s| {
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
