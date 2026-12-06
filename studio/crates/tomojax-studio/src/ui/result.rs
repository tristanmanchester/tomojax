//! A result's own panel: what it is, what made it, read from the result's record, and what
//! to do next with it.
use rune::{El, col, row};
use serde_json::Value;
use studio_core::recipe::record::Record;

use super::controls::*;
use super::model::*;
use super::tokens::*;
use crate::AppState;
use crate::app::scans::{RunAction, step_title};
use crate::project::Asset;

fn act(action: RunAction) -> UiAction {
    UiAction::Run(action)
}

/// The panel at the top of a result's inspector.
pub(crate) fn panel(state: &AppState, result: &Asset) -> El {
    let Some(record) = &result.made else {
        return rune::el();
    };
    let size = crate::app::result::result_size(result);
    let mut body = col()
        .key("result-panel")
        .gap(18.)
        .w_full()
        .child(section("This result", facts(state, result, record, size)));
    // The full record lists every step with its settings, so it takes the short list's place.
    body = if state.ui.result_record_open {
        body.child(everything(state, result, record))
    } else {
        body.child(section("Settings that made it", settings(record)))
    };
    body = body.child(
        quiet_button(
            "result-record",
            if state.ui.result_record_open {
                "Hide the full record"
            } else {
                "View everything that made this"
            },
            false,
            |s, _| s.ui.result_record_open = !s.ui.result_record_open,
        )
        .w_full(),
    );
    // A result made in another project is described by its record; its scan is not here
    // to run again.
    if state.result_scan(result).is_none() {
        return body.child(
            help(format!(
                "Made from {}, which is not in this project. Open that scan's project to run it again or use its settings.",
                record.source.name
            ))
            .key("result-from-elsewhere"),
        );
    }
    if !record.extent.is_whole() {
        body = body.child(whole_scan(state, result));
    }
    body.child(actions(state, result, size))
}

fn facts(state: &AppState, result: &Asset, record: &Record, size: Option<u64>) -> El {
    let scan = state.result_scan(result);
    let rows = state
        .scan_results(scan.unwrap_or(result))
        .into_iter()
        .find(|r| r.asset.as_deref() == Some(result.id.as_str()));
    let made = match record.took {
        Some(ms) => format!(
            "{}, in {}",
            super::when(result.created),
            super::time_left(ms as f64 / 1000.)
        ),
        None => super::when(result.created),
    };
    let mut facts = col()
        .gap(8.)
        .w_full()
        .child(fact(
            "How much",
            record.extent.words(rows.as_ref().is_some_and(|r| r.rows)),
        ))
        .child(fact(
            "How far",
            rows.as_ref().map_or_else(
                || crate::app::scans::WHOLE_RECIPE.into(),
                crate::app::scans::how_far,
            ),
        ))
        .child(property("Made", made));
    if let Some(on) = where_it_ran(record) {
        facts = facts.child(fact("On", on));
    }
    if let Some(size) = size {
        facts = facts.child(property("Size", super::files::file_size(size)));
    }
    facts
}

/// A fact told in words, set as text rather than as a number.
fn fact(title: &str, value: impl Into<String>) -> El {
    let value = value.into();
    row()
        .w_full()
        .gap(10.)
        .justify_between()
        .items_center()
        .child(label(title, 11., muted()))
        .child(
            label(value.clone(), 11.5, ink())
                .min_w(0.)
                .shrink()
                .truncate()
                .help(value),
        )
}

/// Where a run happened, in words: the Slurm partition and GPUs, or the devices it used.
fn where_it_ran(record: &Record) -> Option<String> {
    if let Some(resources) = &record.resources {
        let mut parts = vec![];
        if let Some(partition) = &resources.partition {
            parts.push(partition.clone());
        }
        match resources.gpus {
            Some(1) => parts.push("1 GPU".into()),
            Some(n) => parts.push(format!("{n} GPUs")),
            None => {}
        }
        if !parts.is_empty() {
            return Some(parts.join(" · "));
        }
    }
    match record.devices.len() {
        0 => None,
        1 => Some(crate::ui::device_name(&record.devices[0])),
        n => Some(format!("{n} devices")),
    }
}

/// Each step the result went through and the way it was done.
fn settings(record: &Record) -> El {
    let mut list = col().gap(8.).w_full();
    for step in &record.steps {
        let way = if step.settings.is_null() {
            "Skipped".to_owned()
        } else {
            step.way.clone()
        };
        list = list.child(fact(&step_title(&step.operation), way));
    }
    list
}

/// The whole record: every setting of every step, what was found, the versions, where and
/// when it ran, and the file.
fn everything(state: &AppState, result: &Asset, record: &Record) -> El {
    let mut body = col().key("result-everything").gap(14.).w_full();
    for (place, step) in record.steps.iter().enumerate() {
        let mut lines = col().gap(6.).w_full();
        match &step.settings {
            Value::Null => lines = lines.child(help("Skipped in this result.")),
            Value::Object(fields) if fields.is_empty() => {
                lines = lines.child(help("TomoJAX's own choices for this scan."));
            }
            Value::Object(fields) => {
                for (field, value) in fields.iter().filter(|(_, v)| **v != Value::Bool(false)) {
                    let (name, value) =
                        crate::ui::recipes::setting_words(&step.operation, field, value);
                    lines = lines.child(if value.is_empty() {
                        label(name, 11.5, ink())
                    } else {
                        fact(&name, value)
                    });
                }
            }
            other => lines = lines.child(property_wrap("Settings", plain(other))),
        }
        body = body.child(
            col()
                .gap(6.)
                .w_full()
                .child(strong(
                    format!(
                        "{} {} · {}",
                        place + 1,
                        step_title(&step.operation),
                        step.way
                    ),
                    12.,
                    ink(),
                ))
                .child(lines),
        );
    }
    let detector = state
        .result_scan(result)
        .and_then(crate::app::scan_facts::detector_columns);
    let found = found_lines(&record.found, detector);
    if !found.is_empty() {
        let mut lines = col().gap(6.).w_full();
        for (name, value) in found {
            lines = lines.child(property(&name, value));
        }
        body = body.child(section("Found for this scan", lines));
    }
    let mut when = col().gap(6.).w_full();
    if let Some(started) = record.started {
        when = when.child(property("Started", super::when(started)));
    }
    if let Some(ms) = record.took {
        when = when.child(property("Took", super::time_left(ms as f64 / 1000.)));
    }
    if let Some(on) = where_it_ran(record) {
        when = when.child(property("On", on));
    }
    if let Some(version) = record.versions["tomojax"].as_str() {
        when = when.child(property("TomoJAX", version));
    }
    if let Some(project) = &state.project {
        when = when.child(property_wrap(
            "File",
            project
                .resolve(&result.path)
                .lexical()
                .display()
                .to_string(),
        ));
    }
    body.child(section("Where and when", when))
}

/// What the run found, as lines to read: each value by the name of what it measures. A fit
/// reports a global like the centre as `{"value", "change"}` under its group; the value is
/// what was found. The centre is told as the detector column it sits at when the scan's
/// detector is known (`(columns, pitch)`), as the scan's heading tells it.
pub(crate) fn found_lines(found: &Value, detector: Option<(usize, f64)>) -> Vec<(String, String)> {
    fn walk(
        name: &str,
        value: &Value,
        detector: Option<(usize, f64)>,
        out: &mut Vec<(String, String)>,
    ) {
        match value {
            Value::Object(fields) if fields.contains_key("value") => {
                walk(name, &fields["value"], detector, out)
            }
            Value::Object(fields) => {
                for (key, value) in fields {
                    walk(key, value, detector, out);
                }
            }
            Value::Number(n) if name == "center" => {
                let offset = n.as_f64().unwrap_or_default();
                out.push(match detector {
                    Some((columns, pitch)) => (
                        "Centre of rotation".into(),
                        format!(
                            "column {}",
                            super::column((columns as f64 - 1.) / 2. - offset / pitch)
                        ),
                    ),
                    None => (
                        "Centre of rotation, from the detector's middle".into(),
                        plain(value),
                    ),
                });
            }
            Value::Number(_) | Value::String(_) | Value::Bool(_) => {
                out.push((words(name), plain(value)))
            }
            _ => {}
        }
    }
    let mut out = vec![];
    for summary in found
        .as_object()
        .into_iter()
        .flat_map(|by_line| by_line.values())
    {
        walk("", summary, detector, &mut out);
    }
    out
}

/// A setting's name as words: `max_iterations` reads "Max iterations".
fn words(name: &str) -> String {
    let spaced = name.replace('_', " ");
    let mut chars = spaced.chars();
    chars
        .next()
        .map(|c| c.to_uppercase().chain(chars).collect())
        .unwrap_or_default()
}

/// A value without JSON's quotes and brackets where it has none of its own.
fn plain(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Number(n) => n
            .as_f64()
            .map_or_else(|| n.to_string(), super::compact_number),
        Value::Array(items) => items.iter().map(plain).collect::<Vec<_>>().join(", "),
        other => other.to_string(),
    }
}

/// For a trial: what the whole scan like it costs, and the button that runs it.
fn whole_scan(state: &AppState, result: &Asset) -> El {
    let (took, writes) = state.whole_like_cost(&result.id);
    let cost = match (took, writes) {
        (Some(ms), Some(writes)) => format!(
            "The whole scan with these settings takes about {} and writes {}.",
            super::time_left(ms as f64 / 1000.),
            writes.words()
        ),
        (None, Some(writes)) => format!(
            "The whole scan with these settings writes {}.",
            writes.words()
        ),
        _ => "Runs the whole scan with exactly these settings.".to_owned(),
    };
    let id = result.id.clone();
    col()
        .key("whole-scan")
        .gap(10.)
        .w_full()
        .padding(14.)
        .radius(8.)
        .fill(sage())
        .child(label(cost, 12., ink()).wrap())
        .child(
            button(
                "run-whole-like",
                "Run the whole scan like this",
                true,
                true,
                move |s, tx| s.dispatch(act(RunAction::WholeLike(id.clone())), tx),
            )
            .w_full(),
        )
}

fn actions(state: &AppState, result: &Asset, size: Option<u64>) -> El {
    let id = result.id.clone();
    let delete = match size {
        Some(size) => format!("Delete · {}", super::files::file_size(size)),
        None => "Delete".to_owned(),
    };
    let mut actions = col().gap(8.).w_full().child(
        button(
            "adopt-settings",
            "Use these settings as the recipe",
            false,
            true,
            {
                let id = id.clone();
                move |s, tx| s.dispatch(act(RunAction::AdoptSettings(id.clone())), tx)
            },
        )
        .w_full(),
    );
    if state.ui.confirm_remove.as_deref() == Some(result.id.as_str()) {
        return actions.child(
            col()
                .key("confirm-delete")
                .role("alertdialog")
                .gap(8.)
                .w_full()
                .child(
                    label(
                        format!(
                            "Delete {} and its file? This cannot be undone.",
                            result.name
                        ),
                        12.,
                        ink(),
                    )
                    .wrap(),
                )
                .child(
                    row()
                        .gap(8.)
                        .child(
                            button("delete-result", "Delete", true, true, {
                                let id = id.clone();
                                move |s, tx| s.dispatch(act(RunAction::Delete(id.clone())), tx)
                            })
                            .grow(1.),
                        )
                        .child(
                            quiet_button("keep-result", "Keep it", false, |s, tx| {
                                s.dispatch(act(RunAction::AskDelete(None)), tx)
                            })
                            .grow(1.),
                        ),
                ),
        );
    }
    actions = actions.child(
        quiet_button("ask-delete-result", &delete, false, move |s, tx| {
            s.dispatch(act(RunAction::AskDelete(Some(id.clone()))), tx)
        })
        .w_full(),
    );
    actions
}
