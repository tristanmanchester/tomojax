//! Explore's output choices use the worker's format and option descriptions.
use super::{controls::*, model::*, tokens::*};
use crate::{
    AppState,
    protocol::{ExportFormat, Parameter, Product},
};
use rune::{El, TextEdit, col, el};
use serde_json::Value;

/// The menu of formats, opened from the format button beside the save action.
pub(super) const FORMAT_MENU: &str = "export-format";

/// Where an interchange format writes and its options. A TomoJAX result needs neither: its
/// action asks where to save it.
pub(super) fn form(state: &AppState) -> Option<El> {
    let selected = state.active_export_format();
    let format = state.interchange_format()?;
    let mut body = col().gap(8.);
    let path = state
        .ui
        .export_path
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned());
    body = body.child(
        action_button(
            "export-path",
            path.as_deref().unwrap_or("Choose destination…"),
            false,
            true,
            UiAction::Export(selected.into()),
        )
        .w_full(),
    );
    if let Some(Product::Validated { details }) = &state.model.validation.plan
        && state.export_plan_current()
    {
        let files = &details["files"];
        let count = files["count"].as_u64().unwrap_or_default();
        let bytes = details["payload_bytes"].as_u64().unwrap_or_default();
        body = body.child(property(
            "Writes",
            format!(
                "{} · {}",
                crate::wording::plural(count, "file"),
                super::files::file_size(bytes)
            ),
        ));
        if let Some(first) = files["first"].as_str() {
            body = body.child(help(first).wrap());
        }
        if let Some(carries) = details["carries"].as_str() {
            body = body.child(help(carries).wrap());
        }
    } else if path.is_some() {
        let message = issue_message(state, format);
        body = body.child(help(message).wrap());
    }
    let mask = state.model.active().is_some_and(|a| a.mask);
    for field in format.fields(&state.catalog, mask) {
        body = body.child(option(state, &field));
    }
    Some(section(&format!("Save as {}", format.name), body))
}

/// One export option: a menu when its values are a known set, otherwise a text field.
fn option(state: &AppState, field: &Parameter) -> El {
    let key = &field.name;
    let name = crate::wording::label("Export", key);
    let help = crate::wording::field("Export", key).map_or(field.description.as_str(), |f| f.help);
    let content = col().gap(4.).child(label(&name, 11., muted()));
    if let Some(values) = known_values(state, field) {
        return content.child(option_menu(state, key, &values).help(help));
    }
    match key.as_str() {
        "crop" => {
            return content
                .child(crop(state, &name))
                .child(super::controls::help(help));
        }
        "range" => {
            return content
                .child(range(state, &name))
                .child(super::controls::help(help));
        }
        _ => {}
    }
    let fallback = TextEdit::default();
    let edit = state.ui.export_edits.get(key).unwrap_or(&fallback);
    let hint = field
        .default
        .as_ref()
        .filter(|v| !v.is_null())
        .map_or_else(|| "Automatic".into(), ToString::to_string);
    let editor = input_hint(&format!("export-{key}"), edit, &name, "", &hint, {
        let key = key.clone();
        move |s| s.ui.export_edits.entry(key.clone()).or_default()
    })
    .help(help);
    content.child(editor)
}

/// A number field of the export options, kept under `key`.
fn number_field(state: &AppState, key: String, title: &str, hint: &str) -> El {
    let fallback = TextEdit::default();
    let edit = state.ui.export_edits.get(&key).unwrap_or(&fallback);
    input_hint(
        &format!("export-{}", key.replace('/', "-")),
        edit,
        title,
        "",
        hint,
        move |s| s.ui.export_edits.entry(key.clone()).or_default(),
    )
}

/// What to keep of each axis: from one index up to, not including, another. A blank keeps
/// the axis to that end.
fn crop(state: &AppState, name: &str) -> El {
    let asset = state.model.active();
    let axes: [&str; 3] = match asset.map(|a| a.export) {
        Some(Export::Volume) => ["z", "y", "x"],
        _ => ["view", "v", "u"],
    };
    let mut rows = col().gap(6.).w_full();
    for (place, axis) in axes.iter().enumerate() {
        let length = asset.and_then(|a| a.shape.get(place)).copied();
        rows = rows.child(
            rune::row()
                .gap(8.)
                .items_center()
                .w_full()
                .child(number(*axis, 11.5, ink()).w(36.))
                .child(
                    number_field(
                        state,
                        format!("crop/{place}/from"),
                        &format!("{name} {axis} from"),
                        "0",
                    )
                    .grow(1.)
                    .min_w(0.),
                )
                .child(label("to", 11.5, muted()))
                .child(
                    number_field(
                        state,
                        format!("crop/{place}/to"),
                        &format!("{name} {axis} to"),
                        &length.map_or_else(|| "end".into(), |n| n.to_string()),
                    )
                    .grow(1.)
                    .min_w(0.),
                ),
        );
    }
    rows
}

/// The values the format's range spans, low to high.
fn range(state: &AppState, name: &str) -> El {
    rune::row()
        .gap(8.)
        .items_center()
        .w_full()
        .child(
            number_field(state, "range/low".into(), &format!("{name} low"), "Low")
                .grow(1.)
                .min_w(0.),
        )
        .child(label("to", 11.5, muted()))
        .child(
            number_field(state, "range/high".into(), &format!("{name} high"), "High")
                .grow(1.)
                .min_w(0.),
        )
}

/// An option's values and their names when they are a known set, with "Automatic"
/// first for the default: number formats, on/off, and the axes of the result.
fn known_values(state: &AppState, field: &Parameter) -> Option<Vec<(String, String)>> {
    let schemas = field.schema["anyOf"].as_array();
    let accepts = |ty: &str| {
        field.schema["type"] == ty || schemas.is_some_and(|s| s.iter().any(|t| t["type"] == ty))
    };
    let values: Vec<String> = if !field.choices.is_empty() {
        field
            .choices
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect()
    } else if accepts("boolean") {
        vec!["true".into(), "false".into()]
    } else if field.name == "axis" {
        let axes: &[&str] = match state.model.active().map(|a| a.export) {
            Some(Export::Volume) => &["z", "y", "x"],
            _ => &["view", "v", "u"],
        };
        axes.iter().map(|&a| a.to_owned()).collect()
    } else {
        return None;
    };
    let named = values.into_iter().map(|value| {
        let name = match value.as_str() {
            "true" => "On".to_owned(),
            "false" => "Off".to_owned(),
            v => crate::wording::choice(&field.name, v)
                .unwrap_or(v)
                .to_owned(),
        };
        (value, name)
    });
    Some(
        std::iter::once((String::new(), "Automatic".to_owned()))
            .chain(named)
            .collect(),
    )
}

fn option_menu(state: &AppState, key: &str, values: &[(String, String)]) -> El {
    let menu = format!("export-{key}");
    let open = state.ui.choice_menu.as_deref() == Some(menu.as_str());
    let current = state.ui.export_edits.get(key).map_or("", |e| e.text.trim());
    let title = values
        .iter()
        .find(|(value, _)| value == current)
        .map_or(current, |(_, name)| name.as_str());
    let mut picker = col().gap(3.).w_full().child(
        button(&menu, title, false, true, {
            let menu = menu.clone();
            move |s, _| s.ui.choice_menu = (!open).then(|| menu.clone())
        })
        .w_full()
        .justify_between()
        .child(icon(Icon::Down, 14., muted())),
    );
    if open {
        for (value, name) in values {
            let (key, value) = (key.to_owned(), value.clone());
            picker = picker.child(menu_option(
                &format!("{menu}-{value}"),
                name,
                value == current,
                move |s, _| {
                    s.ui.export_edits.insert(key.clone(), TextEdit::new(&value));
                    s.ui.choice_menu = None;
                },
            ));
        }
    }
    picker
}

/// The first problem with the export settings, named by the option's label.
fn issue_message(state: &AppState, format: &ExportFormat) -> String {
    let validation = &state.model.validation;
    let mask = state.model.active().is_some_and(|a| a.mask);
    let shown = format.fields(&state.catalog, mask);
    validation.issues.first().map_or_else(
        || validation.message.clone(),
        |issue| {
            let root = issue.path.split(['.', '[']).next().unwrap_or_default();
            if shown.iter().any(|field| field.name == root) {
                format!(
                    "{}: {}",
                    crate::wording::label("Export", root),
                    issue.message
                )
            } else {
                issue.message.clone()
            }
        },
    )
}

/// A format as the save action names it.
fn format_title(format: &str) -> &str {
    match format {
        "nxs" => "TomoJAX result (.nxs)",
        "array" => "NumPy arrays (.npy)",
        name => name,
    }
}

/// The chosen format, beside the save action so the choice is always in view. Arrays have
/// one format and no choice, and with nothing to save there is none to make.
pub(super) fn format_choice(state: &AppState) -> El {
    let selected = state.active_export_format();
    if matches!(selected, "array" | "") {
        return el();
    }
    let open = state.ui.choice_menu.as_deref() == Some(FORMAT_MENU);
    rune::row()
        .gap(10.)
        .items_center()
        .w_full()
        .child(label("Save as", 11.5, muted()))
        .child(
            button(
                FORMAT_MENU,
                format_title(selected),
                false,
                true,
                move |s, _| {
                    s.ui.choice_menu = (!open).then(|| FORMAT_MENU.into());
                },
            )
            .grow(1.)
            .min_w(0.)
            .justify_between()
            .child(icon(Icon::Down, 14., muted())),
        )
}

/// Every format the shown data can be saved in, above the format button, each saying what
/// it writes.
pub(super) fn format_menu(state: &AppState) -> El {
    let selected = state.active_export_format();
    let spatial = state
        .model
        .active()
        .is_some_and(|a| a.export == Export::Volume);
    let mut menu = super::topbar::popover(
        &format!("{FORMAT_MENU}-choices"),
        FORMAT_MENU,
        300.,
        "menu",
        "Save as",
    )
    .anchored(FORMAT_MENU, rune::Side::Top, rune::Align::End, 6.);
    let choices = std::iter::once((
        "nxs",
        "One .nxs file with the full record; opens again in Studio".to_owned(),
    ))
    .chain(
        state
            .catalog
            .export_formats
            .iter()
            .filter(|f| spatial || !f.spatial_only)
            .map(|f| (f.name.as_str(), writes(f))),
    );
    for (key, detail) in choices {
        let action = UiAction::SetExportFormat(key.into());
        menu = menu.child(
            super::topbar::menu_item(
                &format!("{FORMAT_MENU}-{key}"),
                format_title(key),
                Some(&detail),
                move |s, tx| s.dispatch(action.clone(), tx),
            )
            .role("menuitemradio")
            .checked(key == selected)
            .fill(if key == selected {
                sage()
            } else {
                rune::Color::TRANSPARENT
            }),
        );
    }
    menu
}

/// What a format writes, in words: "One .ome.tif file", "A folder of files".
fn writes(format: &ExportFormat) -> String {
    let ending = format.suffixes.first();
    match (format.layout.as_str(), ending) {
        ("file", Some(ending)) => format!("One {ending} file"),
        ("group", Some(ending)) => format!("A {ending} file with its data beside it"),
        ("directory", Some(ending)) => format!("A {ending} folder"),
        ("directory", None) => "A folder of files".into(),
        _ => "Files".into(),
    }
}

pub(super) fn submit(state: &AppState) -> El {
    let format = state.active_export_format();
    let operation = match format {
        "nxs" => "save",
        "array" => "export_array",
        _ => "export",
    };
    let (base, ready, action) = state.queue_action(operation);
    let resources = state.job_resources(operation);
    let title = super::resources::queue_label(
        base,
        &action,
        resources.as_ref().ok().and_then(Option::as_ref),
    );
    action_button_icon(
        "export-result",
        &title,
        Icon::Export,
        true,
        ready && resources.is_ok(),
        action,
    )
    .w_full()
    .h(40.)
}
