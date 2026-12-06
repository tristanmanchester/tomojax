//! Contextual scientific controls driven by the engine's operation schema.
use super::{controls::*, model::*, tokens::*};
use crate::AppState;
use crate::app::validation::Phase;
use crate::protocol::Product;
use rune::{El, ScrollSpec, Shape, Side, TextEdit, canvas, col, el, row};

pub fn view(state: &AppState) -> El {
    if state.stack_question() {
        return super::stack::question(state);
    }
    let mut body = col().w_full().gap(18.);
    if let Some(asset) = state.model.active().filter(|a| a.missing) {
        body = body
            .child(help("Studio can't find this scan's file."))
            .child(
                action_button(
                    "relink-inspector",
                    "Reconnect file…",
                    true,
                    true,
                    UiAction::RelinkAsset(asset.id.clone()),
                )
                .w_full(),
            )
            .child(separator());
    }
    body = body.child(match state.ui.workspace {
        Workspace::Reconstruct => processing(state),
        Workspace::Scans | Workspace::Recipes => el(),
        Workspace::Explore => explore(state),
        Workspace::Compare => comparison(state),
        Workspace::Jobs | Workspace::Overview => el(),
    });
    frame("inspector", heading(state), body, footer(state))
}

fn processing(state: &AppState) -> El {
    if waiting_for_a_scan(state) {
        return no_scan(state);
    }
    let mut body = col().gap(18.).w_full().child(operation_selector(state));
    if state.ui.operation == "open" {
        body = body.child(import_controls(state));
    }
    body = body.children(validation_summary(state));
    let mut params = col().gap(15.);
    let mut advanced = 0;
    for parameter in &state.model.parameters {
        if !crate::forms::applies(&state.ui, &state.catalog, &parameter.name) {
            continue;
        }
        if state.advanced_parameter(parameter) {
            advanced += 1;
            if !state.ui.advanced_open {
                continue;
            }
        }
        params = params.child(parameter_field(state, parameter));
    }
    if state.model.parameters.is_empty() {
        params = params.child(help(if state.model.backend.ready {
            "No settings for this operation."
        } else {
            "Connecting to TomoJAX…"
        }));
    }
    body = body.child(params);
    if advanced > 0 {
        body = body.child(
            button(
                "advanced-settings",
                &format!(
                    "{} advanced settings ({advanced})",
                    if state.ui.advanced_open {
                        "Hide"
                    } else {
                        "Show"
                    }
                ),
                false,
                true,
                |s, _| s.ui.advanced_open = !s.ui.advanced_open,
            )
            .w_full(),
        );
    }
    if let Some(plan) = &state.model.validation.plan {
        body = body.child(separator()).child(plan_details(state, plan));
    }
    // One scan is the one on screen; only a choice of several needs counting.
    let selection = state.model.selection_count();
    if selection > 1 {
        body = body
            .child(separator())
            .child(property("Scans chosen", selection.to_string()));
    }
    body
}

/// Add files or a folder of scans, copied into the project or left where they are.
fn import_controls(state: &AppState) -> El {
    col()
        .gap(18.)
        .w_full()
        .child(
            row()
                .gap(8.)
                .child(
                    action_button(
                        "inspector-import-files",
                        "Add scans",
                        false,
                        true,
                        UiAction::ImportFiles,
                    )
                    .grow(1.),
                )
                .child(
                    action_button(
                        "inspector-import-folder",
                        "Add a folder as a series",
                        false,
                        true,
                        UiAction::ImportFolder,
                    )
                    .grow(1.),
                ),
        )
        .child(toggle(
            "copy-imports",
            "Copy the scan files into the project",
            state.ui.import_copy,
            true,
            |s, _| s.ui.import_copy = !s.ui.import_copy,
        ))
}

fn operation_selector(state: &AppState) -> El {
    let title = crate::operations::title(&state.ui.operation);
    let mut selector = col()
        .w_full()
        .gap(7.)
        .child(label("Operation", 11., muted()))
        .child(
            button("operation-selector", title, false, true, |s, _| {
                s.ui.operation_menu = !s.ui.operation_menu
            })
            .w_full()
            .justify_between()
            .child(icon(Icon::Down, 14., muted())),
        );
    if state.ui.operation_menu {
        let mut options = col().gap(3.).padding(5.);
        for group in crate::operations::GROUPS {
            options = options.child(strong(group.title, 11., muted()).px(8.).pt(8.));
            for op in group.operations {
                let id = op.id;
                options = options.child(
                    menu_option(
                        &format!("operation-{}", op.id),
                        op.title,
                        state.ui.operation == op.id,
                        move |s, tx| {
                            s.ui.operation_menu = false;
                            s.dispatch(UiAction::SetOperation(id.into()), tx);
                        },
                    )
                    .help(op.help)
                    .help_side(Side::Left),
                );
            }
        }
        selector = selector.child(
            col()
                .key("operation-menu")
                .max_h(460.)
                .w_full()
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .fill(panel())
                .radius(6.)
                .child(options),
        );
    }
    selector
}

fn parameter_field(state: &AppState, parameter: &ParameterView) -> El {
    if parameter.name == "corrections" {
        return super::corrections::view(state);
    }
    let key = parameter.name.clone();
    let mut content = match parameter.kind {
        ParameterKind::Boolean => {
            let value = state
                .ui
                .parameter_toggles
                .get(&key)
                .copied()
                .unwrap_or(false);
            toggle(
                &format!("parameter-{key}"),
                &parameter.label,
                value,
                true,
                move |s, _| {
                    s.ui.parameter_toggles.insert(key.clone(), !value);
                },
            )
        }
        ParameterKind::Choice => parameter_choice(state, parameter),
        _ => {
            let fallback = TextEdit::default();
            let value = state.ui.parameter_edits.get(&key).unwrap_or(&fallback);
            field_hint(
                &format!("parameter-{key}"),
                value,
                &parameter.label,
                &parameter.unit,
                &crate::forms::default_label(&state.ui, parameter),
                move |s| s.ui.parameter_edits.entry(key.clone()).or_default(),
            )
        }
    };
    if !parameter.help.is_empty() {
        // To the left, over the image: below, it would cover the next field's label.
        content = content.help(&parameter.help).help_side(Side::Left);
    }
    if parameter.required && matches!(parameter.kind, ParameterKind::Text | ParameterKind::Path) {
        content = col()
            .gap(5.)
            .child(content)
            .child(label(&parameter.help, 11., muted()).wrap());
    }
    field_errors(state, &format!("parameter-{}", parameter.name), content)
}

fn parameter_choice(state: &AppState, parameter: &ParameterView) -> El {
    let value = state
        .ui
        .parameter_choices
        .get(&parameter.name)
        .map_or("", String::as_str);
    // The blank choice names the value TomoJAX will use, when that is known.
    let blank = crate::forms::default_label(&state.ui, parameter);
    let label_of = |choice: &Choice| {
        if choice.value.is_empty() && parameter.inherited.is_some() {
            blank.clone()
        } else {
            choice.label.clone()
        }
    };
    let title = parameter
        .choices
        .iter()
        .find(|choice| choice.value == value)
        .map_or_else(|| value.to_owned(), label_of);
    let key = parameter.name.clone();
    let open = state.ui.choice_menu.as_deref() == Some(&key);
    let key_for_toggle = key.clone();
    let mut picker = col()
        .gap(7.)
        .w_full()
        .child(label(&parameter.label, 11., muted()))
        .child(
            button(
                &format!("parameter-{key}"),
                if title.is_empty() {
                    "Choose…"
                } else {
                    &title
                },
                false,
                true,
                move |s, _| {
                    s.ui.choice_menu = if open {
                        None
                    } else {
                        Some(key_for_toggle.clone())
                    };
                },
            )
            .w_full()
            .justify_between()
            .child(icon(Icon::Down, 14., muted())),
        );
    if open {
        let mut choices = col().gap(3.);
        for option in &parameter.choices {
            let key = key.clone();
            let value = option.value.clone();
            let chosen = option.value
                == state
                    .ui
                    .parameter_choices
                    .get(&key)
                    .map_or("", String::as_str);
            choices = choices.child(menu_option(
                &format!("parameter-{key}-{}", option.value),
                &label_of(option),
                chosen,
                move |s, _| {
                    s.ui.parameter_choices.insert(key.clone(), value.clone());
                    s.ui.choice_menu = None;
                },
            ));
        }
        picker = picker.child(
            col()
                .max_h(220.)
                .w_full()
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .child(choices),
        );
    }
    picker
}

fn explore(state: &AppState) -> El {
    let kind = state.ui.main_view;
    let mut sections: Vec<El> = Vec::new();
    // The view's own tools lead so they stay visible at the minimum window size.
    if volume::visible(state) {
        sections.extend(volume::sections(state));
    } else if kind.axis().is_some() {
        sections.push(measure_section(state, kind));
    }
    // A volume's planes fold the display above the tools, as recipe steps do.
    if super::viewer::shows_volume(state)
        && state.ui.volume_mode == VolumeMode::Planes
        && kind.axis().is_some()
    {
        sections.insert(0, display_section(state));
    } else {
        sections.push(display(state));
    }
    sections.extend(super::plane_inspector::readouts(state, kind));
    if !state.active_export_format().is_empty() {
        if state.interchange_format().is_some() {
            sections.insert(0, super::export::form(state));
        } else {
            sections.push(super::export::form(state));
        }
    }
    // A result made by a run leads with what it is and what made it.
    if let Some(result) = state.shown_result() {
        sections.insert(0, super::result::panel(state, result));
    }
    let mut content = col().gap(18.);
    for (index, section) in sections.into_iter().enumerate() {
        if index > 0 {
            content = content.child(separator());
        }
        content = content.child(section);
    }
    content
}

/// Navigate, measure a distance or a box, and the measurements on this image.
fn measure_section(state: &AppState, kind: PlaneKind) -> El {
    let enabled = state.model.planes.get(&kind).is_some_and(|p| p.available);
    let mut measure = col().gap(12.);
    measure = measure
        .child(row().gap(4.)
            .child(choice("tool-navigate","Navigate",state.ui.inspect_tool==InspectTool::Navigate,enabled,UiAction::SetInspectTool(InspectTool::Navigate)))
            .child(choice("tool-distance","Distance",state.ui.inspect_tool==InspectTool::Distance,enabled,UiAction::SetInspectTool(InspectTool::Distance)))
            .child(choice("tool-region","Region",state.ui.inspect_tool==InspectTool::Region,enabled,UiAction::SetInspectTool(InspectTool::Region))))
        .child(help(match state.ui.inspect_tool{
            InspectTool::Navigate if state.model.active().is_some_and(|a|a.kind==AssetKind::Volume)&&[PlaneKind::Axial,PlaneKind::Coronal,PlaneKind::Sagittal].iter().all(|p|state.model.planes.get(p).is_some_and(|p|p.available))=>"Drag to place the linked crosshair. Middle-drag pans; the wheel moves through slices.",
            InspectTool::Navigate=>"Middle-drag pans; the wheel moves through the available planes.",
            InspectTool::Distance=>"Drag between two points in the slice to measure the distance between them.",
            InspectTool::Region=>"Drag a box to see the statistics of its values."}));
    for measurement in state
        .model
        .measurements
        .iter()
        .filter(|m| state.model.active_asset.as_ref() == Some(&m.asset))
    {
        measure = measure.child(
            col()
                .gap(5.)
                .child(
                    row()
                        .justify_between()
                        .gap(8.)
                        .child(strong(&measurement.name, 11., ink()))
                        .child(
                            number(&measurement.value, 11., forest())
                                .shrink()
                                .min_w(0.)
                                .truncate(),
                        )
                        .child({
                            let id = measurement.id.clone();
                            icon_button(
                                &format!("remove-measurement-{id}"),
                                "Remove measurement",
                                Icon::Close,
                                true,
                                move |s, tx| {
                                    s.dispatch(UiAction::RemoveMeasurement(id.clone()), tx)
                                },
                            )
                        }),
                )
                .child(
                    label(
                        format!(
                            "{} · slice {}. {}",
                            measurement.plane.title(),
                            measurement.index + 1,
                            measurement.detail
                        ),
                        11.,
                        muted(),
                    )
                    .wrap(),
                ),
        );
    }
    if state
        .model
        .measurements
        .iter()
        .any(|m| Some(&m.asset) == state.model.active_asset.as_ref())
    {
        measure = measure.child(
            action_button(
                "clear-measurements",
                "Clear measurements",
                false,
                true,
                UiAction::ClearMeasurements,
            )
            .w_full()
            .help("Remove the measurements on this image."),
        );
    }
    section("Measure", measure)
}

fn display(state: &AppState) -> El {
    let comparison = state.ui.workspace == Workspace::Compare;
    let info = if comparison {
        state.model.comparison_planes.iter().flatten().next()
    } else {
        state.model.planes.get(&state.ui.main_view)
    };
    let ready = if comparison {
        info.is_some_and(|p| p.available)
    } else {
        state.model.active().is_some()
    };
    let mut body = col().gap(12.);
    // Compared results share one window, so the histogram under it shows them all.
    let shown = if comparison {
        histogram_across(state.model.comparison_planes.iter().flatten())
    } else {
        histogram_across(info)
    };
    if let Some((counts, range)) = shown {
        body = body.child(histogram(&counts, range));
    }
    if let Some(plane) = info.filter(|p| !p.units.is_empty()) {
        body = body.child(label(format!("Unit: {}", unit_name(&plane.units)), 11., muted()).wrap());
    }
    body = body
        .child(
            row()
                .gap(8.)
                .child(submit_field(
                    "window-low",
                    state.window.field(0),
                    "Minimum",
                    UiAction::ApplyWindow,
                    |s| s.window.field_mut(0),
                ))
                .child(submit_field(
                    "window-high",
                    state.window.field(1),
                    "Maximum",
                    UiAction::ApplyWindow,
                    |s| s.window.field_mut(1),
                )),
        )
        .child(
            row()
                .gap(8.)
                .child(
                    action_button(
                        "apply-window",
                        "Apply window",
                        false,
                        ready,
                        UiAction::ApplyWindow,
                    )
                    .grow(1.),
                )
                .child(action_button(
                    "auto-window",
                    "Auto",
                    false,
                    ready,
                    UiAction::AutoWindow,
                )),
        )
        .child(if volume::visible(state) {
            el()
        } else {
            colormaps(state, ready)
        })
        .child(toggle(
            "invert-display",
            "Invert display",
            state.ui.display.invert,
            ready,
            |s, tx| s.dispatch(UiAction::SetInvert(!s.ui.display.invert), tx),
        ));
    section("Display window", body)
}

fn comparison(state: &AppState) -> El {
    let mut body = super::compare::inspector(state);
    // A difference is drawn on its own window, symmetric about zero.
    if state.ui.compare_mode != CompareMode::Difference {
        body = body.child(separator()).child(display(state));
    }
    body
}

mod display;
use display::{display_section, histogram, histogram_across};
mod plan;
use plan::plan_details;
/// What One operation shows before there is a scan to show.
fn no_scan(state: &AppState) -> El {
    col()
        .key("process-empty")
        .gap(12.)
        .w_full()
        .child(help("Add a scan to start."))
        .child(
            action_button(
                "inspector-add-scans",
                "Add scans",
                true,
                state.project.is_some(),
                UiAction::ImportFiles,
            )
            .w_full(),
        )
}

/// One operation with no scan to show: the open form has nothing to open.
pub(super) fn waiting_for_a_scan(state: &AppState) -> bool {
    state.active_scan().is_none() && state.ui.operation == "open"
}

mod footer;
use footer::footer;
pub(crate) mod heading;
use heading::{frame, heading};
mod validation;
pub(super) use validation::field_errors;
use validation::validation_summary;

mod volume;
fn colormaps(state: &AppState, ready: bool) -> El {
    [
        ("gray", "Grey"),
        ("bone", "Bone"),
        ("viridis", "Viridis"),
        ("magma", "Magma"),
    ]
    .into_iter()
    .fold(row().gap(4.), |row, (map, title)| {
        let map = map.to_owned();
        row.child(choice(
            &format!("colormap-{map}"),
            title,
            state.ui.display.colormap == map,
            ready,
            UiAction::SetColormap(map),
        ))
    })
}
