//! The active scan's recipe: the step strip above the image, the recipe chip beside its name,
//! and the run summary under the inspector.
use rune::{Color, El, col, el, row};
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
    cards(|step| card(state, step, current == Some(step)))
}

fn cards(card: impl Fn(Step) -> El) -> El {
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
        strip = strip.child(card(step));
    }
    strip
}

fn card(state: &AppState, step: Step, selected: bool) -> El {
    let stand = state.step_state(step);
    let summary = summary(state, step);
    step_card(
        step,
        selected,
        stand,
        summary,
        Some(UiAction::ShowStep(step)),
    )
}

fn step_card(
    step: Step,
    selected: bool,
    stand: StepState,
    summary: String,
    action: Option<UiAction>,
) -> El {
    let (marker, subtitle): (El, String) = match stand {
        StepState::Done => (
            el().size(18., 18.)
                .radius(9.)
                .fill(forest())
                .center()
                .child(icon(Icon::Check, 12., paper())),
            summary,
        ),
        StepState::Queued => (
            el().size(18., 18.)
                .center()
                .child(icon(Icon::Time, 17., muted())),
            format!("Queued · {summary}"),
        ),
        StepState::Running => (
            el().size(18., 18.)
                .center()
                .child(icon(Icon::Time, 17., forest())),
            format!("Running · {summary}"),
        ),
        StepState::Edited => (ring(), format!("Edited · {summary}")),
        StepState::NotRun => (ring(), summary),
        StepState::NeedsInput => (
            el().size(18., 18.)
                .center()
                .child(icon(Icon::Alert, 17., warning())),
            summary,
        ),
    };
    let edited = stand == StepState::Edited;
    row()
        .key(format!("step-{}", step.operation()))
        .role("tab")
        .label(step.title())
        .focus_selected(selected)
        .focusable(action.is_some())
        .disabled(action.is_none())
        .grow(1.)
        .min_w(0.)
        .px(9.)
        .py(8.)
        .gap(9.)
        .items_start()
        .radius(7.)
        .fill(if selected { sage() } else { Color::TRANSPARENT })
        .border(if selected { 1. } else { 0. }, color([0xBC, 0xCD, 0xB7]))
        .hover(forest().alpha(0.05))
        .press(ink().alpha(0.08))
        .focus_ring(2., 0., forest())
        .on_press_tx(move |s: &mut AppState, tx| {
            if let Some(action) = &action {
                s.dispatch(action.clone(), tx)
            }
        })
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
                // Two lines, always reserved, so a longer summary never moves the viewer.
                .child(
                    label(&subtitle, 11., if edited { forest() } else { muted() })
                        .min_w(0.)
                        .max_lines(2)
                        .min_h(30.)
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
        Step::Load if state.geometry_missing(scan).is_some() => {
            match state.load_geometry(scan)["kind"].as_str() {
                Some("cone") => "Needs source distances".into(),
                _ => "Needs the tilt".into(),
            }
        }
        Step::Load => match (
            scan.inspection
                .pointer("/flats_darks/sample_count")
                .and_then(Value::as_u64),
            state.model.active().map(|a| a.shape.clone()),
        ) {
            // A raw stack's flats and darks are not views.
            (Some(views), _) => format!("{views} views read"),
            (None, Some(shape)) if !shape.is_empty() => format!("{} views read", shape[0]),
            _ => "Reading the file".into(),
        },
        Step::Correct => correction_words(&scan.kind, &settings),
        Step::Align => fit_words(&settings["fit"]),
        Step::Reconstruct => {
            crate::operations::method_name(settings["method"].as_str().unwrap_or("auto"))
        }
        Step::Export => "NeXus file".into(),
    }
}

fn correction_words(kind: &str, settings: &Value) -> String {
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
    let base = if kind == "frames" {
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

/// An alignment's fit in words: "Centre only", "Centre and drift".
pub fn fit_words(fit: &Value) -> String {
    let parts: Vec<&str> = match fit {
        Value::String(s) if !s.is_empty() => vec![s.as_str()],
        Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
        _ => return "Off".into(),
    };
    fn word(p: &str) -> &str {
        match p {
            "center" => "centre",
            "translations" => "drift",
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

mod estimates;
mod origin;
pub use origin::{result_strip, variant_banner};
mod align;
mod load;
mod menu;
pub use align::align_presets;
pub use load::load_section;
pub use menu::recipe_menu;

/// What a run of the active scan will do, then its resources and the Run button.
pub fn run_panel(state: &AppState) -> El {
    let Some(scan) = state.recipe_scan() else {
        return el();
    };
    let steps = studio_core::recipe::steps_to_run(&scan.kind, |s| state.step_settings(scan, s));
    let ran: Vec<_> = steps.iter().map(|(s, _)| s.title()).collect();
    let edits = state.edited_steps();
    let changed = if edits.is_empty() {
        "Saved recipe".to_owned()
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
    let place = state.remote_project();
    let writes = match place {
        Some(name) => format!("Volume in the results folder on {name}"),
        None => "Volume in the results folder".to_owned(),
    };
    let resources = state.job_resources(RUN);
    let rows = [
        ("Changed", Ok(changed)),
        ("Align", Ok(align)),
        ("Writes", Ok(writes)),
        ("Size", estimates::size(state, &steps)),
        ("Takes", estimates::takes(state, scan, &steps, &resources)),
    ];
    let line = |k: &str, v: El| {
        row()
            .gap(10.)
            .w_full()
            .items_start()
            .child(label(k, 11.5, muted()).w(60.))
            .child(v.grow(1.).min_w(0.))
    };
    let mut summary = col().key("run-summary").gap(3.).w_full();
    for (k, v) in rows {
        // Size reads as data; a value not known yet says what would make it known, quieter.
        let v = match v {
            Ok(v) if k == "Size" => number(v, 11.5, ink()),
            Ok(v) => label(v, 11.5, ink()),
            Err(unknown) => label(unknown, 11.5, muted()),
        };
        summary = summary.child(line(k, v.wrap()));
    }
    summary = summary.child(line("Runs on", runs_on(state, &resources, place)));
    summary = summary.children(estimates::time_limit_warning(
        state, scan, &steps, &resources,
    ));
    let missing = state.geometry_missing(scan);
    let ready = !state.data_offline()
        && (state.model.backend.ready || state.detached_jobs())
        && !state.model.active().is_some_and(|a| a.missing)
        && missing.is_none()
        && resources.is_ok();
    let title = match resources.as_ref().ok().and_then(Option::as_ref) {
        _ if scan.variant_of.is_some() => "Run as a new variant".to_owned(),
        Some(r) if r.partition.is_some() => format!(
            "Run {} on {}",
            scan.name,
            r.partition.as_deref().unwrap_or_default()
        ),
        _ => format!("Run {}", scan.name),
    };
    let mut panel = col().gap(9.).w_full().child(summary);
    if !ready {
        // What the person can fix leads: a missing value before waiting for TomoJAX.
        let reason = if let Some(missing) = missing {
            missing.to_owned()
        } else if state.data_offline() {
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
        .help(ran.join(", then "))
        .w_full()
        .h(40.),
    )
}

/// Where the run goes, and a link to change it where there is a choice.
fn runs_on(
    state: &AppState,
    resources: &Result<Option<studio_core::resources::Resources>, String>,
    place: Option<&str>,
) -> El {
    // Requested resources read as data; a place or a problem reads as words.
    let value = match resources {
        Ok(Some(r)) if !r.summary().is_empty() => number(r.summary(), 11.5, ink()),
        Ok(_) => label(place.unwrap_or("This computer"), 11.5, ink()),
        Err(problem) => label(problem, 11.5, warning()),
    };
    let mut on = row()
        .gap(8.)
        .items_start()
        .child(value.wrap().grow(1.).min_w(0.));
    if state.resources.site.is_some() {
        on = on.child(
            strong("Change", 11.5, forest())
                .key("job-resources")
                .role("button")
                .label("Choose where and how the run runs")
                .focusable(true)
                .focus_ring(2., 2., forest())
                .on_press(|s: &mut AppState| s.edit_job_resources(RUN)),
        );
    }
    on
}

/// A warning that explains what is missing and where to find it.
pub(super) fn note(text: &str) -> El {
    row()
        .gap(8.)
        .w_full()
        .items_start()
        .padding(10.)
        .radius(6.)
        .fill(color([0xFB, 0xF4, 0xE8]))
        .border(1., color([0xE8, 0xD3, 0xB0]))
        .child(icon(Icon::Alert, 14., warning()))
        .child(label(text, 11.5, ink()).wrap().grow(1.).min_w(0.))
}
