//! The Align step: what to fit, and a preview of it on a binned copy.
use rune::{El, col, el, row};

use super::super::{controls::*, model::*, tokens::*};
use super::fit_words;
use crate::AppState;

/// The Align step's three presets, then what they fit as a checklist under Customise.
pub fn align_presets(state: &AppState) -> El {
    let fit = state.align_fit();
    let has = |p: &str| fit.iter().any(|f| f == p);
    let presets: [(&str, &str, &str, &[&str]); 3] = [
        (
            "Centre only",
            "Fastest",
            "Where the rotation axis falls on the detector. Enough for most scans.",
            &["center"],
        ),
        (
            "Centre and drift",
            "Minutes",
            "Also how each view shifted, as smooth motion. For stage drift and slips.",
            &["center", "translations"],
        ),
        (
            "Everything",
            "Longest",
            "Also axis tilt, detector roll and the axis wobbling per view.",
            &["center", "tilt", "roll", "translations", "rotations"],
        ),
    ];
    let mut cards =
        col()
            .key("align-presets")
            .gap(6.)
            .w_full()
            .child(strong("What to fix", 12., muted()));
    for (title, time, detail, parts) in presets {
        let selected = fit.len() == parts.len() && parts.iter().all(|p| has(p));
        let parts: Vec<String> = parts.iter().map(|p| (*p).to_owned()).collect();
        cards = cards.child(
            col()
                .key(format!(
                    "align-preset-{}",
                    title.to_lowercase().replace(' ', "-")
                ))
                .role("radio")
                .label(title)
                .checked(selected)
                .focusable(true)
                .w_full()
                .px(12.)
                .py(10.)
                .gap(3.)
                .radius(8.)
                .fill(if selected {
                    color([0xF3, 0xF7, 0xF1])
                } else {
                    paper()
                })
                .border(
                    if selected { 1.5 } else { 1. },
                    if selected { forest() } else { line() },
                )
                .hover(forest().alpha(0.05))
                .focus_ring(2., 0., forest())
                .on_press_tx(move |s: &mut AppState, tx| {
                    s.dispatch(UiAction::SetAlignFit(parts.clone()), tx)
                })
                .child(
                    row()
                        .gap(8.)
                        .items_center()
                        .child(strong(title, 12.5, ink()))
                        .child(spacer())
                        .child(label(time, 11.5, muted())),
                )
                .child(label(detail, 11.5, muted()).wrap().w_full()),
        );
    }
    let custom = customise(state, &fit);
    let mut column = col().gap(14.).w_full().child(cards).child(custom);
    if fit.as_slice() != ["center"] && !fit.is_empty() {
        column = column.child(binned_preview(state));
    }
    column.child(separator())
}

/// What the Align step fits, part by part, folded under Customise.
fn customise(state: &AppState, fit: &[String]) -> El {
    let has = |p: &str| fit.iter().any(|f| f == p);
    let open = state.ui.customise_open;
    let summary = if fit.is_empty() {
        "Nothing".to_owned()
    } else {
        fit_words(&serde_json::Value::from(fit.to_vec()))
    };
    let mut custom = col().key("align-customise").gap(6.).w_full().child(
        row()
            .key("customise-toggle")
            .role("button")
            .label("Customise")
            .focusable(true)
            .expanded(open)
            .w_full()
            .h(30.)
            .gap(8.)
            .items_center()
            .radius(6.)
            .hover(forest().alpha(0.05))
            .focus_ring(2., 0., forest())
            .on_press(|s: &mut AppState| s.ui.customise_open = !s.ui.customise_open)
            .child(strong("Customise", 12., muted()))
            .child(spacer())
            .child(label(summary, 11.5, ink()).min_w(0.).truncate())
            .child(icon(if open { Icon::Up } else { Icon::Down }, 13., muted())),
    );
    if open {
        for (group, items) in [
            (
                "Shared by every view",
                [
                    ("center", "Centre of rotation"),
                    ("tilt", "Axis tilt"),
                    ("roll", "Detector roll"),
                ]
                .as_slice(),
            ),
            (
                "Per view",
                [("translations", "Shifts"), ("rotations", "Axis wobble")].as_slice(),
            ),
        ] {
            custom = custom.child(label(group, 11., muted()).pt(4.));
            for (part, title) in items {
                let on = has(part);
                let next: Vec<String> = if on {
                    fit.iter().filter(|f| f != part).cloned().collect()
                } else {
                    fit.iter().cloned().chain([(*part).to_owned()]).collect()
                };
                custom = custom.child(toggle(
                    &format!("fit-{part}"),
                    title,
                    on,
                    true,
                    move |s, tx| s.dispatch(UiAction::SetAlignFit(next.clone()), tx),
                ));
            }
        }
    }
    custom
}

/// Fits beyond the centre take minutes on the whole scan: try them on a binned copy first.
fn binned_preview(state: &AppState) -> El {
    let Some(scan) = state.recipe_scan() else {
        return el();
    };
    let binning = crate::app::recipe::preview_binning(scan);
    let size = scan
        .projections()
        .filter(|p| p.shape.len() == 3)
        .map(|p| {
            format!(
                " ({} × {} pixels)",
                p.shape[2] / binning,
                p.shape[1] / binning
            )
        })
        .unwrap_or_default();
    let ran = state
        .ui
        .binned_preview
        .as_ref()
        .is_some_and(|(id, _)| *id == scan.id);
    let stale = ran && state.binned_preview_stale();
    let mut block = col()
        .key("binned-preview")
        .gap(10.)
        .w_full()
        .child(strong("Preview", 12., muted()))
        .child(help(if binning > 1 {
            format!(
                "Try this fit on a copy binned {binning}×{size} before running it on the whole scan."
            )
        } else {
            "Try this fit on the scan before running it with the rest of the recipe.".to_owned()
        }));
    if stale {
        let used = state
            .ui
            .binned_preview
            .as_ref()
            .map(|(_, settings)| fit_words(&settings["fit"]))
            .unwrap_or_default();
        block = block.child(
            super::note(&format!(
                "Out of date: the preview used {}.",
                used.to_lowercase()
            ))
            .key("binned-preview-stale")
            .role("status"),
        );
    }
    if let Some(fitted) = state.binned_fit().filter(|_| !stale) {
        block = block.child(binned_found(state, scan, fitted));
    }
    let title = if ran {
        "Preview again"
    } else {
        "Preview on a binned copy"
    };
    block.child(
        action_button(
            "preview-binned",
            title,
            false,
            state.model.backend.ready,
            UiAction::PreviewBinned,
        )
        .w_full(),
    )
}

/// What the binned preview's fit found.
fn binned_found(
    state: &AppState,
    scan: &crate::project::Asset,
    fitted: &std::collections::BTreeMap<String, f64>,
) -> El {
    let mut found = col().key("binned-found").gap(6.).w_full();
    if let Some(offset) = fitted.get("center")
        && let Some(column) = state.centre_column(*offset)
    {
        found = found.child(property("Centre column", format!("{column:.1}")));
    }
    if let Some(shift) = fitted.get("shift").filter(|s| **s > 0.) {
        let unit = scan
            .projections()
            .and_then(|p| p.axes.last())
            .map(|a| crate::ui::unit_name(&a.unit))
            .unwrap_or_default();
        found = found.child(property(
            "Largest shift",
            format!("{} {unit}", crate::ui::compact_number(*shift))
                .trim_end()
                .to_owned(),
        ));
    }
    if let Some(rotation) = fitted.get("rotation").filter(|r| **r > 0.) {
        found = found.child(property(
            "Largest wobble",
            format!("{}°", crate::ui::compact_number(*rotation)),
        ));
    }
    found
}
