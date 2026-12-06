//! The series inspector: the chosen scan and what to do about it, the recipe every scan runs,
//! the watched folder, and the run controls in the footer.
use super::*;
use crate::ui::inspector::heading::{Heading, frame};
use studio_core::project::Document;

pub(in crate::ui) fn inspector(state: &AppState, series: &Series) -> El {
    let Some(p) = &state.project else { return el() };
    let doc = &p.document;
    let runs = series.runs(doc);
    let review = series.review(&runs);
    let body = col()
        .gap(18.)
        .w_full()
        .child(selection(state, series, doc, &runs, &review))
        .child(separator())
        .child(recipe(series, doc))
        .child(separator())
        .child(section(
            "New scans",
            col()
                .gap(6.)
                .w_full()
                .child(switch(
                    "series-watch",
                    "Watch the folder",
                    series.watch,
                    true,
                    {
                        let id = series.id.clone();
                        move |s, _| s.toggle_watch(&id)
                    },
                ))
                .child(help(format!(
                    "{} scans that appear in {} with this recipe while the project is open.",
                    if series.watch {
                        "On: processes"
                    } else {
                        "Off. When on, processes"
                    },
                    series.folder
                ))),
        ));
    frame(
        "series-inspector",
        Heading::new(
            series.folder.name(),
            "One recipe runs on every scan. Values that differ between scans, like the centre, \
             are found for each.",
        )
        .help("How series work", "studio"),
        body,
        footer(state, series, &runs, &review),
    )
}

/// The scan picked on the sheet or chart, why it needs a look, and the answers to that.
fn selection(
    state: &AppState,
    series: &Series,
    doc: &Document,
    runs: &[Option<&Job>],
    review: &[Concern],
) -> El {
    let i = state.series.anchor;
    let member = series.members.get(i);
    let selected = member.and_then(|m| doc.asset(&m.scan));
    let job = runs.get(i).copied().flatten();
    let concern = review.iter().find(|c| c.index == i);
    let count = state.series.selected.len();
    let title = match review.iter().position(|c| c.index == i) {
        Some(at) if state.series.reviewing => format!("Scan {} of {}", at + 1, review.len()),
        _ if count > 1 => format!("{count} scans selected"),
        _ => "Selected scan".into(),
    };
    let facts = facts(selected, job, concern);
    let pin_title = concern.and_then(|c| c.target).map_or_else(
        || "Pin to the neighbours' centre".into(),
        |t| format!("Pin to the neighbours' centre, {t:.1}"),
    );
    let can_pin = count == 1
        && job.is_some_and(|j| j.found.detector.is_some())
        && concern.is_some_and(|c| c.target.is_some());
    let (leave_key, leave_title, can_leave) = if member.is_some_and(|m| m.excluded) {
        ("include", "Include again", true)
    } else {
        ("exclude", "Leave out", member.is_some())
    };
    let decide = move |key: &'static str| {
        move |s: &mut AppState, _: &mut rune::Tx| {
            if let Err(e) = s.review_decision(key) {
                s.model.error = Some(e)
            }
        }
    };
    let mut body = col()
        .key("series-selection")
        .gap(10.)
        .w_full()
        .child(
            row()
                .gap(4.)
                .items_center()
                .w_full()
                .child(strong(title, 13., ink()).grow(1.).min_w(0.))
                .children((state.series.reviewing && review.len() > 1).then(|| {
                    row()
                        .gap(2.)
                        .child(icon_button(
                            "review-previous",
                            "Previous scan that needs a look",
                            Icon::Left,
                            true,
                            |s, _| s.review_step(false),
                        ))
                        .child(icon_button(
                            "review-next",
                            "Next scan that needs a look",
                            Icon::Right,
                            true,
                            |s, _| s.review_step(true),
                        ))
                })),
        )
        .child(facts)
        .child(button("series-pin", &pin_title, false, can_pin, decide("pin")).w_full())
        .child(
            row()
                .gap(6.)
                .w_full()
                .child(button(leave_key, leave_title, false, can_leave, decide(leave_key)).grow(1.))
                .child(
                    button(
                        "accept",
                        "Accept as it is",
                        false,
                        concern.is_some(),
                        decide("accept"),
                    )
                    .grow(1.),
                ),
        );
    if let Some(asset) = selected {
        body = body.child(
            quiet_button("series-open", "Open this scan", false, {
                let id = asset.id.clone();
                move |s, tx| {
                    s.dispatch(
                        UiAction::SelectAsset {
                            id: id.clone(),
                            extend: false,
                        },
                        tx,
                    )
                }
            })
            .w_full(),
        );
    }
    body
}

/// The recipe every scan of the series runs; the project's first until one is picked.
fn recipe(series: &Series, doc: &Document) -> El {
    let mut choices = col().role("radiogroup").label("Recipe").gap(4.).w_full();
    let picked = series
        .recipe
        .as_deref()
        .or_else(|| doc.recipes.first().map(|r| r.id.as_str()));
    for recipe in &doc.recipes {
        let id = recipe.id.clone();
        choices = choices.child(
            choice_with(
                &format!("series-recipe-{id}"),
                &recipe.name,
                picked == Some(id.as_str()),
                true,
                move |s, _| s.change_series_recipe(id.clone()),
            )
            .w_full(),
        );
    }
    section("Recipe", choices)
}

/// How many scans run at once, and the run, review and pause actions, kept in place.
fn footer(state: &AppState, series: &Series, runs: &[Option<&Job>], review: &[Concern]) -> El {
    let changed = state.changed_scans().len();
    let ran = runs.iter().any(Option::is_some);
    let mut content = col()
        .px(22.)
        .py(18.)
        .gap(8.)
        .w_full()
        .fill(paper())
        .child(concurrency(state, series));
    if !review.is_empty() && !state.series.reviewing {
        let n = review.len();
        content = content.child(
            button(
                "series-review",
                &if n == 1 {
                    "Review the scan that needs a look".to_owned()
                } else {
                    format!("Review the {n} that need a look")
                },
                true,
                true,
                |s, _| s.review_next(),
            )
            .w_full()
            .h(40.),
        );
    }
    let run_title = match (ran, changed) {
        (false, n) => format!("Run {n} {}", if n == 1 { "scan" } else { "scans" }),
        (true, 0) => "Rerun changed scans".to_owned(),
        (true, n) => format!(
            "Rerun {n} changed {}",
            if n == 1 { "scan" } else { "scans" }
        ),
    };
    if ran && changed == 0 {
        content = content.child(help("Pin a centre or leave a scan out to rerun it."));
    }
    content = content
        .child(
            button(
                "series-run",
                &run_title,
                review.is_empty() || state.series.reviewing,
                !series.paused && changed > 0,
                |s, _| {
                    if let Some(limit) = s.active_series().map(|series| series.concurrency)
                        && let Some(id) = s.series.active.clone()
                        && let Err(e) = s.queue_series(&id, &s.changed_scans(), limit)
                    {
                        s.model.error = Some(e)
                    }
                },
            )
            .w_full()
            .h(40.),
        )
        .child(
            button(
                "series-pause",
                if series.paused {
                    "Resume series"
                } else {
                    "Pause series"
                },
                false,
                state.launcher().is_some(),
                |s, _| {
                    if let Err(e) = s.pause_series() {
                        s.model.error = Some(e)
                    }
                },
            )
            .w_full(),
        );
    col().w_full().child(separator()).child(content)
}

/// The scan's name, its centre, and why it needs a look.
fn facts(
    selected: Option<&studio_core::project::Asset>,
    job: Option<&Job>,
    concern: Option<&Concern>,
) -> El {
    let facts = col()
        .gap(4.)
        .w_full()
        .child(mono_strong(
            selected.map_or("Choose a scan", |a| a.name.as_str()),
            13.,
            ink(),
        ))
        .child(number(
            job.and_then(|j| j.found.column).map_or_else(
                || "Centre not measured yet".into(),
                |v| format!("column {v:.2}"),
            ),
            11.,
            muted(),
        ));
    facts.child(match concern {
        Some(c) => row()
            .gap(7.)
            .items_start()
            .w_full()
            .pt(4.)
            .child(icon(Icon::Alert, 13., warning()))
            .child(label(c.reason, 11.5, warning()).wrap().grow(1.).min_w(0.)),
        None => label("Nothing to review for this scan.", 11.5, muted()).pt(4.),
    })
}

/// How many scans run at once, and the resources each asks for.
fn concurrency(state: &AppState, series: &Series) -> El {
    let slurm = state.launcher() == Some("slurm");
    let at_once = if slurm { series.concurrency.get() } else { 1 };
    row()
        .gap(6.)
        .items_center()
        .w_full()
        .child(
            label(
                format!(
                    "{at_once} {} at a time",
                    if at_once == 1 { "scan" } else { "scans" }
                ),
                11.5,
                ink(),
            )
            .grow(1.),
        )
        .child(icon_button(
            "series-fewer",
            "Run fewer at once",
            Icon::Minus,
            slurm && at_once > 1,
            |s, _| s.adjust_series_concurrency(false),
        ))
        .child(icon_button(
            "series-more",
            "Run more at once",
            Icon::Plus,
            slurm,
            |s, _| s.adjust_series_concurrency(true),
        ))
        .child(button(
            "series-resources",
            "Resources…",
            false,
            state.resources.site.is_some(),
            |s, _| s.edit_job_resources(studio_core::recipe::RUN),
        ))
}
