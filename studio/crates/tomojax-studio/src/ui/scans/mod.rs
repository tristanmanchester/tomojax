//! The Scans page: a scan, its run said as a sentence, the steps the run goes through, and
//! the results its runs have made. What was read from the file sits on the right.
use rune::{El, ScrollSpec, col, el, row};
use studio_core::recipe::run::Where;

use super::tokens::warning as warning_color;
use super::{controls::*, model::*, tokens::*};
use crate::AppState;
use crate::app::scans::{Amount, ResultRow, RunAction, how_far, step_title};

mod read;
pub(super) use read::panel as read_panel;

/// Which dial of the sentence has its choices open.
pub(crate) const RECIPE_DIAL: &str = "run-recipe";
pub(crate) const AMOUNT_DIAL: &str = "run-amount";
pub(crate) const STOP_DIAL: &str = "run-stop";
pub(crate) const PLACE_DIAL: &str = "run-place";

fn act(action: RunAction) -> UiAction {
    UiAction::Run(action)
}

pub fn page(state: &AppState) -> El {
    let Some(scan) = state.page_scan() else {
        return no_scan(state);
    };
    let mut page = col()
        .key("scans-page")
        .padding(24.)
        .gap(18.)
        .w_full()
        .child(heading(state, scan))
        .child(run_card(state, scan))
        .child(results(state, scan));
    let ticked = state.run_scans();
    if ticked.len() > 1 {
        page = page.child(help(format!(
            "Run applies to the {} ticked scans, each with its own recipe.",
            ticked.len()
        )));
    }
    col()
        .w_full()
        .h_full()
        .min_h(0.)
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(page)
}

/// The page before a scan is chosen: how to add the first one, or where to choose one.
fn no_scan(state: &AppState) -> El {
    let page = col()
        .key("scans-page")
        .padding(26.)
        .gap(10.)
        .w_full()
        .h_full()
        .child(strong("Scans", 23., ink()));
    let has_scans = state
        .project
        .as_ref()
        .is_some_and(|p| p.document.assets.iter().any(crate::app::scan_runs_recipe));
    if has_scans {
        return page.child(help(
            "Choose a scan on the left to run its recipe and see what it has made.",
        ));
    }
    // While the connection needs something, the bar above leads and adding scans waits.
    let lead = super::files::next_step(state).is_none();
    page.child(help(
        "Add a scan to start. Studio reads it where it is; nothing is copied unless you ask.",
    ))
    .child(
        row()
            .gap(8.)
            .pt(6.)
            .child(action_button_icon(
                "start-import-files",
                "Add scans",
                Icon::Add,
                lead,
                true,
                UiAction::ImportFiles,
            ))
            .child(action_button_icon(
                "start-import-folder",
                "Add a folder as a series",
                Icon::Folder,
                false,
                true,
                UiAction::Files(crate::app::files::Action::Browse(
                    crate::app::files::Purpose::Series,
                )),
            )),
    )
}

/// The scan's name, and what describes it beyond its file.
fn heading(state: &AppState, scan: &crate::project::Asset) -> El {
    let mut line = row().gap(12.).items_end().w_full().child(
        if scan.name.contains(' ') {
            strong(&scan.name, 26., ink())
        } else {
            mono_strong(&scan.name, 26., ink())
        }
        .min_w(0.)
        .truncate(),
    );
    let mut facts = vec![];
    if let Some(centre) = state.found_centre(scan) {
        facts.push(format!(
            "centre found at column {}",
            crate::ui::column(centre)
        ));
    }
    if let Some(recipe) = state.scan_recipe(scan) {
        facts.push(format!("uses the {} recipe", recipe.name));
    }
    if !facts.is_empty() {
        line = line.child(label(facts.join(" · "), 12., muted()).pb(4.));
    }
    line
}

/// The run as a sentence, the steps it goes through, and Run with what it will make.
fn run_card(state: &AppState, scan: &crate::project::Asset) -> El {
    let recipe = state.scan_recipe(scan);
    let draft = &state.ui.run;
    let open = state.ui.choice_menu.as_deref();
    let mut sentence = row()
        .key("run-sentence")
        .gap(8.)
        .items_center()
        .flex_wrap()
        .w_full()
        .child(label("Run", 14., ink()))
        .child(dial(
            RECIPE_DIAL,
            recipe.map_or("No recipe", |r| r.name.as_str()),
            "Recipe",
            open,
        ))
        .child(label("on", 14., ink()))
        .child(dial(AMOUNT_DIAL, draft.amount.words(), "How much", open));
    // The word after a count joins "as far as", so the sentence keeps one gap between words.
    let tail = match draft.amount {
        Amount::Middle => {
            sentence = sentence.child(number_box(
                "run-count",
                &draft.first,
                "Number of slices",
                |s| &mut s.ui.run.first,
            ));
            "slices as far as".to_owned()
        }
        Amount::Every => {
            let suffix = draft
                .first
                .text
                .trim()
                .parse::<u32>()
                .map_or("th", ordinal_suffix);
            sentence = sentence.child(number_box(
                "run-stride",
                &draft.first,
                "Step between slices",
                |s| &mut s.ui.run.first,
            ));
            format!("{suffix} slice as far as")
        }
        Amount::Range => {
            sentence = sentence
                .child(number_box("run-first", &draft.first, "First slice", |s| {
                    &mut s.ui.run.first
                }))
                .child(label("to", 14., ink()))
                .child(number_box("run-last", &draft.last, "Last slice", |s| {
                    &mut s.ui.run.last
                }));
            "as far as".to_owned()
        }
        Amount::Whole => "as far as".to_owned(),
    };
    let stop_title = draft
        .stop_after
        .as_ref()
        .and_then(|id| recipe?.step(id))
        .map_or_else(|| "the end".to_owned(), |s| step_title(&s.operation));
    sentence = sentence
        .child(label(tail, 14., ink()))
        .child(dial(STOP_DIAL, &stop_title, "How far", open))
        .child(label("in", 14., ink()))
        .child(dial(
            PLACE_DIAL,
            match draft.place {
                Where::Session => "the session",
                Where::Queue => "the queue",
            },
            "Where",
            open,
        ));
    let mut card = col()
        .key("run-card")
        .gap(14.)
        .padding(18.)
        .radius(10.)
        .fill(paper())
        .border(1., line())
        .w_full()
        .child(sentence);
    if let Some(recipe) = recipe {
        card = card.child(chips(state, recipe));
        if let Some(note) = crate::ui::recipes::ways::same_ways_note(recipe, None) {
            card = card.child(note);
        }
    }
    if draft.place == Where::Queue {
        card = card.child(crate::ui::resources::queue(state, studio_core::recipe::RUN));
    }
    card.child(run_row(state))
        .children(failure_note(state, scan))
}

/// Why the scan's last run made nothing, and where its log is, when it failed.
fn failure_note(state: &AppState, scan: &crate::project::Asset) -> Option<El> {
    let (job, reason) = state.last_run_failure(scan)?;
    let note = row()
        .key("run-failed")
        .role("alert")
        .gap(8.)
        .items_center()
        .w_full()
        .child(icon(Icon::Alert, 14., error()))
        .child(
            label(format!("The last run failed: {reason}"), 12., error())
                .wrap()
                .grow(1.)
                .min_w(0.),
        )
        .child(quiet_button(
            "run-failed-details",
            "Details",
            false,
            move |s, _| {
                s.ui.activity.show(vec![job.clone()]);
            },
        ));
    Some(note)
}

/// A word of the sentence that opens its choices.
fn dial(key: &'static str, value: &str, title: &str, open: Option<&str>) -> El {
    let selected = open == Some(key);
    row()
        .key(key)
        .role("button")
        .label(format!("{title}: {value}"))
        .expanded(selected)
        .focusable(true)
        .focus_ring(2., 0., forest())
        .gap(6.)
        .items_center()
        .px(11.)
        .h(34.)
        .radius(6.)
        .fill(if selected { sage() } else { background() })
        .border(1., line())
        .hover(forest().alpha(0.06))
        .on_press_tx(move |s: &mut AppState, _| {
            s.ui.choice_menu = if s.ui.choice_menu.as_deref() == Some(key) {
                None
            } else {
                Some(key.to_owned())
            };
        })
        .child(strong(value, 14., ink()))
        .child(icon(Icon::Down, 12., muted()))
}

fn number_box(
    key: &str,
    value: &rune::TextEdit,
    title: &str,
    edit: impl for<'a> Fn(&'a mut AppState) -> &'a mut rune::TextEdit + 'static,
) -> El {
    // Sits among the sentence's words like its dials: same height and ground.
    input(key, value, title, "", edit)
        .w(72.)
        .h(34.)
        .fill(background())
}

/// The open word's choices, in a menu below it that covers the page rather than pushing
/// it down: each choice named, with what it means where that needs saying.
pub(crate) fn dial_menu(state: &AppState) -> Option<El> {
    let open = state.ui.choice_menu.as_deref()?;
    let recipe = state.page_scan().and_then(|scan| state.scan_recipe(scan));
    let (width, title) = match open {
        RECIPE_DIAL => (260., "Recipe"),
        AMOUNT_DIAL => (340., "How much of the scan"),
        STOP_DIAL => (260., "How far through the recipe"),
        PLACE_DIAL => (340., "Where it runs"),
        _ => return None,
    };
    let mut menu = super::topbar::popover(&format!("{open}-choices"), open, width, "menu", title);
    let option =
        |key: String, title: &str, detail: Option<&str>, selected: bool, action: RunAction| {
            super::topbar::menu_item(&key, title, detail, move |s, tx| {
                s.dispatch(act(action.clone()), tx)
            })
            .role("menuitemradio")
            .checked(selected)
            .fill(if selected {
                sage()
            } else {
                rune::Color::TRANSPARENT
            })
        };
    match open {
        RECIPE_DIAL => {
            for r in &state.project.as_ref()?.document.recipes {
                menu = menu.child(option(
                    format!("run-recipe-{}", r.id),
                    &r.name,
                    None,
                    recipe.is_some_and(|c| c.id == r.id),
                    RunAction::PickRecipe(r.id.clone()),
                ));
            }
            menu = menu.child(separator()).child(super::topbar::menu_item(
                "run-recipe-new",
                "New recipe…",
                Some("A copy of this recipe to change, used by this scan"),
                |s, tx| s.dispatch(act(RunAction::NewRecipe), tx),
            ));
        }
        AMOUNT_DIAL => {
            for amount in Amount::ALL {
                menu = menu.child(option(
                    format!("run-amount-{amount:?}").to_lowercase(),
                    &sentence_case(amount.words()),
                    Some(amount.meaning()),
                    state.ui.run.amount == amount,
                    RunAction::SetAmount(amount),
                ));
            }
        }
        STOP_DIAL => {
            menu = menu.child(option(
                "run-stop-end".into(),
                "The end",
                Some("Every step of the recipe"),
                state.ui.run.stop_after.is_none(),
                RunAction::StopAfter(None),
            ));
            for (place, step) in recipe?.steps.iter().filter(|s| s.on).enumerate() {
                menu = menu.child(option(
                    format!("run-stop-{}", step.id),
                    &format!("{} {}", place + 1, step_title(&step.operation)),
                    None,
                    state.ui.run.stop_after.as_deref() == Some(step.id.as_str()),
                    RunAction::StopAfter(Some(step.id.clone())),
                ));
            }
        }
        _ => {
            for (place, title, detail) in [
                (
                    Where::Session,
                    "The session",
                    "Runs in TomoJAX's session while Studio is connected; disconnecting interrupts it",
                ),
                (
                    Where::Queue,
                    "The queue",
                    "A job of its own that keeps running without Studio",
                ),
            ] {
                menu = menu.child(option(
                    format!("run-place-{place:?}").to_lowercase(),
                    title,
                    Some(detail),
                    state.ui.run.place == place,
                    RunAction::SetPlace(place),
                ));
            }
        }
    }
    Some(menu)
}

/// A menu entry from a word in the sentence: "the middle" reads "The middle".
fn sentence_case(words: &str) -> String {
    let mut chars = words.chars();
    chars
        .next()
        .map(|first| first.to_uppercase().chain(chars).collect())
        .unwrap_or_default()
}

/// The recipe's steps as chips: off, done more than one way, and where the run stops.
fn chips(state: &AppState, recipe: &studio_core::recipe::Recipe) -> El {
    let stop = state
        .ui
        .run
        .stop_after
        .as_ref()
        .and_then(|id| recipe.steps.iter().position(|s| &s.id == id));
    let mut chips = row()
        .key("run-steps")
        .gap(6.)
        .items_center()
        .flex_wrap()
        .w_full();
    for (index, step) in recipe.steps.iter().enumerate() {
        let ways = step.ways_on().count();
        let mut words = format!("{} {}", index + 1, step_title(&step.operation));
        if !step.on {
            words.push_str(" · off");
        } else if ways > 1 {
            words.push_str(&format!(" · {ways} ways"));
        }
        let reached = step.on && stop.is_none_or(|s| index <= s);
        let id = step.id.clone();
        let chip = row()
            .key(format!("run-step-{}", step.id))
            .role("button")
            .label(format!("{words}, stop the run here"))
            .focusable(step.on)
            .focus_ring(2., 0., forest())
            .px(9.)
            .h(26.)
            .items_center()
            .radius(13.)
            .fill(if reached { sage() } else { paper() })
            .border(
                1.,
                if reached {
                    forest().alpha(0.35)
                } else {
                    line()
                },
            )
            .hover(forest().alpha(0.06))
            .on_press_tx(move |s: &mut AppState, tx| {
                let stop =
                    (s.ui.run.stop_after.as_deref() != Some(id.as_str())).then(|| id.clone());
                s.dispatch(act(RunAction::StopAfter(stop)), tx);
            })
            .child(label(words, 11.5, if reached { ink() } else { muted() }));
        chips = chips.child(chip);
        if stop == Some(index) && index + 1 < recipe.steps.len() {
            chips = chips.child(label("stops here", 11.5, muted()).key("run-stops-here"));
        }
    }
    chips
}

/// Run, and what it will make.
fn run_row(state: &AppState) -> El {
    let preview = state.run_preview();
    let (words, can_run, size) = match &preview {
        Ok(preview) => {
            let mut words = match preview.planned.len() {
                0 => "Nothing new to make.".to_owned(),
                1 => "Makes 1 result.".to_owned(),
                n => format!("Makes {n} results."),
            };
            match preview.existing {
                0 => {}
                1 => words.push_str(" 1 is made already."),
                n => words.push_str(&format!(" {n} are made already.")),
            }
            match preview.coming {
                0 => {}
                1 => words.push_str(" 1 is being made."),
                n => words.push_str(&format!(" {n} are being made.")),
            }
            let bytes = (preview.writes.bytes > 0).then_some(preview.writes);
            (words, !preview.planned.is_empty(), bytes)
        }
        Err(error) => (error.clone(), false, None),
    };
    let session_waits = state.ui.run.place == Where::Session && !state.model.backend.ready;
    let mut line = row()
        .key("run-row")
        .gap(14.)
        .items_center()
        .w_full()
        .child(
            action_button_icon(
                "run-start",
                "Run",
                Icon::Play,
                true,
                can_run,
                act(RunAction::Start),
            )
            .h(36.),
        )
        // What Run waits for is a next step, not a failure: marked, in the text colour.
        .children(preview.is_err().then(|| icon(Icon::Alert, 14., warning())))
        .child(
            label(
                if session_waits && can_run {
                    use crate::app::session::SessionWait;
                    match state.session_waiting() {
                        Some(SessionWait::Failed(_)) => format!(
                            "{words} The session did not start; Start session below tries again."
                        ),
                        Some(SessionWait::Stopped) => {
                            format!("{words} The session stopped; Start session below starts it.")
                        }
                        _ => format!("{words} Run starts the session first."),
                    }
                } else {
                    words
                },
                12.5,
                ink(),
            )
            .key("run-summary")
            .role("status")
            .wrap()
            .grow(1.)
            .min_w(0.),
        );
    if let Some(writes) = size {
        line = line.child(label(format!("Writes {}", writes.words()), 11.5, muted()));
    }
    // How long a run like this took last time, and whether the queue's limit stops it.
    let resources = match state.ui.run.place {
        Where::Queue => state.job_resources(studio_core::recipe::RUN).ok().flatten(),
        Where::Session => None,
    };
    // With nothing to make, a run takes no time.
    let took = state.last_run_ms(resources.as_ref()).filter(|_| can_run);
    if let Some(ms) = took {
        line = line.child(label(
            format!("Takes about {}", crate::ui::time_left(ms as f64 / 1000.)),
            11.5,
            muted(),
        ));
    }
    let Some(warning) = crate::app::scans::over_time_limit(took, resources.as_ref()) else {
        return line;
    };
    col()
        .gap(8.)
        .w_full()
        .child(line)
        .child(time_limit_note(warning))
}

/// A run that would outlast its time limit, in words.
pub(crate) fn time_limit_note(warning: String) -> El {
    row()
        .key("run-over-time-limit")
        .role("alert")
        .gap(7.)
        .items_start()
        .w_full()
        .child(icon(Icon::Alert, 14., warning_color()).mt(1.))
        .child(
            label(warning, 11.5, warning_color())
                .wrap()
                .grow(1.)
                .min_w(0.),
        )
}

/// The scan's results of every size.
fn results(state: &AppState, scan: &crate::project::Asset) -> El {
    let rows = state.scan_results(scan);
    let others = state.other_results(scan);
    let total: u64 = rows
        .iter()
        .filter_map(|r| r.bytes)
        .chain(
            others
                .iter()
                .filter_map(|a| crate::app::result::result_size(a)),
        )
        .sum();
    let mut table = col().key("scan-results").gap(0.).w_full().child(
        row()
            .gap(10.)
            .items_end()
            .pb(10.)
            .child(strong("Results", 15., ink()))
            .child(label(
                match (rows.len() + others.len(), total) {
                    (0, _) => "None yet. Run the recipe to make some.".to_owned(),
                    // Nothing is on disk until the first result is made.
                    (n, 0) => n.to_string(),
                    (n, bytes) => format!("{n}, using {}", crate::ui::files::file_size(bytes)),
                },
                12.,
                muted(),
            )),
    );
    if rows.is_empty() && others.is_empty() {
        return table;
    }
    table = table.child(
        result_cells(
            label("Result", 11., muted()).truncate(),
            label("How much", 11., muted()).truncate(),
            label("How far", 11., muted()).truncate(),
            label("Made", 11., muted()).truncate(),
            label("Size", 11., muted()).truncate(),
            label("State", 11., muted()).truncate(),
            el(),
        )
        .pb(8.),
    );
    for result in &rows {
        table = table.child(separator()).child(result_row(state, result));
    }
    if !others.is_empty() {
        table = table.child(separator()).child(
            label(
                "Made outside the recipe, with no record of a run",
                11.,
                muted(),
            )
            .pt(14.)
            .pb(4.),
        );
    }
    for other in others {
        table = table.child(separator()).child(other_row(other));
    }
    table
}

/// A result of the scan that no run of its recipe made, and Open.
fn other_row(asset: &crate::project::Asset) -> El {
    let id = asset.id.clone();
    result_cells(
        strong(&asset.name, 12.5, ink())
            .truncate()
            .help(&asset.name),
        el(),
        el(),
        number(crate::ui::when(asset.created), 12., muted()),
        number(
            crate::app::result::result_size(asset)
                .map(crate::ui::files::file_size)
                .unwrap_or_default(),
            12.,
            muted(),
        ),
        label("Ready", 12., forest()),
        button(
            &format!("open-other-{}", asset.id),
            "Open",
            false,
            true,
            move |s, tx| {
                s.dispatch(
                    UiAction::SelectAsset {
                        id: id.clone(),
                        extend: false,
                    },
                    tx,
                )
            },
        )
        .h(30.),
    )
    .key(format!("other-result-{}", asset.id))
    .py(10.)
}

fn result_row(state: &AppState, result: &ResultRow) -> El {
    let job = result
        .job
        .as_ref()
        .and_then(|id| state.model.jobs.iter().find(|j| &j.id == id));
    let (state_word, tone) = match (job, &result.asset) {
        (_, Some(_)) => ("Ready".to_owned(), forest()),
        (Some(job), None) if job.unconfirmed => (job.state_label.to_owned(), muted()),
        (Some(job), None) => match job.status {
            JobStatus::Running => (
                job.progress
                    .map_or_else(|| "Running".to_owned(), |p| format!("{:.0}%", p * 100.)),
                forest(),
            ),
            JobStatus::Queued => ("Queued".to_owned(), muted()),
            other => (format!("{other:?}"), warning()),
        },
        (None, None) => ("Not made".to_owned(), warning()),
    };
    let made = result.made.map(crate::ui::when).unwrap_or_default();
    let key = &result.key;
    let action = match (&result.asset, &result.job) {
        (Some(asset), _) => {
            let id = asset.clone();
            button(
                &format!("open-result-{key}"),
                "Open",
                false,
                true,
                move |s, tx| s.dispatch(act(RunAction::Open(id.clone())), tx),
            )
            .h(30.)
        }
        (None, Some(job)) => button(&format!("stop-result-{key}"), "Stop", false, true, {
            let job = job.clone();
            move |s, tx| s.dispatch(UiAction::CancelJob(job.clone()), tx)
        })
        .h(30.),
        _ => el(),
    };
    result_cells(
        strong(&result.name, 12.5, ink())
            .truncate()
            .help(&result.name),
        label(result.extent.words(result.rows), 12., ink()).truncate(),
        label(how_far(result), 12., ink()).truncate(),
        number(made, 12., muted()),
        number(
            result
                .bytes
                .map(crate::ui::files::file_size)
                .unwrap_or_default(),
            12.,
            muted(),
        ),
        label(state_word, 12., tone),
        action,
    )
    .key(format!("result-row-{key}"))
    .py(10.)
}

fn result_cells(name: El, much: El, far: El, made: El, size: El, word: El, action: El) -> El {
    row()
        .gap(10.)
        .items_center()
        .w_full()
        .child(name.grow(3.).min_w(0.))
        .child(much.w(100.))
        .child(far.grow(2.).min_w(0.))
        .child(made.w(92.))
        .child(size.w(56.))
        .child(word.w(64.))
        .child(el().w(60.).child(action))
}

/// The ending of an ordinal number: 1st, 2nd, 3rd, 4th, 11th.
fn ordinal_suffix(n: u32) -> &'static str {
    match (n % 10, n % 100) {
        (_, 11..=13) => "th",
        (1, _) => "st",
        (2, _) => "nd",
        (3, _) => "rd",
        _ => "th",
    }
}
