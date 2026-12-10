//! Overview: the whole project as a table, a row for each scan and a column for each result
//! its recipe makes, with one sentence that runs everything not yet made.
use rune::{El, ScrollSpec, col, el, row};
use studio_core::recipe::run::Where;

use super::chip::chip;
use super::controls::*;
use super::model::*;
use super::tokens::*;
use crate::AppState;
use crate::app::overview::{AT_ONCE, Cell};

const SCAN: f32 = 170.;
const TAKEN: f32 = 120.;
const CENTRE: f32 = 80.;
const RESULT: f32 = 150.;

pub(crate) fn page(state: &AppState) -> El {
    let Some(project) = &state.project else {
        return el();
    };
    let scans = state.overview_scans();
    let columns = state.overview_columns(&scans);
    let looks = state.needs_a_look(&scans);
    // Each scan counts the results its own recipe makes.
    let (made, making, makes) = scans
        .iter()
        .filter_map(|id| project.document.asset(id))
        .map(|scan| {
            let keys = state.overview_keys(scan);
            let cells: Vec<_> = keys
                .keys()
                .map(|name| state.overview_cell(scan, name, &keys))
                .collect();
            let made = cells.iter().filter(|c| matches!(c, Cell::Ready(_))).count();
            let making = cells
                .iter()
                .filter(|c| matches!(c, Cell::Making(_) | Cell::LastSeen))
                .count();
            (made, making, keys.len())
        })
        .fold((0, 0, 0), |(a, b, c), (d, e, f)| (a + d, b + e, c + f));
    let ticked = matches!(state.ticked(), crate::app::compare::Ticked::Scans(_));
    let subtitle = format!(
        "{} {}scan{} · {made} of {} whole-scan results made{}",
        scans.len(),
        if ticked { "ticked " } else { "" },
        if scans.len() == 1 { "" } else { "s" },
        makes,
        match looks.len() {
            0 => String::new(),
            1 => " · 1 needs a look".into(),
            n => format!(" · {n} need a look"),
        }
    );
    let mut page = col()
        .key("overview")
        .w_full()
        .gap(22.)
        .padding(28.)
        .child(
            col()
                .gap(5.)
                .child(strong(&project.document.name, 24., ink()))
                .child(label(subtitle, 12.5, muted())),
        )
        .child(run_card(state, making));
    if scans.is_empty() {
        page = page.child(help("Add scans to the project to see them here."));
    } else {
        page = page.child(table(state, &scans, &columns, &looks));
    }
    if !project.document.series.is_empty() {
        page = page.child(series(state));
    }
    col()
        .key("overview-scroll")
        .grow(1.)
        .min_h(0.)
        .w_full()
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(page)
}

/// The sentence that runs everything not yet made, and what it would make.
/// `making` counts the results already being made, which Run leaves alone.
fn run_card(state: &AppState, making: usize) -> El {
    let place = state.ui.overview_place;
    let mut places = row().gap(6.).flex_wrap();
    for (choice, words) in [
        (Where::Queue, "in the queue"),
        (Where::Session, "in the open session"),
    ] {
        places = places.child(chip(
            &format!(
                "overview-place-{}",
                if choice == Where::Queue {
                    "queue"
                } else {
                    "session"
                }
            ),
            words,
            place == choice,
            move |s, _| s.ui.overview_place = choice,
        ));
    }
    let preview = state.overview_preview();
    let array = place == Where::Queue && state.launcher() == Some("slurm");
    let (summary, ready) = match &preview {
        Ok((0, _, _)) if making > 0 => (
            format!(
                "Nothing new to make: {} still being made.",
                crate::wording::plural(making, "result")
            ),
            false,
        ),
        Ok((0, _, _)) => ("Everything here is made already.".to_owned(), false),
        Ok((results, scans, writes)) => (
            format!(
                "Makes {} over {}{}{}.",
                crate::wording::plural(*results, "result"),
                crate::wording::plural(*scans, "scan"),
                if array && *scans > 1 {
                    format!(
                        " as one Slurm array, {} scans at a time",
                        AT_ONCE.min(*scans)
                    )
                } else {
                    String::new()
                },
                if writes.bytes > 0 {
                    format!(". Writes {}", writes.words())
                } else {
                    String::new()
                }
            ),
            true,
        ),
        Err(error) => (error.clone(), false),
    };
    col()
        .key("overview-run")
        .gap(12.)
        .w_full()
        .padding(18.)
        .radius(10.)
        .fill(panel())
        .border(1., line())
        .child(
            row()
                .gap(8.)
                .flex_wrap()
                .items_center()
                .child(strong(
                    "Run each scan's recipe on the whole scan, through every step, for everything not yet made",
                    14.,
                    ink(),
                ).wrap())
                .child(places),
        )
        .child(
            row()
                .gap(14.)
                .items_center()
                .w_full()
                .child(
                    label(summary, 12., if preview.is_err() { warning() } else { muted() })
                        .key("overview-summary")
                        .wrap()
                        .grow(1.)
                        .min_w(0.),
                )
                .child(
                    button("overview-start", "Run", true, ready, |s, tx| {
                        s.dispatch(UiAction::OverviewRun, tx)
                    })
                    .w(120.),
                ),
        )
        .child(requested(state))
        .child(memory(state))
}

/// What each queued job asks of the computer, next to how to change it.
fn requested(state: &AppState) -> El {
    if state.ui.overview_place != Where::Queue {
        return el();
    }
    let Some(resources) = state.job_resources(studio_core::recipe::RUN).ok().flatten() else {
        return el();
    };
    label(
        format!("Each scan's job asks for {}.", resources.summary()),
        11.5,
        muted(),
    )
    .key("overview-asks")
    .wrap()
}

/// What the largest scan of the run needs in memory, beside what its job asks for.
fn memory(state: &AppState) -> El {
    use crate::app::overview::Need;
    let (words, tone) = match state.overview_need() {
        // Nothing left to make needs nothing.
        Need::Known(need) if need.host_bytes == 0 && need.device_bytes == 0 => return el(),
        Need::Known(need) => {
            let asked = (state.ui.overview_place == Where::Queue)
                .then(|| state.job_resources(studio_core::recipe::RUN).ok().flatten())
                .flatten()
                .and_then(|r| r.memory_mib)
                .map(|mib| mib << 20);
            // Where TomoJAX computes on the processor alone, its device is that memory.
            let mut words = if state.model.backend.device == "CPU" {
                format!(
                    "The largest scan needs about {} of memory.",
                    gigabytes(need.host_bytes.max(need.device_bytes))
                )
            } else {
                format!(
                    "The largest scan needs about {} of memory and {} on one GPU.",
                    gigabytes(need.host_bytes),
                    gigabytes(need.device_bytes)
                )
            };
            let short = asked.is_some_and(|asked| need.host_bytes > asked);
            if short {
                words.push_str(" That is more than the job asks for: raise its memory.");
            }
            (words, if short { warning() } else { muted() })
        }
        Need::Working => (
            "Working out how much memory each scan needs…".into(),
            muted(),
        ),
        Need::Failed(why) => (
            format!("Studio could not work out the memory: {why}"),
            warning(),
        ),
        Need::NoSession => (
            "How much memory each scan needs shows while a session is open.".into(),
            muted(),
        ),
    };
    label(words, 11.5, tone).key("overview-memory").wrap()
}

/// Bytes as gigabytes, as a job's memory is asked for; under a gigabyte, megabytes.
pub(super) fn gigabytes(bytes: u64) -> String {
    let gb = bytes as f64 / f64::from(1u32 << 30);
    if gb < 1. {
        format!(
            "{:.0} MB",
            (bytes as f64 / f64::from(1u32 << 20)).ceil().max(1.)
        )
    } else if gb < 10. {
        format!("{gb:.1} GB")
    } else {
        format!("{gb:.0} GB")
    }
}

fn table(
    state: &AppState,
    scans: &[String],
    columns: &[String],
    looks: &std::collections::HashMap<String, String>,
) -> El {
    let Some(project) = &state.project else {
        return el();
    };
    let mut header = row()
        .gap(12.)
        .pb(8.)
        .w_full()
        .child(label("Scan", 11., muted()).w(SCAN))
        .child(label("Added", 11., muted()).w(TAKEN))
        .child(label("Centre", 11., muted()).w(CENTRE));
    for name in columns {
        header = header.child(label(name, 11., muted()).w(RESULT).truncate().help(name));
    }
    let mut table = col()
        .key("overview-table")
        .role("table")
        .label("Scans and their results")
        .w_full()
        .child(header);
    for scan in scans.iter().filter_map(|id| project.document.asset(id)) {
        table = table
            .child(separator())
            .child(scan_row(state, scan, columns, looks.get(&scan.id)));
    }
    table
}

fn scan_row(
    state: &AppState,
    scan: &crate::project::Asset,
    columns: &[String],
    look: Option<&String>,
) -> El {
    let id = scan.id.clone();
    let mut name = col().w(SCAN).gap(3.).child(
        el().key(format!(
            "overview-scan-{}",
            crate::app::scans::slug(&scan.name)
        ))
        .role("link")
        .label(&scan.name)
        .focusable(true)
        .focus_ring(1.5, 1., forest())
        .on_press_tx(move |s: &mut AppState, tx| {
            s.dispatch(
                UiAction::SelectAsset {
                    id: id.clone(),
                    extend: false,
                },
                tx,
            );
            s.set_workspace(Workspace::Scans);
        })
        .child(
            mono_strong(&scan.name, 12., forest())
                .truncate()
                .help(&scan.name),
        ),
    );
    if let Some(look) = look {
        name = name.child(
            label(format!("Needs a look · {look}"), 11., warning())
                .wrap()
                .key(format!(
                    "overview-look-{}",
                    crate::app::scans::slug(&scan.name)
                )),
        );
    }
    let centre = state
        .found_centre(scan)
        .map_or_else(|| "not yet".to_owned(), super::column);
    let mut line = row()
        .key(format!(
            "overview-row-{}",
            crate::app::scans::slug(&scan.name)
        ))
        .role("row")
        .gap(12.)
        .py(10.)
        .w_full()
        .items_start()
        .child(name)
        .child(number(super::when(scan.created), 11.5, muted()).w(TAKEN))
        .child(number(centre, 11.5, ink()).w(CENTRE));
    let keys = state.overview_keys(scan);
    for column in columns {
        line = line.child(cell(state, scan, column, &keys).w(RESULT));
    }
    line
}

/// A cell: Ready opens the result; anything else says where it stands.
fn cell(
    state: &AppState,
    scan: &crate::project::Asset,
    name: &str,
    keys: &std::collections::HashMap<String, String>,
) -> El {
    let key = format!(
        "overview-cell-{}-{}",
        crate::app::scans::slug(&scan.name),
        crate::app::scans::slug(name)
    );
    match state.overview_cell(scan, name, keys) {
        Cell::Ready(id) => el()
            .key(key)
            .role("link")
            .label(format!("{name} of {}: ready", scan.name))
            .focusable(true)
            .focus_ring(1.5, 1., forest())
            .on_press_tx(move |s: &mut AppState, tx| {
                s.dispatch(
                    UiAction::Run(crate::app::scans::RunAction::Open(id.clone())),
                    tx,
                )
            })
            .child(strong("Ready", 12., forest())),
        Cell::Making(Some(progress)) => {
            number(format!("{:.0}%", progress * 100.), 12., forest()).key(key)
        }
        Cell::Making(None) => label("Waiting", 12., muted()).key(key),
        Cell::LastSeen => label("Last seen being made", 12., muted()).key(key),
        Cell::Failed(reason) => label(format!("Failed · {reason}"), 11.5, error())
            .key(key)
            .wrap(),
        Cell::Part(words) => label(words, 12., muted()).key(key),
        Cell::NotMade => label("·", 12., muted())
            .key(key)
            .label(format!("{name} of {}: not made", scan.name))
            .help("Not made"),
        Cell::NotInRecipe => label("—", 12., muted())
            .key(key)
            .help("Not in this scan's recipe"),
    }
}

/// The project's series: each watched folder, how far its scans are, and what needs a look.
fn series(state: &AppState) -> El {
    let Some(project) = &state.project else {
        return el();
    };
    let doc = &project.document;
    let mut list = col().key("overview-series").gap(10.).w_full();
    for series in &doc.series {
        let runs = series.runs(doc);
        let done = runs
            .iter()
            .flatten()
            .filter(|j| j.status == crate::project::JobStatus::Completed)
            .count();
        let looks = series.review(&runs).len();
        let id = series.id.clone();
        let watch_id = series.id.clone();
        list = list.child(
            row()
                .gap(14.)
                .items_center()
                .w_full()
                .padding(12.)
                .radius(8.)
                .fill(panel())
                .border(1., line())
                .child(
                    col()
                        .gap(3.)
                        .grow(1.)
                        .min_w(0.)
                        .child(strong(series.folder.name(), 13., ink()))
                        .child(label(
                            format!(
                                "{done} of {} scans done{}",
                                series.members.len(),
                                match looks {
                                    0 => String::new(),
                                    1 => " · 1 needs a look".into(),
                                    n => format!(" · {n} need a look"),
                                }
                            ),
                            11.5,
                            if looks > 0 { warning() } else { muted() },
                        )),
                )
                .child(
                    switch(
                        &format!("overview-watch-{}", series.id),
                        "Watch the folder for new scans",
                        series.watch,
                        true,
                        move |s, _| s.toggle_watch(&watch_id),
                    )
                    // A switch fills its row unless told its width.
                    .w(250.),
                )
                .child(
                    quiet_button(
                        &format!("overview-review-{}", series.id),
                        if looks > 0 { "Review" } else { "Open" },
                        false,
                        move |s, _| s.show_series(&id),
                    )
                    .h(30.),
                ),
        );
    }
    section("Series", list)
}
