//! The scan's results table: what its runs made and are making, and results made elsewhere.
use rune::{El, col, el, row};

use super::super::{controls::*, model::*, tokens::*};
use super::act;
use crate::AppState;
use crate::app::scans::{ResultRow, RunAction, how_far};

/// The scan's results of every size.
pub(super) fn results(state: &AppState, scan: &crate::project::Asset) -> El {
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
    // Too narrow for every column (an agent beside it, a small window): how much and how far
    // go under the name, and the made time and size are left to the result's record.
    let narrow = rune::memo::layout_with("scan-results", |r| r[2] < NARROW_TABLE).unwrap_or(false);
    let heading = |words: &str| (!narrow).then(|| label(words, 11., muted()).truncate());
    table = table.child(
        result_cells(
            narrow,
            label("Result", 11., muted()).truncate(),
            [
                heading("How much").unwrap_or_else(el),
                heading("How far").unwrap_or_else(el),
            ],
            [
                label("Made", 11., muted()).truncate(),
                label("Size", 11., muted()).truncate(),
            ],
            label("State", 11., muted()).truncate(),
            el(),
        )
        .pb(8.),
    );
    for result in &rows {
        table = table
            .child(separator())
            .child(result_row(state, result, narrow));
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
        table = table.child(separator()).child(other_row(other, narrow));
    }
    table
}

/// A result of the scan that no run of its recipe made, and Open.
fn other_row(asset: &crate::project::Asset, narrow: bool) -> El {
    let id = asset.id.clone();
    result_cells(
        narrow,
        strong(&asset.name, 12.5, ink())
            .truncate()
            .help(&asset.name),
        [el(), el()],
        [
            number(crate::ui::when(asset.created), 12., muted()),
            number(
                crate::app::result::result_size(asset)
                    .map(crate::ui::files::file_size)
                    .unwrap_or_default(),
                12.,
                muted(),
            ),
        ],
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

fn result_row(state: &AppState, result: &ResultRow, narrow: bool) -> El {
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
    // Under the name, the two read as a muted detail line.
    let detail = if narrow { muted() } else { ink() };
    result_cells(
        narrow,
        strong(&result.name, 12.5, ink())
            .truncate()
            .help(&result.name),
        [
            label(result.extent.words(result.rows), 12., detail).truncate(),
            label(how_far(result), 12., detail).truncate(),
        ],
        [
            number(made, 12., muted()),
            number(
                result
                    .bytes
                    .map(crate::ui::files::file_size)
                    .unwrap_or_default(),
                12.,
                muted(),
            ),
        ],
        label(state_word, 12., tone),
        action,
    )
    .key(format!("result-row-{key}"))
    .py(10.)
}

/// Below this width the results table cannot hold every column.
const NARROW_TABLE: f32 = 560.;

/// One row of the results table: the name, [how much, how far], [made, size], the state
/// word and its action.
fn result_cells(
    narrow: bool,
    name: El,
    [much, far]: [El; 2],
    [made, size]: [El; 2],
    word: El,
    action: El,
) -> El {
    let cells = row().gap(10.).items_center().w_full();
    let cells = if narrow {
        cells.child(
            col()
                .gap(3.)
                .grow(1.)
                .min_w(0.)
                .child(name)
                .child(row().gap(8.).child(much.min_w(0.)).child(far.min_w(0.))),
        )
    } else {
        cells
            .child(name.grow(3.).min_w(0.))
            .child(much.w(100.))
            .child(far.grow(2.).min_w(0.))
            .child(made.w(92.))
            .child(size.w(56.))
    };
    cells.child(word.w(64.)).child(el().w(60.).child(action))
}
