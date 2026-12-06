//! Comparing ticked results: side by side, flipped through one at a time, or one taken from
//! another. Every pane shows the same place, zoom and display window.
use rune::{El, col, el, row};

use super::controls::*;
use super::model::*;
use super::tokens::*;
use super::viewer::{Segment, canvas_segments, image, image_footer, zoom_controls};
use crate::AppState;
use crate::app::compare::short_name;
use crate::project::Asset;

/// One compared result as its pane names it.
struct Pane<'a> {
    asset: &'a Asset,
    /// The result's name under its scan, or the scan's name across scans.
    title: String,
    /// When across scans, the time the scan was taken; otherwise nothing.
    detail: String,
}

fn panes(state: &AppState) -> Vec<Pane<'_>> {
    let Some(project) = &state.project else {
        return vec![];
    };
    let doc = &project.document;
    let across = across_scans(state);
    state
        .model
        .compared
        .iter()
        .filter_map(|id| doc.asset(id))
        .map(|asset| {
            let scan = asset.parent.as_deref().and_then(|p| doc.asset(p));
            match scan {
                Some(scan) if across => Pane {
                    asset,
                    title: scan.name.clone(),
                    detail: super::when(scan.created),
                },
                Some(scan) => Pane {
                    asset,
                    title: short_name(&asset.name, &scan.name),
                    detail: String::new(),
                },
                None => Pane {
                    asset,
                    title: asset.name.clone(),
                    detail: String::new(),
                },
            }
        })
        .collect()
}

/// Whether the comparison is of one result across several scans.
fn across_scans(state: &AppState) -> bool {
    matches!(state.ticked(), crate::app::compare::Ticked::Scans(_))
}

pub(crate) fn page(state: &AppState) -> El {
    let panes = panes(state);
    let mut page = col()
        .key("compare-workspace")
        .padding(20.)
        .gap(14.)
        .min_h(0.)
        .min_w(0.)
        .w_full()
        .h_full()
        .child(heading(state, &panes));
    if panes.len() < 2 {
        return page.child(
            el().grow(1.).min_h(0.).center().child(
                col()
                    .gap(12.)
                    .max_w(400.)
                    .child(icon(Icon::Compare, 32., forest()))
                    .child(strong("Tick two results or more", 18., ink()))
                    .child(help(
                        "Tick results in the list to compare them here, or tick scans to \
                         compare the same result across them.",
                    )),
            ),
        );
    }
    let plane = state.ui.compare_plane;
    let body = match state.ui.compare_mode {
        CompareMode::SideBySide => side_by_side(state, &panes, plane),
        CompareMode::Flip => flip(state, &panes, plane),
        CompareMode::Difference => difference(state, &panes, plane),
    };
    let next = whole_like(state, &panes);
    page = page.child(
        col()
            .key("compare-canvas")
            .grow(1.)
            .min_h(0.)
            .min_w(0.)
            .radius(10.)
            .clip_rounded(10.)
            .fill(canvas_bg())
            .child(toolbar(state))
            .child(body)
            .child(image_footer(state, plane, true)),
    );
    page.child(next)
}

/// Under Flip through, a trial on screen can be run on the whole scan.
fn whole_like(state: &AppState, panes: &[Pane]) -> El {
    let shown = panes.get(state.ui.compare_flip);
    let trial = shown.filter(|p| p.asset.made.as_ref().is_some_and(|m| !m.extent.is_whole()));
    let (CompareMode::Flip, Some(pane)) = (state.ui.compare_mode, trial) else {
        return el();
    };
    let id = pane.asset.id.clone();
    row()
        .gap(12.)
        .items_center()
        .child(label("Happy with this one?", 12., muted()))
        .child(button(
            "compare-run-whole",
            &format!("Run the whole scan like \u{201c}{}\u{201d}", pane.title),
            true,
            true,
            move |s, tx| {
                s.dispatch(
                    UiAction::Run(crate::app::scans::RunAction::WholeLike(id.clone())),
                    tx,
                )
            },
        ))
}

fn heading(state: &AppState, panes: &[Pane]) -> El {
    let scan_name = |pane: &Pane| {
        let project = state.project.as_ref()?;
        let scan = project.document.asset(pane.asset.parent.as_deref()?)?;
        Some(scan.name.clone())
    };
    let (title, detail) = if across_scans(state) {
        let name = state.ui.compare_name.clone().unwrap_or_default();
        let times: Vec<&str> = panes.iter().map(|p| p.detail.as_str()).collect();
        let span = match (times.first(), times.last()) {
            (Some(first), Some(last)) if first != last => format!("{first} to {last} · "),
            _ => String::new(),
        };
        (
            format!("{} scans", panes.len()),
            format!("{span}{name}, the same slice in each"),
        )
    } else {
        let scans: std::collections::BTreeSet<_> = panes.iter().filter_map(scan_name).collect();
        let of = match scans.iter().next() {
            Some(scan) if scans.len() == 1 => format!(" of {scan}"),
            _ => String::new(),
        };
        (
            format!("{} results{of}", panes.len()),
            "The same slice in each".to_owned(),
        )
    };
    col()
        .gap(4.)
        .child(strong(title, 22., ink()).key("compare-title"))
        .child(label(detail, 12., muted()))
}

fn toolbar(state: &AppState) -> El {
    let plane = state.ui.compare_plane;
    let mode = state.ui.compare_mode;
    let planes = [PlaneKind::Axial, PlaneKind::Coronal, PlaneKind::Sagittal]
        .into_iter()
        .map(|p| {
            Segment::new(
                format!("compare-plane-{}", p.title().to_lowercase()),
                p.title(),
                p == plane,
                UiAction::ComparePlane(p),
            )
        })
        .collect();
    let modes = [
        (CompareMode::SideBySide, "Side by side"),
        (CompareMode::Flip, "Flip through"),
        (CompareMode::Difference, "Difference"),
    ]
    .into_iter()
    .map(|(m, title)| {
        Segment::new(
            format!("compare-mode-{}", title.to_lowercase().replace(' ', "-")),
            title,
            m == mode,
            UiAction::CompareMode(m),
        )
    })
    .collect();
    // A narrow window wraps the zoom controls onto a second line rather than cut them off.
    let mut bar = row()
        .min_h(42.)
        .w_full()
        .px(14.)
        .py(4.)
        .gaps(4., 12.)
        .flex_wrap()
        .items_center()
        .fill(canvas_bg())
        .child(canvas_segments(planes))
        .child(canvas_segments(modes));
    if mode == CompareMode::Flip {
        let playing = state.ui.compare_playing.is_some();
        bar = bar.child(canvas_segments(vec![Segment::new(
            "compare-play",
            if playing { "Pause" } else { "Play" },
            playing,
            UiAction::ComparePlay(!playing),
        )]));
    }
    bar.child(
        label(
            "Linked: slice, zoom and display window",
            11.,
            canvas_muted(),
        )
        .truncate()
        .min_w(0.)
        .shrink(),
    )
    .child(spacer())
    .child(zoom_controls(state))
}

/// A pane's name over its image.
fn caption(pane: &Pane, extra: &str) -> El {
    let mut line = row().h(34.).px(12.).gap(10.).items_center().child(
        strong(&pane.title, 12., canvas_ink())
            .truncate()
            .min_w(0.)
            .shrink()
            .help(&pane.asset.name),
    );
    if !pane.detail.is_empty() {
        line = line.child(number(&pane.detail, 11., canvas_muted()));
    }
    if !extra.is_empty() {
        line = line
            .child(spacer())
            .child(label(extra, 11., canvas_muted()));
    }
    line
}

/// Panes in a grid as square as the count allows: one row up to three, then two rows.
fn side_by_side(state: &AppState, panes: &[Pane], plane: PlaneKind) -> El {
    let columns = match panes.len() {
        0..=3 => panes.len().max(1),
        4 => 2,
        n => n.div_ceil(2),
    };
    let mut grid = col().gap(2.).grow(1.).min_h(0.).min_w(0.);
    for (r, chunk) in panes.chunks(columns).enumerate() {
        let mut line = row().gap(2.).grow(1.).min_h(0.).min_w(0.);
        for (c, pane) in chunk.iter().enumerate() {
            let place = r * columns + c;
            line = line.child(
                col()
                    .key(format!("compare-pane-{place}"))
                    .grow(1.)
                    .w(0.)
                    .min_w(0.)
                    .min_h(0.)
                    .fill(canvas_bg())
                    .child(caption(pane, ""))
                    .child(image(state, plane, AppState::compare_slot(place), true)),
            );
        }
        // A short last row keeps its panes the size of the others.
        for _ in chunk.len()..columns {
            line = line.child(el().grow(1.).w(0.));
        }
        grid = grid.child(line);
    }
    grid
}

/// One result at a time, with a strip to step along.
fn flip(state: &AppState, panes: &[Pane], plane: PlaneKind) -> El {
    let shown = state.ui.compare_flip.min(panes.len() - 1);
    let place = format!("{} of {}", shown + 1, panes.len());
    let mut strip = row()
        .key("compare-strip")
        .role("tablist")
        .label("Compared results")
        .gap(4.)
        .px(12.)
        .py(8.)
        .w_full()
        .flex_wrap()
        .on_key(|s: &mut AppState, event, tx| {
            let count = s.model.compared.len().max(1);
            let step = match event.key {
                rune::Key::Left => count - 1,
                rune::Key::Right => 1,
                _ => return false,
            };
            let next = (s.ui.compare_flip + step) % count;
            s.dispatch(UiAction::CompareFlip(next), tx);
            tx.focus(format!("compare-flip-{next}"), true);
            true
        });
    for (i, pane) in panes.iter().enumerate() {
        let selected = i == shown;
        let title = if pane.detail.is_empty() {
            pane.title.clone()
        } else {
            pane.detail.clone()
        };
        strip = strip.child(
            el().key(format!("compare-flip-{i}"))
                .role("tab")
                .label(&pane.title)
                .focus_selected(selected)
                .focusable(true)
                .focus_ring(2., 0., canvas_ink())
                .h(28.)
                .px(10.)
                .center()
                .radius(5.)
                .fill(if selected {
                    canvas_ink().alpha(0.16)
                } else {
                    canvas_bg()
                })
                .hover(canvas_ink().alpha(0.08))
                .on_press_tx(move |s: &mut AppState, tx| s.dispatch(UiAction::CompareFlip(i), tx))
                .child(
                    strong(
                        title,
                        11.5,
                        if selected {
                            canvas_ink()
                        } else {
                            canvas_muted()
                        },
                    )
                    .truncate()
                    .max_w(180.),
                ),
        );
    }
    col()
        .key("compare-flip")
        .grow(1.)
        .min_h(0.)
        .min_w(0.)
        .fill(canvas_bg())
        .child(caption(
            &panes[shown],
            &format!("{place} · left and right arrows step"),
        ))
        .child(image(state, plane, AppState::compare_slot(shown), true))
        .child(strip)
}

/// The first of the pair minus the second.
fn difference(state: &AppState, panes: &[Pane], plane: PlaneKind) -> El {
    let [a, b] = state.ui.compare_pair.map(|p| p.min(panes.len() - 1));
    let mut body = col().grow(1.).min_h(0.).min_w(0.).fill(canvas_bg()).child(
        row()
            .h(34.)
            .px(12.)
            .gap(8.)
            .items_center()
            .child(
                strong(&panes[a].title, 12., canvas_ink())
                    .truncate()
                    .shrink(),
            )
            .child(strong("minus", 12., canvas_muted()))
            .child(
                strong(&panes[b].title, 12., canvas_ink())
                    .truncate()
                    .shrink(),
            ),
    );
    if let Some(note) = &state.model.comparison_note {
        body = body.child(
            label(note, 12., canvas_ink())
                .wrap()
                .px(12.)
                .pb(8.)
                .key("comparison-note"),
        );
    }
    body.child(image(state, plane, DIFFERENCE_SLOT, true))
        .child(difference_scale(state, &panes[a].title))
}

/// What the difference's grays mean: mid-gray is no change, lighter where the first is
/// higher, across the symmetric window it is drawn on.
fn difference_scale(state: &AppState, first: &str) -> El {
    let Some(reach) = state.difference_reach() else {
        return el();
    };
    const STEPS: usize = 24;
    let mut bar = row().h(8.).w(240.).radius(2.).clip_rounded(2.);
    for step in 0..STEPS {
        let level = (255 * step / (STEPS - 1)) as u8;
        bar = bar.child(el().grow(1.).h_full().fill(color([level, level, level])));
    }
    let value = |v: f32| super::compact_number(f64::from(v));
    row()
        .key("difference-scale")
        .role("group")
        .label("Difference scale")
        .h(40.)
        .px(12.)
        .gap(10.)
        .items_center()
        .child(number(value(-reach), 11., canvas_muted()))
        .child(
            col()
                .gap(3.)
                .items_center()
                .child(bar)
                .child(label("same", 10.5, canvas_muted())),
        )
        .child(number(value(reach), 11., canvas_muted()))
        .child(
            label(
                format!("Lighter where {first} is higher"),
                11.,
                canvas_muted(),
            )
            .truncate()
            .min_w(0.)
            .shrink(),
        )
}

/// The inspector beside a comparison: what is compared and, for Difference, which two.
pub(crate) fn inspector(state: &AppState) -> El {
    let panes = panes(state);
    let mut body = col().gap(18.).w_full();
    if across_scans(state) {
        body = body.child(name_choice(state));
    }
    let mut list = col().gap(6.).w_full();
    for (i, pane) in panes.iter().enumerate() {
        let id = pane.asset.id.clone();
        list = list.child(
            row()
                .gap(8.)
                .items_center()
                .w_full()
                .child(number(format!("{}", i + 1), 11., muted()).w(14.))
                .child(
                    strong(&pane.title, 12., ink())
                        .truncate()
                        .min_w(0.)
                        .grow(1.)
                        .help(&pane.asset.name),
                )
                .child(
                    quiet_button(&format!("compare-open-{i}"), "Open", false, move |s, tx| {
                        s.dispatch(
                            UiAction::SelectAsset {
                                id: id.clone(),
                                extend: false,
                            },
                            tx,
                        )
                    })
                    .h(28.),
                ),
        );
    }
    body = body.child(section("Compared", list));
    if state.ui.compare_mode == CompareMode::Difference {
        body = body.child(pair_choice(state, &panes));
    }
    body
}

/// Across scans, which of their results to show.
fn name_choice(state: &AppState) -> El {
    let crate::app::compare::Ticked::Scans(scans) = state.ticked() else {
        return el();
    };
    let shown = state.ui.compare_name.as_deref();
    let mut choices = row().gap(6.).flex_wrap().w_full();
    for (name, count) in state.names_across(&scans) {
        let words = if count == scans.len() {
            name.clone()
        } else {
            format!("{name} ({count} of {})", scans.len())
        };
        let key = format!("compare-name-{}", crate::app::scans::slug(&name));
        choices = choices.child(super::chip::chip(
            &key,
            &words,
            shown == Some(name.as_str()),
            move |s, tx| s.dispatch(UiAction::CompareName(name.clone()), tx),
        ));
    }
    section("Each scan's result", choices)
}

/// Which result Difference takes from which.
fn pair_choice(state: &AppState, panes: &[Pane]) -> El {
    let [a, b] = state.ui.compare_pair;
    let mut body = col().gap(10.).w_full();
    for (title, side) in [("From", 0usize), ("Take away", 1)] {
        let mut choices = row().gap(6.).flex_wrap().w_full();
        for (i, pane) in panes.iter().enumerate() {
            // Choosing the other side's result swaps the two.
            let pair = if side == 0 {
                [i, if i == b { a } else { b }]
            } else {
                [if i == a { b } else { a }, i]
            };
            let chosen = if side == 0 { a == i } else { b == i };
            choices = choices.child(super::chip::chip(
                &format!("difference-{}-{i}", if side == 0 { "from" } else { "take" }),
                &pane.title,
                chosen,
                move |s, tx| s.dispatch(UiAction::CompareDifference(pair), tx),
            ));
        }
        body = body.child(label(title, 11.5, muted())).child(choices);
    }
    section("Difference", body)
}
