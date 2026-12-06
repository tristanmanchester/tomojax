//! A series: one recipe over a folder of scans, its progress, the values found per scan and a
//! contact sheet of the results, with the scans that need a look reviewed worst first.
use super::*;
use crate::app::series::PAGE;
use rune::{Phase, Shape, canvas};
use std::collections::BTreeSet;
use studio_core::{
    project::{Job, JobStatus},
    series::{Concern, Series, median},
};

mod inspector;
pub(super) use inspector::inspector;

pub(super) fn grouped(state: &AppState) -> BTreeSet<&str> {
    state
        .project
        .iter()
        .flat_map(|p| &p.document.series)
        .flat_map(|s| &s.members)
        .map(|m| m.scan.as_str())
        .collect()
}

/// How far a series has got: finished, running and waiting runs, and the scans to look at.
struct Progress {
    total: usize,
    done: usize,
    running: usize,
    queued: usize,
    concerns: usize,
}

impl Progress {
    fn of(series: &Series, runs: &[Option<&Job>]) -> Self {
        let count =
            |status: JobStatus| runs.iter().flatten().filter(|j| j.status == status).count();
        Self {
            total: series.members.len(),
            done: count(JobStatus::Completed),
            running: count(JobStatus::Running),
            queued: count(JobStatus::Queued),
            concerns: series.review(runs).len(),
        }
    }
    fn fraction(&self, n: usize) -> f32 {
        n as f32 / self.total.max(1) as f32
    }
    /// The bar under the counts: finished, then running.
    fn bar(&self, height: f32) -> El {
        row()
            .h(height)
            .w_full()
            .radius(height / 2.)
            .clip_rounded(height / 2.)
            .fill(line())
            .child(
                el().h_full()
                    .w_frac(self.fraction(self.done))
                    .fill(forest()),
            )
            .child(
                el().h_full()
                    .w_frac(self.fraction(self.running))
                    .fill(color([0x9C, 0xB8, 0xA2])),
            )
    }
}

/// Each series as a folder in the project tree, its scans listed under it when open.
pub(super) fn folders(state: &AppState, mut list: El) -> El {
    let Some(p) = &state.project else { return list };
    for series in &p.document.series {
        let progress = Progress::of(series, &series.runs(&p.document));
        let id = series.id.clone();
        let active = state.series.active.as_ref() == Some(&id);
        let expanded = state.series.expanded.contains(&id);
        let folder = id.clone();
        let (subtitle, tone) = if progress.concerns > 0 {
            (
                format!("Series · {} need a look", progress.concerns),
                warning(),
            )
        } else if progress.running > 0 {
            (format!("Series · {} running", progress.running), muted())
        } else {
            ("Series".to_owned(), muted())
        };
        let name = row()
            .gap(7.)
            .items_center()
            .w_full()
            .child(
                icon_button(
                    &format!("expand-{id}"),
                    if expanded {
                        "Hide the series' scans"
                    } else {
                        "Show the series' scans"
                    },
                    if expanded { Icon::Down } else { Icon::Right },
                    true,
                    move |s, _| {
                        if !s.series.expanded.remove(&folder) {
                            s.series.expanded.insert(folder.clone());
                        }
                    },
                )
                .size(18., 24.),
            )
            .child(icon(
                Icon::Folder,
                15.,
                if active { forest() } else { muted() },
            ))
            .child(
                strong(series.folder.name(), 12.5, ink())
                    .grow(1.)
                    .min_w(0.)
                    .truncate(),
            )
            .child(number(
                format!("{}/{}", progress.done, progress.total),
                11.,
                muted(),
            ));
        list = list.child(
            col()
                .key(&series.id)
                .role("treeitem")
                .label(series.folder.name())
                .focus_selected(active)
                .focusable(true)
                .w_full()
                .min_w(0.)
                .pl(8.)
                .pr(8.)
                .py(9.)
                .gap(5.)
                .radius(6.)
                .fill(if active { sage() } else { paper() })
                .hover(forest().alpha(0.045))
                .focus_ring(1.5, 0., forest())
                .help(series.folder.to_string())
                .on_press_tx(move |s: &mut AppState, _| s.show_series(&id))
                .child(name)
                .child(label(subtitle, 11., tone).min_w(0.).truncate().pl(47.))
                .child(col().pl(47.).w_full().child(progress.bar(3.))),
        );
        if expanded {
            for member in &series.members {
                if let Some(asset) = state.model.assets.iter().find(|a| a.id == member.scan) {
                    list = list.child(super::asset_branch(state, asset, 1));
                }
            }
        }
    }
    list
}

fn metric(job: &Job, index: usize) -> Option<f64> {
    match index {
        1 => job.found.coverage,
        2 => job.found.views.map(|v| v as f64),
        _ => job.found.column,
    }
}

/// A short tag for a scan that needs a look, shown on its tile.
fn concern_tag(reason: &str) -> &'static str {
    match reason {
        "Run did not finish" => "Run failed",
        "Acquisition stopped early" => "Partial scan",
        "Centre differs from nearby scans" => "Centre off",
        _ => "Fewer views",
    }
}

/// The value the picker shows for each scan, as a dot above or below the series median.
fn chart(state: &AppState, series: &Series, runs: &[Option<&Job>], review: &[Concern]) -> El {
    let which = state.series.metric;
    let picker = segmented(
        "Value per scan",
        ["Centre", "Angular coverage", "Views"]
            .into_iter()
            .enumerate()
            .map(|(i, name)| {
                segment(
                    &format!("series-metric-{i}"),
                    name,
                    which == i,
                    move |s, _| s.series.metric = i,
                )
            }),
    );
    let values: Vec<_> = runs
        .iter()
        .map(|j| j.and_then(|j| metric(j, which)))
        .collect();
    let mid = median(
        &mut values
            .iter()
            .zip(&series.members)
            .filter(|(_, m)| !m.excluded)
            .filter_map(|(v, _)| *v)
            .collect::<Vec<_>>(),
    );
    let centre = mid.unwrap_or_default();
    let reach = values
        .iter()
        .flatten()
        .map(|v| (v - centre).abs())
        .fold(1., f64::max);
    let unit = ["px", "°", "views"][which];
    let plot = plot(state, series, &values, centre, reach, review);
    col()
        .key("series-values")
        .grow(1.)
        .min_w(0.)
        .padding(14.)
        .gap(10.)
        .radius(10.)
        .fill(paper())
        .border(1., line())
        .child(picker)
        .child(
            label(
                mid.map_or_else(
                    || "Values appear as scans finish.".into(),
                    |v| {
                        format!(
                            "{unit} from the series median, {}",
                            compact_number((v * 100.).round() / 100.)
                        )
                    },
                ),
                11.,
                muted(),
            )
            .truncate(),
        )
        .child(plot)
}

/// One dot per scan, at its distance from the median; flagged scans in the warning colour.
fn plot(
    state: &AppState,
    series: &Series,
    values: &[Option<f64>],
    centre: f64,
    reach: f64,
    review: &[Concern],
) -> El {
    let (w, h) = (400_f32, 84_f32);
    let x = |i: usize| (i as f32 + 0.5) / values.len().max(1) as f32 * w;
    let y = |v: f64| h / 2. - ((v - centre) / reach) as f32 * (h / 2. - 6.);
    let mut shape = Shape::new()
        .view_box(w, h)
        .stroke(vec![[0., h / 2.], [w, h / 2.]], 1., line());
    let measured: Vec<_> = values
        .iter()
        .enumerate()
        .filter_map(|(i, v)| v.map(|v| [x(i), y(v)]))
        .collect();
    if measured.len() > 1 {
        shape = shape.stroke(measured, 1.2, forest().alpha(0.55));
    }
    for (i, value) in values.iter().enumerate() {
        let Some(v) = value else { continue };
        let flagged = review.iter().any(|c| c.index == i);
        let excluded = series.members[i].excluded;
        let size = if state.series.selected.contains(&i) {
            7.
        } else {
            5.
        };
        let tone = if excluded {
            muted()
        } else if flagged {
            warning()
        } else {
            forest()
        };
        shape = shape.rounded_rect(
            [x(i) - size / 2., y(*v) - size / 2., size, size],
            size / 2.,
            tone,
        );
    }
    let count = values.len();
    let current = state.series.anchor;
    let last = count.saturating_sub(1);
    let plot = canvas(shape)
        .key("series-chart")
        .role("slider")
        .label("Choose a scan by its value")
        .focusable(count > 0)
        .disabled(count == 0)
        .focus_ring(1.5, 0., forest())
        .range_value(state.series.anchor as f64, 0., last as f64)
        .range_step(1.)
        .on_step(move |s: &mut AppState, steps, tx| {
            let i = current.saturating_add_signed(steps as isize).min(last);
            s.choose_series_scan(i, tx.mods().shift)
        })
        .on_step_limit(move |s: &mut AppState, end, tx| {
            let i = if end { last } else { 0 };
            s.choose_series_scan(i, tx.mods().shift)
        })
        .w_full()
        .h(h)
        .on_drag(move |s: &mut AppState, d, tx| {
            if matches!(d.phase, Phase::Down) && count > 0 {
                let i = ((d.x / d.w.max(1.)) * count as f32).floor() as usize;
                s.choose_series_scan(i.min(count - 1), tx.mods().shift);
            }
        });
    let scale = col()
        .w(34.)
        .h(h)
        .justify_between()
        .child(number(format!("+{}", compact_number(reach)), 10., muted()))
        .child(number("0", 10., muted()))
        .child(number(format!("−{}", compact_number(reach)), 10., muted()));
    row()
        .gap(6.)
        .w_full()
        .child(scale)
        .child(plot.grow(1.).min_w(0.))
}

/// Finished, running, waiting and flagged scans over one bar.
fn status_card(series: &Series, progress: &Progress) -> El {
    let mut counts = row().gap(16.).items_end();
    for (n, title, tone) in [
        (progress.done, "Done", forest()),
        (progress.running, "Running", color([0x9C, 0xB8, 0xA2])),
        (progress.queued, "Queued", line()),
        (progress.concerns, "Need a look", warning()),
    ] {
        counts = counts.child(
            col()
                .gap(4.)
                .child(number(n.to_string(), 22., ink()))
                .child(
                    row()
                        .gap(5.)
                        .items_center()
                        .child(el().size(7., 7.).radius(2.).fill(tone))
                        .child(label(title, 11.5, muted())),
                ),
        );
    }
    col()
        .key("series-progress")
        .grow(1.)
        .min_w(0.)
        .padding(14.)
        .gap(12.)
        .radius(10.)
        .fill(paper())
        .border(1., line())
        .child(counts)
        .child(progress.bar(5.))
        // How many run at once is set in the inspector's footer, beside Run.
        .children(
            series
                .paused
                .then(|| label("Paused", 11., muted()).key("series-paused")),
        )
}

/// The scan's middle slice or sinogram, with the reason it needs a look over it.
fn thumbnail(
    state: &AppState,
    member: &studio_core::series::Member,
    job: Option<&Job>,
    concern: Option<&Concern>,
) -> El {
    let thumb = format!(
        "{}/{}",
        state.series.thumbnail_id(member, job),
        state.series.sinogram
    );
    let mut image = el()
        .w_full()
        .h(104.)
        .radius(5.)
        .clip_rounded(5.)
        .fill(color([0x1B, 0x26, 0x22]));
    image = match state.series.thumbs.get(&thumb) {
        Some(p) => image.pixels_fit(p, rune::SurfaceFit::Fit),
        None => image.center().child(label(
            if job.is_some_and(|j| j.status == JobStatus::Completed) {
                "Reading…"
            } else {
                "No image yet"
            },
            10.5,
            canvas_muted(),
        )),
    };
    if let Some(concern) = concern {
        image = image.child(
            label(concern_tag(concern.reason), 10.5, canvas_ink())
                .px(6.)
                .py(2.)
                .radius(4.)
                .fill(color([0x5A, 0x42, 0x22]))
                .pin(Some(6.), None, None, Some(6.)),
        );
    }
    image
}

fn tile(
    state: &AppState,
    series: &Series,
    index: usize,
    job: Option<&Job>,
    concern: Option<&Concern>,
) -> El {
    let member = &series.members[index];
    let Some(asset) = state
        .project
        .as_ref()
        .and_then(|p| p.document.asset(&member.scan))
    else {
        return el().grow(1.);
    };
    let image = thumbnail(state, member, job, concern);
    // A finished scan needs no word; anything else says how it stands.
    let status = if member.excluded {
        "Left out"
    } else {
        job.map_or("Not run", |j| match j.status {
            JobStatus::Completed => "",
            _ => j.status.title(),
        })
    };
    let date = crate::ui::when(member.modified_ms.unwrap_or(asset.created));
    let selected = state.series.selected.contains(&index);
    col()
        .key(format!("series-card-{index}"))
        .role("button")
        .label(&asset.name)
        .checked(selected)
        .focusable(true)
        .grow(1.)
        .min_w(0.)
        .padding(5.)
        .gap(3.)
        .radius(7.)
        .border(
            if selected { 2. } else { 1. },
            if selected {
                color([0x8F, 0xB9, 0x9A])
            } else if concern.is_some() {
                warning()
            } else {
                canvas_bg()
            },
        )
        .opacity(if member.excluded { 0.5 } else { 1. })
        .hover(canvas_ink().alpha(0.05))
        .focus_ring(1.5, 0., canvas_muted())
        .on_press_tx(move |s: &mut AppState, tx| s.choose_series_scan(index, tx.mods().shift))
        .child(image)
        .child(
            mono_strong(&asset.name, 11.5, canvas_ink())
                .truncate()
                .pt(3.),
        )
        .child(
            row()
                .gap(6.)
                .w_full()
                .child(
                    number(date, 10., canvas_muted())
                        .grow(1.)
                        .min_w(0.)
                        .truncate(),
                )
                .child(label(status, 10.5, canvas_muted())),
        )
}

/// What the contact sheet shows, and the review banner while reviewing.
fn sheet_tools(state: &AppState, pages: usize) -> El {
    let page = state.series.page;
    let mut tools = row()
        .items_center()
        .gap(10.)
        .w_full()
        .child(strong("Scans", 14., ink()))
        .child(
            label(
                if state.series.reviewing {
                    "Worst first"
                } else {
                    "Shift-click to select several"
                },
                11.5,
                muted(),
            )
            .grow(1.)
            .min_w(0.)
            .truncate(),
        );
    if pages > 1 {
        tools = tools
            .child(icon_button(
                "series-prev",
                "Previous page",
                Icon::Left,
                page > 0,
                |s, _| s.series.page = s.series.page.saturating_sub(1),
            ))
            .child(number(format!("{} / {pages}", page + 1), 11., muted()))
            .child(icon_button(
                "series-next",
                "Next page",
                Icon::Right,
                page + 1 < pages,
                |s, _| s.series.page += 1,
            ));
    }
    tools.child(segmented(
        "Image shown",
        [(false, "Middle slice"), (true, "Sinogram")].map(|(sinogram, title)| {
            segment(
                &format!(
                    "series-show-{}",
                    if sinogram { "sinogram" } else { "slice" }
                ),
                title,
                state.series.sinogram == sinogram,
                move |s, _| s.series.sinogram = sinogram,
            )
        }),
    ))
}

fn review_banner(concerns: usize) -> El {
    row()
        .key("series-review-banner")
        .role("status")
        .w_full()
        .px(14.)
        .py(10.)
        .gap(10.)
        .items_center()
        .radius(8.)
        .fill(color([0xFB, 0xF4, 0xE8]))
        .border(1., color([0xE8, 0xD3, 0xB0]))
        .child(icon(Icon::Alert, 14., warning()))
        .child(
            label(
                format!(
                    "Reviewing {concerns} {} that {} a look. Pin a centre, leave a scan out, or accept it.",
                    if concerns == 1 { "scan" } else { "scans" },
                    if concerns == 1 { "needs" } else { "need" },
                ),
                12.,
                ink(),
            )
            .wrap()
            .grow(1.)
            .min_w(0.),
        )
        .child(button(
            "series-end-review",
            "Done reviewing",
            false,
            true,
            |s, _| {
                s.series.reviewing = false;
                s.series.page = 0;
            },
        ))
}

pub(super) fn view(state: &AppState, series: &Series) -> El {
    let Some(p) = &state.project else { return el() };
    let runs = series.runs(&p.document);
    let review = series.review(&runs);
    let progress = Progress::of(series, &runs);
    let visible = state.series.visible(series, &runs);
    let pages = visible.len().div_ceil(PAGE).max(1);
    let mut body = col()
        .key("series-view")
        .w_full()
        .padding(20.)
        .gap(14.)
        .child(
            col()
                .gap(5.)
                .w_full()
                .child(strong(series.folder.name(), 24., ink()))
                .child(
                    row()
                        .gap(6.)
                        .w_full()
                        .child(label(
                            format!(
                                "{} {} in",
                                progress.total,
                                if progress.total == 1 { "scan" } else { "scans" }
                            ),
                            12.,
                            muted(),
                        ))
                        .child(
                            number(series.folder.to_string(), 12., muted())
                                .min_w(0.)
                                .truncate_middle(),
                        ),
                ),
        )
        .child(
            row()
                .gap(12.)
                .w_full()
                .items_stretch()
                .child(status_card(series, &progress))
                .child(chart(state, series, &runs, &review)),
        );
    if state.series.reviewing {
        body = body.child(review_banner(review.len()));
    }
    body = body.child(sheet_tools(state, pages));
    let mut sheet = col()
        .key("series-sheet")
        .w_full()
        .padding(12.)
        .gap(10.)
        .radius(10.)
        .fill(canvas_bg());
    let shown = visible
        .chunks(PAGE)
        .nth(state.series.page)
        .unwrap_or_default();
    if shown.is_empty() {
        sheet = sheet.child(
            label(
                if state.series.reviewing {
                    "Nothing left to review."
                } else {
                    "No scans in this folder yet."
                },
                12.,
                canvas_muted(),
            )
            .py(30.)
            .w_full(),
        );
    }
    for indices in shown.chunks(4) {
        let mut tiles = row().gap(10.).w_full();
        for &i in indices {
            let concern = review.iter().find(|c| c.index == i);
            tiles = tiles.child(tile(state, series, i, runs[i], concern));
        }
        for _ in indices.len()..4 {
            tiles = tiles.child(el().grow(1.));
        }
        sheet = sheet.child(tiles);
    }
    body.child(sheet).scroll(ScrollSpec {
        stick_bottom: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::tests::{click, project_state, runtime};
    use studio_core::{project::Asset, series::Member};

    /// A finished whole-scan run of `scan` that found the centre at `column`, with its result.
    fn ran(state: &mut crate::AppState, scan: &str, column: f64) {
        let run = state.whole_run(scan).unwrap();
        let (run, mut jobs) = state.run_jobs(run).unwrap();
        let mut job = jobs.remove(0);
        job.found.observe(&serde_json::json!({"value":{"type":"scan","projections":{"shape":[10,8,49],"axes":[{"coordinates":{"spacing":0.5}}]}},"info":{"summary":{"geometry":{"center_uv":[0.,3.]}}}}));
        job.found.column = Some(column);
        job.status = JobStatus::Completed;
        let project = state.project.as_mut().unwrap();
        for (index, planned) in job.planned.iter_mut().enumerate() {
            let mut result = Asset::input(format!("/results/{scan}-{index}.nxs").into(), false);
            result.kind = "reconstruction".into();
            result.parent = Some(scan.to_owned());
            planned.asset = Some(result.id.clone());
            project.document.assets.push(result);
        }
        for planned in &job.planned {
            let made = job.record(planned);
            let id = planned.asset.clone().unwrap();
            project.document.asset_mut(&id).unwrap().made = Some(made);
        }
        project.document.runs.push(run);
        project.document.jobs.push(job);
    }

    #[test]
    fn the_review_steps_through_the_scans_that_need_a_look_and_round() {
        let (_dir, mut state) = project_state();
        let mut series = Series::new("/beamline/scans".into(), None);
        let mut scans = vec![];
        for i in 0..6 {
            let mut asset = Asset::input(format!("/data/{i}.nxs").into(), false);
            asset.kind = "scan".into();
            series.members.push(Member {
                scan: asset.id.clone(),
                ..Default::default()
            });
            scans.push(asset.id.clone());
            state.project.as_mut().unwrap().document.assets.push(asset);
        }
        for (scan, column) in scans.iter().zip([20., 26., 20., 14., 20., 20.]) {
            ran(&mut state, scan, column);
            let project = state.project.as_mut().unwrap();
            project.document.jobs.last_mut().unwrap().series = Some(series.id.clone());
        }
        let key = series.id.clone();
        state.project.as_mut().unwrap().document.series.push(series);
        let mut ui = runtime(state, (1440., 1000.));
        click(&mut ui, &key);
        click(&mut ui, "series-review");
        assert_eq!(ui.state.series.anchor, 1);
        for (button, anchor) in [
            ("review-next", 3),
            ("review-next", 1),
            ("review-previous", 3),
        ] {
            click(&mut ui, button);
            assert_eq!(ui.state.series.anchor, anchor, "after {button}");
        }
    }

    #[test]
    fn series_review_selects_the_outlier_and_preserves_unchanged_runs() {
        let (_dir, mut state) = project_state();
        let mut series = Series::new("/beamline/scans".into(), None);
        let mut scans = vec![];
        for i in 0..5 {
            let mut asset = Asset::input(format!("/data/{i}.nxs").into(), false);
            asset.kind = "scan".into();
            series.members.push(Member {
                scan: asset.id.clone(),
                ..Default::default()
            });
            scans.push(asset.id.clone());
            state.project.as_mut().unwrap().document.assets.push(asset);
        }
        for (scan, column) in scans.iter().zip([20., 20., 26., 20., 20.]) {
            ran(&mut state, scan, column);
            let job = state
                .project
                .as_mut()
                .unwrap()
                .document
                .jobs
                .last_mut()
                .unwrap();
            job.series = Some(series.id.clone());
        }
        let key = series.id.clone();
        state.project.as_mut().unwrap().document.series.push(series);
        let mut ui = runtime(state, (1440., 1000.));
        click(&mut ui, &key);
        click(&mut ui, "series-card-1");
        ui.state.choose_series_scan(3, true);
        assert_eq!(
            ui.state.series.selected.iter().copied().collect::<Vec<_>>(),
            [1, 2, 3]
        );
        click(&mut ui, "series-review");
        assert_eq!(ui.state.series.anchor, 2);
        click(&mut ui, "accept");
        let s = ui.state.active_series().unwrap();
        assert!(
            s.review(&s.runs(&ui.state.project.as_ref().unwrap().document))
                .is_empty()
        );
        assert!(ui.state.changed_scans().is_empty());
        // A scan that picks another recipe would make results its runs have not made.
        let id = s.members[1].scan.clone();
        let project = ui.state.project.as_mut().unwrap();
        let mut faster = project.document.recipes[0].duplicate("Faster");
        for step in faster
            .steps
            .iter_mut()
            .filter(|s| s.operation == "reconstruct")
        {
            step.ways[0].doing =
                studio_core::recipe::Doing::Settings(serde_json::json!({"method": "fbp"}));
        }
        let faster_id = faster.id.clone();
        project.document.recipes.push(faster);
        project.document.asset_mut(&id).unwrap().recipe = Some(faster_id);
        assert_eq!(ui.state.changed_scans(), std::slice::from_ref(&id));
        let project = ui.state.project.as_mut().unwrap();
        project.document.series[0].members[2].accepted = None;
        ui.state.review_next();
        ui.invalidate();
        ui.frame(1. / 60.);
        click(&mut ui, "series-pin");
        let project = ui.state.project.as_ref().unwrap();
        let pinned = &project.document.series[0].members[2].scan;
        let scan = project.document.asset(pinned).unwrap();
        assert_eq!(
            scan.load["geometry"]["detector_center"],
            serde_json::json!([2., 3.])
        );
        assert_eq!(ui.state.changed_scans(), [id, pinned.clone()]);
    }
}
