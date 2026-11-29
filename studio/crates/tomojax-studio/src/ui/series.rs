use super::*;
use crate::app::series::PAGE;
use std::collections::BTreeSet;
use studio_core::{
    project::{Job, JobStatus},
    series::{Series, median},
};

pub(super) fn grouped(state: &AppState) -> BTreeSet<&str> {
    state
        .project
        .iter()
        .flat_map(|p| &p.document.series)
        .flat_map(|s| &s.members)
        .map(|m| m.scan.as_str())
        .collect()
}

pub(super) fn folders(state: &AppState, mut list: El) -> El {
    let Some(p) = &state.project else { return list };
    for series in &p.document.series {
        let id = series.id.clone();
        let done = series
            .runs(&p.document)
            .into_iter()
            .flatten()
            .filter(|j| j.status == JobStatus::Completed)
            .count();
        let expanded = state.series.expanded.contains(&id);
        let folder = id.clone();
        let title = format!("{}   {done}/{}", series.folder.name(), series.members.len());
        list = list
            .child(
                row()
                    .items_center()
                    .gap(3.)
                    .child(icon_button(
                        &format!("expand-{id}"),
                        if expanded {
                            "Collapse series"
                        } else {
                            "Expand series"
                        },
                        Icon::Folder,
                        true,
                        move |s, _| {
                            if !s.series.expanded.remove(&folder) {
                                s.series.expanded.insert(folder.clone());
                            }
                        },
                    ))
                    .child(
                        button(
                            &series.id,
                            &title,
                            state.series.active.as_ref() == Some(&id),
                            true,
                            move |s, _| s.show_series(&id),
                        )
                        .grow(1.),
                    ),
            )
            .child(
                el().h(2.).w_full().fill(line()).child(
                    el().h_full()
                        .w_frac(done as f32 / series.members.len().max(1) as f32)
                        .fill(forest()),
                ),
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

fn chart(state: &AppState, series: &Series, runs: &[Option<&Job>]) -> El {
    let mut picker = row().gap(6.);
    for (i, name) in ["Centre per scan", "Angular coverage", "View count"]
        .into_iter()
        .enumerate()
    {
        picker = picker.child(button(
            &format!("series-metric-{i}"),
            name,
            state.series.metric == i,
            true,
            move |s, _| s.series.metric = i,
        ));
    }
    let values: Vec<_> = runs
        .iter()
        .map(|j| j.and_then(|j| metric(j, state.series.metric)))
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
    let range = values
        .iter()
        .flatten()
        .map(|v| (v - centre).abs())
        .fold(1., f64::max);
    let unit = ["px", "°", "views"][state.series.metric];
    let mut bars = row().h(84.).w_full().items_center().fill(panel());
    for (i, value) in values.iter().enumerate() {
        let height = value.map_or(0., |v| ((v - centre).abs() / range * 38.) as f32);
        let below = value.is_some_and(|v| v < centre);
        let bar =
            el().h(height.max(1.))
                .w_full()
                .fill(if value.is_some() { forest() } else { line() });
        let above = col().h(40.).w_full().justify_end();
        let below_row = col().h(40.).w_full();
        bars = bars.child(
            col()
                .grow(1.)
                .min_w(0.)
                .help(value.map_or_else(
                    || "Not measured".into(),
                    |v| format!("{v:.2} {unit} · {:+.2} from median", v - centre),
                ))
                .on_press_tx(move |s: &mut AppState, tx| s.choose_series_scan(i, tx.mods().shift))
                .child(if below {
                    above
                } else {
                    above.child(bar.clone())
                })
                .child(if below {
                    below_row.child(bar)
                } else {
                    below_row
                }),
        );
    }
    col()
        .gap(7.)
        .child(picker)
        .child(number(
            mid.map_or_else(
                || "Waiting for measurements".into(),
                |v| format!("Difference from series median · {v:.2} {unit}"),
            ),
            12.,
            muted(),
        ))
        .child(bars)
}

fn card(state: &AppState, series: &Series, index: usize, job: Option<&Job>) -> El {
    let member = &series.members[index];
    let Some(asset) = state
        .project
        .as_ref()
        .and_then(|p| p.document.asset(&member.scan))
    else {
        return el();
    };
    let thumb = format!(
        "{}/{}",
        state.series.thumbnail_id(member, job),
        state.series.sinogram
    );
    let image = el().w_full().h(76.).fill(canvas_bg());
    let image = if let Some(p) = state.series.thumbs.get(&thumb) {
        image.pixels_fit(p, rune::SurfaceFit::Fit)
    } else {
        image
    };
    let status = if member.excluded {
        "Left out"
    } else {
        job.map_or("Not run", |j| j.status.title())
    };
    let date =
        jiff::Timestamp::from_millisecond(member.modified_ms.unwrap_or(asset.created) as i64)
            .map(|t| t.strftime("%d %b %Y · %H:%M UTC").to_string())
            .unwrap_or_default();
    col()
        .key(format!("series-card-{index}"))
        .role("button")
        .label(&asset.name)
        .grow(1.)
        .min_w(0.)
        .padding(5.)
        .gap(3.)
        .fill(if state.series.selected.contains(&index) {
            sage()
        } else {
            paper()
        })
        .on_press_tx(move |s: &mut AppState, tx| s.choose_series_scan(index, tx.mods().shift))
        .child(image)
        .child(mono_strong(&asset.name, 12., ink()).truncate())
        .child(number(date, 10., muted()).truncate())
        .child(label(status, 11., muted()))
}

fn sheet_tools(state: &AppState) -> El {
    let mut tools = row().items_center().gap(7.);
    tools = tools.child(
        help(if state.series.reviewing {
            "Reviewing scans · worst first"
        } else {
            "Shift-click to select several"
        })
        .grow(1.),
    );
    if state.series.reviewing {
        tools = tools.child(button(
            "series-end-review",
            "Done reviewing",
            false,
            true,
            |s, _| {
                s.series.reviewing = false;
                s.series.page = 0;
            },
        ));
    }
    for (sinogram, title) in [(false, "Middle image"), (true, "Sinogram")] {
        tools = tools.child(button(
            title,
            title,
            state.series.sinogram == sinogram,
            true,
            move |s, _| s.series.sinogram = sinogram,
        ));
    }
    tools
}

pub(super) fn view(state: &AppState, series: &Series) -> El {
    let Some(p) = &state.project else { return el() };
    let runs = series.runs(&p.document);
    let done = runs
        .iter()
        .flatten()
        .filter(|j| j.status == JobStatus::Completed)
        .count();
    let running = runs
        .iter()
        .flatten()
        .filter(|j| j.status == JobStatus::Running)
        .count();
    let queued = runs
        .iter()
        .flatten()
        .filter(|j| j.status == JobStatus::Queued)
        .count();
    let concerns = series.review(&runs).len();
    let total = series.members.len();
    let visible = state.series.visible(series, &runs);
    let mut body = col()
        .padding(18.)
        .gap(12.)
        .child(strong(series.folder.name(), 24., ink()))
        .child(number(
            format!("{total} scans   ·   {done} done   ·   {running} running   ·   {queued} queued   ·   {concerns} need a look"),
            13.,
            muted(),
        ))
        .child(
            el().w_full().h(4.).fill(line()).child(
                el().h_full()
                    .w_frac(done as f32 / total.max(1) as f32)
                    .fill(forest()),
            ),
        )
        .child(chart(state, series, &runs));
    let page = state.series.page;
    let pages = visible.len().div_ceil(PAGE).max(1);
    body = body.child(
        row()
            .gap(8.)
            .items_center()
            .child(strong("Scans", 16., ink()).grow(1.))
            .child(button(
                "series-prev",
                "Previous",
                false,
                page > 0,
                |s, _| s.series.page = s.series.page.saturating_sub(1),
            ))
            .child(number(format!("{} / {pages}", page + 1), 12., muted()))
            .child(button(
                "series-next",
                "Next",
                false,
                page + 1 < pages,
                |s, _| s.series.page += 1,
            )),
    );
    body = body.child(sheet_tools(state));
    for indices in visible.chunks(PAGE).nth(page).unwrap_or_default().chunks(4) {
        let mut tiles = row().gap(6.).w_full();
        for &i in indices {
            tiles = tiles.child(card(state, series, i, runs[i]));
        }
        for _ in indices.len()..4 {
            tiles = tiles.child(el().grow(1.));
        }
        body = body.child(tiles);
    }
    body.scroll(ScrollSpec {
        stick_bottom: false,
    })
}

pub(super) fn inspector(state: &AppState, series: &Series) -> El {
    let Some(p) = &state.project else { return el() };
    let doc = &p.document;
    let runs = series.runs(doc);
    let review = series.review(&runs);
    let changed = state.changed_scans();
    let mut body = selection(state, series, doc, &runs, &review);
    body = body
        .child(separator())
        .child(strong("Recipe", 14., ink()))
        .child(button(
            "series-default",
            "Standard recipe",
            series.recipe.is_none(),
            true,
            |s, _| s.change_series_recipe(None),
        ));
    for recipe in doc
        .recipes
        .iter()
        .filter(|r| r.operation == studio_core::recipe::RUN)
    {
        let id = recipe.id.clone();
        body = body.child(button(
            &format!("series-recipe-{id}"),
            &recipe.name,
            series.recipe.as_ref() == Some(&id),
            true,
            move |s, _| s.change_series_recipe(Some(id.clone())),
        ));
    }
    body.child(concurrency(state, series))
        .child(button(
            "series-resources",
            "Resources per scan…",
            false,
            state.resources.site.is_some(),
            |s, _| s.edit_job_resources(studio_core::recipe::RUN),
        ))
        .child(separator())
        .child(toggle(
            "series-watch",
            "Watch the folder",
            series.watch,
            true,
            |s, _| s.toggle_watch(),
        ))
        .child(help(format!(
            "Process new scans in {} while this project is open.",
            series.folder
        )))
        .child(button(
            "series-review",
            &format!("Review the {} that need a look", review.len()),
            false,
            !review.is_empty(),
            |s, _| s.review_next(),
        ))
        .child(button(
            "series-run",
            &format!(
                "{} {} scans",
                if runs.iter().any(Option::is_some) {
                    "Rerun changed"
                } else {
                    "Run"
                },
                changed.len()
            ),
            true,
            !series.paused && !changed.is_empty(),
            |s, _| {
                if let Some(limit) = s.active_series().map(|series| series.concurrency)
                    && let Some(id) = s.series.active.clone()
                    && let Err(e) = s.queue_series(&id, &s.changed_scans(), limit)
                {
                    s.model.error = Some(e)
                }
            },
        ))
        .child(button(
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
        ))
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
}

fn concurrency(state: &AppState, series: &Series) -> El {
    let enabled = state.launcher() == Some("slurm");
    row()
        .gap(6.)
        .items_center()
        .child(
            number(
                format!(
                    "{} scans at a time",
                    if enabled { series.concurrency.get() } else { 1 }
                ),
                12.,
                ink(),
            )
            .grow(1.),
        )
        .child(button(
            "series-fewer",
            "−",
            false,
            enabled && series.concurrency.get() > 1,
            |s, _| s.adjust_series_concurrency(false),
        ))
        .child(button("series-more", "+", false, enabled, |s, _| {
            s.adjust_series_concurrency(true)
        }))
}
fn selection(
    state: &AppState,
    series: &Series,
    doc: &studio_core::project::Document,
    runs: &[Option<&Job>],
    review: &[studio_core::series::Concern],
) -> El {
    let i = state.series.anchor;
    let member = series.members.get(i);
    let selected = member.and_then(|m| doc.asset(&m.scan));
    let concern = review.iter().find(|c| c.index == i);
    let count = state.series.selected.len();

    let mut body = col()
        .w(300.)
        .padding(16.)
        .gap(9.)
        .fill(paper())
        .child(strong("Series", 20., ink()))
        .child(help("One recipe runs on every included scan."))
        .child(strong(
            if count > 1 {
                format!("{count} scans selected")
            } else {
                "Selected scan".into()
            },
            14.,
            ink(),
        ))
        .child(number(
            selected.map_or("Choose a scan", |a| &a.name),
            14.,
            ink(),
        ))
        .child(number(
            runs.get(i)
                .copied()
                .flatten()
                .and_then(|j| j.found.column)
                .map_or_else(
                    || "Centre not measured".into(),
                    |v| format!("Column {v:.2}"),
                ),
            13.,
            muted(),
        ))
        .child(help(concern.map_or("No review pending", |c| c.reason)));
    for (key, title, enabled) in [
        (
            "series-pin",
            "Pin to nearby centre",
            count == 1
                && runs
                    .get(i)
                    .copied()
                    .flatten()
                    .is_some_and(|j| j.found.detector.is_some())
                && concern.is_some_and(|c| c.target.is_some()),
        ),
        if member.is_some_and(|m| m.excluded) {
            ("include", "Include in series", true)
        } else {
            ("exclude", "Leave out of series", member.is_some())
        },
        ("accept", "Accept as it is", concern.is_some()),
    ] {
        body = body.child(button(key, title, false, enabled, move |s, _| {
            if let Err(e) = s.review_decision(if key == "series-pin" { "pin" } else { key }) {
                s.model.error = Some(e)
            }
        }));
    }
    if let Some(asset) = selected {
        body = body.child(action_button(
            "series-open",
            "Open scan",
            false,
            true,
            UiAction::SelectAsset {
                id: asset.id.clone(),
                extend: false,
            },
        ));
    }
    body
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::tests::{click, project_state, runtime};
    use studio_core::{
        project::{Asset, CapturedInput},
        recipe::{default_settings, run_parameters, steps_to_run},
        series::Member,
    };
    #[test]
    fn series_review_selects_the_outlier_and_preserves_unchanged_runs() {
        let (_dir, mut state) = project_state();
        let mut series = Series::new("/beamline/scans".into(), None);
        let project = state.project.as_mut().unwrap();
        for (i, column) in [20., 20., 26., 20., 20.].into_iter().enumerate() {
            let asset = Asset::input(format!("/data/{i}.nxs").into(), false);
            let mut job = Job::new(
                "pipeline",
                run_parameters(&steps_to_run("scan", default_settings)),
                vec![CapturedInput::from_asset(&asset, project.data_root())],
            );
            job.found.observe(&serde_json::json!({"value":{"type":"scan","projections":{"shape":[10,8,49],"axes":[{"coordinates":{"spacing":0.5}}]}},"info":{"summary":{"geometry":{"center_uv":[0.,3.]}}}}));
            job.found.column = Some(column);
            job.status = JobStatus::Completed;
            series.members.push(Member {
                scan: asset.id.clone(),
                ..Default::default()
            });
            project.document.assets.push(asset);
            project.document.jobs.push(job);
        }
        let key = series.id.clone();
        project.document.series.push(series);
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
        let id = s.members[1].scan.clone();
        let scan = ui
            .state
            .project
            .as_mut()
            .unwrap()
            .document
            .asset_mut(&id)
            .unwrap();
        scan.recipe
            .edits
            .insert("reconstruct".into(), serde_json::json!({"method":"fbp"}));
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
            scan.recipe.edits["open"]["geometry"]["detector_center"],
            serde_json::json!([2., 3.])
        );
        assert_eq!(ui.state.changed_scans(), [id, pinned.clone()]);
    }
}
