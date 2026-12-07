//! Job visibility and keyboard fluency without taking the specimen out of context.
use super::{controls::*, model::*, tokens::*};
use crate::AppState;
use rune::{El, Key, KeyEvent, ScrollSpec, Tx, col, el, row, text_input};

pub fn jobs_workspace(state: &AppState) -> El {
    let mut content = col()
        .key("jobs-workspace")
        .padding(26.)
        .gap(20.)
        .h_full()
        .w_full()
        .min_h(0.)
        .min_w(0.)
        .child(
            row()
                .gap(20.)
                .items_center()
                .child(strong("Activity", 26., ink()))
                .child(spacer())
                .child(action_button(
                    "jobs-prepare",
                    "One operation",
                    false,
                    true,
                    UiAction::SetWorkspace(Workspace::Reconstruct),
                )),
        );
    if state.model.jobs.is_empty() {
        return content.child(
            el().grow(1.).center().child(
                col()
                    .max_w(390.)
                    .gap(16.)
                    .center()
                    .child(icon(Icon::Jobs, 36., forest()))
                    .child(strong("Nothing has run yet", 21., ink()))
                    .child(action_button(
                        "jobs-start",
                        "Prepare reconstruction",
                        true,
                        true,
                        UiAction::SetWorkspace(Workspace::Reconstruct),
                    )),
            ),
        );
    }
    if state.live.frame().is_some() || state.live.loading() || state.live.error().is_some() {
        content = content.child(super::progress::live(state, false));
    }
    let mut list = col().gap(0.).w_full();
    for (title, category) in [
        ("Last seen", 3),
        ("In progress", 0),
        ("Queued", 1),
        ("History", 2),
    ] {
        let jobs: Vec<_> = state
            .model
            .jobs
            .iter()
            .filter(|job| match category {
                3 => job.unconfirmed,
                _ if job.unconfirmed => false,
                0 => matches!(job.status, JobStatus::Running | JobStatus::Paused),
                1 => job.status == JobStatus::Queued,
                _ => !matches!(
                    job.status,
                    JobStatus::Running | JobStatus::Paused | JobStatus::Queued
                ),
            })
            .collect();
        if jobs.is_empty() {
            continue;
        }
        list = list.child(
            row()
                .gap(8.)
                .items_center()
                .pt(10.)
                .pb(3.)
                .child(strong(title, 13., ink()))
                .child(number(jobs.len().to_string(), 11., muted())),
        );
        for job in jobs {
            list = list.child(separator()).child(job_row(state, job, false));
        }
    }
    content = content.child(
        col()
            .key("jobs-scroll")
            .grow(1.)
            .min_h(0.)
            .w_full()
            .scroll(ScrollSpec {
                stick_bottom: false,
            })
            .child(list),
    );
    content
}

fn job_color(status: JobStatus) -> rune::Color {
    match status {
        JobStatus::Failed => error(),
        // Stopped but resumable, or not located: these need attention, not alarm.
        JobStatus::Interrupted | JobStatus::Unknown | JobStatus::Paused => warning(),
        JobStatus::Running | JobStatus::Completed => forest(),
        _ => muted(),
    }
}

fn job_actions(job: &JobView, compact: bool) -> El {
    let mut actions = row().gap(7.).justify_end();
    let control = |key: &str, label: &str, action: fn(String) -> UiAction| {
        action_button(
            &format!("{key}-job-{}", job.id),
            label,
            false,
            true,
            action(job.id.clone()),
        )
        .h(30.)
    };
    match job.status {
        JobStatus::Running | JobStatus::Paused => {
            if job.status == JobStatus::Paused || job.pause_requested {
                actions = actions.child(control("resume", "Resume", UiAction::ResumeJob));
            } else if job.can_pause {
                actions = actions.child(control("pause", "Pause", UiAction::PauseJob));
            }
            actions = actions.child(control("cancel", "Cancel", UiAction::CancelJob));
        }
        JobStatus::Queued => {
            if !compact && job.waiting {
                for (key, label, icon, delta) in [
                    ("up", "Move earlier in queue", Icon::Up, -1),
                    ("down", "Move later in queue", Icon::Down, 1),
                ] {
                    let id = job.id.clone();
                    actions = actions.child(icon_button(
                        &format!("job-{key}-{id}"),
                        label,
                        icon,
                        true,
                        move |s, tx| {
                            s.dispatch(
                                UiAction::MoveJob {
                                    id: id.clone(),
                                    delta,
                                },
                                tx,
                            )
                        },
                    ));
                }
            }
            actions = actions.child(control(
                "cancel",
                if job.waiting { "Remove" } else { "Cancel" },
                UiAction::CancelJob,
            ));
        }
        JobStatus::Unknown => {
            actions = actions.child(control("abandon", "Abandon", UiAction::AbandonJob));
        }
        JobStatus::Failed | JobStatus::Interrupted | JobStatus::Canceled => {
            if job.can_resume {
                actions = actions.child(control("resume", "Resume", UiAction::ResumeJob));
            }
            actions = actions.child(control("retry", "Retry job", UiAction::RetryJob));
            if job.status == JobStatus::Failed {
                actions = actions.child(
                    super::asking::ask_button(
                        &format!("ask-agent-job-{}", job.id),
                        crate::app::asking::Ask::AboutJob(job.id.clone()),
                    )
                    .h(30.),
                );
            }
        }
        JobStatus::Completed => {
            if let Some(asset) = &job.result_asset {
                let id = asset.clone();
                actions = actions.child(
                    button(
                        &format!("open-job-result-{}", job.id),
                        "Open result",
                        false,
                        true,
                        move |s, tx| {
                            s.dispatch(
                                UiAction::SelectAsset {
                                    id: id.clone(),
                                    extend: false,
                                },
                                tx,
                            );
                            s.dispatch(UiAction::SetWorkspace(Workspace::Explore), tx);
                            s.ui.activity.close();
                        },
                    )
                    .h(30.),
                );
            }
        }
    }
    actions
}

fn job_row(state: &AppState, job: &JobView, compact: bool) -> El {
    let expanded = state.ui.selected_job.as_deref() == Some(&job.id);
    let id = job.id.clone();
    let mut heading = row()
        .gap(12.)
        .items_center()
        .w_full()
        .child(icon(
            match job.status {
                JobStatus::Completed => Icon::Check,
                JobStatus::Failed | JobStatus::Interrupted | JobStatus::Unknown => Icon::Alert,
                JobStatus::Paused => Icon::Pause,
                _ => Icon::Jobs,
            },
            18.,
            job_color(job.status),
        ))
        .child(
            col()
                .grow(1.)
                .min_w(0.)
                .gap(5.)
                .child(strong(&job.name, 12., ink()).truncate().help(&job.name))
                .child(label(&job.operation, 11., muted()).truncate()),
        )
        .child(label(job.state_label, 11., job_color(job.status)));
    if !compact && let Some(elapsed) = &job.elapsed {
        heading = heading.child(number(elapsed, 11., muted()));
    }
    if !compact {
        heading = heading.child(label(
            if expanded { "Hide details" } else { "Details" },
            11.,
            forest(),
        ));
    }
    let body = col()
        .key(format!("job-{}", job.id))
        .w_full()
        .min_w(0.)
        .py(if compact { 12. } else { 14. })
        .px(if compact { 2. } else { 4. })
        .gap(10.)
        .child(
            row()
                .gap(14.)
                .items_center()
                .w_full()
                .child(
                    el().role("button")
                        .key(format!("job-details-{}", job.id))
                        .label(format!(
                            "{}: {}. {} progress, measurements and settings used",
                            job.name,
                            job.state_label,
                            if expanded { "Hide" } else { "Show" }
                        ))
                        .focusable(true)
                        .expanded(expanded)
                        .focus_ring(1.5, 2., forest())
                        .grow(1.)
                        .min_w(0.)
                        .on_press(move |s: &mut AppState| {
                            s.ui.selected_job = if expanded { None } else { Some(id.clone()) }
                        })
                        .child(heading),
                )
                .child(job_actions(job, compact)),
        );
    job_body(state, job, body, compact, expanded)
}

fn job_body(state: &AppState, job: &JobView, mut body: El, compact: bool, expanded: bool) -> El {
    if !job.stage.is_empty()
        && job.stage != job.state_label
        && job.error.as_ref() != Some(&job.stage)
    {
        body = body.child(label(&job.stage, 11., muted()).wrap());
    }
    if let Some(progress) = job
        .progress
        .filter(|_| matches!(job.status, JobStatus::Running | JobStatus::Paused))
    {
        body = body.child(
            row()
                .gap(10.)
                .items_center()
                .child(
                    el().grow(1.).h(4.).radius(2.).fill(line()).child(
                        el().w_frac(progress.clamp(0., 1.))
                            .h_full()
                            .radius(2.)
                            .fill(forest()),
                    ),
                )
                .child(number(
                    format!("{:.0}%", progress.clamp(0., 1.) * 100.),
                    11.,
                    muted(),
                )),
        );
    }
    if job.status == JobStatus::Unknown {
        // What Studio knows comes first; the scheduler's own words are a detail under it.
        body = body.child(label(
            "Studio cannot find this job on the machine or in its scheduler. Abandon stops waiting for it; if it turns up later, Studio cancels it.",
            11.5,
            job_color(job.status),
        ).wrap());
        if let Some(error) = &job.error {
            body = body.child(help(format!("Last scheduler reply: {error}")));
        }
    } else if let Some(error) = &job.error {
        body = body.child(label(error, 11.5, job_color(job.status)).wrap());
    }
    if let Some(limit) = &job.over_time_limit {
        body = body.child(
            row()
                .key(format!("job-over-limit-{}", job.id))
                .role("alert")
                .gap(7.)
                .items_start()
                .child(icon(Icon::Alert, 14., warning()).mt(1.))
                .child(label(limit, 11.5, warning()).wrap().grow(1.).min_w(0.)),
        );
    }
    if matches!(
        job.status,
        JobStatus::Interrupted | JobStatus::Failed | JobStatus::Canceled
    ) && job.can_resume
    {
        body = body.child(help(
            "Resume continues from the saved checkpoint. Retry job starts again from the beginning.",
        ));
    }
    if !job.resources.is_empty() {
        body = body.child(property_wrap("Requested resources", &job.resources));
    }
    if (compact || expanded) && !job.devices.is_empty() {
        body = body.child(property("Devices", &job.devices));
    }
    // The steps a run was on when last seen may be over until TomoJAX answers.
    if !job.unconfirmed {
        body = body.child(super::progress::telemetry(state, job, compact, expanded));
    }
    if expanded && (!job.settings.is_empty() || !job.inputs.is_empty()) {
        let mut details =
            col()
                .gap(8.)
                .child(separator())
                .child(strong("Settings used", 11., muted()));
        if !job.inputs.is_empty() {
            details = details.child(property("Inputs", &job.inputs));
        }
        for (name, value) in &job.settings {
            details = details.child(property(name, value));
        }
        body = body.child(details);
    }
    job_files(state, job, body, expanded || compact)
}

fn job_files(state: &AppState, job: &JobView, mut body: El, show_files: bool) -> El {
    if state.remote_project().is_some()
        && let Some(record) = state.project.as_ref().and_then(|p| p.document.job(&job.id))
    {
        if state.data_offline() || (record.script.is_some() && !state.job_seen(&job.id)) {
            let seen = record
                .script
                .as_ref()
                .and_then(|s| s.seen)
                .or(record.finished)
                .or(record.started)
                .unwrap_or(record.submitted);
            let seconds = crate::project::now_ms().saturating_sub(seen) / 1000;
            body = body.child(label(format!("Last update {seconds} s ago"), 11., muted()));
        } else if job.status == JobStatus::Completed && show_files {
            let files = record.outputs.iter();
            let destination = record
                .destination
                .iter()
                .filter(|_| record.outputs.is_empty());
            for (i, path) in files.chain(destination).enumerate() {
                body = body.child(
                    action_button(
                        &format!("job-file-{}-{i}", job.id),
                        &format!("Show {}", path.name()),
                        false,
                        true,
                        UiAction::Files(crate::app::files::Action::Output(path.clone())),
                    )
                    .help(path.to_string()),
                );
            }
        }
    }
    body
}

/// Activity's jobs by state. A finished job is listed while Activity tracks it, or while its
/// slices are the ones shown, so they sit under its name rather than another job's.
fn activity_groups(state: &AppState) -> [(&'static str, Vec<&JobView>); 5] {
    let (mut seen, mut running, mut queued, mut stopped, mut finished) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for job in &state.model.jobs {
        match job.status {
            _ if job.unconfirmed => seen.push(job),
            JobStatus::Running | JobStatus::Paused | JobStatus::Unknown => running.push(job),
            JobStatus::Queued => queued.push(job),
            _ if !state.ui.activity.tracks(&job.id) && state.live.job() != Some(&job.id) => {
                continue;
            }
            JobStatus::Completed => finished.push(job),
            _ => stopped.push(job),
        }
    }
    [
        ("Last seen", seen),
        ("Running now", running),
        ("Waiting to start", queued),
        ("Need attention", stopped),
        ("Finished", finished),
    ]
}

pub fn jobs_drawer(state: &AppState) -> El {
    let groups = activity_groups(state);
    let mut rows = col().gap(8.);
    let previews = state.live.frame().is_some() || state.live.loading();
    let listed = |id: &str| groups.iter().flat_map(|(_, jobs)| jobs).any(|j| j.id == id);
    // Slices from no listed job (a result processed in the session) lead the list.
    if previews && state.live.job().is_none_or(|id| !listed(id)) {
        rows = rows.child(super::progress::live(state, true));
    }
    let transient = super::status::transient_rows(state);
    if groups.iter().all(|(_, jobs)| jobs.is_empty()) && transient.is_empty() {
        rows = rows.child(help(
            "Nothing is running. Queued runs and their progress show here.",
        ));
    }
    for line in transient {
        rows = rows.child(line);
    }
    for (title, group) in groups {
        if group.is_empty() {
            continue;
        }
        rows = rows.child(
            row()
                .gap(6.)
                .items_center()
                .child(strong(title, 11.5, muted()))
                .child(number(group.len().to_string(), 11., muted())),
        );
        for (i, job) in group.into_iter().enumerate() {
            if i > 0 {
                rows = rows.child(separator());
            }
            rows = rows.child(job_row(state, job, true));
            if previews && state.live.job() == Some(job.id.as_str()) {
                rows = rows.child(super::progress::live(state, true));
            }
        }
    }
    // A panel under its top-bar trigger, sized to its content. It opens by itself when work is
    // queued, so it never blocks the rest of the window; Escape or its close button dismisses it.
    col()
        .key("jobs-drawer")
        .role("region")
        .label("Activity")
        .w(440.)
        .max_h(560.)
        .anchored_fit("toggle-jobs", rune::Side::Bottom, rune::Align::End, 6.)
        .radius(10.)
        .fill(paper())
        .shadow(8., 30., ink().alpha(0.18))
        .child(
            row()
                .h(55.)
                .px(18.)
                .gap(10.)
                .items_center()
                .child(strong("Activity", 15., ink()))
                .child(spacer())
                .child(icon_button(
                    "close-jobs",
                    "Close activity",
                    Icon::Close,
                    true,
                    |s, _| s.ui.activity.close(),
                )),
        )
        .child(separator())
        .child(
            col()
                .key("jobs-drawer-scroll")
                .shrink()
                .min_h(0.)
                .w_full()
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .child(rows.padding(14.)),
        )
        .child(separator())
        .child(
            button("all-jobs", "View all activity", false, true, |s, tx| {
                s.ui.activity.close();
                s.dispatch(UiAction::SetWorkspace(Workspace::Jobs), tx);
            })
            .w_full()
            .h(42.),
        )
}

fn matching_commands(state: &AppState) -> Vec<&CommandView> {
    let query = state.ui.command_query.text.to_lowercase();
    state
        .model
        .commands
        .iter()
        .filter(|command| {
            // The palette is open already.
            command.enabled
                && command.id != "palette"
                && format!("{} {}", command.category, command.title)
                    .to_lowercase()
                    .contains(&query)
        })
        .collect()
}

/// Up and Down move the choice while the search field keeps focus, so typing and choosing mix.
fn move_through_commands(state: &mut AppState, event: &KeyEvent, tx: &mut Tx) -> bool {
    let last = matching_commands(state).len().saturating_sub(1);
    let index = match event.key {
        Key::Down => (state.ui.command_index() + 1).min(last),
        Key::Up => state.ui.command_index().saturating_sub(1),
        _ => return false,
    };
    state.ui.choose_command(index);
    if let Some(command) = matching_commands(state).get(index) {
        tx.scroll_into_view(format!("command-{}", command.id));
    }
    true
}

pub fn command_palette(state: &AppState) -> El {
    let commands = matching_commands(state);
    let mut results = col().gap(3.).padding(8.);
    if commands.is_empty() {
        results = results.child(help("No matching commands").padding(18.));
    }
    for (index, command) in commands.into_iter().enumerate() {
        let selected = index == state.ui.command_index();
        let id = command.id.clone();
        results = results.child(
            row()
                .key(format!("command-{}", command.id))
                .role("option")
                .label(&command.title)
                .focus_selected(selected)
                .focusable(true)
                .w_full()
                .min_h(43.)
                .px(12.)
                .gap(12.)
                .items_center()
                .radius(5.)
                .fill(if selected { sage() } else { paper() })
                .hover(forest().alpha(0.05))
                .focus_ring(1.5, 0., forest())
                .on_press_tx(move |s: &mut AppState, tx| {
                    s.dispatch(UiAction::RunCommand(id.clone()), tx)
                })
                .child(strong(&command.title, 12., ink()))
                .child(label(&command.category, 11., muted()))
                .child(spacer())
                .child(number(&command.binding, 11., muted())),
        );
    }
    let search = text_input(&state.ui.command_query, type_style(15., 400.))
        .key("command-search")
        .label("Search commands")
        .placeholder("Search commands, workspaces and actions…", muted())
        .grow(1.)
        .min_w(0.)
        .single_line()
        .color(ink())
        .autofocus()
        .on_edit(|s: &mut AppState| &mut s.ui.command_query)
        .on_submit(|s: &mut AppState, tx| {
            if let Some(command) = matching_commands(s).get(s.ui.command_index()) {
                let id = command.id.clone();
                s.dispatch(UiAction::RunCommand(id), tx);
            }
        });
    let panel = dialog_card("command-dialog", "Command palette")
        .w(650.)
        .max_h(540.)
        .modal(true, |s: &mut AppState| s.ui.palette_open = false)
        .focus_return("command-palette")
        .on_key_preview(move_through_commands)
        .child(
            row()
                .h(64.)
                .px(20.)
                .gap(14.)
                .items_center()
                .child(icon(Icon::Search, 20., forest()))
                .child(search)
                .child(icon_button(
                    "close-palette",
                    "Close command palette",
                    Icon::Close,
                    true,
                    |s, _| s.ui.palette_open = false,
                )),
        )
        .child(separator())
        .child(
            col()
                .key("command-results")
                .role("listbox")
                .label("Matching commands")
                .max_h(400.)
                .w_full()
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .child(results),
        )
        .child(separator())
        .child(
            label(
                "Arrow keys to choose  ·  Enter to run  ·  Escape to close",
                11.,
                muted(),
            )
            .px(20.)
            .py(12.),
        );
    col()
        .w_full()
        .h_full()
        .absolute(0., 0.)
        .fill(ink().alpha(0.12))
        .items_center()
        .pt(106.)
        .child(panel)
}
