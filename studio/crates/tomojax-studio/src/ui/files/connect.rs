//! The SSH form and the choices reported by the data host.
use super::*;
use crate::app::files::{ConnectionAttempt, FilePanel, HostReview, SetupAction};
use rune::{GrowthSpec, ScrollSpec};
use studio_core::connection::SetupStep;

/// Partitions shown before the list scrolls inside itself.
const VISIBLE_PARTITIONS: usize = 6;

pub(super) fn editor(state: &AppState) -> El {
    let panel = &state.files;
    if let Some(attempt) = &panel.setup {
        return working(state, attempt);
    }
    if let Some(login) = &panel.login_needed {
        return col()
            .max_w(600.)
            .w_full()
            .gap(12.)
            .child(strong(format!("{} needs you to log in", login.name), 17., ink()))
            .child(help(
                "Studio could not log in without you. Choose Log in… to answer the computer’s questions here.",
            ))
            .child(row().pt(4.).child(action(
                "setup-login",
                "Log in…",
                true,
                true,
                Action::Setup(SetupAction::Login),
            )));
    }
    if let Some(review) = &panel.review {
        return host_settings(panel, review);
    }
    address_form(panel)
}

fn address_form(panel: &FilePanel) -> El {
    let mut fields = col()
        .w_full()
        .max_w(650.)
        .gap(14.)
        .child(field_hint(
            "host",
            &panel.editor[1],
            "Computer address",
            "",
            "Host name, IP address or user@host",
            |s| &mut s.files.editor[1],
        ))
        .child(
            col()
                .w_full()
                .gap(5.)
                .child(field_hint(
                    "gateway",
                    &panel.gateway,
                    "SSH gateway (optional)",
                    "",
                    "Gateway host name or user@gateway",
                    |s| &mut s.files.gateway,
                ))
                .child(help(
                    "Only if your site has you log in to a gateway before the computer itself.",
                )),
        )
        .child(disclosure(
            "advanced-connection",
            "Advanced",
            panel.advanced,
            |s, _| s.files.advanced = !s.files.advanced,
        ));
    if panel.advanced {
        fields = fields.child(advanced_fields(panel));
        if panel.original.is_some() && !panel.editor[1].text.trim().is_empty() {
            fields = fields.child(row().child(action(
                "check-setup",
                "Check remote setup",
                false,
                true,
                Action::Setup(SetupAction::Connect),
            )));
        } else if !panel.editor[0].text.trim().is_empty()
            || panel.editor[2..].iter().any(|f| !f.text.trim().is_empty())
        {
            fields = fields.child(row().child(action(
                "save-advanced",
                "Save advanced settings",
                false,
                true,
                Action::Save,
            )));
        }
    }
    if let Some(message) = &panel.connection_error {
        fields = fields.child(problem("ssh-form-error", message));
    }
    let editing = panel.original.is_some();
    fields = fields.child(row().pt(4.).child(action(
        "save-profile",
        if editing {
            "Save connection"
        } else {
            "Connect"
        },
        true,
        !panel.editor[1].text.trim().is_empty()
            || (panel.advanced && !panel.editor[0].text.trim().is_empty()),
        if editing || (panel.advanced && panel.editor[1].text.trim().is_empty()) {
            Action::Save
        } else {
            Action::Setup(SetupAction::Connect)
        },
    )));
    if !editing && panel.creating && !panel.names.is_empty() {
        let mut saved = col()
            .w_full()
            .pt(14.)
            .child(strong("Saved connections", 13., ink()).pb(6.));
        for (i, name) in panel.names.iter().enumerate() {
            saved = saved.child(separator()).child(machine(
                &format!("saved-{i}"),
                name,
                None,
                action(
                    &format!("saved-host-{i}"),
                    "Use connection",
                    false,
                    true,
                    Action::Choose(Some(name.clone())),
                ),
            ));
        }
        fields = fields.child(saved.child(separator()));
    }
    fields
}

fn working(state: &AppState, attempt: &ConnectionAttempt) -> El {
    let (title, detail) = match attempt.task.step {
        SetupStep::Login => return login::screen(state, &attempt.target.name),
        SetupStep::Discover => (
            format!("Checking {}…", attempt.target.name),
            "Looking for TomoJAX, a GPU and a job scheduler.",
        ),
        SetupStep::Install { .. } => (
            format!("Installing TomoJAX {}…", studio_core::TOMOJAX_VERSION),
            "Creating the environment on the login host. This can take a few minutes.",
        ),
    };
    col()
        .max_w(600.)
        .w_full()
        .gap(8.)
        .child(strong(title, 17., ink()))
        .child(help(if attempt.progress.is_empty() {
            detail
        } else {
            &attempt.progress
        }))
}

/// What Studio found on the computer, most important first: whether TomoJAX is ready,
/// where jobs run, then the folder it suggests for results.
fn host_settings(panel: &FilePanel, review: &HostReview) -> El {
    let report = &review.report;
    let ready = report.matching_python().is_some();
    let heading = col()
        .gap(4.)
        .child(strong(&panel.editor[1].text, 17., ink()))
        .child(help(platform_name(&report.platform)));
    let mut footer = row().gap(8.).pt(4.);
    if ready {
        footer = footer.child(action(
            "accept-setup",
            "Use connection",
            true,
            true,
            Action::Setup(SetupAction::AcceptSetup),
        ));
    }
    col()
        .w_full()
        .max_w(650.)
        .gap(20.)
        .child(heading)
        .child(section("TomoJAX", environment(panel, review)))
        .child(section("Jobs", resources(review)))
        .child(section(
            "Results",
            col()
                .w_full()
                .gap(5.)
                .child(path_text(
                    review.profile.results.as_deref().unwrap_or(&report.home),
                ))
                .child(help(
                    "Suggested. You confirm this project’s results folder in the next step.",
                )),
        ))
        .child(footer.child(action(
            "edit-setup",
            "Advanced settings",
            false,
            true,
            Action::Setup(SetupAction::AdjustSetup),
        )))
}

/// Whether the computer has the TomoJAX this Studio needs, and the ways to get it.
fn environment(panel: &FilePanel, review: &HostReview) -> El {
    let version = studio_core::TOMOJAX_VERSION;
    let report = &review.report;
    let status = |tone, sentence: String| {
        row()
            .gap(7.)
            .items_center()
            .child(status_dot(tone))
            .child(label(sentence, 12., ink()).wrap().grow(1.).min_w(0.))
    };
    let mut body = col().w_full().gap(8.);
    if let Some(path) = report.matching_python() {
        return body
            .child(status(forest(), format!("TomoJAX {version} is installed.")))
            .child(path_text(path));
    }
    let (sentence, path) = match &report.environment {
        Some(env) if env.version.is_some() => (
            format!(
                "This environment has TomoJAX {}. This Studio needs {version}.",
                env.version.as_deref().unwrap_or("")
            ),
            Some(env.python.as_str()),
        ),
        None if review.profile.python().is_some() => (
            "Studio could not run this Python interpreter on the data host.".to_owned(),
            review.profile.python(),
        ),
        _ => (
            format!("TomoJAX {version} is not installed on this computer."),
            None,
        ),
    };
    body = body.child(status(warning(), sentence));
    if let Some(path) = path {
        body = body.child(path_text(path));
    }
    body = body.child(row().pt(6.).child(action(
        "install",
        "Install matching TomoJAX",
        true,
        true,
        Action::Setup(SetupAction::Install),
    )));
    body = body.child(
        row()
            .w_full()
            .pt(10.)
            .gap(8.)
            .items_end()
            .child(
                field_hint(
                    "existing-env",
                    &panel.editor[2],
                    "Or use a Python environment already on the computer",
                    "",
                    "/path/to/environment/bin/python",
                    |s| &mut s.files.editor[2],
                )
                .grow(1.),
            )
            .child(action(
                "check-python",
                "Check environment",
                false,
                !panel.editor[2].text.trim().is_empty(),
                Action::Setup(SetupAction::CheckPython),
            )),
    );
    body = body.child(help(
        "It must be visible on the data host and its compute nodes.",
    ));
    if let Some(message) = &panel.connection_error {
        body = body.child(problem("ssh-form-error", message));
    }
    body
}

fn resources(review: &HostReview) -> El {
    let Some(parts) = &review.report.partitions else {
        return col()
            .w_full()
            .gap(10.)
            .child(property(
                "NVIDIA GPU",
                if review.report.gpu {
                    "Available"
                } else {
                    "None reported"
                },
            ))
            .child(property("Jobs", "Separate processes on this computer"));
    };
    if !review.report.needs_partition(&review.profile) {
        return help("Jobs use the launcher set in Advanced settings.");
    }
    let choices = partitions(review);
    let Some(p) = parts
        .iter()
        .find(|p| Some(p.name.as_str()) == review.partition.as_deref())
    else {
        return choices;
    };
    col()
        .w_full()
        .gap(14.)
        .child(choices)
        .child(device_choice(review, p.cpu, p.gpu))
}

/// The Slurm partitions the account may use. A site can offer a dozen or more: past six
/// rows the list scrolls inside itself and brings the chosen one into view, so the
/// actions below it stay on screen.
fn partitions(review: &HostReview) -> El {
    let parts = review.report.partitions.as_deref().unwrap_or_default();
    let rows = parts.iter().map(|p| {
        let name = p.name.clone();
        radio_line(
            &format!("partition-{}", p.name),
            &p.name,
            match (p.cpu, p.gpu) {
                (true, true) => "CPU or GPU jobs",
                (false, true) => "GPU jobs",
                (true, false) => "CPU jobs",
                (false, false) => "",
            },
            review.partition.as_deref() == Some(&p.name),
            true,
            move |s, tx| {
                s.dispatch(
                    UiAction::Files(Action::Setup(SetupAction::Partition(name.clone()))),
                    tx,
                )
            },
        )
    });
    let list = col().w_full().gap(4.).children(rows);
    let list = if parts.len() > VISIBLE_PARTITIONS {
        col()
            .key("partition-scroll")
            .w_full()
            .max_h(VISIBLE_PARTITIONS as f32 * 40. - 20.)
            .scroll(ScrollSpec::default())
            // Most of the neighbouring row stays visible under the fade, so the list
            // plainly continues past the chosen partition.
            .scroll_edge_fade(20.)
            .scroll_margin(30.)
            .child(
                list.key("partition-rows")
                    .growth(GrowthSpec::default())
                    .virtualize(40.)
                    .reveal_selected(true),
            )
    } else {
        list
    };
    col()
        .key("partitions")
        .role("radiogroup")
        .label("Slurm partition")
        .w_full()
        .gap(6.)
        .child(label(
            format!(
                "{} Slurm partition{} your account may use",
                parts.len(),
                if parts.len() == 1 { "" } else { "s" }
            ),
            11.,
            muted(),
        ))
        .child(list)
}

/// CPU or GPU on the chosen partition, saying which one it does not offer.
fn device_choice(review: &HostReview, cpu: bool, gpu: bool) -> El {
    let device = |key: &str, title: &str, gpu: bool, offered: bool| {
        radio_line(
            key,
            title,
            if offered {
                ""
            } else {
                "Not offered on this partition"
            },
            review.gpu == gpu,
            offered,
            move |s, tx| s.dispatch(UiAction::Files(Action::Setup(SetupAction::Gpu(gpu))), tx),
        )
        .grow(1.)
    };
    col()
        .key("job-device")
        .role("radiogroup")
        .label("Run jobs on")
        .w_full()
        .gap(6.)
        .child(label("Run jobs on", 11., muted()))
        .child(
            row()
                .w_full()
                .gap(8.)
                .child(device("cpu", "CPU", false, cpu))
                .child(device("gpu", "GPU", true, gpu)),
        )
}

fn advanced_fields(panel: &FilePanel) -> El {
    let launcher = launcher(panel);
    let mut fields = col().w_full().gap(14.);
    for (i, (title, hint, explanation)) in [
        (
            "Connection name",
            "Use the host name",
            "How Studio lists this machine.",
        ),
        ("", "", ""), // The SSH destinations are on the main form.
        (
            "Python interpreter",
            "python3",
            "The Python environment with TomoJAX on the last host.",
        ),
        (
            "Session launcher",
            "Optional",
            "A command that TomoJAX runs under for interactive work, such as an srun line on a cluster.",
        ),
        ("Job launcher", "", ""),
        (
            "Scheduler options",
            "Optional",
            "Default Slurm options for each job, such as --time=02:00:00. You can change them per job.",
        ),
        (
            "Default results folder",
            "Optional",
            "Where a new project on this machine suggests saving its results.",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let field = match i {
            1 => continue,
            0 if panel.original.is_some() => property(title, &panel.editor[0].text),
            4 => {
                fields = fields.child(launcher_choice(launcher));
                continue;
            }
            5 if launcher != "slurm" => continue,
            _ => field_hint(
                &format!("connection-field-{i}"),
                &panel.editor[i],
                title,
                "",
                hint,
                move |s| &mut s.files.editor[i],
            ),
        };
        fields = fields.child(col().w_full().gap(5.).child(field).child(help(explanation)));
    }
    fields
}

/// The launcher the editor shows as chosen: the saved one, or the worker's default for
/// the SSH destinations entered (inline on this computer, a process elsewhere).
fn launcher(panel: &FilePanel) -> &str {
    match panel.editor[4].text.trim() {
        "" if panel.editor[1].text.trim().is_empty() => "inline",
        "" => "process",
        chosen => chosen,
    }
}

fn launcher_choice(chosen: &str) -> El {
    let mut options = col()
        .key("job-launcher")
        .role("radiogroup")
        .label("Job launcher")
        .w_full()
        .gap(6.)
        .child(label("Job launcher", 11., muted()));
    for (value, title, meaning) in [
        (
            "inline",
            "In the session",
            "Runs in TomoJAX’s session while Studio is connected. Disconnecting interrupts it.",
        ),
        (
            "process",
            "Separate process",
            "Keeps running on that machine after you disconnect.",
        ),
        (
            "slurm",
            "Slurm batch job",
            "Queued with Slurm and run on the cluster, with or without Studio.",
        ),
    ] {
        options = options.child(radio_row(
            &format!("job-launcher-{value}"),
            title,
            meaning,
            chosen == value,
            true,
            move |s, _| s.files.editor[4] = rune::TextEdit::new(value),
        ));
    }
    options
}
