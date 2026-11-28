//! The SSH form and the choices reported by the data host.
use super::*;
use crate::app::files::{ConnectionAttempt, FilePanel, HostReview, SetupAction};
use studio_core::connection::SetupStep;

pub(super) fn editor(state: &AppState) -> El {
    let panel = &state.files;
    if let Some(attempt) = &panel.setup {
        return working(state, attempt);
    }
    if let Some(login) = &panel.login_needed {
        return col()
            .gap(12.)
            .child(help(format!("{} needs you to log in.", login.name)))
            .child(row().child(action(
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
        .child(field_hint(
            "gateway",
            &panel.gateway,
            "SSH gateway (optional)",
            "",
            "Gateway host name or user@gateway",
            |s| &mut s.files.gateway,
        ))
        .child(quiet_button(
            "advanced-connection",
            if panel.advanced {
                "▾  Advanced"
            } else {
                "▸  Advanced"
            },
            false,
            |s, _| s.files.advanced = !s.files.advanced,
        ));
    if panel.advanced {
        fields = fields.child(advanced_fields(panel));
        if panel.original.is_some() && !panel.editor[1].text.trim().is_empty() {
            fields = fields.child(action(
                "check-setup",
                "Check remote setup",
                false,
                true,
                Action::Setup(SetupAction::Connect),
            ));
        } else if !panel.editor[0].text.trim().is_empty()
            || panel.editor[2..].iter().any(|f| !f.text.trim().is_empty())
        {
            fields = fields.child(action(
                "save-advanced",
                "Save advanced settings",
                false,
                true,
                Action::Save,
            ));
        }
    }
    if let Some(message) = &panel.connection_error {
        fields = fields.child(label(message, 12., error()).key("ssh-form-error").wrap());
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
            .gap(8.)
            .pt(12.)
            .child(strong("Saved connections", 13., ink()));
        for (i, name) in panel.names.iter().enumerate() {
            saved = saved.child(action(
                &format!("saved-host-{i}"),
                name,
                false,
                true,
                Action::Choose(Some(name.clone())),
            ));
        }
        fields = fields.child(saved);
    }
    fields
}

fn working(state: &AppState, attempt: &ConnectionAttempt) -> El {
    let (title, detail) = match attempt.task.step {
        SetupStep::Login => return login::screen(state, &attempt.target.name),
        SetupStep::Discover => (
            format!("Checking {}…", attempt.target.name),
            "Checking the Python environment, GPU and job scheduler.",
        ),
        SetupStep::Install { .. } => (
            format!("Installing TomoJAX {}…", studio_core::TOMOJAX_VERSION),
            "Creating the environment on the login host.",
        ),
    };
    col()
        .gap(12.)
        .child(strong(title, 16., ink()))
        .child(help(if attempt.progress.is_empty() {
            detail
        } else {
            &attempt.progress
        }))
}

fn host_settings(panel: &FilePanel, review: &HostReview) -> El {
    let report = &review.report;
    let mut fields = col()
        .w_full()
        .max_w(650.)
        .gap(14.)
        .child(strong(&panel.editor[1].text, 17., ink()))
        .child(property("Platform", &report.platform))
        .child(property(
            "Suggested results folder",
            review.profile.results.as_deref().unwrap_or(&report.home),
        ));
    fields = fields.child(resources(review));
    let version = studio_core::TOMOJAX_VERSION;
    if let Some(path) = report.matching_python() {
        fields = fields
            .child(property(&format!("TomoJAX {version}"), path))
            .child(action(
                "accept-setup",
                "Use connection",
                true,
                true,
                Action::Setup(SetupAction::AcceptSetup),
            ));
    } else {
        let status = match &report.environment {
            Some(env) if env.version.is_some() => format!(
                "{} has TomoJAX {}. This Studio needs {version}.",
                env.python,
                env.version.as_deref().unwrap_or("")
            ),
            None if review.profile.python().is_some() => format!(
                "Could not run {} on the data host. Choose a Python environment visible on that host and its compute nodes.",
                review.profile.python().unwrap_or("the interpreter")
            ),
            _ => format!("Could not find TomoJAX {version} on this computer."),
        };
        fields = fields
            .child(help(status))
            .child(action(
                "install",
                "Install matching TomoJAX",
                true,
                true,
                Action::Setup(SetupAction::Install),
            ))
            .child(field_hint(
                "existing-env",
                &panel.editor[2],
                "Existing Python interpreter",
                "",
                "/path/to/environment/bin/python",
                |s| &mut s.files.editor[2],
            ))
            .child(action(
                "check-python",
                "Check environment",
                false,
                !panel.editor[2].text.trim().is_empty(),
                Action::Setup(SetupAction::CheckPython),
            ));
    }
    if let Some(message) = &panel.connection_error {
        fields = fields.child(label(message, 12., error()).key("ssh-form-error").wrap());
    }
    fields.child(action(
        "edit-setup",
        "Advanced settings",
        false,
        true,
        Action::Setup(SetupAction::AdjustSetup),
    ))
}

fn resources(review: &HostReview) -> El {
    if let Some(parts) = &review.report.partitions {
        if !review.report.needs_partition(&review.profile) {
            return property("Job launcher", "Use advanced settings");
        }
        let mut choices = col()
            .gap(6.)
            .child(help("Slurm partitions available to your account"));
        for p in parts {
            let selected = review.partition.as_deref() == Some(&p.name);
            choices = choices.child(choice(
                &format!("partition-{}", p.name),
                &p.name,
                selected,
                true,
                UiAction::Files(Action::Setup(SetupAction::Partition(p.name.clone()))),
            ));
        }
        if let Some(p) = parts
            .iter()
            .find(|p| Some(p.name.as_str()) == review.partition.as_deref())
        {
            choices = choices.child(help("Run jobs with")).child(
                row()
                    .gap(8.)
                    .child(choice(
                        "cpu",
                        "CPU",
                        !review.gpu,
                        p.cpu,
                        UiAction::Files(Action::Setup(SetupAction::Gpu(false))),
                    ))
                    .child(choice(
                        "gpu",
                        "GPU",
                        review.gpu,
                        p.gpu,
                        UiAction::Files(Action::Setup(SetupAction::Gpu(true))),
                    )),
            );
        }
        choices
    } else {
        col()
            .gap(14.)
            .child(property(
                "NVIDIA GPU",
                if review.report.gpu {
                    "Available"
                } else {
                    "None reported"
                },
            ))
            .child(property("Jobs", "Separate processes on this computer"))
    }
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
        let selected = chosen == value;
        options = options.child(
            row()
                .key(format!("job-launcher-{value}"))
                .role("radio")
                .label(title)
                .checked(selected)
                .focusable(true)
                .w_full()
                .px(12.)
                .py(9.)
                .gap(10.)
                .items_center()
                .radius(6.)
                .border(1., if selected { forest() } else { line() })
                .fill(if selected { sage() } else { paper() })
                .hover(forest().alpha(0.06))
                .focus_ring(1.5, 1., forest())
                .on_press(move |s: &mut AppState| {
                    s.files.editor[4] = rune::TextEdit::new(value);
                })
                .child(
                    el().size(14., 14.)
                        .radius(7.)
                        .border(
                            if selected { 4.5 } else { 1.5 },
                            if selected { forest() } else { muted() },
                        )
                        .fill(paper()),
                )
                .child(
                    col()
                        .grow(1.)
                        .min_w(0.)
                        .gap(3.)
                        .child(strong(title, 12., ink()))
                        .child(label(meaning, 11., muted()).wrap().w_full()),
                ),
        );
    }
    options
}
