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
    if let Some(message) = &panel.error {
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
            "Creating a Python environment for TomoJAX. This can take a few minutes.",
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
            "Studio could not run this Python interpreter on the computer.".to_owned(),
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
    body = body.child(
        row()
            .w_full()
            .pt(6.)
            .gap(8.)
            .items_end()
            .child(
                field_hint(
                    "install-into",
                    &panel.install_into,
                    "Install in",
                    "",
                    "~/.local/share/tomojax/envs",
                    |s| &mut s.files.install_into,
                )
                .grow(1.),
            )
            .child(action(
                "install",
                "Install matching TomoJAX",
                true,
                true,
                Action::Setup(SetupAction::Install),
            )),
    );
    body = body.child(help(
        "TomoJAX with its GPU libraries takes about 7 GB, in a folder the compute nodes also see. A home folder on a cluster is often too small; a project or scratch folder works.",
    ));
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
        "Enter its path on the computer. Its compute nodes must see the same path.",
    ));
    if let Some(message) = &panel.error {
        body = body.child(problem("ssh-form-error", message));
    }
    body
}

/// What was found, in plain words: where interactive work and runs would go.
fn resources(review: &HostReview) -> El {
    let host = review
        .profile
        .hops()
        .last()
        .map_or("This computer", String::as_str);
    help(found(
        host,
        &review.report.site,
        &review.profile.session_command(),
    ))
}

/// The session a profile's own launcher asks for, when it asks the queue for one.
fn launcher_session(command: &[String]) -> Option<studio_core::resources::Resources> {
    use studio_core::resources::{Resources, SessionLauncher};
    SessionLauncher::is_srun(command)
        .then(|| Resources::from_options(&SessionLauncher::parse(command).resource_options).ok())
        .flatten()
}

fn found(host: &str, site: &studio_core::resources::Site, launcher: &[String]) -> String {
    let gpus = site.devices.len();
    let here = match gpus {
        0 => "has no GPU itself".to_owned(),
        1 => "has a GPU".to_owned(),
        n => format!("has {n} GPUs"),
    };
    match &site.partitions {
        Some(_) => {
            match launcher_session(launcher).map_or_else(|| site.interactive_session(), Ok) {
                Ok(session) => format!(
                    "{host} can queue jobs on Slurm and {here}. Studio asks the queue for a small session ({}) when a run in the session needs it, and you choose the resources of runs in the queue when you run them.",
                    session.summary()
                ),
                Err(error) => format!("{host} can queue jobs on Slurm and {here}. {error}"),
            }
        }
        None if gpus > 0 => format!(
            "{host} {here}. TomoJAX starts there when you connect, and runs are separate processes on it."
        ),
        None => format!(
            "{host} {here}, so TomoJAX runs on its processors. Runs are separate processes on it."
        ),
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

#[cfg(test)]
mod review_tests {
    use super::*;

    #[test]
    fn the_review_describes_the_session_the_launcher_asks_for() {
        let site: studio_core::resources::Site = serde_json::from_value(serde_json::json!({
            "devices": [],
            "partitions": [{"name": "cs05r", "cpu": true, "gpu": true, "max_minutes": 11520,
                "default_memory": "unspecified", "max_memory": "unspecified",
                "nodes": [{"cores": 40, "memory_mib": 753000, "gpus": 4}]}]
        }))
        .unwrap();
        let launcher: Vec<String> = [
            "srun",
            "--partition=k11",
            "--gres=gpu:1",
            "--cpus-per-task=8",
            "--mem=32768M",
            "--time=45",
        ]
        .map(str::to_owned)
        .into();
        let said = found("wilson", &site, &launcher);
        assert!(said.contains("k11 partition"), "{said}");
        assert!(!said.contains("cs05r"), "{said}");
    }
}
