//! What a queued job or the interactive session runs on: a Slurm partition and amounts,
//! or a GPU on a workstation.
use super::*;
use crate::app::resources::{ResourceForm, Target};
use studio_core::resources::{Partition, Resources, duration, slurm_gb};

pub(super) fn queue_label(label: &str, action: &UiAction, r: Option<&Resources>) -> String {
    let verb = match action {
        UiAction::QueueOperation(_) | UiAction::QueueExport => "Queue",
        UiAction::Run(_) => "Run",
        _ => return label.into(),
    };
    if let Some(r) = r {
        if let Some(partition) = &r.partition {
            return match r.gpus {
                Some(0) => format!("{verb} on the {partition} partition · CPU only"),
                Some(1) => format!("{verb} on the {partition} partition · 1 GPU"),
                Some(n) => format!("{verb} on the {partition} partition · {n} GPUs"),
                None => format!("{verb} on the {partition} partition"),
            };
        }
        if let Some(device) = &r.device {
            return format!("{verb} on {}", device.split(':').next().unwrap_or(device));
        }
    }
    label.into()
}

/// What the next job will ask for, above the queue button, and the way to change it.
pub(super) fn queue(state: &AppState, operation: &str) -> El {
    // Where the job runs, said every time: a queued run can go to another computer.
    let place = state.remote_project().unwrap_or("this computer");
    let title = match state.job_resources(operation) {
        Ok(None) => return help(format!("Runs on {place}.")).key("job-place"),
        Ok(Some(r)) => {
            let text = r.summary();
            if text.is_empty() {
                format!("Runs on {place}. TomoJAX uses the GPUs it finds there.")
            } else {
                text
            }
        }
        Err(message) => message,
    };
    let op = operation.to_owned();
    col().w_full().gap(6.).child(help(title)).child(button(
        "job-resources",
        "Choose job resources…",
        false,
        state.resources.site.is_some(),
        move |s, _| s.edit_job_resources(&op),
    ))
}

/// What a job of this operation is called in a sentence.
fn job_noun(operation: &str) -> &'static str {
    match operation {
        "reconstruct" => "reconstruction",
        "correct" => "corrections job",
        "align" => "alignment",
        "simulate" => "simulation",
        "save" | "export" => "export",
        studio_core::recipe::RUN => "run",
        _ => "job",
    }
}

pub(super) fn panel(state: &AppState, form: &ResourceForm) -> El {
    let Some(site) = &state.resources.site else {
        return col()
            .grow(1.)
            .padding(24.)
            .child(help("Checking the site’s resources…"));
    };
    let place = state.remote_project().unwrap_or("this computer");
    let session = matches!(form.target, Some(Target::Session));
    let (heading, intro) = match &form.target {
        Some(Target::Job(op)) if site.partitions.is_some() => (
            "Job resources".to_owned(),
            format!(
                "What Slurm reserves on {place} for this {noun}. Studio remembers your choice for the next {noun}.",
                noun = job_noun(op)
            ),
        ),
        Some(Target::Job(op)) => (
            "Job resources".to_owned(),
            format!("Which GPU on {place} runs this {}.", job_noun(op)),
        ),
        _ => (
            "Session resources".to_owned(),
            format!(
                "The session runs quick runs, single operations and previews. On {place} it is a Slurm job of its own; queued runs ask for their own resources."
            ),
        ),
    };
    let refused = form.request().ok().and_then(|r| state.refused_amount(&r));
    let body = match &site.partitions {
        Some(partitions) => slurm_choices(form, partitions, refused),
        None => device_choices(form, &site.devices),
    };
    let plan = form.request().and_then(|r| state.resolve_resources(&r));
    let content = col()
        .w_full()
        .max_w(620.)
        .min_h(0.)
        .shrink()
        .gap(18.)
        .child(
            col()
                .w_full()
                .gap(6.)
                .child(strong(heading, 23., ink()))
                .child(help(intro)),
        )
        .child(locked(
            state,
            col()
                .w_full()
                .min_h(0.)
                .shrink()
                .scroll(ScrollSpec::default())
                .scroll_edge_fade(20.)
                .child(body),
        ))
        .child(locked(state, time_limit(state, form)))
        .child(footer(state, form, session, plan));
    col()
        .key("resources")
        .grow(1.)
        .min_h(0.)
        .w_full()
        .padding(24.)
        .child(content)
}

/// While the session restarts with the choices made, they stay as asked: faded, and no
/// press or key reaches them.
fn locked(state: &AppState, part: El) -> El {
    if state.resources.changing_session {
        part.inert().layer_opacity(0.55)
    } else {
        part
    }
}

/// The request in a sentence, or why it cannot run, then the decision beside it.
fn footer(
    state: &AppState,
    form: &ResourceForm,
    session: bool,
    plan: Result<Resources, String>,
) -> El {
    let mut footer = col().w_full().gap(12.).child(separator());
    let changing = state.resources.changing_session;
    let enabled = plan.is_ok() && !changing;
    let title = match &form.target {
        Some(Target::Job(op)) => {
            let (base, ready, action) = state.queue_action(op);
            if ready && state.active_series().is_none() {
                // A refused request keeps its button's words: what it asks for, not a
                // different action.
                let asked = plan.as_ref().ok().cloned().or_else(|| form.request().ok());
                queue_label(base, &action, asked.as_ref())
            } else {
                "Use these resources".into()
            }
        }
        _ if changing => "Restarting session…".into(),
        _ => "Restart session".into(),
    };
    match &plan {
        Ok(r) => {
            footer = footer.child(
                label(request_sentence(form, r), 12., ink())
                    .key("resource-request")
                    .wrap()
                    .w_full(),
            )
        }
        Err(error) => footer = footer.child(forms::problem("resource-refusal", error)),
    }
    if let Some(error) = &form.error {
        footer = footer.child(forms::problem("resource-error", error));
    }
    if session {
        if changing {
            footer = footer.child(
                help("Asking Slurm for the new session…")
                    .key("session-restarting")
                    .role("status"),
            );
        } else {
            footer = footer.child(help(
                "Restarting clears previews you have not kept. Files, kept results and queued jobs stay as they are.",
            ));
        }
        if !changing
            && !studio_core::resources::SessionLauncher::is_srun(&state.resources.session)
            && !state.resources.session.is_empty()
        {
            footer = footer.child(help(format!(
                "Studio saves this choice with {place}.",
                place = state.remote_project().unwrap_or("this connection")
            )));
        }
    }
    footer.child(
        row()
            .gap(10.)
            .pt(2.)
            .child(button(
                "resource-cancel",
                if changing { "Close" } else { "Cancel" },
                false,
                true,
                |s, _| s.resources.editor.target = None,
            ))
            .child(button("resource-apply", &title, true, enabled, |s, tx| {
                s.confirm_resources(tx)
            })),
    )
}

/// "Studio asks Slurm for 2 GPUs, 1 CPU core and 8 GB of memory for up to 1 hour on
/// partition gpu." Options the person typed and options the connection adds follow.
fn request_sentence(form: &ResourceForm, r: &Resources) -> String {
    let Some(partition) = &r.partition else {
        return match &r.device {
            Some(device) => format!("Runs on {device}."),
            None => "TomoJAX uses the computer's GPUs.".into(),
        };
    };
    let plural = |n: u64, one: &str| format!("{n} {one}{}", if n == 1 { "" } else { "s" });
    let mut items = Vec::new();
    if let Some(n) = r.gpus.filter(|n| *n > 0) {
        items.push(match &r.gpu_type {
            Some(kind) => plural(n.into(), &format!("{kind} GPU")),
            None => plural(n.into(), "GPU"),
        });
    }
    if let Some(n) = r.cores {
        items.push(plural(n.into(), "CPU core"));
    }
    if let Some(n) = r.memory_mib {
        items.push(format!("{} GB of memory", slurm_gb(n)));
    }
    let mut text = String::from("Studio asks Slurm for ");
    match items.as_slice() {
        [] => text.push_str("a job"),
        [one] => text.push_str(one),
        [rest @ .., last] => {
            text.push_str(&rest.join(", "));
            text.push_str(" and ");
            text.push_str(last);
        }
    }
    if r.gpus == Some(0) {
        text.push_str(", without a GPU,");
    }
    if let Some(n) = r.time_minutes {
        text.push_str(&format!(" for up to {}", duration(n)));
    }
    text.push_str(&format!(" on the {partition} partition."));
    let typed = Resources::parse_additional(&form.fields[4].text).unwrap_or_default();
    let (yours, connection): (Vec<_>, Vec<_>) = r
        .additional
        .iter()
        .map(String::as_str)
        .partition(|arg| typed.iter().any(|t| t == arg));
    if !yours.is_empty() {
        text.push_str(&format!(" It also passes {}.", yours.join(" ")));
    }
    if !connection.is_empty() {
        text.push_str(&format!(" This connection adds {}.", connection.join(" ")));
    }
    text
}

/// What one partition offers, on its row.
fn offers(p: &Partition) -> String {
    let n = p.gpu_count();
    let gpus = if n == 1 {
        "1 GPU".to_owned()
    } else {
        format!("{n} GPUs")
    };
    let devices = match (p.cpu, p.gpu) {
        (true, true) => format!("CPU or up to {gpus}"),
        (false, true) => format!("Up to {gpus}"),
        _ => "CPU only".to_owned(),
    };
    match p.max_minutes {
        Some(max) => format!("{devices} · up to {}", duration(max)),
        None => devices,
    }
}

fn slurm_choices(
    form: &ResourceForm,
    partitions: &[Partition],
    refused: Option<studio_core::resources::Amount>,
) -> El {
    let rows = partitions
        .iter()
        .map(|p| {
            let name = p.name.clone();
            forms::radio_line(
                &format!("partition-{name}"),
                &p.name,
                &offers(p),
                form.partition.as_ref() == Some(&name),
                true,
                move |s, _| s.choose_partition(name.clone()),
            )
        })
        .collect();
    let count = partitions.len();
    let mut body = col().w_full().gap(20.).child(
        col()
            .w_full()
            .gap(8.)
            .child(strong("Partition", 13., ink()))
            .child(forms::choice_list(
                "partitions",
                "Partition",
                &format!(
                    "{count} Slurm partition{} your account may use. A partition is a group of the cluster’s computers with its own limits.",
                    if count == 1 { "" } else { "s" }
                ),
                rows,
            )),
    );
    let partition = partitions
        .iter()
        .find(|p| Some(&p.name) == form.partition.as_ref());
    let gpu = form.fields[0].text.trim() != "0" && partition.is_some_and(|p| p.gpu);
    if let Some(p) = partition {
        body = body.child(device_kind(p, gpu));
    }
    let mut amounts = row().w_full().gap(10.);
    use studio_core::resources::Amount;
    if gpu {
        amounts = amounts.child(amount(form, 0, "GPUs", "", refused == Some(Amount::Gpus)));
    }
    amounts = amounts
        .child(amount(
            form,
            1,
            "CPU cores",
            "",
            refused == Some(Amount::Cores),
        ))
        .child(amount(
            form,
            2,
            "Memory",
            "GB",
            refused == Some(Amount::Memory),
        ))
        .child(amount(
            form,
            3,
            "Time limit",
            "hours",
            refused == Some(Amount::Time),
        ));
    let limit = match partition.and_then(|p| p.max_minutes.map(|max| (p, max))) {
        Some((p, max)) => format!(
            "Slurm stops the job when its time limit runs out. The {} partition allows up to {}.",
            p.name,
            duration(max)
        ),
        None => "Slurm stops the job when its time limit runs out.".into(),
    };
    body.child(
        col()
            .w_full()
            .gap(6.)
            .child(amounts)
            .child(help(limit)),
    )
    .child(
        col().w_full().gap(6.).child(field_hint(
            "resource-4",
            &form.fields[4],
            "Other Slurm options",
            "",
            "--account=… --qos=…",
            |s| &mut s.resources.editor.fields[4],
        ))
        .child(help(
            "Anything else your site needs, such as an account, QoS or reservation, written as for sbatch.",
        )),
    )
}

/// CPU or GPU on the chosen partition. A choice the partition does not offer stays in
/// view and says so, so the link between the two is plain.
fn device_kind(p: &Partition, gpu: bool) -> El {
    let name = p.name.clone();
    let cpu_meaning = if p.cpu {
        "No GPU reserved".to_owned()
    } else {
        format!("Not offered on {name}")
    };
    let gpu_meaning = if p.gpu {
        format!("Up to {} on a node", p.gpu_count())
    } else {
        format!("Not offered on {name}")
    };
    col()
        .w_full()
        .gap(8.)
        .child(strong(
            format!("Processors on the {name} partition"),
            13.,
            ink(),
        ))
        .child(
            row()
                .key("job-device")
                .role("radiogroup")
                .label("CPU or GPU")
                .w_full()
                .gap(8.)
                .child(
                    forms::radio_line(
                        "resource-cpu",
                        "CPU only",
                        &cpu_meaning,
                        !gpu,
                        p.cpu,
                        |s, _| s.resources.editor.fields[0].replace_text("0"),
                    )
                    .grow(1.),
                )
                .child(
                    forms::radio_line("resource-gpu", "GPUs", &gpu_meaning, gpu, p.gpu, |s, _| {
                        if s.resources.editor.fields[0].text.trim() == "0" {
                            s.resources.editor.fields[0].replace_text("1")
                        }
                    })
                    .grow(1.),
                ),
        )
}

/// One amount of the request; the one the partition refuses has its label and border in the
/// error colour, as an invalid setting does.
fn amount(form: &ResourceForm, index: usize, title: &str, unit: &str, refused: bool) -> El {
    let key = format!("resource-{index}");
    fn edit(index: usize) -> impl for<'a> Fn(&'a mut AppState) -> &'a mut rune::TextEdit {
        move |s| &mut s.resources.editor.fields[index]
    }
    if !refused {
        return field(&key, &form.fields[index], title, unit, edit(index))
            .grow(1.)
            .min_w(0.);
    }
    col()
        .key(format!("{key}-refused"))
        .grow(1.)
        .min_w(0.)
        .min_h(57.)
        .gap(7.)
        .child(label(title, 11., error()).wrap())
        .child(input(&key, &form.fields[index], title, unit, edit(index)).border(1.5, error()))
}

fn device_choices(form: &ResourceForm, devices: &[String]) -> El {
    let mut rows = vec![forms::radio_line(
        "device-auto",
        "Automatic",
        "TomoJAX uses the computer's GPUs",
        form.device.is_none(),
        true,
        |s, _| s.resources.editor.device = None,
    )];
    for (i, device) in devices.iter().enumerate() {
        let id = device.clone();
        rows.push(forms::radio_line(
            &format!("device-{i}"),
            device.split(" (UUID:").next().unwrap_or(device),
            "",
            form.device.as_ref() == Some(device),
            true,
            move |s, _| s.resources.editor.device = Some(id.clone()),
        ));
    }
    col()
        .w_full()
        .gap(8.)
        .child(strong("GPU", 13., ink()))
        .child(forms::choice_list("devices", "GPU", "", rows))
}

/// Where the time limit is typed for a run: whether the last run like it would outlast it.
fn time_limit(state: &AppState, form: &ResourceForm) -> El {
    let run = matches!(&form.target, Some(Target::Job(op)) if op == studio_core::recipe::RUN);
    let Ok(request) = form.request().and_then(|r| state.resolve_resources(&r)) else {
        return el();
    };
    if !run {
        return el();
    }
    let took = state.last_run_ms(Some(&request));
    crate::app::scans::over_time_limit(took, Some(&request))
        .map_or_else(el, super::scans::time_limit_note)
}
