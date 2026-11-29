use super::*;
use crate::app::resources::ResourceForm;

pub(super) fn queue_label(
    label: &str,
    action: &UiAction,
    r: Option<&studio_core::resources::Resources>,
) -> String {
    if matches!(action, UiAction::QueueOperation(_) | UiAction::QueueExport)
        && let Some(r) = r
    {
        if let Some(partition) = &r.partition {
            return match r.gpus {
                Some(0) => format!("Queue on {partition} · CPU"),
                Some(1) => format!("Queue on {partition} · 1 GPU"),
                Some(n) => format!("Queue on {partition} · {n} GPUs"),
                None => format!("Queue on {partition}"),
            };
        }
        if let Some(device) = &r.device {
            return format!("Queue on {}", device.split(':').next().unwrap_or(device));
        }
    }
    label.into()
}

pub(super) fn queue(state: &AppState, operation: &str) -> El {
    let title = match state.job_resources(operation) {
        Ok(None) => return el(),
        Ok(Some(r)) => {
            let text = r.summary();
            if text.is_empty() {
                "Automatic GPU selection".into()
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

pub(super) fn panel(state: &AppState, form: &ResourceForm) -> El {
    let Some(site) = &state.resources.site else {
        return help("Checking available resources…");
    };
    let mut body = col().w_full().max_w(600.).gap(12.);
    if let Some(partitions) = &site.partitions {
        body = body.child(slurm_fields(form, partitions));
    } else {
        body = body.child(forms::radio_row(
            "device-auto",
            "Automatic",
            "Let the machine choose a GPU",
            form.device.is_none(),
            true,
            |s, _| s.resources.editor.device = None,
        ));
        for (i, device) in site.devices.iter().enumerate() {
            let id = device.clone();
            body = body.child(forms::radio_row(
                &format!("device-{i}"),
                device.split(" (UUID:").next().unwrap_or(device),
                "",
                form.device.as_ref() == Some(device),
                true,
                move |s, _| s.resources.editor.device = Some(id.clone()),
            ));
        }
    }
    let plan = form.request().and_then(|r| state.resolve_resources(&r));
    let session = matches!(form.target, Some(crate::app::resources::Target::Session));
    let enabled = plan.is_ok() && !state.resources.changing_session;
    if session {
        body=body.child(help("Starting this allocation restarts the interactive TomoJAX executor. Save any session results you want to keep. Files, saved images and queued jobs stay available."));
        if !studio_core::resources::SessionLauncher::is_srun(&state.resources.session)
            && !state.resources.session.is_empty()
        {
            body = body.child(help(format!(
                "The current session uses {}. This change starts the session with srun.",
                state.resources.session.join(" ")
            )));
        }
    }
    let title = match &form.target {
        Some(crate::app::resources::Target::Job(op)) => {
            let (base, ready, action) = state.queue_action(op);
            if ready {
                queue_label(base, &action, plan.as_ref().ok())
            } else {
                "Review job settings".into()
            }
        }
        _ => "Restart session".into(),
    };
    match plan {
        Ok(r) => {
            let summary = r.summary();
            if !summary.is_empty() {
                body = body.child(property("Request", summary));
            }
        }
        Err(error) => body = body.child(forms::problem("resource-refusal", &error)),
    }
    col()
        .grow(1.)
        .min_h(0.)
        .w_full()
        .padding(24.)
        .gap(14.)
        .child(strong(
            if session {
                "Interactive session resources"
            } else {
                "Job resources"
            },
            23.,
            ink(),
        ))
        .child(
            col()
                .grow(1.)
                .min_h(0.)
                .w_full()
                .scroll(ScrollSpec::default())
                .child(body),
        )
        .child(
            row()
                .gap(10.)
                .child(button("resource-cancel", "Cancel", false, true, |s, _| {
                    s.resources.editor.target = None
                }))
                .child(button("resource-apply", &title, true, enabled, |s, tx| {
                    s.confirm_resources(tx)
                })),
        )
}

fn field(form: &ResourceForm, index: usize, title: &str, unit: &str) -> El {
    col()
        .min_w(0.)
        .gap(4.)
        .child(label(title, 12., ink()))
        .child(input(
            &format!("resource-{index}"),
            &form.fields[index],
            title,
            unit,
            move |s| &mut s.resources.editor.fields[index],
        ))
}

fn slurm_fields(form: &ResourceForm, partitions: &[studio_core::resources::Partition]) -> El {
    let mut body = col().w_full().gap(10.);
    body = body.child(strong("Slurm partition", 15., ink()));
    let rows = partitions.iter().map(|p| {
        let name = p.name.clone();
        forms::radio_line(
            &format!("partition-{name}"),
            &p.name,
            &if p.gpu {
                format!("Up to {} GPUs per node", p.gpu_count())
            } else {
                "CPU only".into()
            },
            form.partition.as_ref() == Some(&name),
            true,
            move |s, _| s.choose_partition(name.clone()),
        )
    });
    body = body.child(
        col()
            .w_full()
            .gap(3.)
            .max_h(160.)
            .scroll(ScrollSpec::default())
            .children(rows),
    );
    let partition = partitions
        .iter()
        .find(|p| Some(&p.name) == form.partition.as_ref());
    if let Some(p) = partition
        && p.gpu
    {
        let gpu = form.fields[0].text != "0";
        body = body.child(
            row()
                .w_full()
                .gap(8.)
                .child(
                    forms::radio_line("resource-cpu", "CPU only", "", !gpu, p.cpu, |s, _| {
                        s.resources.editor.fields[0].replace_text("0")
                    })
                    .grow(1.),
                )
                .child(
                    forms::radio_line("resource-gpu", "Use GPU", "", gpu, true, |s, _| {
                        s.resources.editor.fields[0].replace_text("1")
                    })
                    .grow(1.),
                ),
        );
        if gpu {
            body = body.child(field(form, 0, "GPUs", ""));
        }
    }
    body = body.child(
        row()
            .w_full()
            .gap(10.)
            .child(field(form, 1, "CPU cores", "").grow(1.))
            .child(field(form, 2, "Memory", "GB").grow(1.))
            .child(field(form, 3, "Time limit", "min").grow(1.)),
    );
    body = body
        .child(field(form, 4, "Additional Slurm options", ""))
        .child(help(
            "For account, QoS, reservations or other site requirements.",
        ));
    body
}
