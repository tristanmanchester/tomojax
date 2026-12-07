use super::*;

pub(super) fn footer(state: &AppState) -> El {
    if state.ui.workspace == Workspace::Reconstruct && super::waiting_for_a_scan(state) {
        return el();
    }
    let mut content = col().px(22.).py(18.).gap(8.).fill(paper());
    match state.ui.workspace {
        Workspace::Reconstruct => {
            let operation = &state.ui.operation;
            let (base, ready, action) = state.queue_action(operation);
            let resources = state.job_resources(operation);
            let available = ready && resources.is_ok();
            let name = crate::ui::resources::queue_label(
                base,
                &action,
                resources.as_ref().ok().and_then(Option::as_ref),
            );
            content = content.child(crate::ui::resources::queue(state, &state.ui.operation));
            if !available {
                let wait;
                let reason = if state.data_offline() {
                    "Not connected"
                } else if !state.model.backend.ready {
                    wait = state.tomojax_wait();
                    &wait
                } else if state.model.active().is_some_and(|asset| asset.missing) {
                    "Reconnect the scan's file to queue this."
                } else if let Err(problem) = &resources {
                    problem
                } else if state.current_validation_error(operation).is_some() {
                    "Fix the highlighted setting to queue this."
                } else {
                    "Select a scan or result to queue this."
                };
                content = content.child(help(reason).key("queue-unavailable").role("status"));
            }
            content = content.child(start_session(state));
            content = content.child(
                action_button_icon(
                    "queue-operation",
                    &name,
                    Icon::Play,
                    true,
                    available,
                    action,
                )
                .w_full()
                .h(40.),
            );
        }
        Workspace::Explore => {
            let op = match state.active_export_format() {
                "array" | "" => None,
                "nxs" => Some("save"),
                _ => Some("export"),
            };
            if let Some(op) = op {
                content = content.child(crate::ui::resources::queue(state, op));
            }
            content = content
                .child(start_session(state))
                .child(crate::ui::export::format_choice(state))
                .child(crate::ui::export::submit(state));
        }
        Workspace::Scans
        | Workspace::Recipes
        | Workspace::Compare
        | Workspace::Overview
        | Workspace::Jobs => {
            return el();
        }
    }
    col().w_full().child(separator()).child(content)
}

/// The session's start, beside a form that cannot go on until the person starts it.
fn start_session(state: &AppState) -> El {
    if !state.session_needs_start() {
        return el();
    }
    action_button(
        "form-start-session",
        "Start session",
        false,
        true,
        UiAction::SessionStartup(true),
    )
    .w_full()
    .h(32.)
}
