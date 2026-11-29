//! Temporary preview controls. Keeping a result is an explicit project action.
use super::{controls::*, model::*, tokens::*};
use crate::AppState;
use crate::previews::PreviewPhase;
use rune::{El, col, el, row};

pub fn controls(state: &AppState) -> El {
    let Some(preview) = &state.model.preview else {
        return el();
    };
    let mut body = heading(state);
    if matches!(preview.operation.as_str(), "slice" | "center_sweep") {
        let count = preview.count.unwrap_or(1);
        body = body.child(slider(
            "preview-index",
            "Slice index",
            preview.index as f32 / count.saturating_sub(1).max(1) as f32,
            &format!(
                "{}{}",
                preview.index,
                preview
                    .count
                    .map(|count| format!(" / {}", count.saturating_sub(1)))
                    .unwrap_or_default()
            ),
            state.model.backend.ready && preview.count.is_some_and(|count| count > 1),
            move |value| {
                UiAction::SetPreviewIndex((value * count.saturating_sub(1) as f32).round() as usize)
            },
        ));
    }
    if preview.operation == "center_sweep" {
        let span = state
            .ui
            .preview_span
            .text
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.);
        let width = span.unwrap_or(8.);
        let center = preview.center.unwrap_or(0.);
        // In a recipe the centre reads as the detector column it falls on.
        let (title, reading) = match state.centre_column(center) {
            Some(column) if state.current_step().is_some() => (
                "Centre of rotation, detector column",
                format!("{column:.2}"),
            ),
            _ => ("Center offset", format!("{center:+.3} px")),
        };
        body = body
            .child(slider(
                "preview-center",
                title,
                ((center + width) / (2. * width)) as f32,
                &reading,
                state.model.backend.ready && span.is_some(),
                move |value| {
                    UiAction::SetPreviewCenter(
                        ((f64::from(value) * 2. - 1.) * width * 1000.).round() / 1000.,
                    )
                },
            ))
            .child(
                row()
                    .gap(8.)
                    .items_center()
                    .child(label("Slider range ±", 11., muted()).grow(1.))
                    .child(
                        input(
                            "preview-span",
                            &state.ui.preview_span,
                            "How far the slider reaches each way, in detector pixels",
                            "",
                            |state| &mut state.ui.preview_span,
                        )
                        .w(62.),
                    )
                    .child(label("px", 11., muted())),
            );
        if state.current_step() == Some(studio_core::recipe::Step::Align) {
            body = body
                .child(help(
                    "Move the centre until edges are single and arcs disappear, then use it. The scan is read again with its centre there, and Align stops fitting it.",
                ))
                .child(
                    action_button(
                        "pin-centre",
                        "Use this centre for the scan",
                        false,
                        state.model.backend.ready,
                        UiAction::PinCentre,
                    )
                    .w_full(),
                );
        }
    }
    if let Some(path) = &preview.error_path {
        body = body.child(label(format!("{path}: {}", preview.message), 11., error()).wrap());
    }
    body
}

pub fn footer(state: &AppState) -> El {
    let Some(preview) = &state.model.preview else {
        return el();
    };
    let pending = matches!(
        preview.phase,
        PreviewPhase::Opening
            | PreviewPhase::Debouncing
            | PreviewPhase::Queued
            | PreviewPhase::Running
            | PreviewPhase::Paused
    );
    let mut body = col()
        .key("preview-footer")
        .padding(20.)
        .gap(10.)
        .w_full()
        .fill(paper())
        .child(
            label(
                &preview.message,
                11.,
                if preview.phase == PreviewPhase::Failed {
                    error()
                } else {
                    muted()
                },
            )
            .wrap(),
        )
        .child(
            action_button(
                "keep-preview",
                "Keep result",
                true,
                preview.can_keep,
                UiAction::KeepPreview,
            )
            .w_full()
            .h(40.),
        )
        .child(
            row()
                .gap(8.)
                .child(
                    action_button(
                        "refresh-preview",
                        "Update preview",
                        false,
                        state.model.backend.ready,
                        UiAction::RefreshPreview,
                    )
                    .grow(1.),
                )
                .child(action_button(
                    "cancel-preview",
                    "Stop",
                    false,
                    pending,
                    UiAction::CancelPreview,
                )),
        );
    if let Some(job) = state.preview_blocker() {
        body = body
            .child(help(if job.status == JobStatus::Paused {
                "A paused job is holding TomoJAX. Resume or cancel it to run previews."
            } else {
                "Previews run after this job."
            }))
            .child(
                row()
                    .gap(8.)
                    .child(
                        action_button(
                            "preview-blocker-control",
                            if job.status == JobStatus::Paused || job.pause_requested {
                                "Resume job"
                            } else {
                                "Pause job"
                            },
                            false,
                            job.can_pause,
                            if job.status == JobStatus::Paused || job.pause_requested {
                                UiAction::ResumeJob(job.id.clone())
                            } else {
                                UiAction::PauseJob(job.id.clone())
                            },
                        )
                        .grow(1.),
                    )
                    .child(
                        action_button(
                            "preview-cancel-blocker",
                            "Cancel job",
                            false,
                            true,
                            UiAction::CancelJob(job.id.clone()),
                        )
                        .grow(1.),
                    ),
            );
    }
    col().w_full().child(separator()).child(body)
}

pub fn status_bar(state: &AppState) -> El {
    let Some(preview) = &state.model.preview else {
        return el();
    };
    row()
        .key("preview-status")
        .role("status")
        .w_full()
        .min_h(34.)
        .gap(9.)
        .px(12.)
        .py(8.)
        .fill(sage())
        .radius(5.)
        .child(status_dot(if preview.can_keep {
            forest()
        } else {
            muted()
        }))
        .child(strong(
            if preview.has_image {
                "Temporary preview"
            } else {
                "Waiting for preview"
            },
            11.,
            forest(),
        ))
        .child(
            label(&preview.message, 11., ink())
                .wrap()
                .grow(1.)
                .min_w(0.),
        )
        .child(number(
            preview
                .revision
                .map(|v| format!("revision {v}"))
                .unwrap_or_default(),
            11.,
            muted(),
        ))
}

/// The preview's heading. A recipe step already divides its display from its settings, and
/// names what the preview shows there.
fn heading(state: &AppState) -> El {
    let step = state.current_step();
    let title = match step {
        Some(studio_core::recipe::Step::Correct) => "Steps",
        Some(_) => "Preview",
        None => "Interactive preview",
    };
    let mut body = col().key("interactive-preview-controls").gap(12.).w_full();
    if step.is_none() {
        body = body.child(separator());
    }
    body.child(strong(title, 13., ink()))
}
