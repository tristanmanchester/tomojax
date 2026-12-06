//! The settings check under the form: its status, each problem as a row that leads
//! to its field, and the message under each highlighted field.
use super::*;

/// What TomoJAX said of the form, or nothing when it has said nothing: an empty summary
/// would leave a gap that its first words then fill, moving the form.
pub(super) fn validation_summary(state: &AppState) -> Option<El> {
    let validation = &state.model.validation;
    if validation.phase == Phase::Idle
        || (validation.message.is_empty()
            && validation.scope.is_empty()
            && validation.issues.is_empty())
    {
        return None;
    }
    let tone = match validation.phase {
        Phase::Invalid => error(),
        Phase::Valid => forest(),
        _ => muted(),
    };
    let mut content = col()
        .key("form-validation")
        .role("status")
        .w_full()
        .gap(6.)
        .child(label(&validation.message, 11., tone).wrap());
    if !validation.scope.is_empty() {
        content = content.child(property("Applies to", &validation.scope));
    }
    for issue in &validation.issues {
        let text = issue.sentence();
        if let Some(control) = &issue.control {
            let control = control.clone();
            let json = control == "corrections-json";
            content = content.child(
                row()
                    .key(format!("review-error-{}", issue.path))
                    .role("button")
                    .label(&text)
                    .focusable(true)
                    .w_full()
                    .min_w(0.)
                    .min_h(30.)
                    .px(8.)
                    .py(6.)
                    .gap(6.)
                    .items_center()
                    .radius(6.)
                    .border(1., line())
                    .hover(forest().alpha(0.06))
                    .press(ink().alpha(0.09))
                    .focus_ring(2., 2., forest())
                    .on_press_tx(move |state: &mut AppState, tx| {
                        state.ui.advanced_open = true;
                        if json {
                            crate::ui::corrections::reveal_json(&mut state.ui);
                        }
                        tx.focus(control.clone(), true);
                        tx.scroll_into_view(format!("validation-field-{control}"));
                    })
                    .child(label(text, 11., error()).wrap().grow(1.).min_w(0.))
                    .child(icon(Icon::Right, 12., muted())),
            );
        } else {
            content = content.child(label(text, 11., error()).wrap());
        }
    }
    Some(content)
}

pub(in crate::ui) fn field_errors(state: &AppState, control: &str, field: El) -> El {
    let issues: Vec<_> = state
        .model
        .validation
        .issues
        .iter()
        .filter(|issue| issue.control.as_deref() == Some(control))
        .collect();
    if issues.is_empty() {
        return field;
    }
    let mut content = col()
        .key(format!("validation-field-{control}"))
        .w_full()
        .min_w(0.)
        .gap(6.)
        .padding(5.)
        .radius(6.)
        .border(1., error())
        .child(field);
    for issue in issues {
        content = content.child(
            label(issue.under_field(), 11., error())
                .key(format!("validation-message-{}", issue.path))
                .role("alert")
                .wrap(),
        );
    }
    content
}
