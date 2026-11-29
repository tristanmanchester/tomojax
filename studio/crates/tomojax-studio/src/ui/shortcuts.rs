//! The keyboard shortcuts panel: the fixed keys, then every command's binding to edit.
use super::{controls::*, model::*, tokens, tokens::*};
use crate::AppState;
use rune::{El, ScrollSpec, col, el, row};

/// Keys that cannot be reassigned, with the group they belong to and the words a search also
/// finds them by. The image keys work while the image has focus; the arrow keys there keep
/// changing the slice or angle.
const FIXED_KEYS: &[(&str, &str, &str, &str)] = &[
    (
        "Close the open panel or menu",
        "Esc",
        "Workspace",
        "escape popover",
    ),
    ("Move the cursor", "I J K L", "Focused image", "probe"),
    ("Pan the image", "Shift+I J K L", "Focused image", "move"),
    ("Set a measurement end", "Enter", "Focused image", "measure"),
];

/// The fixed keys, laid out as the command rows are but with the keys as plain text, since
/// they cannot be changed.
fn shortcut_rows(query: &str) -> El {
    let mut rows = col().gap(5.).padding(18.);
    for (title, keys, group, also) in FIXED_KEYS {
        if format!("{title} {keys} {group} {also}")
            .to_lowercase()
            .contains(query)
        {
            let item = row()
                .gap(12.)
                .py(10.)
                .items_center()
                .w_full()
                .child(
                    col()
                        .gap(4.)
                        .grow(1.)
                        .min_w(0.)
                        .child(strong(*title, 12., ink()))
                        .child(label(*group, 11., muted())),
                )
                .child(
                    el().min_w(104.)
                        .center()
                        .child(mono_strong(*keys, 12., ink())),
                )
                .child(el().size(32., 32.));
            rows = rows.child(item).child(separator());
        }
    }
    rows
}

/// Whether a search finds a command by its title, group or binding.
fn found(shortcut: &ShortcutView, query: &str) -> bool {
    format!(
        "{} {} {} {}",
        shortcut.title,
        shortcut.category,
        shortcut.binding,
        crate::preferences::binding_label(&shortcut.binding)
    )
    .to_lowercase()
    .contains(query)
}

pub fn shortcuts(state: &AppState) -> El {
    let query = state.ui.shortcut_query.text.to_lowercase();
    let mut rows = shortcut_rows(&query);
    for shortcut in state.model.shortcuts.iter().filter(|s| found(s, &query)) {
        rows = rows
            .child(shortcut_item(state, shortcut))
            .child(separator());
    }
    let mut panel = col()
        .key("shortcuts-dialog")
        .role("dialog")
        .label("Keyboard shortcuts")
        .w(720.)
        .h(640.)
        .radius(12.)
        .fill(paper())
        .shadow(14., 44., ink().alpha(0.2))
        .modal(true, |s: &mut AppState| s.ui.shortcuts_open = false)
        .focus_return("shortcut-settings")
        .child(
            col()
                .padding(24.)
                .gap(16.)
                .child(
                    row()
                        .gap(12.)
                        .items_center()
                        .child(strong("Keyboard shortcuts", 23., ink()))
                        .child(spacer())
                        .child(action_button(
                            "documentation",
                            "Documentation",
                            false,
                            true,
                            UiAction::RunCommand("documentation".into()),
                        ))
                        .child(icon_button(
                            "close-shortcuts",
                            "Close keyboard shortcuts",
                            Icon::Close,
                            true,
                            |s, _| s.ui.shortcuts_open = false,
                        )),
                )
                .child(search_input(
                    "shortcut-search",
                    &state.ui.shortcut_query,
                    "Find a shortcut",
                    |s| &mut s.ui.shortcut_query,
                )),
        )
        .child(separator())
        .child(
            col()
                .key("shortcuts-scroll")
                .grow(1.)
                .min_h(0.)
                .w_full()
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .child(rows),
        );
    if let Some(error) = &state.model.shortcut_error {
        panel = panel.child(
            label(error, 12., tokens::error())
                .role("alert")
                .wrap()
                .px(24.)
                .py(12.),
        );
    }
    if state.ui.editing_shortcut.is_some() {
        panel = panel.child(separator()).child(
            label(
                "Type a shortcut such as mod+shift+r, where mod is Ctrl, or Cmd on macOS, or choose Record and press the keys.",
                11.,
                muted(),
            )
            .wrap()
            .px(24.)
            .py(14.),
        );
    }
    el().w_full()
        .h_full()
        .absolute(0., 0.)
        .fill(ink().alpha(0.12))
        .center()
        .child(panel)
}

/// One command, its binding, and while it is being changed, the field to type a new one.
fn shortcut_item(state: &AppState, shortcut: &ShortcutView) -> El {
    let selected = state.ui.editing_shortcut.as_deref() == Some(&shortcut.id);
    let mut item = col().gap(10.).py(10.).w_full();
    item = item.child(
        row()
            .gap(12.)
            .items_center()
            .w_full()
            .child(
                col()
                    .gap(4.)
                    .grow(1.)
                    .min_w(0.)
                    .child(strong(&shortcut.title, 12., ink()))
                    .child(label(&shortcut.category, 11., muted())),
            )
            .child(
                action_button(
                    &format!("edit-shortcut-{}", shortcut.id),
                    &crate::preferences::binding_label(&shortcut.binding),
                    false,
                    true,
                    UiAction::BeginShortcutEdit(shortcut.id.clone()),
                )
                .min_w(104.),
            )
            .child(icon_button(
                &format!("reset-shortcut-{}", shortcut.id),
                "Restore the default shortcut",
                Icon::Refresh,
                shortcut.binding != shortcut.default_binding,
                {
                    let id = shortcut.id.clone();
                    move |s, tx| s.dispatch(UiAction::ResetShortcut(id.clone()), tx)
                },
            )),
    );
    if selected {
        let id = shortcut.id.clone();
        item = item.child(
            row()
                .gap(8.)
                .items_center()
                .w_full()
                .child(
                    input(
                        "shortcut-binding",
                        &state.ui.shortcut_binding,
                        "Shortcut",
                        "",
                        |s| &mut s.ui.shortcut_binding,
                    )
                    .grow(1.),
                )
                .child(quiet_button(
                    "record-shortcut",
                    if state.ui.recording_shortcut {
                        "Press keys…"
                    } else {
                        "Record"
                    },
                    state.ui.recording_shortcut,
                    |s, _| s.ui.recording_shortcut = !s.ui.recording_shortcut,
                ))
                .child(button(
                    "save-shortcut",
                    "Apply",
                    true,
                    true,
                    move |s, tx| {
                        s.dispatch(
                            UiAction::SaveShortcut {
                                command: id.clone(),
                                binding: s.ui.shortcut_binding.text.clone(),
                            },
                            tx,
                        )
                    },
                ))
                .child(button("cancel-shortcut", "Cancel", false, true, |s, _| {
                    s.ui.editing_shortcut = None
                })),
        );
    }
    item
}
