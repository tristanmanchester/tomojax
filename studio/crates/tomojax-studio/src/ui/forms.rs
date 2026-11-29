//! Form pieces for questions with a few answers, long values and problems.
use rune::{El, GrowthSpec, ScrollSpec, Tx, col, el, row};

use super::{
    controls::{Icon, icon, spacer},
    tokens::*,
};
use crate::AppState;

/// A file path or other long token people may need to read whole or copy: it wraps
/// instead of truncating, and can be selected.
pub fn path_text(value: impl Into<String>) -> El {
    number(value, 12., ink())
        .selectable(true)
        .wrap_anywhere()
        .w_full()
}

/// What went wrong, as a contained block: the first sentence names the problem and the
/// rest says why and what to do. A message of one sentence is all headline.
pub fn problem(key: &str, message: &str) -> El {
    let (headline, detail) = split_headline(message);
    let mut text = col()
        .grow(1.)
        .min_w(0.)
        .gap(4.)
        .child(strong(headline, 12., error()).wrap().w_full());
    if !detail.is_empty() {
        text = text.child(label(detail, 12., ink()).selectable(true).wrap().w_full());
    }
    row()
        .key(key)
        .role("alert")
        .w_full()
        .gap(10.)
        .padding(12.)
        .radius(6.)
        .fill(error_tint())
        .child(icon(Icon::Alert, 16., error()))
        .child(text)
}

/// The first sentence of a message and the rest. A sentence ends at a full stop followed
/// by a space and a capital letter, so paths, versions and host names stay whole.
pub fn split_headline(message: &str) -> (&str, &str) {
    let message = message.trim();
    let bytes = message.as_bytes();
    for (i, _) in message.match_indices(". ") {
        if bytes.get(i + 2).is_some_and(u8::is_ascii_uppercase) {
            return (&message[..=i], message[i + 2..].trim());
        }
    }
    (message, "")
}

/// One choice among a few, each saying what it means below its name. The whole row is
/// the target.
pub fn radio_row(
    key: &str,
    title: &str,
    meaning: &str,
    selected: bool,
    enabled: bool,
    f: impl Fn(&mut AppState, &mut Tx) + 'static,
) -> El {
    let mut text = col()
        .grow(1.)
        .min_w(0.)
        .gap(3.)
        .child(strong(title, 12., ink()).truncate());
    if !meaning.is_empty() {
        text = text.child(label(meaning, 11., muted()).wrap().w_full());
    }
    radio(key, title, selected, enabled, f).py(9.).child(text)
}

/// One choice in a longer list, on one line: its name, then what it offers.
pub fn radio_line(
    key: &str,
    title: &str,
    detail: &str,
    selected: bool,
    enabled: bool,
    f: impl Fn(&mut AppState, &mut Tx) + 'static,
) -> El {
    radio(key, title, selected, enabled, f)
        .h(36.)
        .child(strong(title, 12., ink()).min_w(0.).shrink().truncate())
        .child(spacer())
        .child(label(detail, 11., muted()).truncate())
}

/// Rows a [`choice_list`] shows before it scrolls inside itself.
const VISIBLE_CHOICES: usize = 6;

/// A labelled group of [`radio_line`] choices. A site can offer a dozen or more: past six
/// rows the list scrolls inside itself, with faded edges, and brings the chosen row into
/// view, so what follows it stays on screen.
pub fn choice_list(key: &str, name: &str, caption: &str, rows: Vec<El>) -> El {
    let count = rows.len();
    let list = col().w_full().gap(4.).children(rows);
    let list = if count > VISIBLE_CHOICES {
        col()
            .key(format!("{key}-scroll"))
            .w_full()
            .max_h(VISIBLE_CHOICES as f32 * 40. - 20.)
            .scroll(ScrollSpec::default())
            // Most of the neighbouring row stays visible under the fade, so the list
            // plainly continues past the chosen row.
            .scroll_edge_fade(20.)
            .scroll_margin(30.)
            .child(
                list.key(format!("{key}-rows"))
                    .growth(GrowthSpec::default())
                    .virtualize(40.)
                    .reveal_selected(true),
            )
    } else {
        list
    };
    let mut group = col()
        .key(key)
        .role("radiogroup")
        .label(name)
        .w_full()
        .gap(6.);
    if !caption.is_empty() {
        group = group.child(label(caption, 11., muted()).wrap().w_full());
    }
    group.child(list)
}

fn radio(
    key: &str,
    title: &str,
    selected: bool,
    enabled: bool,
    f: impl Fn(&mut AppState, &mut Tx) + 'static,
) -> El {
    row()
        .key(key)
        .role("radio")
        .label(title)
        .checked(selected)
        .focus_selected(selected)
        .focusable(enabled)
        .disabled(!enabled)
        .w_full()
        .min_w(0.)
        .px(12.)
        .gap(10.)
        .items_center()
        .radius(6.)
        .border(1., if selected { forest() } else { line() })
        .fill(if selected { sage() } else { paper() })
        .hover(forest().alpha(0.06))
        .focus_ring(1.5, 1., forest())
        .opacity(if enabled { 1. } else { 0.5 })
        .on_press_tx(move |s: &mut AppState, tx| {
            if enabled {
                f(s, tx)
            }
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
}

/// A borderless toggle that shows or hides a group of settings below it.
pub fn disclosure(
    key: &str,
    title: &str,
    open: bool,
    f: impl Fn(&mut AppState, &mut Tx) + 'static,
) -> El {
    row().child(
        row()
            .key(key)
            .role("button")
            .label(title)
            .focusable(true)
            .h(32.)
            .px(6.)
            .gap(6.)
            .items_center()
            .radius(6.)
            .hover(forest().alpha(0.06))
            .press(ink().alpha(0.09))
            .focus_ring(2., 2., forest())
            .on_press_tx(f)
            .child(icon(
                if open { Icon::Down } else { Icon::Right },
                13.,
                forest(),
            ))
            .child(strong(title, 12., ink())),
    )
}
