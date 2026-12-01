//! A choice as wide as its words, for rows of a few choices that wrap.
use rune::{El, Tx, row};

use super::tokens::*;
use crate::AppState;

/// One of a few choices laid out in a wrapping row, as wide as its words.
pub fn chip(
    key: &str,
    title: &str,
    selected: bool,
    f: impl Fn(&mut AppState, &mut Tx) + 'static,
) -> El {
    row()
        .key(key)
        .role("radio")
        .label(title)
        .checked(selected)
        .focusable(true)
        .h(30.)
        .px(11.)
        .items_center()
        .radius(15.)
        .fill(if selected { sage() } else { panel() })
        .border(
            1.,
            if selected {
                forest().alpha(0.35)
            } else {
                line()
            },
        )
        .hover(forest().alpha(0.06))
        .focus_ring(1.5, 1., forest())
        .on_press_tx(f)
        .child(strong(title, 12., if selected { forest() } else { ink() }))
}

/// A switch with no words beside it; its title is what assistive technology reads.
pub fn bare_switch(
    key: &str,
    title: &str,
    checked: bool,
    f: impl Fn(&mut AppState, &mut Tx) + 'static,
) -> El {
    row()
        .key(key)
        .role("switch")
        .label(title)
        .help(title)
        .checked(checked)
        .focusable(true)
        .focus_ring(2., 2., forest())
        .h(30.)
        .items_center()
        .on_press_tx(f)
        .child(
            rune::el()
                .size(30., 16.)
                .radius(8.)
                .fill(if checked { forest() } else { muted() })
                .child(
                    rune::el()
                        .size(12., 12.)
                        .radius(6.)
                        .fill(paper())
                        .absolute(if checked { 16. } else { 2. }, 2.),
                ),
        )
}
