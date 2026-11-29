//! Check against data: the volume projected back onto the detector beside what was measured.
use rune::{El, col};

use super::super::tokens::*;
use crate::AppState;

pub(super) fn view(_state: &AppState) -> El {
    col()
        .key("volume-check")
        .grow(1.)
        .w_full()
        .center()
        .radius(10.)
        .fill(canvas_bg())
        .child(label("Checking against the data…", 13., canvas_muted()))
}
