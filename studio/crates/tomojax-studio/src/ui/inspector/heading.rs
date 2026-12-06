//! The inspector's frame: a heading that says what the panel sets, a sentence on what it does
//! and where to read more, then scrolling settings over a footer that stays in place.
use super::*;

/// What the panel is about, in a sentence, with the documentation page that explains it.
pub(crate) struct Heading {
    pub title: String,
    pub intro: String,
    /// The link's words and the documentation page it opens.
    pub help: Option<(&'static str, &'static str)>,
}

impl Heading {
    pub(crate) fn new(title: impl Into<String>, intro: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            intro: intro.into(),
            help: None,
        }
    }
    pub(crate) fn help(mut self, words: &'static str, page: &'static str) -> Self {
        self.help = Some((words, page));
        self
    }
}

/// Every inspector has the same width, heading and scrolling body above its footer.
pub(crate) fn frame(key: &str, heading: Heading, body: El, footer: El) -> El {
    let mut head = col()
        .px(22.)
        .pt(25.)
        .pb(18.)
        .gap(7.)
        .w_full()
        .child(strong(heading.title, 22., ink()).wrap().w_full());
    if !heading.intro.is_empty() {
        head = head.child(help(heading.intro));
    }
    if let Some((words, page)) = heading.help {
        head = head.child(help_link(page, words));
    }
    col()
        .key(key)
        .w(304.)
        .h_full()
        .min_h(0.)
        .fill(paper())
        .child(head)
        .child(separator())
        .child(
            col()
                .key(format!("{key}-scroll"))
                .grow(1.)
                .min_h(0.)
                .w_full()
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                // Settings scrolled under the footer fade out, so the cut reads as more below.
                .scroll_edge_fade(28.)
                .child(body.padding(22.)),
        )
        .child(footer)
}

/// A link to one page of the documentation, opened in the browser.
fn help_link(page: &'static str, words: &str) -> El {
    row()
        .key(format!("help-{page}"))
        .role("link")
        .label(words)
        .focusable(true)
        .focus_ring(2., 2., forest())
        .gap(6.)
        .items_center()
        .on_press_tx(move |s: &mut AppState, tx| {
            s.dispatch(UiAction::RunCommand(format!("help:{page}")), tx)
        })
        .child(icon(Icon::Info, 13., forest()))
        .child(strong(words, 11.5, forest()))
}

/// The heading over a workspace.
pub(super) fn heading(state: &AppState) -> Heading {
    // A result's page is headed by what it is.
    let title = match state.shown_result() {
        Some(_) if state.ui.workspace == Workspace::Explore => "Result",
        _ => state.ui.workspace.title(),
    };
    Heading::new(title, "")
}
