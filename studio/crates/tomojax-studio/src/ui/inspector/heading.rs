//! The inspector's frame: a heading that says what the panel sets, a sentence on what it does
//! and where to read more, then scrolling settings over a footer that stays in place.
use super::*;
use studio_core::recipe::Step;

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

/// The heading over a recipe step, the volume check, or a workspace.
pub(super) fn heading(state: &AppState) -> Heading {
    let checking =
        super::super::viewer::shows_volume(state) && state.ui.volume_mode == VolumeMode::Check;
    match state.current_step() {
        Some(Step::Load) => {
            let missing = state
                .recipe_scan()
                .is_some_and(|scan| state.geometry_missing(scan).is_some());
            Heading::new(
                "Load",
                if missing {
                    "TomoJAX read the frames from the file, but the geometry needs a value \
                     the file doesn't record. Everything else came from the file."
                } else {
                    "TomoJAX read the frames and geometry from the file. Check them before \
                     correcting."
                },
            )
            .help("How loading works", "beamline-exports")
        }
        Some(Step::Correct) => Heading::new(
            "Correct",
            "Turns detector counts into line integrals. The steps run top to bottom; drag the \
             line on the image to compare before and after.",
        )
        .help("How corrections work", "corrections"),
        Some(Step::Align) => Heading::new(
            "Align",
            "Finds where the rotation axis is and how the sample moved during the scan. Start \
             with the centre; if slices still look doubled or smeared, add drift.",
        )
        .help("How alignment works", "align-a-scan"),
        Some(Step::Reconstruct) => Heading::new(
            "Reconstruct",
            "Turns the corrected, aligned projections into a volume.",
        )
        .help("How reconstruction works", "quickstart"),
        Some(Step::Export) => Heading::new(
            "Export",
            "Writes the volume to a file other programs can open.",
        )
        .help("How exporting works", "export"),
        None if checking => Heading::new(
            "Check against data",
            "Projects the volume back onto the detector and compares it with what was \
             measured. Where they disagree points to a problem in the data, the alignment or \
             the method.",
        )
        .help("How this check works", "held-out-evaluation"),
        None => Heading::new(state.ui.workspace.title(), ""),
    }
}
