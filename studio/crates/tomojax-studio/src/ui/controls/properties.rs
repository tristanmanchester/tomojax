//! Sections and the label-and-value rows inside them.
use super::*;

/// A titled group of the inspector.
pub fn section(title: &str, body: El) -> El {
    col()
        .w_full()
        .gap(13.)
        .pt(3.)
        .child(strong(title, 13., ink()))
        .child(body)
}

/// A label and a value read as data, such as a count or a length, in the data face.
pub fn property(title: &str, value: impl Into<String>) -> El {
    let value = value.into();
    property_row(title, number(value.clone(), 11., ink()).truncate(), value)
}

/// A label and a value said in words, such as "Not recorded in the file", in the text face.
pub fn property_words(title: &str, value: impl Into<String>) -> El {
    let value = value.into();
    property_row(title, label(value.clone(), 11.5, ink()).truncate(), value)
}

fn property_row(title: &str, shown: El, value: String) -> El {
    row()
        .w_full()
        .gap(10.)
        .justify_between()
        .items_center()
        .child(label(title, 11., muted()))
        .child(shown.min_w(0.).shrink().help(value))
}

/// A file's path on one line: the start gives way so the file's name stays in view, and the
/// whole path shows on hover. A path broken over lines breaks at its hyphens, mid-name.
pub fn property_path(title: &str, path: impl Into<String>) -> El {
    let path = path.into();
    property_row(
        title,
        number(path.clone(), 11., ink())
            .selectable(true)
            .truncate_head(),
        path,
    )
}

/// A property whose value is worth reading whole, such as a list of requested resources:
/// the value wraps under itself instead of being cut off.
pub fn property_wrap(title: &str, value: impl Into<String>) -> El {
    row()
        .w_full()
        .gap(10.)
        .items_start()
        .child(label(title, 11., muted()))
        .child(
            // Long values without spaces break anywhere rather than run off the edge.
            number(value, 11., ink())
                .selectable(true)
                .wrap_anywhere()
                .grow(1.)
                .min_w(0.),
        )
}
