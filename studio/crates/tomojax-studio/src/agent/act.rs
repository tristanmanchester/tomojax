//! An action on a control by its key, through the accessibility actions a screen reader uses.
use super::{Act, keys};
use crate::AppState;
use rune::{Runtime, accesskit::Action, accesskit::ActionData};

/// What follows an action that has been handed to the window.
pub(super) enum Then {
    /// Answer once the next frame has run it.
    Ack,
    /// Type this once the focus has moved.
    Type(String),
}

pub(super) fn run(rt: &mut Runtime<AppState>, key: Option<&str>, act: Act) -> Result<Then, String> {
    let (action, data, verb) = match act {
        Act::Key(chord) => {
            rt.key(keys::parse(&chord)?);
            return Ok(Then::Ack);
        }
        Act::Type(text) => {
            if let Some(key) = key
                && !rt.accessibility_action(key, Action::Focus, None)
            {
                return Err(missing(key, "take the focus"));
            }
            return Ok(Then::Type(text));
        }
        Act::Click => {
            // A person's click takes the focus, without a ring. Left where it was, focus in a
            // field the click removes falls to the nearest control and rings it.
            if let Some(key) = key {
                let key = key.to_owned();
                rt.update(move |_, tx| tx.focus(key, false));
            }
            (Action::Click, None, "click")
        }
        Act::Focus => (Action::Focus, None, "take the focus"),
        Act::Expand => (Action::Expand, None, "expand"),
        Act::Collapse => (Action::Collapse, None, "collapse"),
        Act::Increment => (Action::Increment, None, "increase"),
        Act::Decrement => (Action::Decrement, None, "decrease"),
        Act::ScrollIntoView => (Action::ScrollIntoView, None, "scroll into view"),
        Act::SetValue(value) => (
            Action::SetValue,
            Some(ActionData::Value(value.into())),
            "take a value",
        ),
    };
    let key = key.ok_or("Name the control's key, as the snapshot shows it in brackets.")?;
    if rt.accessibility_action(key, action, data) {
        Ok(Then::Ack)
    } else {
        Err(missing(key, verb))
    }
}

fn missing(key: &str, verb: &str) -> String {
    format!(
        "Nothing on screen with the key \"{key}\" can {verb}. Take a snapshot to see the controls and their keys."
    )
}
