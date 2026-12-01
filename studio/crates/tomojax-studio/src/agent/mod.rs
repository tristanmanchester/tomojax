//! Studio drivable by an agent. The running Studio, with a window or without one, serves MCP
//! on a local port: a tree of what is on screen (the accessibility tree a screen reader gets),
//! actions on a control by its key, waiting for text or a control, and a picture of the window.
//! Every request is answered on the UI thread, inside a frame, so an agent sees and acts on
//! exactly what a person would.
mod act;
mod compositor;
pub(crate) mod control;
pub(crate) mod host;
mod http;
mod items;
mod keys;
pub(crate) mod tree;

pub(crate) use compositor::AgentCompositor;
pub(crate) use http::{Access, Server};

use crate::AppState;
use rune::Runtime;
use serde_json::Value;
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// What an agent asks of the window.
#[derive(Debug)]
pub(crate) enum Call {
    /// The outline, of the whole window or of one control's part; words in full or shortened.
    Snapshot {
        under: Option<String>,
        full: bool,
    },
    /// The project's scans, results, recipes and runs, with their links.
    Items,
    /// Open a link at the view it names.
    Open(String),
    Act {
        key: Option<String>,
        act: Act,
    },
    Wait {
        text: Option<String>,
        key: Option<String>,
        gone: bool,
        timeout: Duration,
    },
    Picture,
}

#[derive(Debug, Clone)]
pub(crate) enum Act {
    Click,
    Focus,
    Expand,
    Collapse,
    Increment,
    Decrement,
    ScrollIntoView,
    /// Replace a field's whole value.
    SetValue(String),
    /// Type at the caret of the control with focus (after focusing `key`, if given).
    Type(String),
    /// A key or chord such as `enter`, `escape` or `mod+k` (⌘ on macOS, Ctrl elsewhere).
    Key(String),
}

/// A finished answer: text, or a PNG of the window.
pub(crate) enum Reply {
    Text(String),
    Png(Vec<u8>),
}

pub(crate) struct Request {
    pub call: Call,
    pub reply: mpsc::Sender<Result<Reply, String>>,
}

/// Work started in one frame and answered in a later one, once its effect is on screen.
enum Pending {
    /// Answer after this frame number, when the action has run.
    Ack {
        after: u64,
        reply: mpsc::Sender<Result<Reply, String>>,
    },
    /// Type once the focus has moved.
    Type {
        after: u64,
        text: String,
        reply: mpsc::Sender<Result<Reply, String>>,
    },
    Wait {
        text: Option<String>,
        key: Option<String>,
        gone: bool,
        deadline: Instant,
        reply: mpsc::Sender<Result<Reply, String>>,
    },
    /// A picture, taken once the window stops moving, as a person would look at it.
    Picture {
        asked: Instant,
        reply: mpsc::Sender<Result<Reply, String>>,
    },
}

/// The longest a picture waits for the window to stop moving.
const SETTLE: Duration = Duration::from_secs(2);

/// The UI thread's end: requests arrive here and are answered from the frame.
pub(crate) struct Bridge {
    requests: mpsc::Receiver<Request>,
    pending: Vec<Pending>,
    frame: u64,
}

impl Bridge {
    pub(crate) fn new(requests: mpsc::Receiver<Request>) -> Self {
        Self {
            requests,
            pending: Vec::new(),
            frame: 0,
        }
    }

    /// Whether something waits for a later frame.
    pub(crate) fn busy(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Answer what can be answered in this frame; a picture request is handed back for the
    /// caller, which owns the GPU frame, to draw.
    pub(crate) fn serve(&mut self, rt: &mut Runtime<AppState>) -> Vec<Answer> {
        self.frame += 1;
        let tree = Tree::default();
        let mut pictures = Vec::new();
        let moving = rt.elements().iter().any(|e| e.moving || e.revealing);
        for pending in std::mem::take(&mut self.pending) {
            if let Some(still) = self.settle(rt, &tree, moving, pending, &mut pictures) {
                self.pending.push(still);
            }
        }
        while let Ok(Request { call, reply }) = self.requests.try_recv() {
            self.start(rt, &tree, call, reply);
        }
        pictures
    }

    /// Finish earlier work whose frame has come; what must wait longer is returned.
    fn settle(
        &mut self,
        rt: &mut Runtime<AppState>,
        tree: &Tree,
        moving: bool,
        pending: Pending,
        pictures: &mut Vec<Answer>,
    ) -> Option<Pending> {
        let frame = self.frame;
        match pending {
            Pending::Picture { asked, reply } if !moving || asked.elapsed() >= SETTLE => {
                pictures.push(reply);
            }
            Pending::Ack { after, reply } if frame > after => {
                let _ = reply.send(Ok(Reply::Text("Done.".into())));
            }
            Pending::Type { after, text, reply } if frame > after => {
                rt.key(rune::KeyEvent {
                    key: rune::Key::Text(text),
                    mods: rune::Mods::default(),
                });
                return Some(Pending::Ack {
                    after: frame,
                    reply,
                });
            }
            Pending::Wait {
                text,
                key,
                gone,
                deadline,
                reply,
            } => {
                let root = tree.get_or_init(|| rt.accessibility_json());
                // With a key, the text is looked for in that control's part only.
                let scope = match key.as_deref() {
                    Some(k) => tree::find(root, k),
                    None => Some(root),
                };
                let present =
                    scope.is_some_and(|node| text.as_deref().is_none_or(|t| tree::shows(node, t)));
                if present != gone {
                    let _ = reply.send(Ok(Reply::Text(
                        if gone {
                            "It is gone."
                        } else {
                            "It is on screen."
                        }
                        .into(),
                    )));
                } else if Instant::now() >= deadline {
                    let what = match (&key, &text) {
                        (Some(k), Some(t)) => format!("{t}\" in \"{k}"),
                        _ => text.or(key).unwrap_or_default(),
                    };
                    let _ = reply.send(Err(format!(
                        "Timed out: \"{what}\" {} on screen.",
                        if gone { "is still" } else { "is not" }
                    )));
                } else {
                    return Some(Pending::Wait {
                        text,
                        key,
                        gone,
                        deadline,
                        reply,
                    });
                }
            }
            other => return Some(other),
        }
        None
    }

    /// Begin a new request: answer it now, or keep it for a later frame.
    fn start(&mut self, rt: &mut Runtime<AppState>, tree: &Tree, call: Call, reply: Answer) {
        let after = self.frame;
        let later = match call {
            Call::Snapshot { under, full } => {
                let root = tree.get_or_init(|| rt.accessibility_json());
                let part = match under.as_deref() {
                    Some(key) => {
                        tree::find(root, key).ok_or(format!("No control \"{key}\" is on screen."))
                    }
                    None => Ok(root),
                };
                let _ = reply.send(part.map(|node| Reply::Text(tree::outline(node, full))));
                return;
            }
            Call::Items => {
                let _ = reply.send(Ok(Reply::Text(items::items(&rt.state))));
                return;
            }
            Call::Open(link) => match rt.state.open_link(&link) {
                Ok(said) => {
                    rt.invalidate();
                    let _ = reply.send(Ok(Reply::Text(said)));
                    return;
                }
                Err(error) => {
                    let _ = reply.send(Err(error));
                    return;
                }
            },
            Call::Picture => Pending::Picture {
                asked: Instant::now(),
                reply,
            },
            Call::Wait {
                text,
                key,
                gone,
                timeout,
            } => Pending::Wait {
                text,
                key,
                gone,
                deadline: Instant::now() + timeout,
                reply,
            },
            Call::Act { key, act } => match act::run(rt, key.as_deref(), act) {
                Ok(act::Then::Ack) => Pending::Ack { after, reply },
                Ok(act::Then::Type(text)) => Pending::Type { after, text, reply },
                Err(error) => {
                    let _ = reply.send(Err(error));
                    return;
                }
            },
        };
        self.pending.push(later);
    }
}

type Answer = mpsc::Sender<Result<Reply, String>>;
type Tree = std::cell::OnceCell<Value>;

/// Parse a tool call's arguments into a call.
pub(crate) fn call(tool: &str, args: &Value) -> Result<Call, String> {
    let text = |name: &str| args[name].as_str().map(str::to_owned);
    let key = text("key");
    Ok(match tool {
        "studio_snapshot" => Call::Snapshot {
            under: text("under"),
            full: args["full"].as_bool().unwrap_or(false),
        },
        "studio_items" => Call::Items,
        "studio_open" => Call::Open(text("link").ok_or("Give the link to open.")?),
        "studio_picture" => Call::Picture,
        "studio_wait" => {
            let (text, key) = (text("text"), key);
            if text.is_none() && key.is_none() {
                return Err("Give the text or the control key to wait for.".into());
            }
            Call::Wait {
                text,
                key,
                gone: args["gone"].as_bool().unwrap_or(false),
                timeout: Duration::from_secs_f64(
                    args["timeout_s"].as_f64().unwrap_or(30.).clamp(0., 3600.),
                ),
            }
        }
        "studio_act" => {
            let action = args["action"].as_str().ok_or("Say which action.")?;
            let value = || text("text").ok_or(format!("The {action} action needs text."));
            let act = match action {
                "click" => Act::Click,
                "focus" => Act::Focus,
                "expand" => Act::Expand,
                "collapse" => Act::Collapse,
                "increment" => Act::Increment,
                "decrement" => Act::Decrement,
                "scroll_into_view" => Act::ScrollIntoView,
                "set_value" => Act::SetValue(value()?),
                "type" => Act::Type(value()?),
                "key" => Act::Key(value()?),
                other => return Err(format!("There is no action \"{other}\".")),
            };
            Call::Act { key, act }
        }
        other => return Err(format!("There is no tool \"{other}\".")),
    })
}
