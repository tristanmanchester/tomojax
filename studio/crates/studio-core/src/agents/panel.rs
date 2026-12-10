//! A conversation with the person's own Claude Code or Codex, inside Studio: one interface
//! over both, and the record a project keeps of it. Studio starts the installed program on
//! the person's own sign-in, gives it only Studio's window tools, and holds no login.
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex, mpsc};

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::Agent;

/// What a conversation reports, in the order it happens.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// The program's own id for the conversation, to resume it later.
    Session(String),
    /// A whole message from the agent.
    Message(String),
    /// The agent called a tool.
    ToolCall {
        id: String,
        name: String,
        input: Value,
    },
    /// A tool answered: its words and any pictures (PNG or JPEG bytes).
    ToolResult {
        id: String,
        text: String,
        images: Vec<Vec<u8>>,
        error: bool,
    },
    /// The agent wanted something outside Studio's tools, which was refused.
    Refused(String),
    /// The turn ended: what this turn cost or used, when the program says.
    TurnEnd {
        cost_usd: Option<f64>,
        tokens: Option<u64>,
        error: Option<String>,
    },
    /// The program stopped or broke the protocol.
    Failed(String),
}

/// A running conversation.
pub trait Client: Send {
    /// Send a message from the person; the reply arrives as events.
    fn send(&mut self, text: &str) -> Result<(), String>;
    /// Stop the turn in progress.
    fn interrupt(&mut self) -> Result<(), String>;
    /// Events since the last call, without waiting.
    fn events(&mut self) -> Vec<Event>;
}

/// What a conversation starts with.
pub struct Launch {
    /// The installed program: `claude` or `codex`.
    pub program: PathBuf,
    /// Where it runs: the project's folder.
    pub cwd: PathBuf,
    /// Studio's instructions, added to the program's own.
    pub instructions: String,
    /// Studio's window server and the token issued for this conversation.
    pub url: String,
    pub token: String,
    /// The program's id of the conversation to continue, if any.
    pub resume: Option<String>,
    /// A private folder for files the program reads at start.
    pub scratch: PathBuf,
    /// The PATH the program runs with: the person's login shell's.
    pub path: String,
    /// Called whenever the program says something, so the window takes it in.
    pub wake: Wake,
}

/// Wakes the window.
pub type Wake = Arc<dyn Fn() + Send + Sync>;

/// The longest a tool call waits for the person to approve it.
pub const WAIT: std::time::Duration = std::time::Duration::from_secs(3600);

/// The name Studio's tools have in the agent: `tomojax-studio`.
pub const SERVER: &str = "tomojax-studio";

/// Start a conversation with `agent`.
pub fn start(agent: Agent, launch: &Launch) -> Result<Box<dyn Client>, String> {
    match agent {
        Agent::Claude => super::claude::start(launch),
        Agent::Codex => super::codex::start(launch),
    }
}

/// A child program speaking JSON lines: what it says arrives on a channel; what Studio
/// says is written whole, one line at a time.
pub(super) struct Lines {
    child: Child,
    stdin: Arc<Mutex<ChildStdin>>,
    pub(super) incoming: mpsc::Receiver<Result<Value, String>>,
}

impl Lines {
    pub(super) fn spawn(mut command: Command, wake: Wake) -> Result<Self, String> {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Could not start the agent: {e}"))?;
        let stdin = child.stdin.take().ok_or("The agent has no input")?;
        let stdout = child.stdout.take().ok_or("The agent has no output")?;
        let (send, incoming) = mpsc::channel();
        std::thread::Builder::new()
            .name("agent-reader".into())
            .spawn(move || {
                for line in BufReader::new(stdout).lines() {
                    let Ok(line) = line else { break };
                    if line.trim().is_empty() {
                        continue;
                    }
                    let parsed = serde_json::from_str(&line)
                        .map_err(|e| format!("The agent said something Studio cannot read: {e}"));
                    if send.send(parsed).is_err() {
                        return;
                    }
                    wake();
                }
                let _ = send.send(Err("The agent stopped.".into()));
                wake();
            })
            .map_err(|e| e.to_string())?;
        Ok(Self {
            child,
            stdin: Arc::new(Mutex::new(stdin)),
            incoming,
        })
    }

    pub(super) fn write(&self, value: &Value) -> Result<(), String> {
        let mut stdin = self
            .stdin
            .lock()
            .map_err(|_| "The agent's input is broken")?;
        writeln!(stdin, "{value}")
            .and_then(|()| stdin.flush())
            .map_err(|e| format!("The agent stopped listening: {e}"))
    }
}

impl Drop for Lines {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A file only this account can read, for the token in the agent's server settings.
pub(super) fn private_file(path: &Path, text: &str) -> Result<(), String> {
    use std::os::unix::fs::OpenOptionsExt;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)
        .map_err(|e| e.to_string())?;
    file.write_all(text.as_bytes()).map_err(|e| e.to_string())
}

/// A tool's answer as MCP content: its text joined, and its pictures decoded.
pub(super) fn content(items: &Value) -> (String, Vec<Vec<u8>>) {
    let mut text = vec![];
    let mut images = vec![];
    if let Some(text) = items.as_str() {
        return (text.to_owned(), images);
    }
    for item in items.as_array().into_iter().flatten() {
        match item["type"].as_str() {
            Some("text") => text.push(item["text"].as_str().unwrap_or_default().to_owned()),
            Some("image") => {
                // MCP puts the data on the item; Claude's tool results nest it in `source`.
                let data = item["data"].as_str().or(item["source"]["data"].as_str());
                if let Some(bytes) =
                    data.and_then(|d| base64::engine::general_purpose::STANDARD.decode(d).ok())
                {
                    images.push(bytes);
                }
            }
            _ => {}
        }
    }
    (text.join("\n"), images)
}

/// One entry of a conversation as the panel shows it and the project keeps it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Item {
    /// The person's message.
    Person { text: String },
    /// The agent's message.
    Agent { text: String },
    /// A tool call, and once it answers, its words and the files of its pictures.
    Tool {
        id: String,
        name: String,
        input: Value,
        status: ToolStatus,
        #[serde(default)]
        result: String,
        #[serde(default)]
        images: Vec<String>,
    },
    /// Something Studio says: a stop, a refusal, a failure, what a turn cost.
    Note { text: String },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolStatus {
    Running,
    Done,
    Failed,
    Declined,
}

/// A project's conversation: which agent, its id there, and what was said.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Conversation {
    pub agent: Option<String>,
    pub session: Option<String>,
    #[serde(default)]
    pub items: Vec<Item>,
    /// Dollars the conversation has cost, as Claude reports it.
    #[serde(default)]
    pub cost_usd: f64,
    /// Tokens the conversation has used, as Codex reports them.
    #[serde(default)]
    pub tokens: u64,
}

impl Conversation {
    /// The conversation kept in `dir`, or a new one. A file Studio can't read is moved
    /// aside, kept for the person, and the new conversation opens with a note saying where.
    /// When even that fails, the error says so; the file stays as it is, because a folder
    /// Studio can't move a file in is one it can't save into either.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let path = dir.join(FILE);
        let cause = match std::fs::read(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => e.to_string(),
            Ok(bytes) => match serde_json::from_slice::<Self>(&bytes) {
                Ok(mut conversation) => {
                    conversation.finish_pending_tools();
                    return Ok(conversation);
                }
                Err(e) => e.to_string(),
            },
        };
        let aside = (1..)
            .map(|n| match n {
                1 => dir.join("conversation.unreadable.json"),
                n => dir.join(format!("conversation.unreadable-{n}.json")),
            })
            .find(|p| !p.exists())
            .unwrap_or_default();
        std::fs::rename(&path, &aside).map_err(|e| {
            format!(
                "Studio couldn't read the earlier agent conversation ({cause}) or move it \
                 aside ({e}), so it keeps no new one. Check {} and its folder, then reopen \
                 the project.",
                path.display()
            )
        })?;
        Ok(Self {
            items: vec![Item::Note {
                text: format!(
                    "Studio couldn't read the earlier conversation ({cause}), so this one \
                     starts afresh. The earlier one is kept in {}.",
                    aside.display()
                ),
            }],
            ..Self::default()
        })
    }

    /// Keep it in `dir`, whole: written aside, then moved into place.
    pub fn save(&self, dir: &Path) -> Result<(), String> {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let bytes = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
        crate::write_atomically(&dir.join(FILE), &bytes).map_err(|e| e.to_string())
    }

    fn finish_pending_tools(&mut self) {
        for item in &mut self.items {
            if let Item::Tool {
                status: status @ ToolStatus::Running,
                ..
            } = item
            {
                *status = ToolStatus::Failed;
            }
        }
    }

    /// Take in an event: a new entry, or a tool row brought up to date. Pictures are
    /// written beside the conversation and referenced by its tool row.
    pub fn take(&mut self, event: Event, dir: &Path) {
        match event {
            Event::Session(id) => self.session = Some(id),
            Event::Message(text) => self.items.push(Item::Agent { text }),
            Event::ToolCall { id, name, input } => self.items.push(Item::Tool {
                id,
                name,
                input,
                status: ToolStatus::Running,
                result: String::new(),
                images: vec![],
            }),
            Event::ToolResult {
                id,
                text,
                images: pictures,
                error,
            } => {
                let declined = text.contains(DECLINED);
                if let Some(Item::Tool {
                    status,
                    result,
                    images,
                    ..
                }) = self
                    .items
                    .iter_mut()
                    .rev()
                    .find(|i| matches!(i, Item::Tool { id: t, .. } if *t == id))
                {
                    *status = match (error, declined) {
                        (_, true) => ToolStatus::Declined,
                        (true, false) => ToolStatus::Failed,
                        (false, false) => ToolStatus::Done,
                    };
                    *result = text;
                    images.clear();
                    let folder = dir.join("pictures");
                    for bytes in pictures {
                        let name = format!("{}.png", uuid());
                        if let Err(error) = std::fs::create_dir_all(&folder)
                            .and_then(|()| crate::write_atomically(&folder.join(&name), &bytes))
                        {
                            self.items.push(Item::Note {
                                text: format!("Studio could not save the tool's picture: {error}"),
                            });
                            break;
                        }
                        images.push(name);
                    }
                }
            }
            Event::Refused(what) => self.items.push(Item::Note {
                text: format!("Refused: {what}. The agent works only through Studio's tools."),
            }),
            Event::TurnEnd {
                cost_usd,
                tokens,
                error,
            } => {
                self.cost_usd += cost_usd.unwrap_or(0.);
                self.tokens += tokens.unwrap_or(0);
                self.finish_pending_tools();
                if let Some(error) = error {
                    self.items.push(Item::Note { text: error });
                }
            }
            Event::Failed(error) => {
                self.finish_pending_tools();
                self.items.push(Item::Note { text: error });
            }
        }
    }
}

/// What Studio's window server answers when the person declines an action.
pub const DECLINED: &str = "The person declined this action.";

const FILE: &str = "conversation.json";

/// A random version 4 UUID, for a conversation id Studio chooses.
pub(super) fn uuid() -> String {
    let n: u128 = rand::random();
    let n = (n & !(0xf << 76) | (0x4 << 76)) & !(0x3 << 62) | (0x2 << 62);
    let hex = format!("{n:032x}");
    format!(
        "{}-{}-{}-{}-{}",
        &hex[..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..]
    )
}
