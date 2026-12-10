//! Codex driven over `codex app-server`, its documented JSON-RPC on stdio. The thread runs
//! in a read-only sandbox, Studio's window server is added for it alone, and every command
//! or file change Codex asks to make is declined, so it works only through Studio's tools.
use std::collections::HashMap;
use std::process::Command;

use serde_json::{Value, json};

use super::panel::{Client, Event, Launch, Lines, SERVER, WAIT, content};

/// What a request Studio sent was for, to read its answer.
enum Asked {
    Initialize,
    Thread,
    Turn,
    Other,
}

pub(super) fn start(launch: &Launch) -> Result<Box<dyn Client>, String> {
    let mut command = Command::new(&launch.program);
    command
        .current_dir(&launch.cwd)
        .env("PATH", &launch.path)
        .arg("app-server");
    let mut codex = Codex {
        lines: Lines::spawn(command, launch.wake.clone())?,
        next: 0,
        asked: HashMap::new(),
        thread: None,
        turn: Turn::Idle,
        waiting: vec![],
        pending: vec![],
        tokens: None,
        total: None,
        start: thread_params(launch),
        resume: launch.resume.clone(),
    };
    codex.request(
        "initialize",
        json!({"clientInfo": {"name": "tomojax_studio", "title": "TomoJAX Studio",
            "version": env!("CARGO_PKG_VERSION")}}),
        Asked::Initialize,
    )?;
    Ok(Box::new(codex))
}

/// The thread's settings: Studio's instructions, its window server with this
/// conversation's token, and a sandbox that cannot write.
fn thread_params(launch: &Launch) -> Value {
    json!({
        "cwd": launch.cwd,
        "developerInstructions": launch.instructions,
        "sandbox": "read-only",
        "approvalPolicy": "on-request",
        "config": {
            format!("mcp_servers.{SERVER}"): {
                "url": launch.url,
                "http_headers": {"Authorization": format!("Bearer {}", launch.token)},
            },
            format!("mcp_servers.{SERVER}.default_tools_approval_mode"): "approve",
            // An action waits while the person decides on it.
            format!("mcp_servers.{SERVER}.tool_timeout_sec"): WAIT.as_secs(),
            "features.shell_tool": false,
        },
    })
}

enum Turn {
    Idle,
    Starting { request: u64, stop_requested: bool },
    Running(String),
    Stopping,
}

struct Codex {
    lines: Lines,
    next: u64,
    asked: HashMap<u64, Asked>,
    thread: Option<String>,
    turn: Turn,
    /// Messages sent before the thread was ready.
    waiting: Vec<String>,
    /// Events Studio itself has to report, such as a stop before the turn began.
    pending: Vec<Event>,
    /// Tokens the turn so far has used.
    tokens: Option<u64>,
    /// The thread's running total when Codex last reported it.
    total: Option<u64>,
    start: Value,
    resume: Option<String>,
}

impl Client for Codex {
    fn send(&mut self, text: &str) -> Result<(), String> {
        match self.thread.clone() {
            Some(thread) => {
                self.request(
                    "turn/start",
                    json!({"threadId": thread, "input": [{"type": "text", "text": text}]}),
                    Asked::Turn,
                )?;
                self.turn = Turn::Starting {
                    request: self.next,
                    stop_requested: false,
                };
                Ok(())
            }
            None => {
                self.waiting.push(text.to_owned());
                Ok(())
            }
        }
    }

    fn interrupt(&mut self) -> Result<(), String> {
        match &mut self.turn {
            Turn::Starting { stop_requested, .. } => {
                *stop_requested = true;
                Ok(())
            }
            Turn::Running(id) => {
                let params = json!({"threadId": self.thread, "turnId": id});
                self.request("turn/interrupt", params, Asked::Other)?;
                self.turn = Turn::Stopping;
                Ok(())
            }
            Turn::Stopping => Ok(()),
            Turn::Idle => {
                self.waiting.clear();
                self.pending.push(Event::TurnEnd {
                    cost_usd: None,
                    tokens: None,
                    error: Some("Stopped.".into()),
                });
                Ok(())
            }
        }
    }

    fn events(&mut self) -> Vec<Event> {
        let mut events = std::mem::take(&mut self.pending);
        while let Ok(line) = self.lines.incoming.try_recv() {
            let result = match line {
                Ok(message) => self.read(&message, &mut events),
                Err(error) => Err(error),
            };
            if let Err(error) = result {
                events.push(Event::Failed(error));
            }
        }
        events
    }
}

impl Codex {
    fn request(&mut self, method: &str, params: Value, asked: Asked) -> Result<(), String> {
        self.next += 1;
        self.asked.insert(self.next, asked);
        self.lines
            .write(&json!({"id": self.next, "method": method, "params": params}))
    }

    fn read(&mut self, message: &Value, events: &mut Vec<Event>) -> Result<(), String> {
        let method = message["method"].as_str();
        match (message.get("id").and_then(Value::as_u64), method) {
            // An answer to one of Studio's requests.
            (Some(id), None) => self.answered(id, message, events),
            // A request from Codex: only Studio's tools are allowed.
            (_, Some(method)) if message.get("id").is_some() => {
                self.refuse(method, message, events)
            }
            (None, Some(method)) => self.notified(method, &message["params"], events),
            _ => Ok(()),
        }
    }

    fn answered(
        &mut self,
        id: u64,
        message: &Value,
        events: &mut Vec<Event>,
    ) -> Result<(), String> {
        if let Some(error) = message.get("error") {
            let text = error["message"]
                .as_str()
                .unwrap_or("Codex refused a request");
            return Err(format!("Codex: {text}"));
        }
        let result = &message["result"];
        match self.asked.remove(&id) {
            Some(Asked::Initialize) => {
                self.lines.write(&json!({"method": "initialized"}))?;
                let mut params = self.start.clone();
                match self.resume.clone() {
                    Some(thread) => {
                        params["threadId"] = json!(thread);
                        self.request("thread/resume", params, Asked::Thread)
                    }
                    None => self.request("thread/start", params, Asked::Thread),
                }
            }
            Some(Asked::Thread) => {
                let thread = result["thread"]["id"]
                    .as_str()
                    .ok_or("Codex started no thread")?
                    .to_owned();
                events.push(Event::Session(thread.clone()));
                self.thread = Some(thread);
                for text in std::mem::take(&mut self.waiting) {
                    self.send(&text)?;
                }
                Ok(())
            }
            Some(Asked::Turn) => {
                if matches!(self.turn, Turn::Starting {request, ..} if request == id) {
                    self.turn_started(&result["turn"])?;
                }
                Ok(())
            }
            Some(Asked::Other) | None => Ok(()),
        }
    }

    /// Decline whatever Codex asks to do outside Studio's tools, and say so.
    fn refuse(
        &mut self,
        method: &str,
        message: &Value,
        events: &mut Vec<Event>,
    ) -> Result<(), String> {
        let params = &message["params"];
        let (what, answer) = match method {
            "item/commandExecution/requestApproval" => (
                format!(
                    "running `{}`",
                    params["command"].as_str().unwrap_or("a command")
                ),
                json!({"decision": "decline"}),
            ),
            "item/fileChange/requestApproval" => {
                ("changing files".to_owned(), json!({"decision": "decline"}))
            }
            "mcpServer/elicitation/request" if params["serverName"] == SERVER => {
                // Studio's window server asks the person itself, in the panel.
                return self.lines.write(
                    &json!({"id": message["id"], "result": {"action": "accept", "content": null}}),
                );
            }
            "mcpServer/elicitation/request" => (
                format!(
                    "using {}",
                    params["serverName"].as_str().unwrap_or("another server")
                ),
                json!({"action": "decline", "content": null}),
            ),
            "item/tool/requestUserInput" => (
                "asking a question in a form".to_owned(),
                json!({"answers": {}}),
            ),
            other => (other.to_owned(), json!({"decision": "decline"})),
        };
        events.push(Event::Refused(what));
        self.lines
            .write(&json!({"id": message["id"], "result": answer}))
    }

    fn turn_started(&mut self, turn: &Value) -> Result<(), String> {
        if let Turn::Starting { stop_requested, .. } = self.turn {
            let id = turn["id"].as_str().ok_or("Codex started no turn")?;
            self.turn = Turn::Running(id.to_owned());
            if stop_requested {
                self.interrupt()?;
            }
        }
        Ok(())
    }

    fn notified(
        &mut self,
        method: &str,
        params: &Value,
        events: &mut Vec<Event>,
    ) -> Result<(), String> {
        let item = &params["item"];
        match (method, item["type"].as_str()) {
            ("turn/started", _) => {
                self.turn_started(&params["turn"])?;
                self.tokens = None;
            }
            ("item/started", Some("mcpToolCall")) => events.push(Event::ToolCall {
                id: item["id"].as_str().unwrap_or_default().to_owned(),
                name: item["tool"].as_str().unwrap_or_default().to_owned(),
                input: item["arguments"].clone(),
            }),
            ("item/completed", Some("mcpToolCall")) => {
                let failed = item["status"] == "failed" || !item["error"].is_null();
                let (text, images) = if failed && item["result"].is_null() {
                    (
                        item["error"]["message"]
                            .as_str()
                            .unwrap_or("The tool failed")
                            .to_owned(),
                        vec![],
                    )
                } else {
                    content(&item["result"]["content"])
                };
                events.push(Event::ToolResult {
                    id: item["id"].as_str().unwrap_or_default().to_owned(),
                    text,
                    images,
                    error: failed,
                });
            }
            ("item/completed", Some("agentMessage")) => {
                let text = item["text"].as_str().unwrap_or_default();
                if !text.trim().is_empty() {
                    events.push(Event::Message(text.to_owned()));
                }
            }
            // Codex reports the thread's running total and its last request; the turn's
            // share is what the total grew by, or the first request this run saw.
            ("thread/tokenUsage/updated", _) => {
                let usage = &params["tokenUsage"];
                let total = usage["total"]["totalTokens"].as_u64();
                let grew = match (self.total, total) {
                    (Some(before), Some(now)) => now.saturating_sub(before),
                    _ => usage["last"]["totalTokens"].as_u64().unwrap_or(0),
                };
                self.total = total.or(self.total);
                self.tokens = Some(self.tokens.unwrap_or(0) + grew);
            }
            ("turn/completed", _) => {
                let turn = &params["turn"];
                self.turn = Turn::Idle;
                events.push(Event::TurnEnd {
                    cost_usd: None,
                    tokens: self.tokens.take(),
                    error: turn["error"]["message"].as_str().map(str::to_owned),
                });
            }
            _ => {}
        }
        Ok(())
    }
}
