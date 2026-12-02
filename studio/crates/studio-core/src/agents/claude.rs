//! Claude Code driven over its JSON lines (`claude -p --input-format stream-json`), the
//! protocol its Agent SDK speaks, with no tools but Studio's and none of the person's
//! settings, hooks or other servers.
use std::process::Command;

use serde_json::{Value, json};

use super::panel::{Client, Event, Launch, Lines, SERVER, WAIT, content, private_file, uuid};

pub(super) fn start(launch: &Launch) -> Result<Box<dyn Client>, String> {
    let config = launch.scratch.join("claude-mcp.json");
    private_file(
        &config,
        &json!({"mcpServers": {SERVER: {
            "type": "http",
            "url": launch.url,
            "headers": {"Authorization": format!("Bearer {}", launch.token)},
            // An action waits while the person decides on it.
            "timeout": WAIT.as_millis() as u64,
        }}})
        .to_string(),
    )?;
    let mut command = Command::new(&launch.program);
    command
        .current_dir(&launch.cwd)
        .env("PATH", &launch.path)
        .args(["-p", "--input-format", "stream-json", "--output-format"])
        .args([
            "stream-json",
            "--verbose",
            "--strict-mcp-config",
            "--mcp-config",
        ])
        .arg(&config)
        .args(["--tools", "", "--setting-sources", ""])
        .args(["--allowedTools", &format!("mcp__{SERVER}")])
        .args(["--permission-prompt-tool", "stdio"])
        .args(["--append-system-prompt", &launch.instructions]);
    let session = match &launch.resume {
        Some(id) => {
            command.args(["--resume", id]);
            None
        }
        None => {
            let id = uuid();
            command.args(["--session-id", &id]);
            Some(id)
        }
    };
    let lines = Lines::spawn(command, launch.wake.clone())?;
    lines.write(
        &json!({"type": "control_request", "request_id": "studio-init",
        "request": {"subtype": "initialize"}}),
    )?;
    let mut pending = vec![];
    if let Some(id) = session {
        pending.push(Event::Session(id));
    }
    Ok(Box::new(Claude {
        lines,
        pending,
        requests: 0,
        spent: 0.,
    }))
}

struct Claude {
    lines: Lines,
    pending: Vec<Event>,
    requests: u64,
    /// What this run of the program has cost so far: Claude reports a running total.
    spent: f64,
}

impl Client for Claude {
    fn send(&mut self, text: &str) -> Result<(), String> {
        self.lines.write(&json!({"type": "user", "session_id": "",
            "message": {"role": "user", "content": text}, "parent_tool_use_id": null}))
    }

    fn interrupt(&mut self) -> Result<(), String> {
        self.requests += 1;
        self.lines.write(&json!({"type": "control_request",
            "request_id": format!("studio-stop-{}", self.requests),
            "request": {"subtype": "interrupt"}}))
    }

    fn events(&mut self) -> Vec<Event> {
        let mut events = std::mem::take(&mut self.pending);
        while let Ok(line) = self.lines.incoming.try_recv() {
            match line {
                Ok(message) => self.read(&message, &mut events),
                Err(error) => events.push(Event::Failed(error)),
            }
        }
        events
    }
}

impl Claude {
    fn read(&mut self, message: &Value, events: &mut Vec<Event>) {
        match message["type"].as_str() {
            Some("system") if message["subtype"] == "init" => {
                if let Some(id) = message["session_id"].as_str() {
                    events.push(Event::Session(id.to_owned()));
                }
            }
            Some("assistant") => {
                let mut text = vec![];
                for block in blocks(message) {
                    match block["type"].as_str() {
                        Some("text") => {
                            text.push(block["text"].as_str().unwrap_or_default().to_owned());
                        }
                        Some("tool_use") => {
                            if !text.is_empty() {
                                events.push(Event::Message(text.join("\n\n")));
                                text.clear();
                            }
                            events.push(Event::ToolCall {
                                id: block["id"].as_str().unwrap_or_default().to_owned(),
                                name: tool_name(block["name"].as_str().unwrap_or_default()),
                                input: block["input"].clone(),
                            });
                        }
                        _ => {}
                    }
                }
                let text = text.join("\n\n");
                if !text.trim().is_empty() {
                    events.push(Event::Message(text));
                }
            }
            Some("user") => {
                for block in blocks(message) {
                    if block["type"] == "tool_result" {
                        let (text, images) = content(&block["content"]);
                        events.push(Event::ToolResult {
                            id: block["tool_use_id"].as_str().unwrap_or_default().to_owned(),
                            text,
                            images,
                            error: block["is_error"] == true,
                        });
                    }
                }
            }
            Some("result") => events.push(Event::TurnEnd {
                cost_usd: message["total_cost_usd"].as_f64().map(|total| {
                    let turn = (total - self.spent).max(0.);
                    self.spent = total;
                    turn
                }),
                tokens: None,
                error: (message["is_error"] == true).then(|| {
                    message["result"]
                        .as_str()
                        .unwrap_or("The turn ended with an error.")
                        .to_owned()
                }),
            }),
            Some("control_request") => self.permission(message, events),
            _ => {}
        }
    }

    /// Studio's tools run; anything else the program asks to use is refused.
    fn permission(&mut self, message: &Value, events: &mut Vec<Event>) {
        let request = &message["request"];
        if request["subtype"] != "can_use_tool" {
            return;
        }
        let tool = request["tool_name"].as_str().unwrap_or_default();
        let ours = tool.starts_with(&format!("mcp__{SERVER}__"));
        let response = if ours {
            json!({"behavior": "allow", "updatedInput": request["input"]})
        } else {
            events.push(Event::Refused(tool.to_owned()));
            json!({"behavior": "deny", "message": "Only Studio's tools are available here."})
        };
        let answer = json!({"type": "control_response", "response": {"subtype": "success",
            "request_id": message["request_id"], "response": response}});
        if let Err(error) = self.lines.write(&answer) {
            events.push(Event::Failed(error));
        }
    }
}

fn blocks(message: &Value) -> Vec<Value> {
    match &message["message"]["content"] {
        Value::Array(list) => list.clone(),
        Value::String(text) => vec![json!({"type": "text", "text": text})],
        _ => vec![],
    }
}

/// A Studio tool's own name, without Claude's `mcp__<server>__` prefix.
fn tool_name(name: &str) -> String {
    name.strip_prefix(&format!("mcp__{SERVER}__"))
        .unwrap_or(name)
        .to_owned()
}
