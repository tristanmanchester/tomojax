//! MCP over HTTP on 127.0.0.1, one JSON reply per request (the Streamable HTTP transport
//! without a server stream). Each agent session gets its own bearer token; the token for a
//! person's own scripts is in a file only their account can read. An agent in Studio's own
//! panel gets a token whose actions wait for the person to approve them there.
use super::{Bridge, Reply, Request, call};
use base64::Engine as _;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

/// Requests larger than this are refused; tool calls are small.
const BODY_LIMIT: usize = 1 << 20;

pub(crate) type Wake = Arc<dyn Fn() + Send + Sync>;

/// Who a token was issued to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Holder {
    /// An agent the person runs themselves, or their own scripts.
    Outside,
    /// The agent in Studio's panel: its actions wait for the person's approval.
    Panel,
}

type Tokens = Arc<Mutex<Vec<(String, Holder)>>>;

/// The listening end. Dropping it removes the connection file; the listener thread ends with
/// the process.
pub(crate) struct Server {
    pub port: u16,
    tokens: Tokens,
    file: Option<PathBuf>,
}

impl Server {
    /// Listen on a free local port. `wake` makes the UI thread run a frame, where requests
    /// are answered.
    pub(crate) fn start(wake: Wake) -> std::io::Result<(Self, Bridge)> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        let (send, requests) = mpsc::channel::<Request>();
        let tokens: Tokens = Arc::new(Mutex::new(Vec::new()));
        let shared = tokens.clone();
        std::thread::Builder::new()
            .name("studio-agent".into())
            .spawn(move || {
                for stream in listener.incoming().flatten() {
                    let (send, tokens, wake) = (send.clone(), shared.clone(), wake.clone());
                    let _ = std::thread::Builder::new()
                        .name("studio-agent-request".into())
                        .spawn(move || {
                            let _ = serve(stream, port, &tokens, &send, &wake);
                        });
                }
            })?;
        let server = Self {
            port,
            tokens,
            file: None,
        };
        Ok((server, Bridge::new(requests)))
    }

    pub(crate) fn url(&self) -> String {
        self.access().url
    }

    /// A new bearer token, for one agent session.
    pub(crate) fn issue(&self) -> std::io::Result<String> {
        self.access().issue(Holder::Outside)
    }

    /// What the window keeps to give agents it opens a way in.
    pub(crate) fn access(&self) -> Access {
        Access {
            url: format!("http://127.0.0.1:{}/mcp", self.port),
            tokens: self.tokens.clone(),
        }
    }

    /// Write `studio-<pid>.json` with the address and a token, readable by this account only,
    /// so the person's own tools (`tomojax-studio control`) find this Studio.
    pub(crate) fn publish(&mut self) -> Result<(), String> {
        let dir = connection_dir();
        self.file = Some(self.write_record(&dir).map_err(|e| {
            format!(
                "Studio couldn't write the file that lets tomojax-studio control find this \
                 window ({e}). Check that you can write to {}, then restart Studio.",
                dir.display()
            )
        })?);
        Ok(())
    }

    fn write_record(&self, dir: &Path) -> std::io::Result<PathBuf> {
        use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)?;
        let path = dir.join(format!("studio-{}.json", std::process::id()));
        let record = json!({"url": self.url(), "token": self.issue()?, "pid": std::process::id()});
        let partial = path.with_extension("partial");
        std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&partial)?
            .write_all(record.to_string().as_bytes())?;
        std::fs::rename(&partial, &path)?;
        Ok(path)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        if let Some(file) = &self.file {
            let _ = std::fs::remove_file(file);
        }
        // The agent panel's server settings hold its token; it ends with this Studio.
        let _ = std::fs::remove_dir_all(panel_dir());
    }
}

/// Where the agent panel keeps the files its agent reads at start, such as its server
/// settings with the panel's token: this Studio's own folder in the runtime directory.
pub(crate) fn panel_dir() -> PathBuf {
    connection_dir().join(format!("panel-{}", std::process::id()))
}

/// The server's address and its token list: each agent Studio opens gets its own token.
#[derive(Clone)]
pub(crate) struct Access {
    pub url: String,
    tokens: Tokens,
}

impl Access {
    pub(crate) fn issue(&self, holder: Holder) -> std::io::Result<String> {
        let mut bytes = [0u8; 32];
        getrandom::fill(&mut bytes).map_err(std::io::Error::other)?;
        let token: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        if let Ok(mut tokens) = self.tokens.lock() {
            tokens.push((token.clone(), holder));
        }
        Ok(token)
    }
}

/// Where running Studios list themselves: the user's runtime directory.
pub(crate) fn connection_dir() -> PathBuf {
    std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let user = std::env::var("USER").unwrap_or_default();
            std::env::temp_dir().join(format!("tomojax-{user}"))
        })
        .join("tomojax")
}

struct Http {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Http {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

fn read(stream: &TcpStream) -> Result<Http, String> {
    let mut reader = BufReader::new(stream.take((BODY_LIMIT + (64 << 10)) as u64));
    let mut first = String::new();
    reader.read_line(&mut first).map_err(|e| e.to_string())?;
    let mut parts = first.split_whitespace();
    let (method, path) = (
        parts.next().unwrap_or_default().to_owned(),
        parts.next().unwrap_or_default().to_owned(),
    );
    let mut headers = Vec::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            return Err("connection closed in the headers".into());
        }
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_owned(), v.trim().to_owned()));
        }
        if headers.len() > 100 {
            return Err("too many headers".into());
        }
    }
    let length: usize = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, v)| v.parse().ok())
        .unwrap_or(0);
    if length > BODY_LIMIT {
        return Err("request too large".into());
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    Ok(Http {
        method,
        path,
        headers,
        body,
    })
}

fn respond(mut stream: &TcpStream, status: &str, extra: &[(&str, &str)], body: &[u8]) {
    let mut head = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    if !body.is_empty() {
        head.push_str("Content-Type: application/json\r\n");
    }
    for (k, v) in extra {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
}

fn serve(
    stream: TcpStream,
    port: u16,
    tokens: &Mutex<Vec<(String, Holder)>>,
    send: &mpsc::Sender<Request>,
    wake: &Wake,
) -> Result<(), String> {
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .map_err(|e| e.to_string())?;
    let request = read(&stream)?;
    // A web page cannot reach this server: it must name this port on the loopback address,
    // and browsers announce themselves with Origin.
    let host_ok = request.header("host").is_some_and(|h| {
        [format!("127.0.0.1:{port}"), format!("localhost:{port}")].contains(&h.to_owned())
    });
    if !host_ok || request.header("origin").is_some() {
        respond(&stream, "403 Forbidden", &[], b"");
        return Ok(());
    }
    let presented = request
        .header("authorization")
        .and_then(|h| h.strip_prefix("Bearer "))
        .unwrap_or("");
    let holder = tokens.lock().ok().and_then(|t| {
        t.iter()
            .find(|(token, _)| equal(token.as_bytes(), presented.as_bytes()))
            .map(|(_, holder)| *holder)
    });
    let Some(holder) = holder else {
        respond(&stream, "401 Unauthorized", &[], b"");
        return Ok(());
    };
    match (request.method.as_str(), request.path.as_str()) {
        ("POST", "/mcp") => {}
        ("DELETE", "/mcp") => {
            respond(&stream, "200 OK", &[], b"");
            return Ok(());
        }
        (_, "/mcp") => {
            respond(
                &stream,
                "405 Method Not Allowed",
                &[("Allow", "POST, DELETE")],
                b"",
            );
            return Ok(());
        }
        _ => {
            respond(&stream, "404 Not Found", &[], b"");
            return Ok(());
        }
    }
    let message: Value = match serde_json::from_slice(&request.body) {
        Ok(v) => v,
        Err(e) => {
            let error =
                json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":e.to_string()}});
            respond(
                &stream,
                "400 Bad Request",
                &[],
                error.to_string().as_bytes(),
            );
            return Ok(());
        }
    };
    // A notification or a reply from the client wants no answer.
    let Some(id) = message
        .get("id")
        .cloned()
        .filter(|_| message.get("method").is_some())
    else {
        respond(&stream, "202 Accepted", &[], b"");
        return Ok(());
    };
    let method = message["method"].as_str().unwrap_or_default();
    let params = &message["params"];
    let result = match method {
        "initialize" => Ok(json!({
            "protocolVersion": params["protocolVersion"].as_str().unwrap_or("2025-06-18"),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "tomojax-studio", "version": studio_core::TOMOJAX_VERSION},
            "instructions": INSTRUCTIONS,
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({"tools": tools()})),
        "tools/call" => Ok(tool(params, holder, send, wake)),
        other => Err(json!({"code": -32601, "message": format!("Unknown method {other}")})),
    };
    let reply = match result {
        Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
        Err(error) => json!({"jsonrpc": "2.0", "id": id, "error": error}),
    };
    let session = [("Mcp-Session-Id", "studio")];
    respond(&stream, "200 OK", &session, reply.to_string().as_bytes());
    Ok(())
}

/// Compare without stopping at the first difference.
fn equal(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

fn tool(params: &Value, holder: Holder, send: &mpsc::Sender<Request>, wake: &Wake) -> Value {
    let name = params["name"].as_str().unwrap_or_default();
    let args = params.get("arguments").cloned().unwrap_or(json!({}));
    let outcome = call(name, &args).and_then(|call| {
        // A wait answers by its own deadline, an action from the panel once the person has
        // decided on it, and anything else within a minute of frames.
        let limit = match &call {
            super::Call::Wait { timeout, .. } => *timeout + Duration::from_secs(10),
            super::Call::Act { .. } if holder == Holder::Panel => {
                studio_core::agents::panel::WAIT + Duration::from_secs(10)
            }
            _ => Duration::from_secs(60),
        };
        let (reply, answer) = mpsc::channel();
        send.send(Request {
            call,
            holder,
            reply,
        })
        .map_err(|_| "Studio is closing.".to_owned())?;
        wake();
        answer
            .recv_timeout(limit)
            .map_err(|_| "Studio did not answer in time; it may be busy or closing.".to_owned())?
    });
    match outcome {
        Ok(Reply::Text(text)) => json!({"content": [{"type": "text", "text": text}]}),
        Ok(Reply::Png(png)) => json!({"content": [{
            "type": "image",
            "mimeType": "image/png",
            "data": base64::engine::general_purpose::STANDARD.encode(png),
        }]}),
        Err(message) => json!({"content": [{"type": "text", "text": message}], "isError": true}),
    }
}

const INSTRUCTIONS: &str = "These tools act on the TomoJAX Studio window that is open on this computer, as a person at the screen would. Take a snapshot to see what is on screen: each control is listed with its role, its words and its key in brackets. Act on a control by its key; after acting, take another snapshot or wait for the text you expect. A picture shows the window as it looks. Items lists the project's scans, results, recipes and runs, each with a tomojax-studio:// link; open takes such a link and shows what it points at. Write links in what you tell the person, as given: they open in Studio.";

fn tools() -> Value {
    json!([
        {
            "name": "studio_snapshot",
            "description": "What the Studio window shows now, as an indented outline: each control's role, key in brackets, words, value and state (focused, checked, expanded, disabled). Words longer than 240 characters are shortened unless full is true; under limits the outline to one control and what it holds.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "under": {"type": "string", "description": "The key of a control whose part of the outline to show."},
                    "full": {"type": "boolean", "description": "Show every word of long labels and values."},
                },
            },
        },
        {
            "name": "studio_items",
            "description": "What the open project holds: each scan with its recipe and its results (how much of the scan, how far through the recipe, made or being made), the recipes and the recent runs, each with a tomojax-studio:// link to it.",
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "studio_open",
            "description": "Show what a tomojax-studio:// link points at: a scan, a result (at the plane, slice and display window the link names), results side by side, a recipe (at a step), or a run. Says what it showed, or that the thing has since been deleted.",
            "inputSchema": {
                "type": "object",
                "properties": {"link": {"type": "string"}},
                "required": ["link"],
            },
        },
        {
            "name": "studio_act",
            "description": "Act on a control by its key from the snapshot, as a person would: click, focus, set_value (replace a field's text), type (at the caret of the focused control, or of `key` after focusing it), key (a key or chord such as enter, escape, tab or mod+k, where mod is ⌘ on macOS and Ctrl elsewhere; no key needed), expand, collapse, increment, decrement or scroll_into_view. Answers once the action has run.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["click", "focus", "set_value", "type", "key", "expand", "collapse", "increment", "decrement", "scroll_into_view"]},
                    "key": {"type": "string", "description": "The control's key, as the snapshot shows it in brackets."},
                    "text": {"type": "string", "description": "The value, text or key chord."},
                },
                "required": ["action"],
            },
        },
        {
            "name": "studio_wait",
            "description": "Wait until text appears on screen, or a control with a key does; with both, until that control shows the text; with gone, until it is no longer so. Answers as soon as it is so, or with an error after timeout_s (default 30).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "key": {"type": "string"},
                    "gone": {"type": "boolean"},
                    "timeout_s": {"type": "number"},
                },
            },
        },
        {
            "name": "studio_picture",
            "description": "A PNG picture of the Studio window as it looks now.",
            "inputSchema": {"type": "object", "properties": {}},
        },
    ])
}

#[cfg(test)]
mod tests {
    use super::Server;

    /// Run in a child process, so its runtime folder can be one Studio can't write in.
    #[test]
    fn a_connection_file_studio_cannot_write_is_an_error_that_says_where() {
        if std::env::var_os("TOMOJAX_TEST_RUNTIME").is_none() {
            let root = tempfile::tempdir().unwrap();
            let blocked = root.path().join("not-a-folder");
            std::fs::write(&blocked, b"").unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "agent::http::tests::a_connection_file_studio_cannot_write_is_an_error_that_says_where",
                ])
                .env("TOMOJAX_TEST_RUNTIME", "1")
                .env("XDG_RUNTIME_DIR", &blocked)
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let (mut server, _bridge) = Server::start(std::sync::Arc::new(|| {})).unwrap();
        let problem = server.publish().unwrap_err();
        assert!(problem.contains("not-a-folder"), "{problem}");
        assert!(problem.contains("restart Studio"), "{problem}");
    }
}
