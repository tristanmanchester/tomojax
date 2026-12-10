//! The panel's two clients against stand-in programs that speak each protocol: a turn with
//! a tool call and its picture, a refusal of anything but Studio's tools, stopping a turn,
//! and resuming. The stand-ins record how they were started beside themselves, in a
//! throwaway folder.
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::Value;
use studio_core::agents::Agent;
use studio_core::agents::panel::{self, Conversation, Event, Item, Launch, ToolStatus};

/// A one-pixel PNG, as a tool's picture.
const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";

const CLAUDE: &str = r#"#!/usr/bin/env python3
import json, os, sys
log = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "claude-argv.json")
argv = sys.argv[1:]
config = open(argv[argv.index("--mcp-config") + 1]).read()
json.dump({"argv": argv, "config": json.loads(config)}, open(log, "w"))
session = argv[argv.index("--session-id") + 1] if "--session-id" in argv else argv[argv.index("--resume") + 1]
def say(o): print(json.dumps(o), flush=True)
def ask(o):
    say(o)
    return json.loads(sys.stdin.readline())
for line in sys.stdin:
    m = json.loads(line)
    if m["type"] == "control_request" and m["request"]["subtype"] == "initialize":
        say({"type": "control_response", "response": {"subtype": "success", "request_id": m["request_id"], "response": {}}})
        continue
    if m["type"] != "user":
        continue
    text = m["message"]["content"]
    say({"type": "system", "subtype": "init", "session_id": session, "tools": ["mcp__tomojax-studio__studio_items"]})
    if text == "wait":
        stop = json.loads(sys.stdin.readline())
        assert stop["request"]["subtype"] == "interrupt", stop
        say({"type": "result", "subtype": "error_during_execution", "is_error": True, "result": "Stopped.", "session_id": session})
        continue
    if "--resume" in argv:
        say({"type": "assistant", "message": {"content": [{"type": "text", "text": "I remember: one scan."}]}})
        say({"type": "result", "subtype": "success", "total_cost_usd": 0.001, "session_id": session})
        continue
    answer = ask({"type": "control_request", "request_id": "p1", "request": {"subtype": "can_use_tool", "tool_name": "Bash", "input": {"command": "ls"}}})
    assert answer["response"]["response"]["behavior"] == "deny", answer
    say({"type": "assistant", "message": {"content": [{"type": "text", "text": "Let me look."}, {"type": "tool_use", "id": "t1", "name": "mcp__tomojax-studio__studio_items", "input": {}}]}})
    answer = ask({"type": "control_request", "request_id": "p2", "request": {"subtype": "can_use_tool", "tool_name": "mcp__tomojax-studio__studio_items", "input": {}}})
    assert answer["response"]["response"]["behavior"] == "allow", answer
    say({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "Scans (1)"}, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "PNG"}}]}]}})
    say({"type": "assistant", "message": {"content": [{"type": "text", "text": "One scan: tomojax-studio://p/scan/s1"}]}})
    # Claude reports what the run has cost so far, not the turn.
    spent = globals().get("spent", 0) + 0.0123
    say({"type": "result", "subtype": "success", "total_cost_usd": spent, "session_id": session})
"#;

const CODEX: &str = r#"#!/usr/bin/env python3
import json, os, sys
log = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "codex-thread.json")
def say(o): print(json.dumps(o), flush=True)
def read(): return json.loads(sys.stdin.readline())
assert sys.argv[1:] == ["app-server"], sys.argv
while True:
    m = read()
    if m.get("method") == "initialize":
        assert m["params"]["clientInfo"]["name"] == "tomojax_studio"
        say({"id": m["id"], "result": {"userAgent": "stand-in"}})
    elif m.get("method") == "initialized":
        pass
    elif m.get("method") in ("thread/start", "thread/resume"):
        json.dump({"method": m["method"], "params": m["params"]}, open(log, "w"))
        say({"id": m["id"], "result": {"thread": {"id": m["params"].get("threadId", "thr-1")}}})
    elif m.get("method") == "turn/start":
        text = m["params"]["input"][0]["text"]
        say({"id": m["id"], "result": {"turn": {"id": "turn-1"}}})
        say({"method": "turn/started", "params": {"turn": {"id": "turn-1"}}})
        if text == "wait":
            stop = read()
            assert stop["method"] == "turn/interrupt" and stop["params"]["turnId"] == "turn-1", stop
            open(log + ".interrupted", "w").close()
            say({"id": stop["id"], "result": {}})
            say({"method": "turn/completed", "params": {"turn": {"id": "turn-1", "status": "interrupted", "error": {"message": "Stopped."}}}})
            continue
        say({"method": "item/started", "params": {"item": {"type": "mcpToolCall", "id": "c1", "server": "tomojax-studio", "tool": "studio_picture", "arguments": {}}}})
        say({"method": "item/completed", "params": {"item": {"type": "mcpToolCall", "id": "c1", "server": "tomojax-studio", "tool": "studio_picture", "status": "completed", "error": None, "result": {"content": [{"type": "image", "data": "PNG", "mimeType": "image/png"}]}}}})
        say({"id": 900, "method": "item/commandExecution/requestApproval", "params": {"command": "rm -rf /data"}})
        answer = read()
        assert answer["id"] == 900 and answer["result"]["decision"] == "decline", answer
        say({"method": "item/completed", "params": {"item": {"type": "agentMessage", "id": "m1", "text": "The window shows one scan.", "phase": "final_answer"}}})
        say({"method": "thread/tokenUsage/updated", "params": {"tokenUsage": {"total": {"totalTokens": 9000}, "last": {"totalTokens": 1000}}}})
        say({"method": "thread/tokenUsage/updated", "params": {"tokenUsage": {"total": {"totalTokens": 9500}, "last": {"totalTokens": 500}}}})
        say({"method": "turn/completed", "params": {"turn": {"id": "turn-1", "status": "completed", "error": None}}})
"#;

/// A stand-in program named `name` in a throwaway home, and that home.
fn stand_in(name: &str, script: &str) -> (tempfile::TempDir, PathBuf) {
    use std::os::unix::fs::PermissionsExt;
    let home = tempfile::tempdir().unwrap();
    let program = home.path().join(name);
    std::fs::write(&program, script.replace("\"PNG\"", &format!("\"{PNG}\""))).unwrap();
    std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
    (home, program)
}

fn launch(home: &Path, program: PathBuf, resume: Option<String>) -> Launch {
    Launch {
        program,
        cwd: home.to_path_buf(),
        instructions: "Studio's instructions".into(),
        url: "http://127.0.0.1:1/mcp".into(),
        token: "secret-token".into(),
        resume,
        scratch: home.join("scratch"),
        path: format!("{}:/usr/bin:/bin", home.display()),
        wake: std::sync::Arc::new(|| {}),
    }
}

/// Events until a turn ends.
fn turn(client: &mut Box<dyn panel::Client>) -> Vec<Event> {
    let until = Instant::now() + Duration::from_secs(20);
    let mut events = vec![];
    while !events
        .iter()
        .any(|e| matches!(e, Event::TurnEnd { .. } | Event::Failed(_)))
    {
        assert!(Instant::now() < until, "no end of turn: {events:?}");
        events.extend(client.events());
        std::thread::sleep(Duration::from_millis(5));
    }
    events
}

#[test]
fn claude_runs_only_studios_tools_and_reports_a_turn_whole() {
    let (home, program) = stand_in("claude", CLAUDE);
    let mut client =
        panel::start(Agent::Claude, &launch(home.path(), program.clone(), None)).unwrap();
    client.send("hello").unwrap();
    let events = turn(&mut client);
    let Event::Session(session) = events[0].clone() else {
        panic!("{events:?}")
    };
    assert!(
        events.contains(&Event::Refused("Bash".into())),
        "{events:?}"
    );
    assert!(events.contains(&Event::Message("Let me look.".into())));
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::ToolCall { name, .. } if name == "studio_items"))
    );
    assert!(events.iter().any(|e| matches!(e, Event::ToolResult { text, images, .. } if text == "Scans (1)" && images.len() == 1)));
    assert!(
        matches!(events.last(), Some(Event::TurnEnd { cost_usd: Some(c), error: None, .. }) if (c - 0.0123).abs() < 1e-9)
    );
    // A second turn costs its own share of the running total.
    client.send("hello").unwrap();
    let again = turn(&mut client);
    assert!(
        matches!(again.last(), Some(Event::TurnEnd { cost_usd: Some(c), .. }) if (c - 0.0123).abs() < 1e-9),
        "{again:?}"
    );

    // Started with no tools of its own, none of the person's settings or servers, and
    // the token only in a file this account can read.
    let started: Value =
        serde_json::from_slice(&std::fs::read(home.path().join("claude-argv.json")).unwrap())
            .unwrap();
    let argv: Vec<&str> = started["argv"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for flag in [
        "--strict-mcp-config",
        "--tools",
        "--setting-sources",
        "--permission-prompt-tool",
    ] {
        assert!(argv.contains(&flag), "{argv:?}");
    }
    assert!(!argv.iter().any(|a| a.contains("secret-token")), "{argv:?}");
    assert_eq!(
        started["config"]["mcpServers"]["tomojax-studio"]["headers"]["Authorization"],
        "Bearer secret-token"
    );

    // A conversation keeps what was said and the picture, and resumes by its id.
    let dir = home.path().join("agent");
    let mut kept = Conversation::default();
    for event in events {
        kept.take(event, &dir);
    }
    kept.save(&dir).unwrap();
    let kept = Conversation::load(&dir).unwrap();
    assert_eq!(kept.session.as_deref(), Some(session.as_str()));
    assert!(
        matches!(&kept.items[2], Item::Tool { status: ToolStatus::Done, images, .. } if images.len() == 1)
    );
    drop(client);
    let mut again = panel::start(
        Agent::Claude,
        &launch(home.path(), program.clone(), kept.session.clone()),
    )
    .unwrap();
    again.send("what did you find?").unwrap();
    assert!(turn(&mut again).contains(&Event::Message("I remember: one scan.".into())));

    // Stop ends the turn in progress.
    let mut stopped = panel::start(Agent::Claude, &launch(home.path(), program, None)).unwrap();
    stopped.send("wait").unwrap();
    std::thread::sleep(Duration::from_millis(50));
    stopped.interrupt().unwrap();
    assert!(matches!(
        turn(&mut stopped).last(),
        Some(Event::TurnEnd { error: Some(_), .. })
    ));
}

#[test]
fn codex_declines_commands_in_a_read_only_sandbox_and_reports_a_turn_whole() {
    let (home, program) = stand_in("codex", CODEX);
    let mut client =
        panel::start(Agent::Codex, &launch(home.path(), program.clone(), None)).unwrap();
    // A message sent before the thread is ready waits for it.
    client.send("hello").unwrap();
    let events = turn(&mut client);
    assert_eq!(events[0], Event::Session("thr-1".into()));
    assert!(
        events.iter().any(
            |e| matches!(e, Event::ToolResult { images, error: false, .. } if images.len() == 1)
        )
    );
    assert!(
        events.contains(&Event::Refused("running `rm -rf /data`".into())),
        "{events:?}"
    );
    assert!(events.contains(&Event::Message("The window shows one scan.".into())));
    assert!(matches!(
        events.last(),
        Some(Event::TurnEnd {
            tokens: Some(1500),
            error: None,
            ..
        })
    ));
    let thread: Value =
        serde_json::from_slice(&std::fs::read(home.path().join("codex-thread.json")).unwrap())
            .unwrap();
    assert_eq!(thread["params"]["sandbox"], "read-only");
    assert_eq!(
        thread["params"]["config"]["mcp_servers.tomojax-studio"]["http_headers"]["Authorization"],
        "Bearer secret-token"
    );

    drop(client);
    let mut again = panel::start(
        Agent::Codex,
        &launch(home.path(), program.clone(), Some("thr-1".into())),
    )
    .unwrap();
    again.send("hello").unwrap();
    turn(&mut again);
    let thread: Value =
        serde_json::from_slice(&std::fs::read(home.path().join("codex-thread.json")).unwrap())
            .unwrap();
    assert_eq!(thread["method"], "thread/resume");

    let mut stopped = panel::start(Agent::Codex, &launch(home.path(), program, None)).unwrap();
    // Wait until the thread exists, then stop after sending turn/start but before
    // polling its reply. The live process must receive an interrupt for this turn.
    let until = Instant::now() + Duration::from_secs(10);
    while !stopped
        .events()
        .iter()
        .any(|e| matches!(e, Event::Session(_)))
    {
        assert!(Instant::now() < until);
        std::thread::yield_now();
    }
    stopped.send("wait").unwrap();
    stopped.interrupt().unwrap();
    assert!(matches!(
        turn(&mut stopped).last(),
        Some(Event::TurnEnd { error: Some(_), .. })
    ));
    assert!(home.path().join("codex-thread.json.interrupted").exists());
}

#[test]
fn a_conversation_studio_cannot_read_is_kept_and_the_new_one_says_where() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("conversation.json"), b"{\"items\": [trunc").unwrap();
    let fresh = Conversation::load(dir.path()).unwrap();
    let kept = dir.path().join("conversation.unreadable.json");
    assert_eq!(std::fs::read(&kept).unwrap(), b"{\"items\": [trunc");
    let [Item::Note { text }] = fresh.items.as_slice() else {
        panic!("{:?}", fresh.items)
    };
    assert!(text.contains(&kept.display().to_string()), "{text}");
    // Saving the new conversation leaves the old one where it was moved.
    fresh.save(dir.path()).unwrap();
    std::fs::write(dir.path().join("conversation.json"), b"also broken").unwrap();
    Conversation::load(dir.path()).unwrap();
    assert!(dir.path().join("conversation.unreadable-2.json").exists());
    assert_eq!(std::fs::read(&kept).unwrap(), b"{\"items\": [trunc");
}

#[cfg(unix)]
#[test]
fn a_conversation_that_cannot_be_moved_aside_is_left_as_it_is() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("conversation.json");
    std::fs::write(&file, b"not json").unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o500)).unwrap();
    let error = Conversation::load(dir.path()).unwrap_err();
    let saved = Conversation::default().save(dir.path());
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    assert!(error.contains("reopen the project"), "{error}");
    assert!(saved.is_err());
    assert_eq!(std::fs::read(&file).unwrap(), b"not json");
}

#[test]
fn a_tool_cannot_still_be_running_after_its_client_stops() {
    let dir = tempfile::tempdir().unwrap();
    let mut conversation = Conversation::default();
    conversation.take(
        Event::ToolCall {
            id: "read".into(),
            name: "inspect".into(),
            input: Value::Null,
        },
        dir.path(),
    );
    conversation.save(dir.path()).unwrap();
    let reopened = Conversation::load(dir.path()).unwrap();
    conversation.take(Event::Failed("Agent stopped".into()), dir.path());
    for record in [reopened, conversation] {
        assert!(matches!(
            record.items[0],
            Item::Tool {
                status: ToolStatus::Failed,
                ..
            }
        ));
    }
}

#[test]
fn a_tool_picture_write_failure_is_kept_with_the_result() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("pictures"), "occupied").unwrap();
    let mut record = Conversation::default();
    record.take(
        Event::ToolCall {
            id: "id".into(),
            name: "picture".into(),
            input: Value::Null,
        },
        dir.path(),
    );
    record.take(
        Event::ToolResult {
            id: "id".into(),
            text: "slice".into(),
            images: vec![vec![42]],
            error: false,
        },
        dir.path(),
    );
    record.save(dir.path()).unwrap();
    assert!(matches!(&Conversation::load(dir.path()).unwrap().items[..],
        [Item::Tool {status: ToolStatus::Done, result, images, ..}, Item::Note { text }] if result == "slice" && images.is_empty() && text.contains("picture")));
}
