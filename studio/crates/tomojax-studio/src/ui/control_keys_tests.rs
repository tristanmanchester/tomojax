//! An agent acts on a control by its key, and a screen reader says its name: every control a
//! person can use, on every named screen, has both.
use super::tests::{runtime, viewing_state};
use serde_json::Value;
use std::collections::BTreeSet;

fn walk(node: &Value, scene: &str, faults: &mut BTreeSet<String>) {
    let actions: Vec<&str> = node["actions"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let usable = actions
        .iter()
        .any(|a| matches!(*a, "click" | "set-value" | "increment" | "expand"));
    if usable {
        let key = node["key"].as_str();
        let name = node["name"].as_str().filter(|n| !n.trim().is_empty());
        if key.is_none() || name.is_none() {
            faults.insert(format!(
                "{scene}: {} key={key:?} name={name:?} path-hint={:?}",
                node["role"].as_str().unwrap_or(""),
                node["value"].as_str().or(node["description"].as_str()),
            ));
        }
    }
    for child in node["children"].as_array().into_iter().flatten() {
        walk(child, scene, faults);
    }
}

#[test]
fn every_control_on_every_named_screen_has_a_key_and_a_name() {
    let mut faults = BTreeSet::new();
    for (scene, prepare) in crate::scenes::SCENES {
        let (_dir, mut state) = viewing_state();
        prepare(&mut state);
        let rt = runtime(state, (1540., 980.));
        walk(&rt.accessibility_json(), scene, &mut faults);
    }
    assert!(
        faults.is_empty(),
        "{} controls lack a key or a name:\n{}",
        faults.len(),
        faults.into_iter().collect::<Vec<_>>().join("\n")
    );
}

/// Send raw HTTP and return the status line, for the refusals.
fn status(port: u16, headers: &str) -> String {
    use std::io::{Read, Write};
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    let body = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut reply = String::new();
    stream.read_to_string(&mut reply).unwrap();
    reply.lines().next().unwrap_or_default().to_owned()
}

#[test]
fn an_agent_reads_and_drives_the_window_over_mcp() {
    use crate::agent::{Server, control::post};
    use serde_json::json;
    let (server, mut bridge) = Server::start(std::sync::Arc::new(|| {})).unwrap();
    let (url, port, token) = (server.url(), server.port, server.issue().unwrap());
    let (_dir, state) = viewing_state();
    let mut rt = runtime(state, (1540., 980.));
    let agent = std::thread::spawn(move || {
        let host = format!("Host: 127.0.0.1:{port}\r\n");
        // Without its token, or from a web page, nothing answers.
        assert!(status(port, &host).starts_with("HTTP/1.1 401"));
        let page = format!("{host}Authorization: Bearer {token}\r\nOrigin: http://example.com\r\n");
        assert!(status(port, &page).starts_with("HTTP/1.1 403"));
        let other = format!("Host: example.com\r\nAuthorization: Bearer {token}\r\n");
        assert!(status(port, &other).starts_with("HTTP/1.1 403"));
        let rpc = |method: &str, params: serde_json::Value| {
            post(
                &url,
                &token,
                &json!({"jsonrpc":"2.0","id":7,"method":method,"params":params}),
            )
            .unwrap()
        };
        let init = rpc("initialize", json!({"protocolVersion":"2025-06-18"}));
        assert_eq!(init["result"]["serverInfo"]["name"], "tomojax-studio");
        let tools = rpc("tools/list", json!({}));
        let names: Vec<_> = tools["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(
            names,
            [
                "studio_snapshot",
                "studio_items",
                "studio_open",
                "studio_act",
                "studio_wait",
                "studio_picture"
            ]
        );
        let call = |name: &str, arguments: serde_json::Value| {
            let reply = rpc("tools/call", json!({"name":name,"arguments":arguments}));
            let text = reply["result"]["content"][0]["text"]
                .as_str()
                .unwrap_or("")
                .to_owned();
            (reply["result"]["isError"] == true, text)
        };
        let (_, outline) = call("studio_snapshot", json!({}));
        assert!(outline.contains("button [project-button]"), "{outline}");
        assert!(!outline.contains("command-dialog"), "{outline}");
        let (failed, said) = call(
            "studio_act",
            json!({"action":"click","key":"no-such-control"}),
        );
        assert!(failed && said.contains("no-such-control"), "{said}");
        let (failed, said) = call(
            "studio_act",
            json!({"action":"click","key":"command-palette"}),
        );
        assert!(!failed, "{said}");
        let (failed, said) = call(
            "studio_wait",
            json!({"key":"command-dialog","timeout_s":10}),
        );
        assert!(!failed, "{said}");
        let (failed, _) = call("studio_act", json!({"action":"key","text":"escape"}));
        assert!(!failed);
        let (failed, said) = call(
            "studio_wait",
            json!({"key":"command-dialog","gone":true,"timeout_s":10}),
        );
        assert!(!failed, "{said}");
    });
    // The UI thread: frames answer the agent's requests until it is done.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !agent.is_finished() {
        assert!(
            std::time::Instant::now() < deadline,
            "the agent got no answer"
        );
        rt.frame(1. / 60.);
        assert!(bridge.serve(&mut rt).is_empty());
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    agent.join().unwrap();
}
