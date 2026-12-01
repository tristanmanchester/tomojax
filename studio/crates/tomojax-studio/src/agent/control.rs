//! `tomojax-studio control TOOL [JSON] [--out FILE]`: call a running Studio's agent tools from
//! a shell, as an agent's MCP client would. TOOL is snapshot, act, wait, picture, items or open; JSON holds
//! the tool's arguments, as `{"action":"click","key":"start-create"}`.
use super::http::connection_dir;
use base64::Engine as _;
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::TcpStream;

pub(crate) fn main(args: &[String]) -> i32 {
    match run(args) {
        Ok(()) => 0,
        Err(message) => {
            eprintln!("{message}");
            1
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let mut out = None;
    let mut rest = Vec::new();
    let mut words = args.iter();
    while let Some(word) = words.next() {
        if word == "--out" {
            out = Some(words.next().ok_or("--out needs a file")?.clone());
        } else {
            rest.push(word.as_str());
        }
    }
    let [tool, more @ ..] = rest.as_slice() else {
        return Err(
            "usage: tomojax-studio control snapshot|act|wait|picture|items|open [JSON] [--out FILE]".into(),
        );
    };
    let arguments: Value = match more {
        [] => json!({}),
        [text] => serde_json::from_str(text).map_err(|e| format!("Arguments are not JSON: {e}"))?,
        _ => return Err("Give the arguments as one JSON object.".into()),
    };
    let (url, token) = running()?;
    let call = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":format!("studio_{tool}"),"arguments":arguments}});
    let reply = post(&url, &token, &call)?;
    let result = &reply["result"];
    if !reply["error"].is_null() {
        return Err(reply["error"]["message"]
            .as_str()
            .unwrap_or("Studio refused the call")
            .into());
    }
    for item in result["content"].as_array().into_iter().flatten() {
        match item["type"].as_str() {
            Some("image") => {
                let png = base64::engine::general_purpose::STANDARD
                    .decode(item["data"].as_str().unwrap_or_default())
                    .map_err(|e| e.to_string())?;
                let path = out.clone().unwrap_or_else(|| "studio.png".into());
                std::fs::write(&path, png).map_err(|e| format!("{path}: {e}"))?;
                println!("{path}");
            }
            _ => print!("{}", item["text"].as_str().unwrap_or_default()),
        }
    }
    if result["isError"] == true {
        println!();
        return Err(String::new());
    }
    if !result["content"][0]["text"]
        .as_str()
        .unwrap_or("\n")
        .ends_with('\n')
    {
        println!();
    }
    Ok(())
}

/// The newest running Studio's address and token.
fn running() -> Result<(String, String), String> {
    let dir = connection_dir();
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .map_err(|_| "No Studio is running for this account.".to_owned())?
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".json"))
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    files.sort();
    for (_, path) in files.into_iter().rev() {
        let Ok(record) = std::fs::read(&path) else {
            continue;
        };
        let Ok(record) = serde_json::from_slice::<Value>(&record) else {
            continue;
        };
        let (Some(url), Some(token)) = (record["url"].as_str(), record["token"].as_str()) else {
            continue;
        };
        if post(url, token, &json!({"jsonrpc":"2.0","id":0,"method":"ping"})).is_ok() {
            return Ok((url.into(), token.into()));
        }
    }
    Err("No Studio is running for this account.".into())
}

pub(crate) fn post(url: &str, token: &str, message: &Value) -> Result<Value, String> {
    let address = url
        .strip_prefix("http://")
        .and_then(|rest| rest.split_once('/'))
        .map(|(host, _)| host)
        .ok_or("Studio's address is not local HTTP.")?;
    let mut stream = TcpStream::connect(address).map_err(|e| e.to_string())?;
    let body = message.to_string();
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .map_err(|e| e.to_string())?;
    let mut text = Vec::new();
    stream.read_to_end(&mut text).map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&text);
    let (head, body) = text.split_once("\r\n\r\n").ok_or("Studio sent no reply.")?;
    if !head.starts_with("HTTP/1.1 200") {
        return Err(format!(
            "Studio refused: {}",
            head.lines().next().unwrap_or_default()
        ));
    }
    serde_json::from_str(body).map_err(|e| e.to_string())
}
