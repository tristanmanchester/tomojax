//! Register image pages on the data machine in a seekable file for the plane reader.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::Command;

pub fn question() -> Value {
    json!({"type":"stored","kind":"image_stack","arrays":{},"report":{"image_stack":true}})
}

#[derive(Deserialize)]
pub struct Read {
    path: PathBuf,
    cache: PathBuf,
    settings: Value,
}

impl Read {
    pub fn run(self, python: &str) -> Result<Value> {
        std::fs::create_dir_all(&self.cache)?;
        let tmp = tempfile::Builder::new()
            .prefix("stack-")
            .suffix(".npy")
            .tempfile_in(&self.cache)?;
        let reply = Command::new(python)
            .arg("-c")
            .arg(include_str!("read_image_stack.py"))
            .arg(self.path)
            .arg(tmp.path())
            .arg(self.settings.to_string())
            .output()?;
        ensure!(
            reply.status.success(),
            "{}",
            String::from_utf8_lossy(&reply.stderr).trim()
        );
        let mut result: Value = serde_json::from_slice(&reply.stdout)?;
        let member = if self.settings["volume"] == true {
            "volume"
        } else {
            "counts"
        };
        let (_, path) = tmp.keep()?;
        result["arrays"][member]["storage"] = json!({"type":"npy","path":path});
        Ok(result)
    }
}
