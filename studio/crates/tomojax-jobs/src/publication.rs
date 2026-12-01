//! A receipt and all of its storage are published in one rename.
use crate::directory::{create_record, optional};
use serde_json::{Value, json};
use std::io::Write;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
};

fn visit(value: &Value, tokens: &mut BTreeSet<String>) {
    match value {
        Value::Object(map) if value["type"] == "npy" => {
            if let Some(token) = map.get("artifact").and_then(Value::as_str) {
                tokens.insert(token.into());
            }
        }
        Value::Object(map) => map.values().for_each(|v| visit(v, tokens)),
        Value::Array(items) => items.iter().for_each(|v| visit(v, tokens)),
        _ => {}
    }
}

pub fn tokens(value: &Value) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    visit(value, &mut found);
    found
}

pub struct Publication<'a> {
    stage: &'a Path,
    published: &'a Path,
    copies: BTreeMap<PathBuf, PathBuf>,
}

impl<'a> Publication<'a> {
    pub fn new(stage: &'a Path, published: &'a Path) -> Self {
        Self {
            stage,
            published,
            copies: BTreeMap::new(),
        }
    }

    /// Preserve descriptors including coordinate arrays. Keys in info.arrays are JSON
    /// pointers and must never become file names.
    pub fn arrays(&mut self, value: &mut Value) -> io::Result<()> {
        match value {
            Value::Object(obj)
                if matches!(
                    obj.get("type").and_then(Value::as_str),
                    Some("npy" | "hdf5")
                ) =>
            {
                let src = PathBuf::from(
                    obj["path"]
                        .as_str()
                        .ok_or_else(|| io::Error::other("storage missing path"))?,
                );
                let path = if let Ok(rel) = src.strip_prefix(self.stage) {
                    self.published.join(rel)
                } else if let Some(path) = self.copies.get(&src) {
                    path.clone()
                } else {
                    let ext = if obj["type"] == "npy" { "npy" } else { "h5" };
                    let name = format!("array-{}.{ext}", self.copies.len());
                    fs::copy(&src, self.stage.join(&name))?;
                    let dest = self.published.join(&name);
                    self.copies.insert(src, dest.clone());
                    dest
                };
                obj.insert("path".into(), json!(path));
                obj.remove("artifact");
            }
            Value::Object(obj) if obj.get("type").and_then(Value::as_str) == Some("member") => {
                return Err(io::Error::other(
                    "an executor member cannot be published as file storage",
                ));
            }
            Value::Object(obj) => {
                for child in obj.values_mut() {
                    self.arrays(child)?;
                }
            }
            Value::Array(items) => {
                for child in items {
                    self.arrays(child)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// A provenance tree can mention the handle an earlier script request produced.
/// The durable record refers to that immutable request and its named output; paths in the
/// staging folder become their published paths when `moved` gives both.
fn provenance(value: &mut Value, moved: Option<(&Path, &Path)>) {
    match value {
        Value::Object(_) if value["type"] == "member" => {
            *value = json!({"request":value["handle"], "output":value["member"]});
        }
        Value::Object(map) => map.values_mut().for_each(|v| provenance(v, moved)),
        Value::Array(items) => items.iter_mut().for_each(|v| provenance(v, moved)),
        Value::String(path) => {
            if let Some((stage, destination)) = moved
                && let Ok(rel) = Path::new(path).strip_prefix(stage)
            {
                *path = destination.join(rel).to_string_lossy().into_owned();
            }
        }
        _ => {}
    }
}

pub(crate) fn needs_dataset_save(product: &Value) -> bool {
    matches!(
        product["type"].as_str(),
        Some("simulation" | "scan" | "alignment" | "reconstruction")
    )
}

pub fn receipt(
    dir: &Path,
    command: &Value,
    output: Value,
    stored: &dyn Fn(&Path) -> io::Result<Value>,
) -> io::Result<Value> {
    let stage = dir.join("work/result");
    let dest = dir.join("result");
    let mut files = Publication::new(&stage, &dest);
    let product = &output["value"];
    let mut info = output["info"].clone();
    files.arrays(&mut info["arrays"])?;
    let kind = product["type"]
        .as_str()
        .ok_or_else(|| io::Error::other("executor output missing product"))?;
    let mut result = json!({"product":kind,"info":info,"manifest":output["manifest"]});
    let written_volume = kind == "files"
        && command["type"] == "run"
        && command.pointer("/operation/type") == Some(&json!("reconstruct"));
    if needs_dataset_save(product) || written_volume {
        let mut arrays = stored(&stage.join("result.nxs"))?;
        files.arrays(&mut arrays)?;
        result["type"] = json!("dataset");
        result["method"] = if written_volume {
            info["summary"]["method"].clone()
        } else {
            product["method"].clone()
        };
        result["path"] = json!(dest.join("result.nxs"));
        result["arrays"] = arrays;
        if written_volume {
            result["product"] = json!("reconstruction");
        }
    } else if kind == "frames" && command["type"] == "open" {
        result["type"] = json!("source");
        result["open_parameters"] = command.clone();
    } else if kind == "files" {
        result["type"] = json!("files");
        result["paths"] = product["paths"].clone();
    } else if kind == "inspection" || kind.ends_with("_plan") || kind == "validated" {
        result["type"] = json!("report");
        result["report"] = product.clone();
    } else {
        let mut arrays = product.clone();
        let fields = arrays
            .as_object_mut()
            .ok_or_else(|| io::Error::other("array product must be an object"))?;
        fields.remove("type");
        fields.remove("handle");
        files.arrays(&mut arrays)?;
        result["type"] = json!("arrays");
        result["arrays"] = arrays;
    }
    provenance(&mut result["manifest"], Some((&stage, &dest)));
    provenance(&mut result["info"]["summary"], Some((&stage, &dest)));
    Ok(result)
}

/// A result a recipe run wrote straight to its own file: a NeXus file as a dataset with its
/// registered arrays, any other output as its files.
pub fn published(
    line: &Value,
    output: &Value,
    stored: &dyn Fn(&Path) -> io::Result<Value>,
) -> io::Result<Value> {
    let product = &output["value"];
    let paths = product["paths"]
        .as_array()
        .filter(|p| product["type"] == "files" && !p.is_empty())
        .ok_or_else(|| io::Error::other("a published line must write files"))?;
    let mut result = json!({
        "line": line["id"],
        "info": {"summary": output["info"]["summary"]},
        "manifest": output["manifest"],
    });
    // The executor's record of what made the result, as written into its file.
    if !product["made"].is_null() {
        result["made"] = product["made"].clone();
    }
    let first = paths[0].as_str().unwrap_or_default();
    if first.ends_with(".nxs") {
        let arrays = stored(Path::new(first))?;
        result["product"] = json!(if arrays.get("volume").is_some() {
            "reconstruction"
        } else {
            "scan"
        });
        result["type"] = json!("dataset");
        result["method"] = output["info"]["summary"]["method"].clone();
        result["path"] = json!(first);
        result["arrays"] = arrays;
    } else {
        result["product"] = json!("files");
        result["type"] = json!("files");
        result["paths"] = json!(paths);
    }
    provenance(&mut result["manifest"], None);
    Ok(result)
}

pub fn publish(dir: &Path, receipt: &Value) -> io::Result<()> {
    let stage = dir.join("work/result");
    if !create_record(&stage.join("receipt.json"), receipt)? {
        return Err(io::Error::other("staging already contains a receipt"));
    }
    // One runner owns the directory. POSIX rename cannot replace a previously
    // published nonempty result and is supported on the cluster filesystem.
    fs::rename(stage, dir.join("result"))
}

pub fn preview(dir: &Path, attempt: u64, n: u64, mut row: Value) -> io::Result<()> {
    let root = dir.join("preview");
    fs::create_dir_all(&root)?;
    let generation = format!("{attempt}-{n}");
    let dest = root.join(&generation);
    let stage = tempfile::Builder::new()
        .prefix(".preview-")
        .tempdir_in(&root)?;
    Publication::new(stage.path(), &dest).arrays(&mut row["record"]["arrays"])?;
    row["generation"] = json!(generation);
    create_record(&stage.path().join("preview.json"), &row)?;
    fs::rename(stage.path(), &dest)?;
    // Retain the current and immediately preceding generation, across attempts.
    let previous = optional(fs::read_to_string(root.join("current")))?;
    let mut current = tempfile::NamedTempFile::new_in(&root)?;
    current.write_all(generation.as_bytes())?;
    current.persist(root.join("current"))?;
    for entry in fs::read_dir(&root)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name != generation
            && previous.as_deref() != Some(&name)
            && name
                .split_once('-')
                .is_some_and(|(a, b)| a.parse::<u64>().is_ok() && b.parse::<u64>().is_ok())
        {
            fs::remove_dir_all(entry.path())?;
        }
    }
    Ok(())
}

pub fn current_preview(dir: &Path) -> io::Result<Option<Value>> {
    let root = dir.join("preview");
    let Some(generation) = optional(fs::read_to_string(root.join("current")))? else {
        return Ok(None);
    };
    optional(fs::read(root.join(generation).join("preview.json")))?
        .map(|data| Ok(serde_json::from_slice(&data)?))
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_published_line_is_its_own_files_or_dataset() {
        let stored = |path: &Path| -> io::Result<Value> {
            assert_eq!(path, Path::new("/r/scan/Fourier · 20 slices.nxs"));
            Ok(json!({"volume": {"shape": [20, 8, 8]}}))
        };
        let line = json!({"id": "j.4-reconstruct", "publish": true});
        let output = json!({
            "value": {"type": "files", "paths": ["/r/scan/Fourier · 20 slices.nxs"],
                "made": {"run_id": "run-1", "key": "ab12", "took": 38000}},
            "info": {"summary": {"method": "fourier"}, "arrays": {"x": {"type": "npy", "artifact": "a"}}},
            "manifest": {"operation": "reconstruct", "inputs": [{"type": "member", "handle": "j.2-align", "member": "scan"}]},
        });
        let result = published(&line, &output, &stored).unwrap();
        assert_eq!(result["line"], "j.4-reconstruct");
        assert_eq!(result["type"], "dataset");
        assert_eq!(result["product"], "reconstruction");
        assert_eq!(result["method"], "fourier");
        assert_eq!(result["arrays"]["volume"]["shape"], json!([20, 8, 8]));
        // The executor's record of what made it travels with the result.
        assert_eq!(result["made"]["key"], "ab12");
        assert!(result["info"].get("arrays").is_none());
        assert_eq!(
            result["manifest"]["inputs"][0],
            json!({"request": "j.2-align", "output": "scan"})
        );
        let tiffs = json!({"value": {"type": "files", "paths": ["/r/scan/a.tif", "/r/scan/a.json"]}, "info": {}, "manifest": {}});
        let result = published(&line, &tiffs, &stored).unwrap();
        assert_eq!(result["type"], "files");
        assert_eq!(result["paths"][1], "/r/scan/a.json");
        assert!(result.get("made").is_none());
        let handle =
            json!({"value": {"type": "reconstruction", "handle": "h"}, "info": {}, "manifest": {}});
        assert!(published(&line, &handle, &stored).is_err());
    }
}
