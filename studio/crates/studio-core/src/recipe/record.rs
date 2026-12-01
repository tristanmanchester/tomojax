//! What made a result, kept with it, and the key that says whether it already exists.
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use super::run::Extent;

/// One step a result went through: its operation, the way it was done, and that way's
/// settings (null when the way skipped the step).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MadeStep {
    pub operation: String,
    pub way: String,
    pub settings: Value,
}

/// The scan a result was made from, as it was read.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Source {
    pub path: String,
    pub name: String,
    /// How the scan was opened: its geometry, flats and darks, a pinned centre.
    #[serde(default)]
    pub open: Value,
}

/// A result's record, as the worker writes it into the result file (`files.made`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub run_id: String,
    pub steps: Vec<MadeStep>,
    pub extent: Extent,
    pub source: Source,
    /// What the run found: centre, shifts, tilt, by the line that found them.
    #[serde(default)]
    pub found: Value,
    #[serde(default)]
    pub versions: Value,
    #[serde(default)]
    pub devices: Vec<String>,
    #[serde(default)]
    pub resources: Option<crate::resources::Resources>,
    #[serde(default)]
    pub started: Option<u64>,
    /// Milliseconds the run took.
    #[serde(default)]
    pub took: Option<u64>,
}

impl Record {
    /// The key of the result this record describes.
    pub fn key(&self) -> String {
        let done: Vec<MadeStep> = self
            .steps
            .iter()
            .filter(|s| !s.settings.is_null())
            .cloned()
            .collect();
        key(&self.source, &done, self.extent)
    }
}

/// A result's key: the scan as read, the settings of every step that ran, and the extent.
/// Way and result names, the run and the time are not part of it, so asking again for a
/// result that exists finds it.
pub fn key(source: &Source, steps: &[MadeStep], extent: Extent) -> String {
    let steps: Vec<Value> = steps
        .iter()
        .map(|s| serde_json::json!([s.operation, canonical(&s.settings)]))
        .collect();
    let identity = serde_json::json!({
        "path": source.path,
        "open": canonical(&source.open),
        "steps": steps,
        "extent": extent.slices(),
    });
    let digest = Sha256::digest(identity.to_string().as_bytes());
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// Settings with keys in order and unset (null) fields dropped, as `recipe::same` compares
/// them.
fn canonical(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = Map::new();
            for k in keys {
                if !map[k].is_null() {
                    out.insert(k.clone(), canonical(&map[k]));
                }
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonical).collect()),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn step(op: &str, way: &str, settings: Value) -> MadeStep {
        MadeStep {
            operation: op.into(),
            way: way.into(),
            settings,
        }
    }

    #[test]
    fn a_key_names_what_was_made_not_what_it_was_called() {
        let source = Source {
            path: "/dls/k11/k11-52567.nxs".into(),
            name: "k11-52567".into(),
            open: json!({"kind": "frames"}),
        };
        let a = [
            step("align", "Centre only", json!({"fit": "center"})),
            step(
                "reconstruct",
                "Fourier",
                json!({"method": "fourier", "filter": null}),
            ),
        ];
        let renamed = [
            step("align", "Centre", json!({"fit": "center"})),
            step("reconstruct", "Fast", json!({"method": "fourier"})),
        ];
        let middle = Extent::Middle { count: 20 };
        assert_eq!(key(&source, &a, middle), key(&source, &renamed, middle));
        assert_ne!(key(&source, &a, middle), key(&source, &a, Extent::Whole));
        let stopped = &a[..1];
        assert_ne!(key(&source, &a, middle), key(&source, stopped, middle));
        let other = Source {
            open: json!({"kind": "frames", "geometry": {"center": 1281.4}}),
            ..source.clone()
        };
        assert_ne!(key(&source, &a, middle), key(&other, &a, middle));
    }
}
