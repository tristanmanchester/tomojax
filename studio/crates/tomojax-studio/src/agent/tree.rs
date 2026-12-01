//! What is on screen, as an agent reads it: the accessibility tree a screen reader gets, one
//! line per control or text, indented by nesting, with the key that acts on it.
use serde_json::Value;

/// The tree as text. Containers that neither name nor key anything are left out, their
/// contents kept at the container's depth.
pub(crate) fn outline(root: &Value, full: bool) -> String {
    let mut out = String::new();
    line(root, 0, full, &mut out);
    out
}

fn line(node: &Value, depth: usize, full: bool, out: &mut String) {
    let role = node["role"].as_str().unwrap_or("");
    let key = node["key"].as_str();
    let name = node["name"].as_str().filter(|n| !n.trim().is_empty());
    let value = node["value"].as_str().filter(|v| !v.is_empty());
    let actions: Vec<&str> = list(&node["actions"]);
    let shown = key.is_some()
        || name.is_some()
        || value.is_some()
        || !matches!(role, "genericContainer" | "group" | "none" | "unknown" | "")
            && !actions.is_empty();
    let depth = if shown {
        out.push_str(&"  ".repeat(depth));
        out.push_str(role);
        if let Some(key) = key {
            out.push_str(&format!(" [{key}]"));
        } else if actions.contains(&"click") {
            // Acting needs a key; a control without one is a fault to fix in Studio.
            out.push_str(" [no key]");
        }
        if let Some(name) = name {
            out.push_str(&format!(" {}", quote(name, full)));
        }
        if let Some(value) = value.filter(|v| Some(*v) != name) {
            out.push_str(&format!(" value={}", quote(value, full)));
        }
        if let Some(p) = node["placeholder"].as_str() {
            out.push_str(&format!(" hint={}", quote(p, full)));
        }
        if let Some(range) = node["range"]
            .as_array()
            .and_then(|r| r.first())
            .and_then(Value::as_f64)
        {
            out.push_str(&format!(" at={range}"));
        }
        let states: Vec<&str> = list(&node["states"])
            .into_iter()
            .filter(|s| {
                !matches!(
                    *s,
                    "clips" | "live-polite" | "live-assertive" | "unselected"
                )
            })
            .collect();
        if !states.is_empty() {
            out.push_str(&format!(" ({})", states.join(", ")));
        }
        out.push('\n');
        depth + 1
    } else {
        depth
    };
    for child in node["children"].as_array().into_iter().flatten() {
        line(child, depth, full, out);
    }
}

fn list(value: &Value) -> Vec<&str> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect()
}

/// Words as the outline shows them: on one line, shortened to 240 characters unless `full`.
fn quote(text: &str, full: bool) -> String {
    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let short: String = flat
        .chars()
        .take(if full { usize::MAX } else { 240 })
        .collect();
    let cut = if short.len() < flat.len() { "…" } else { "" };
    format!("\"{}{cut}\"", short.replace('"', "\\\""))
}

/// Whether `text` is on screen in a name, value or placeholder, ignoring case and spacing.
pub(crate) fn shows(root: &Value, text: &str) -> bool {
    let wanted = normal(text);
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        for field in ["name", "value", "description"] {
            if node[field]
                .as_str()
                .is_some_and(|t| normal(t).contains(&wanted))
            {
                return true;
            }
        }
        stack.extend(node["children"].as_array().into_iter().flatten());
    }
    false
}

/// The node whose key is `key`, if it is on screen.
pub(crate) fn find<'a>(root: &'a Value, key: &str) -> Option<&'a Value> {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        if node["key"].as_str() == Some(key) {
            return Some(node);
        }
        stack.extend(node["children"].as_array().into_iter().flatten());
    }
    None
}

fn normal(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_outline_names_each_control_by_its_key_and_drops_empty_containers() {
        let tree = json!({"role":"window","name":"TomoJAX Studio","children":[
            {"role":"genericContainer","children":[
                {"role":"button","key":"start-create","name":"Create a project","actions":["click","focus"]},
                {"role":"button","name":"Close","actions":["click"]},
                {"role":"textInput","key":"host","name":"Computer address","value":"wilson","placeholder":"Host name","states":["focused"]},
                {"role":"checkBox","key":"copy","name":"Copy the scan files","states":["unchecked"],"actions":["click"]}
            ]}
        ]});
        assert_eq!(
            outline(&tree, false),
            "window \"TomoJAX Studio\"\n  button [start-create] \"Create a project\"\n  button [no key] \"Close\"\n  textInput [host] \"Computer address\" value=\"wilson\" hint=\"Host name\" (focused)\n  checkBox [copy] \"Copy the scan files\" (unchecked)\n"
        );
        assert!(shows(&tree, "create A  project"));
        assert!(!shows(&tree, "Delete"));
        assert_eq!(find(&tree, "host").unwrap()["value"], "wilson");
    }
}
