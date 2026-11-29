//! Probe once per worker transport. Reading data-host files never waits for Slurm discovery.
use super::{connection::Session, tools::query};
use anyhow::Result;
use serde_json::{Value, json};
use std::sync::{Arc, OnceLock};
use studio_core::{connection::Profile, resources::Site};
use tokio::sync::watch;

#[derive(Default)]
pub(super) struct Inventory(OnceLock<watch::Receiver<Option<Value>>>);

impl Inventory {
    pub fn refresh(&self, name: &str, worker: &Value, session: &Arc<Session>) {
        if !matches!(worker["jobs"].as_str(), Some("slurm" | "process"))
            || !worker["capabilities"]
                .as_array()
                .is_some_and(|c| c.iter().any(|v| v == "site_resources"))
        {
            return;
        }
        self.0.get_or_init(|| {
            let (tx, rx) = watch::channel(None);
            let session = Arc::clone(session);
            let name = name.to_owned();
            tokio::spawn(async move {
                let result = discover(&session, &name)
                    .await
                    .unwrap_or_else(|error| json!({"site_error":error.to_string()}));
                tx.send_replace(Some(result));
            });
            rx
        });
    }

    pub async fn report(&self, report: &mut Value) {
        if let Some(mut rx) = self.0.get().cloned()
            && let Ok(row) = rx.wait_for(Option::is_some).await
            && let Some(fields) = row.as_ref().and_then(Value::as_object)
        {
            for (key, value) in fields {
                report[key] = value.clone();
            }
        }
    }
}

async fn discover(session: &Session, name: &str) -> Result<Value> {
    let profile = Profile::load(name);
    let inventory = query(session, json!({"type":"site_resources"})).await?;
    let site: Site = serde_json::from_value(inventory["site"].clone())?;
    let mut fields = json!({"site":site, "job_defaults":inventory["job_defaults"],
        "session_resources":inventory["session_resources"]});
    if name != "local"
        && let Err(e) = profile.and_then(|profile| profile.save_site(name, &site))
    {
        fields["site_cache_error"] = json!(e.to_string());
    }
    Ok(fields)
}
