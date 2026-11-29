//! Resource choices are scoped to an operation on this connection.
use super::*;
use rune::TextEdit;
use studio_core::{
    connection::Profile,
    resources::{Resources, Site},
};

#[derive(Default)]
pub(crate) struct ResourceChoices {
    pub site: Option<Site>,
    pub defaults: Vec<String>,
    pub drafts: BTreeMap<String, Resources>,
    pub editor: ResourceForm,
}

#[derive(Default)]
pub(crate) struct ResourceForm {
    pub operation: Option<String>,
    pub partition: Option<String>,
    pub device: Option<String>,
    pub fields: [TextEdit; 5],
}

impl ResourceForm {
    pub fn new(operation: &str, r: &Resources) -> Self {
        let number = |n: Option<u64>| n.map(|v| v.to_string()).unwrap_or_default();
        Self {
            operation: Some(operation.into()),
            partition: r.partition.clone(),
            device: r.device.clone(),
            fields: [
                number(r.gpus.map(u64::from)),
                number(r.cores.map(u64::from)),
                number(r.memory_mib),
                number(r.time_minutes.map(u64::from)),
                r.additional_text(),
            ]
            .map(TextEdit::new),
        }
    }
    pub fn request(&self) -> Result<Resources, String> {
        fn number<T: std::str::FromStr>(edit: &TextEdit, label: &str) -> Result<Option<T>, String> {
            let text = edit.text.trim();
            if text.is_empty() {
                return Ok(None);
            }
            text.parse()
                .map(Some)
                .map_err(|_| format!("Enter a whole number for {label}."))
        }
        Ok(Resources {
            partition: self.partition.clone(),
            device: self.device.clone(),
            gpus: number(&self.fields[0], "GPUs")?,
            cores: number(&self.fields[1], "CPU cores")?,
            memory_mib: number(&self.fields[2], "memory")?,
            time_minutes: number(&self.fields[3], "time")?,
            additional: Resources::parse_additional(&self.fields[4].text)
                .map_err(|e| e.to_string())?,
        })
    }
}

impl AppState {
    pub(super) fn refresh_resources(&mut self, ready: &crate::protocol::Ready) {
        let crate::protocol::Peer::Worker { jobs, .. } = &ready.peer else {
            return;
        };
        if !matches!(jobs.as_str(), Some("slurm" | "process"))
            || !ready.capabilities.iter().any(|s| s == "site_resources")
        {
            return;
        }
        let engine = self
            .engine
            .owner()
            .and_then(|o| o.engine())
            .or_else(|| self.engine.as_ref());
        let Some(files) = engine.map(Engine::files) else {
            return;
        };
        self.spawn_local(None, move |_| {
            LocalEvent::Resources(
                files
                    .request(json!({"type":"site_resources"}))
                    .and_then(|r| match r {
                        ResultValue::SiteResources { site, defaults } => Ok((site, defaults)),
                        _ => Err("The worker did not return the site's resources.".into()),
                    }),
            )
        });
    }
    pub(super) fn accept_resources(&mut self, result: Result<(Site, Vec<String>), String>) {
        match result {
            Ok((site, defaults)) => {
                if let Some(name) = self.remote_project()
                    && let Err(error) = Profile::cache_site(name, &site)
                {
                    self.model.error = Some(error.to_string());
                }
                self.resources.site = Some(site);
                self.resources.defaults = defaults;
            }
            Err(error) => {
                self.model.error = Some(format!("Could not check available resources: {error}"))
            }
        }
    }

    pub(crate) fn job_resources(&self, operation: &str) -> Result<Option<Resources>, String> {
        if !matches!(self.launcher(), Some("slurm" | "process"))
            || matches!(operation, "inspect" | "open" | "plan" | "export_array")
        {
            return Ok(None);
        }
        let Some(site) = &self.resources.site else {
            return if self.launcher() == Some("slurm") {
                Err("Checking the site's Slurm partitions…".into())
            } else {
                Ok(None)
            };
        };
        if site.partitions.is_none() && site.devices.len() < 2 {
            return Ok(None);
        }
        let connection = self.remote_project().unwrap_or("local");
        let r = self
            .resources
            .drafts
            .get(operation)
            .or_else(|| {
                self.preferences
                    .job_resources
                    .get(connection)?
                    .get(operation)
            })
            .cloned()
            .unwrap_or_default();
        self.resolve_resources(&r).map(Some)
    }
    pub(crate) fn resolve_resources(&self, request: &Resources) -> Result<Resources, String> {
        self.resources
            .site
            .as_ref()
            .ok_or("Checking the site's resources…")?
            .resolve(&self.resources.defaults, request)
            .map_err(|e| e.to_string())
    }
    pub(crate) fn edit_job_resources(&mut self, operation: &str) {
        let r = self
            .job_resources(operation)
            .ok()
            .flatten()
            .unwrap_or_default();
        self.resources.editor = ResourceForm::new(operation, &r);
    }
    pub(crate) fn choose_partition(&mut self, name: String) {
        let form = &self.resources.editor;
        let Some(op) = form.operation.clone() else {
            return;
        };
        let r = Resources {
            partition: Some(name),
            ..Default::default()
        };
        // A partition change starts with its own allowances and limits.
        let Some(site) = &self.resources.site else {
            return;
        };
        match site.resolve(&[], &r) {
            Ok(plan) => self.resources.editor = ResourceForm::new(&op, &plan),
            Err(e) => self.model.error = Some(e.to_string()),
        }
    }
    pub(crate) fn apply_job_resources(&mut self) {
        let form = &self.resources.editor;
        let Some(op) = form.operation.clone() else {
            return;
        };
        match form.request().and_then(|r| self.resolve_resources(&r)) {
            Ok(r) => {
                self.resources.drafts.insert(op, r);
                self.resources.editor.operation = None;
            }
            Err(e) => self.model.error = Some(e),
        }
    }
}
