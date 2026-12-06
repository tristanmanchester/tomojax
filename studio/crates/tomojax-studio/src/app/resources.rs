//! Resource choices are scoped to an operation on this connection.
use super::*;
use rune::{TextEdit, Tx};
use studio_core::{
    connection::Profile,
    resources::{Resources, Site, parse_slurm_gb, slurm_gb},
};

#[derive(Default)]
pub(crate) struct ResourceChoices {
    pub site: Option<Site>,
    /// The saved connection's job launcher, before its worker reports one.
    pub launcher: Option<&'static str>,
    pub defaults: Vec<String>,
    pub session: Vec<String>,
    pub changing_session: bool,
    pub drafts: BTreeMap<String, Resources>,
    pub editor: ResourceForm,
}

#[derive(Clone)]
pub(crate) enum Target {
    Job(String),
    Session,
}

#[derive(Default)]
pub(crate) struct ResourceForm {
    pub error: Option<String>,
    pub target: Option<Target>,
    pub partition: Option<String>,
    pub device: Option<String>,
    gpu_type: Option<String>,
    pub fields: [TextEdit; 5],
}

impl ResourceForm {
    pub fn new(target: Target, r: &Resources) -> Self {
        let number = |n: Option<u64>| n.map(|v| v.to_string()).unwrap_or_default();
        Self {
            error: None,
            target: Some(target),
            partition: r.partition.clone(),
            device: r.device.clone(),
            gpu_type: r.gpu_type.clone(),
            fields: [
                number(r.gpus.map(u64::from)),
                number(r.cores.map(u64::from)),
                r.memory_mib.map(slurm_gb).unwrap_or_default(),
                r.time_minutes.map(hours).unwrap_or_default(),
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
                .map_err(|_| format!("Enter {label} as a whole number."))
        }
        Ok(Resources {
            partition: self.partition.clone(),
            device: self.device.clone(),
            gpu_type: self.gpu_type.clone(),
            gpus: number(&self.fields[0], "the number of GPUs")?,
            cores: number(&self.fields[1], "the number of CPU cores")?,
            memory_mib: parse_slurm_gb(&self.fields[2].text).map_err(|e| e.to_string())?,
            time_minutes: minutes(&self.fields[3].text)?,
            additional: Resources::parse_additional(&self.fields[4].text)
                .map_err(|e| e.to_string())?,
        })
    }
}

/// A time limit in hours as the form shows it: 90 minutes is "1.5", 2 hours "2".
fn hours(minutes: u32) -> String {
    format!("{:.2}", f64::from(minutes) / 60.)
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_owned()
}

/// The time limit typed in hours, as whole minutes for Slurm.
fn minutes(text: &str) -> Result<Option<u32>, String> {
    let text = text.trim();
    if text.is_empty() {
        return Ok(None);
    }
    match text.parse::<f64>() {
        Ok(h) if h > 0. && h * 60. < f64::from(u32::MAX) => {
            Ok(Some((h * 60.).round().max(1.) as u32))
        }
        _ => Err("Enter the time limit in hours, such as 2 or 0.5.".into()),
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
                        ResultValue::SiteResources {
                            site,
                            defaults,
                            session,
                        } => Ok((site, defaults, session)),
                        _ => Err("The connection did not report the site's resources.".into()),
                    }),
            )
        });
    }
    pub(super) fn accept_resources(
        &mut self,
        result: Result<(Site, Vec<String>, Vec<String>), String>,
    ) {
        match result {
            Ok((site, defaults, session)) => {
                self.resources.session = session;
                if let Some(name) = self.remote_project()
                    && let Err(error) = Profile::load(name).and_then(|p| p.save_site(name, &site))
                {
                    self.model.error = Some(error.to_string());
                }
                self.resources.site = Some(site);
                self.resources.defaults = defaults;
            }
            Err(error) => {
                self.model.error = Some(format!(
                    "Studio could not check the site's resources. {error}"
                ))
            }
        }
    }

    pub(crate) fn job_resources(&self, operation: &str) -> Result<Option<Resources>, String> {
        let launcher = self.launcher().or(self.resources.launcher);
        if !matches!(launcher, Some("slurm" | "process"))
            || matches!(operation, "inspect" | "open" | "plan" | "export_array")
        {
            return Ok(None);
        }
        let Some(site) = &self.resources.site else {
            return if launcher == Some("slurm") {
                Err("Checking the site's Slurm partitions…".into())
            } else {
                Ok(None)
            };
        };
        if site.partitions.is_none() && site.devices.len() < 2 {
            return Ok(None);
        }
        let connection = self.remote_project().unwrap_or("local");
        let chosen = self.resources.drafts.get(operation).or_else(|| {
            self.preferences
                .job_resources
                .get(connection)?
                .get(operation)
        });
        // Nobody chose and the connection sets no job options: what the site offers, with
        // the memory TomoJAX's plan asks for. An export only copies, so it takes the defaults.
        let r = match chosen {
            Some(r) => r.clone(),
            None if self.resources.defaults.is_empty() && operation != "export" => site
                .recommend(
                    None,
                    // The partition the session's launcher names, as written.
                    Resources::from_options(
                        &studio_core::resources::SessionLauncher::parse(&self.resources.session)
                            .resource_options,
                    )
                    .ok()
                    .and_then(|r| r.partition)
                    .as_deref(),
                )
                .unwrap_or_default(),
            None => Resources::default(),
        };
        site.resolve(&self.resources.defaults, &r)
            .map(Some)
            .map_err(|e| e.to_string())
    }
    pub(crate) fn resolve_resources(&self, request: &Resources) -> Result<Resources, String> {
        self.resolve_on_site(request)
            .ok_or("Checking the site's resources…")?
            .map_err(|e| e.to_string())
    }

    /// The amount in the form the site refuses, so the form can mark its field.
    pub(crate) fn refused_amount(
        &self,
        request: &Resources,
    ) -> Option<studio_core::resources::Amount> {
        studio_core::resources::refused_amount(&self.resolve_on_site(request)?.err()?)
    }

    fn resolve_on_site(&self, request: &Resources) -> Option<std::io::Result<Resources>> {
        let defaults = if matches!(self.resources.editor.target, Some(Target::Session)) {
            studio_core::resources::SessionLauncher::parse(&self.resources.session).resource_options
        } else {
            self.resources.defaults.clone()
        };
        Some(self.resources.site.as_ref()?.resolve(&defaults, request))
    }

    /// What the interactive session asked its launcher for, when it was started with resources.
    fn session_resources(&self) -> Option<Resources> {
        let options = studio_core::resources::SessionLauncher::parse(&self.resources.session)
            .resource_options;
        if options.is_empty() {
            return None;
        }
        self.resources
            .site
            .as_ref()?
            .resolve(&options, &Default::default())
            .ok()
    }

    /// The interactive session's resources as the resource picker words them.
    pub(crate) fn session_summary(&self) -> Option<String> {
        self.session_resources().map(|r| r.summary())
    }

    /// A few words for the location chip: the session's partition and whether it has GPUs.
    pub(crate) fn session_partition(&self) -> Option<String> {
        let r = self.session_resources()?;
        let partition = r.partition?;
        Some(match r.gpus {
            Some(0) | None => format!("{partition} · CPU"),
            Some(n) => format!("{partition} · {n} GPU"),
        })
    }

    pub(crate) fn edit_session_resources(&mut self) {
        let Some(site) = &self.resources.site else {
            return;
        };
        let defaults = studio_core::resources::SessionLauncher::parse(&self.resources.session)
            .resource_options;
        let plan = if defaults.is_empty() {
            site.interactive_session()
        } else {
            site.resolve(&defaults, &Default::default())
        };
        match plan {
            Ok(r) => self.resources.editor = ResourceForm::new(Target::Session, &r),
            Err(e) => {
                self.resources.editor = ResourceForm::new(Target::Session, &Default::default());
                self.resources.editor.error = Some(e.to_string());
            }
        }
    }

    fn change_session(&mut self, request: Resources) -> Result<(), String> {
        let name = self
            .remote_project()
            .ok_or("Connect to a Slurm site first.")?
            .to_owned();
        let profile = Profile::load(&name).map_err(|e| e.to_string())?;
        let files = self
            .file_reads()
            .ok_or("Reconnect to change session resources.")?;
        self.resources.changing_session = true;
        self.spawn_local(None, move |_| {
            LocalEvent::SessionAllocation(
                files
                    .request(json!({"type":"set_session_resources","resources":request}))
                    .and_then(|response| {
                        let ResultValue::SessionAllocation { session, .. } = response else {
                            return Err(
                                "The session did not confirm its restart. Check the connection, then restart the session again."
                                    .into(),
                            );
                        };
                        let saved = profile.save_session(&name, &session).map_err(|e| {
                            format!(
                                "The session restarted with the new resources, but Studio could not remember them for next time. {e}"
                            )
                        });
                        Ok((session, saved))
                    }),
            )
        });
        Ok(())
    }
    pub(super) fn session_changed(
        &mut self,
        result: Result<(Vec<String>, Result<(), String>), String>,
    ) {
        self.resources.changing_session = false;
        match result {
            Ok((session, saved)) => {
                self.resources.session = session;
                self.resources.editor.target = None;
                self.files.panel = files::Panel::Closed;
                if let Err(e) = saved {
                    self.model.error = Some(e);
                }
            }
            Err(e) if matches!(self.resources.editor.target, Some(Target::Session)) => {
                self.resources.editor.error = Some(e);
            }
            Err(e) => self.model.error = Some(e),
        }
    }

    pub(crate) fn edit_job_resources(&mut self, operation: &str) {
        let r = self
            .job_resources(operation)
            .ok()
            .flatten()
            .unwrap_or_default();
        self.resources.editor = ResourceForm::new(Target::Job(operation.into()), &r);
    }
    pub(crate) fn choose_partition(&mut self, name: String) {
        let form = &self.resources.editor;
        let Some(op) = form.target.clone() else {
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
            Ok(plan) => self.resources.editor = ResourceForm::new(op, &plan),
            Err(e) => self.resources.editor.error = Some(e.to_string()),
        }
    }
    pub(crate) fn confirm_resources(&mut self, tx: &mut Tx) {
        self.resources.editor.error = None;
        let form = &self.resources.editor;
        let Some(op) = form.target.clone() else {
            return;
        };
        match form.request().and_then(|r| self.resolve_resources(&r)) {
            Ok(r) => match op {
                Target::Job(operation) => {
                    let (_, ready, action) = self.queue_action(&operation);
                    self.resources.drafts.insert(operation, r);
                    self.resources.editor.target = None;
                    if ready && self.active_series().is_none() {
                        self.dispatch(action, tx);
                    }
                }
                Target::Session => {
                    if let Err(e) = self.change_session(r) {
                        self.resources.editor.error = Some(e);
                    }
                }
            },
            Err(e) => self.resources.editor.error = Some(e),
        }
    }
}

#[cfg(test)]
mod time_tests {
    #[test]
    fn the_time_limit_reads_in_hours() {
        assert_eq!(super::hours(120), "2");
        assert_eq!(super::hours(90), "1.5");
        assert_eq!(super::hours(100), "1.67");
        assert_eq!(super::minutes("1.67"), Ok(Some(100)));
        assert_eq!(super::minutes("0.05"), Ok(Some(3)));
        assert_eq!(super::minutes(" "), Ok(None));
        assert!(super::minutes("two").is_err() && super::minutes("0").is_err());
    }
}
