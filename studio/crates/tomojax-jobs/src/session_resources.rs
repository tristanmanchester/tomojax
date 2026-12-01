//! Keep a site's srun launcher flags when changing an interactive allocation.
use crate::resources::{Resources, Site};
use std::{io, path::Path};

pub struct SessionLauncher {
    pub resource_options: Vec<String>,
    prefix: Vec<String>,
}

impl SessionLauncher {
    pub fn is_srun(command: &[String]) -> bool {
        command
            .first()
            .and_then(|p| Path::new(p).file_name())
            .is_some_and(|p| p == "srun")
    }
    pub fn parse(command: &[String]) -> Self {
        let managed = Self::is_srun(command);
        let mut resource_options = Vec::new();
        let mut prefix = vec![if managed {
            command[0].clone()
        } else {
            "srun".into()
        }];
        if managed {
            let mut args = command[1..].iter();
            while let Some(word) = args.next() {
                if word == "--" {
                    prefix.push(word.clone());
                    prefix.extend(args.cloned());
                    break;
                }
                let (key, value) = crate::slurm::option_parts(word);
                if crate::slurm::resource_name(key).is_some() {
                    resource_options.push(word.clone());
                    if value.is_none()
                        && let Some(value) = args.next()
                    {
                        resource_options.push(value.clone());
                    }
                } else {
                    prefix.push(word.clone());
                }
            }
        } else {
            prefix.push("--unbuffered".into());
        }
        Self {
            prefix,
            resource_options,
        }
    }

    pub fn cpu_only(&self) -> io::Result<bool> {
        let resources = Resources::from_options(&self.resource_options)?;
        Ok(resources.gpus.unwrap_or(0) == 0
            && !resources
                .additional
                .iter()
                .any(|option| option.starts_with("--gres=") && option.contains("gpu")))
    }

    pub fn command(&self, r: &Resources) -> Vec<String> {
        self.prefix[..1]
            .iter()
            .cloned()
            .chain(r.arguments())
            .chain(self.prefix[1..].iter().cloned())
            .collect()
    }
}

impl Site {
    /// The session Studio asks for the first time a setting is tried: a small share of one
    /// GPU node where the site has GPUs (at most 8 cores and 32 GB, for two hours or the
    /// partition's limit), otherwise the same on CPU.
    pub fn interactive_session(&self) -> io::Result<Resources> {
        let mut r = self.recommend(None, None).ok_or_else(|| {
            io::Error::other("Your account has no Slurm partition that can run the session.")
        })?;
        r.cores = r.cores.map(|c| c.min(8));
        r.memory_mib = r.memory_mib.map(|m| m.min(32 << 10));
        let limit = self
            .partitions
            .iter()
            .flatten()
            .find(|p| Some(&p.name) == r.partition.as_ref())
            .and_then(|p| p.max_minutes)
            .unwrap_or(u32::MAX);
        r.time_minutes = Some(120.min(limit));
        self.resolve(&[], &r)
    }
}
