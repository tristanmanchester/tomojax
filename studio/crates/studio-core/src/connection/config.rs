use std::{collections::BTreeMap, env, fs, path::PathBuf};

use serde::{Deserialize, Serialize};

use super::Failure;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Jobs {
    Inline,
    Process,
    Slurm,
}

impl Jobs {
    /// The launcher's name, as the worker's `--jobs` takes it.
    fn name(self) -> &'static str {
        match self {
            Jobs::Inline => "inline",
            Jobs::Process => "process",
            Jobs::Slurm => "slurm",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Profile {
    ssh: Vec<String>,
    pub(super) session: Option<String>,
    pub(super) python: Option<String>,
    pub(super) jobs: Option<Jobs>,
    pub(super) sbatch: Option<String>,
    pub results: Option<String>,
    /// Where Studio installs TomoJAX environments on the first host; home by default.
    pub envs: Option<String>,
    pub site: Option<crate::resources::Site>,
}

impl Profile {
    /// Whether a running connection made from `self` already runs as `other` says: the
    /// same hosts, interpreter, session launcher, job launcher and job options. The
    /// remembered site resources and the default results folder do not change it.
    pub fn same_session(&self, other: &Self) -> bool {
        (
            &self.ssh,
            &self.session,
            &self.python,
            &self.jobs,
            &self.sbatch,
        ) == (
            &other.ssh,
            &other.session,
            &other.python,
            &other.jobs,
            &other.sbatch,
        )
    }

    pub fn load(name: &str) -> Result<Self, Failure> {
        if name == "local" {
            return Ok(Self {
                python: env::var("TOMOJAX_STUDIO_PYTHON").ok(),
                ..Self::default()
            });
        }
        let profile = Self::find(name)?
            .ok_or_else(|| Failure::blocked(format!("No connection named {name:?}")))?;
        profile.validate()?;
        Ok(profile)
    }

    /// The saved connection `name` as written, or none when there is no such connection.
    pub fn find(name: &str) -> Result<Option<Self>, Failure> {
        Ok(Self::catalog()?.remove(name))
    }

    fn config_path() -> Result<PathBuf, Failure> {
        let root = env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
            .ok_or_else(|| {
                Failure::blocked("Studio found no settings folder to keep connections in")
            })?;
        Ok(root.join("tomojax/connections.toml"))
    }

    pub fn catalog() -> Result<BTreeMap<String, Self>, Failure> {
        let path = Self::config_path()?;
        let contents = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
            Err(e) => return Err(e.into()),
        };
        toml::from_str(&contents).map_err(|e| {
            Failure::blocked(format!(
                "Studio couldn't read the saved connections in {}. Fix the file, or move it \
                 aside to start again. {e}",
                path.display()
            ))
        })
    }

    pub(super) fn validate(&self) -> Result<(), Failure> {
        if self.ssh.len() > 2
            || self.ssh.iter().any(|h| {
                h.is_empty()
                    || h.starts_with('-')
                    || h.chars().any(|c| c.is_control() || c.is_whitespace())
            })
        {
            return Err(Failure::blocked(
                "A connection has at most two SSH hosts: a gateway and the computer",
            ));
        }
        Ok(())
    }

    /// Use the host as the display name. Accounts and routes to the same host
    /// keep separate entries, and an existing advanced profile is never overwritten.
    pub fn suggested_name(&self, catalog: &BTreeMap<String, Self>) -> Result<String, Failure> {
        let host = self
            .ssh
            .last()
            .ok_or_else(|| Failure::blocked("Enter a computer address"))?;
        let base = host.rsplit('@').next().unwrap_or(host);
        for index in 1.. {
            let name = if index == 1 {
                base.to_owned()
            } else {
                format!("{base} ({index})")
            };
            if name != "local" && !catalog.contains_key(&name) {
                return Ok(name);
            }
        }
        unreachable!()
    }

    /// Save one entry under a lock. An editor opened before another edit to
    /// this entry must reload it before replacing it.
    pub fn save(name: &str, prior: Option<&Profile>, entry: &Profile) -> Result<(), Failure> {
        if name.trim().is_empty() || name == "local" {
            return Err(Failure::blocked(
                "Choose a connection name other than local",
            ));
        }
        entry.validate()?;
        let table = toml::to_string(entry)
            .map_err(|e| Failure::blocked(e.to_string()))?
            .parse::<toml_edit::DocumentMut>()
            .map_err(|e| Failure::blocked(e.to_string()))?
            .into_table();
        Self::edit(name, prior, |doc| {
            doc[name] = toml_edit::Item::Table(table);
        })
    }

    /// Forget one entry, under the same lock and staleness check as saving it.
    pub fn remove(name: &str, prior: &Profile) -> Result<(), Failure> {
        Self::edit(name, Some(prior), |doc| {
            doc.remove(name);
        })
    }

    fn edit(
        name: &str,
        prior: Option<&Profile>,
        change: impl FnOnce(&mut toml_edit::DocumentMut),
    ) -> Result<(), Failure> {
        let path = Self::config_path()?;
        let parent = path
            .parent()
            .ok_or_else(|| Failure::blocked("Missing settings directory"))?;
        fs::create_dir_all(parent)?;
        let lock = fs::File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path.with_extension("lock"))?;
        lock.lock()?;
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(e.into()),
        };
        let mut doc = text
            .parse::<toml_edit::DocumentMut>()
            .map_err(|e| Failure::blocked(e.to_string()))?;
        let catalog: BTreeMap<String, Self> =
            toml::from_str(&text).map_err(|e| Failure::blocked(e.to_string()))?;
        if catalog.get(name) != prior {
            return Err(Failure::blocked(
                "This connection has changed. Reopen it before saving.",
            ));
        }
        change(&mut doc);
        crate::write_atomically(&path, doc.to_string().as_bytes())?;
        Ok(())
    }

    pub fn save_session(&self, name: &str, command: &[String]) -> Result<(), Failure> {
        let mut entry = self.clone();
        entry.session = Some(
            shlex::try_join(command.iter().map(String::as_str))
                .map_err(|e| Failure::blocked(e.to_string()))?,
        );
        Self::save(name, Some(self), &entry)
    }

    pub fn save_site(&self, name: &str, site: &crate::resources::Site) -> Result<(), Failure> {
        if self.site.as_ref() == Some(site) {
            return Ok(());
        }
        let mut entry = self.clone();
        entry.site = Some(site.clone());
        Self::save(name, Some(self), &entry)
    }

    pub fn job_defaults(&self) -> Result<Vec<String>, Failure> {
        shlex::split(self.sbatch.as_deref().unwrap_or("")).ok_or_else(|| {
            Failure::blocked(
                "The job options have a quote that is never closed. Close it in the \
                     connection's settings.",
            )
        })
    }

    pub fn python(&self) -> Option<&str> {
        self.python.as_deref()
    }
    /// How this connection runs jobs, as the worker names its launcher.
    pub fn launcher(&self) -> Option<&'static str> {
        self.jobs.map(Jobs::name)
    }
    /// The interactive session's launcher command, as the worker runs it.
    pub fn session_command(&self) -> Vec<String> {
        self.session
            .as_deref()
            .and_then(shlex::split)
            .unwrap_or_default()
    }
    pub fn set_python(&mut self, python: String) {
        self.python = (!python.is_empty()).then_some(python);
    }
    pub fn hops(&self) -> &[String] {
        &self.ssh
    }

    /// The worker's arguments. A Slurm connection without a session command asks for one
    /// sized from the partitions it found; before it has looked, for one modest core.
    pub(super) fn worker_args(&self) -> Result<Vec<String>, Failure> {
        let jobs = self
            .jobs
            .unwrap_or(if self.ssh.is_empty() {
                Jobs::Inline
            } else {
                Jobs::Process
            })
            .name();
        let mut args = vec![
            "serve".into(),
            "--jobs".into(),
            jobs.into(),
            "--idle-exit".into(),
            "120".into(),
        ];
        let session = match (&self.session, &self.site) {
            (Some(session), _) => Some(session.clone()),
            (None, _) if jobs != "slurm" => None,
            (None, Some(site)) if site.partitions.is_some() => {
                let request = site
                    .interactive_session()
                    .map(|r| r.arguments())
                    .and_then(|args| {
                        shlex::try_join(args.iter().map(String::as_str))
                            .map_err(std::io::Error::other)
                    })
                    .map_err(|e| {
                        Failure::blocked(format!(
                            "Studio couldn't choose what to ask Slurm for to run the session: \
                             {e} Set the session command in the connection's settings."
                        ))
                    })?;
                Some(format!("srun --unbuffered {request}"))
            }
            (None, _) => Some("srun --unbuffered --cpus-per-task=1 --mem=2048M".into()),
        };
        for (flag, value) in [
            ("--sbatch", &self.sbatch),
            ("--session", &session),
            ("--results", &self.results),
            ("--python", &self.python),
        ] {
            if let Some(value) = value {
                args.extend([flag.to_owned(), value.clone()]);
            }
        }
        Ok(args)
    }
}

#[cfg(test)]
mod session_tests {
    use super::Profile;

    #[test]
    fn a_slurm_session_studio_cannot_size_is_an_error_that_says_what_to_set() {
        let profile = |site: serde_json::Value| -> Profile {
            serde_json::from_value(
                serde_json::json!({"ssh": ["host"], "jobs": "slurm", "site": site}),
            )
            .unwrap()
        };
        let error = profile(serde_json::json!({"partitions": []}))
            .worker_args()
            .unwrap_err()
            .to_string();
        assert!(error.contains("no Slurm partition"), "{error}");
        assert!(error.contains("Set the session command"), "{error}");
        // Before Studio has looked at the partitions, the session asks for one core.
        let args = profile(serde_json::json!({})).worker_args().unwrap();
        assert!(
            args.contains(&"srun --unbuffered --cpus-per-task=1 --mem=2048M".to_owned()),
            "{args:?}"
        );
    }

    #[test]
    fn a_connection_names_its_launcher_and_session_command() {
        let profile: Profile = serde_json::from_value(serde_json::json!({
            "ssh": ["gateway", "host"],
            "jobs": "slurm",
            "session": "srun -p k11 -c 4 --mem=16G -t 2:00:00 -J tj-session -u",
        }))
        .unwrap();
        assert_eq!(profile.launcher(), Some("slurm"));
        assert_eq!(
            profile.session_command(),
            [
                "srun",
                "-p",
                "k11",
                "-c",
                "4",
                "--mem=16G",
                "-t",
                "2:00:00",
                "-J",
                "tj-session",
                "-u"
            ]
        );
    }

    #[test]
    fn a_new_interpreter_changes_the_running_session_and_a_results_folder_does_not() {
        let base: Profile = serde_json::from_value(serde_json::json!({
            "ssh": ["gateway", "host"],
            "python": "/env/rc12/bin/python",
            "jobs": "slurm",
            "session": "srun -p k11 -u",
            "results": "/visit/processing",
        }))
        .unwrap();
        let mut moved = base.clone();
        moved.results = Some("/visit/other".into());
        assert!(base.same_session(&moved));
        for change in [
            serde_json::json!({"python": "/env/rc13/bin/python"}),
            serde_json::json!({"session": "srun -p k11 --gres=gpu:1 -u"}),
            serde_json::json!({"sbatch": "-p k11 -t 1:00:00"}),
            serde_json::json!({"jobs": "process"}),
        ] {
            let mut value = serde_json::to_value(&base).unwrap();
            value
                .as_object_mut()
                .unwrap()
                .extend(change.as_object().unwrap().clone());
            let changed: Profile = serde_json::from_value(value).unwrap();
            assert!(!base.same_session(&changed), "{change}");
        }
    }
}
