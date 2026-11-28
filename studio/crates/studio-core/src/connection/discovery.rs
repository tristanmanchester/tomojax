//! Inspect the data host before starting its executor or requesting an allocation.
use super::{
    Failure, Profile,
    command::{self, quote},
    diagnostics::Stage,
};
use crate::TOMOJAX_VERSION;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    env, fs,
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Duration,
};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Environment {
    pub python: String,
    pub version: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Partition {
    pub name: String,
    pub cpu: bool,
    pub gpu: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Discovery {
    pub platform: String,
    pub home: String,
    pub environment: Option<Environment>,
    pub gpu: bool,
    pub partitions: Option<Vec<Partition>>,
}

impl Discovery {
    pub fn matching_python(&self) -> Option<&str> {
        self.environment
            .as_ref()
            .filter(|e| e.version.as_deref() == Some(TOMOJAX_VERSION))
            .map(|e| e.python.as_str())
    }

    pub fn needs_partition(&self, profile: &Profile) -> bool {
        self.partitions.is_some()
            && matches!(profile.jobs, None | Some(super::config::Jobs::Slurm))
            && (profile.session.is_none() || profile.sbatch.is_none())
    }

    /// Fill only settings for which the user has not supplied a site-specific override.
    pub fn configure(
        &self,
        mut profile: Profile,
        partition: Option<&str>,
        gpu: bool,
    ) -> Result<Profile, Failure> {
        let python = self.matching_python().ok_or_else(|| {
            Failure::blocked(format!(
                "Choose an environment with TomoJAX {TOMOJAX_VERSION}"
            ))
        })?;
        profile.python = Some(python.into());
        profile.results.get_or_insert_with(|| self.home.clone());
        if let Some(partitions) = &self.partitions
            && self.needs_partition(&profile)
        {
            let selected = partitions
                .iter()
                .find(|p| Some(p.name.as_str()) == partition && if gpu { p.gpu } else { p.cpu })
                .ok_or_else(|| {
                    Failure::blocked("Choose an available Slurm partition and resource type.")
                })?;
            let mut options = format!("--partition={}", quote(&selected.name));
            if gpu {
                options.push_str(" --gres=gpu:1");
            }
            profile
                .session
                .get_or_insert_with(|| format!("srun {options} --unbuffered"));
            profile.sbatch.get_or_insert(options);
        }
        if self.partitions.is_some() && profile.jobs.is_none() {
            profile.jobs = Some(super::config::Jobs::Slurm);
        }
        Ok(profile)
    }
}

fn on_path(command: &str) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    env::split_paths(&env::var_os("PATH")?)
        .map(|dir| dir.join(command))
        .find(|path| {
            path.metadata()
                .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        })
}

fn run(cmd: &mut Command) -> Result<command::Output, Failure> {
    command::run_probe(
        cmd,
        Duration::from_secs(45),
        Stage::Local,
        false,
        Stdio::null(),
    )
}

fn launcher_python() -> Option<PathBuf> {
    let file = fs::File::open(on_path("tomojax")?).ok()?;
    let mut line = String::new();
    BufReader::new(file.take(4096)).read_line(&mut line).ok()?;
    let path = Path::new(line.trim_end().strip_prefix("#!")?);
    (path.is_absolute() && path.file_name()?.to_str()?.starts_with("python"))
        .then(|| path.to_owned())
}

fn find_environment(home: &Path, specified: Option<&str>) -> Result<Option<Environment>, Failure> {
    let mut candidates = Vec::new();
    if let Some(python) = specified {
        candidates.push(PathBuf::from(python));
    } else {
        candidates.push(
            home.join(".local/share/tomojax/envs")
                .join(TOMOJAX_VERSION)
                .join("bin/python"),
        );
        candidates.push(
            home.join(".local/share/tomojax/envs")
                .join(format!("{TOMOJAX_VERSION}-cpu"))
                .join("bin/python"),
        );
        candidates.extend(launcher_python());
        candidates.extend(["python3", "python"].into_iter().filter_map(on_path));
    }
    let mut first = None;
    for python in candidates {
        // Preserve the venv path: canonicalizing its symlink would select the base Python.
        let Some(executable) = (if python.is_absolute() || python.components().count() > 1 {
            python.is_file().then_some(python)
        } else {
            python.to_str().and_then(on_path)
        }) else {
            continue;
        };
        let output = run(Command::new(executable).args([
            "-c",
            r#"import json, sys
try:
    from tomojax import __version__ as version
except ImportError:
    version = None
print(json.dumps(dict(python=sys.executable, version=version)))"#,
        ]))?;
        if output.success
            && let Some(found) = output
                .out
                .lines()
                .last()
                .and_then(|l| serde_json::from_str::<Environment>(l).ok())
        {
            if found.version.as_deref() == Some(TOMOJAX_VERSION) {
                return Ok(Some(found));
            }
            if first
                .as_ref()
                .is_none_or(|e: &Environment| e.version.is_none())
            {
                first = Some(found);
            }
        }
    }
    Ok(first)
}

fn slurm_partitions() -> Result<Option<Vec<Partition>>, Failure> {
    let Some(sinfo) = on_path("sinfo") else {
        return if on_path("sbatch").is_none() {
            Ok(None)
        } else {
            Err(Failure::blocked(
                "Slurm is installed, but sinfo is unavailable. Check the remote PATH or configure the site launcher under Advanced.",
            ))
        };
    };
    let info = run(Command::new(sinfo).env("LC_ALL", "C").args([
        "--local",
        "--noheader",
        "--format=%P|%a|%G",
    ]))?;
    if !info.success {
        return Err(Failure::blocked(format!(
            "Slurm could not list the partitions: {}",
            info.err
        )));
    }
    let mut nodes = BTreeMap::new();
    let mut default = String::new();
    for line in info.out.lines() {
        let fields: Vec<_> = line.trim().split('|').collect();
        let [partition, availability, resources] = fields.as_slice() else {
            return Err(Failure::blocked(format!(
                "Unexpected sinfo response: {line}"
            )));
        };
        if *availability != "up" {
            continue;
        }
        let name = partition.trim_end_matches('*');
        if partition.ends_with('*') {
            default = name.to_owned();
        }
        let gpu = resources.split(',').any(|r| r.starts_with("gpu:"));
        *nodes.entry(name.to_owned()).or_insert(false) |= gpu;
    }
    let mut partitions = Vec::new();
    let mut refusal = String::new();
    for (name, has_gpu) in nodes {
        // Sinfo visibility alone does not test the user's account, QOS or GPU entitlement.
        // --test-only validates the request with Slurm without submitting a job.
        let mut allowed = |gpu: bool| -> Result<bool, Failure> {
            let mut cmd = Command::new("sbatch");
            cmd.env("LC_ALL", "C")
                .args(["--test-only", "--ntasks=1"])
                .arg(format!("--partition={name}"));
            if gpu {
                cmd.arg("--gres=gpu:1");
            }
            let result = run(cmd.arg("--wrap=true"))?;
            if !result.success {
                refusal = result.err;
            }
            Ok(result.success)
        };
        let cpu = allowed(false)?;
        let gpu = has_gpu && allowed(true)?;
        if cpu || gpu {
            partitions.push(Partition { name, cpu, gpu });
        }
    }
    if partitions.is_empty() {
        return Err(Failure::blocked(format!(
            "Slurm reported no usable partitions for this account. Check your allocation or set the site launcher under Advanced. {refusal}"
        )));
    }
    partitions.sort_by_key(|p| p.name != default);
    Ok(Some(partitions))
}

/// Called by the deployed worker on the data host.
pub fn inspect_host(python: Option<&str>) -> Result<Discovery, Failure> {
    let home = env::var("HOME")
        .map_err(|_| Failure::blocked("The data host did not report its home directory."))?;
    let gpu = if let Some(smi) = on_path("nvidia-smi") {
        let devices = run(Command::new(smi).arg("-L"))?;
        devices.success && devices.out.lines().any(|line| line.starts_with("GPU "))
    } else {
        false
    };
    let environment = find_environment(Path::new(&home), python)?;
    Ok(Discovery {
        platform: format!("{} {}", env::consts::OS, env::consts::ARCH),
        home,
        environment,
        gpu,
        partitions: slurm_partitions()?,
    })
}

/// Run the file worker's environment probe on the data host.
pub(super) fn remote(
    route: &command::Route<'_>,
    profile: &Profile,
    program: String,
) -> Result<String, Failure> {
    let mut args = vec![program, "discover".into()];
    if let Some(python) = &profile.python {
        args.push(python.clone());
    }
    let depth = profile.hops().len();
    let output = command::run_probe(
        &mut route.command(
            depth,
            format!("exec {}", command::shell_command(&args)),
            true,
        ),
        std::time::Duration::from_secs(300),
        Stage::Ssh(command::STARTUP),
        false,
        std::process::Stdio::null(),
    )?;
    if output.code == Some(255) {
        return Err(route.classify(Failure::ssh(&output.err), depth));
    }
    if !output.success {
        return Err(Failure::blocked(output.err));
    }
    Ok(output.out)
}
