//! Inspect the data host before starting its executor or requesting an allocation.
use super::{
    Failure, Profile,
    command::{self, quote},
    diagnostics::Stage,
};
use crate::{
    TOMOJAX_VERSION,
    resources::{Capacity, Memory, Partition, Site, minutes},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    env, fs,
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Environment {
    pub python: String,
    pub version: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Discovery {
    pub platform: String,
    pub home: String,
    pub environment: Option<Environment>,
    #[serde(flatten)]
    pub site: Site,
}

impl Discovery {
    pub fn matching_python(&self) -> Option<&str> {
        self.environment
            .as_ref()
            .filter(|e| e.version.as_deref() == Some(TOMOJAX_VERSION))
            .map(|e| e.python.as_str())
    }

    pub fn configure(&self, mut profile: Profile) -> Result<Profile, Failure> {
        let python = self.matching_python().ok_or_else(|| {
            Failure::blocked(format!(
                "Choose an environment with TomoJAX {TOMOJAX_VERSION}"
            ))
        })?;
        profile.python = Some(python.into());
        profile.results.get_or_insert_with(|| self.home.clone());
        profile.site = Some(self.site.clone());
        if self.site.partitions.is_some() && profile.jobs.is_none() {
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

fn node_capacities(report: &str) -> Result<(BTreeMap<String, Partition>, String), Failure> {
    let mut nodes = BTreeMap::<String, Partition>::new();
    let mut default = String::new();
    for line in report.lines() {
        let fields: Vec<_> = line.trim().split('|').collect();
        let [
            partition,
            availability,
            resources,
            cores,
            memory,
            limit,
            default_time,
        ] = fields.as_slice()
        else {
            return Err(Failure::blocked(format!(
                "Studio couldn't read Slurm's list of partitions: {line}"
            )));
        };
        if *availability != "up" {
            continue;
        }
        let name = partition.trim_end_matches('*');
        if partition.ends_with('*') {
            default = name.to_owned();
        }
        let p = nodes.entry(name.to_owned()).or_insert_with(|| Partition {
            name: name.to_owned(),
            max_minutes: minutes(limit),
            default_minutes: minutes(default_time),
            ..Default::default()
        });
        let gpus = resources
            .split(',')
            .filter_map(|r| {
                let gpu = r.split('(').next()?.strip_prefix("gpu:")?;
                gpu.rsplit(':').next()?.parse::<u32>().ok()
            })
            .sum();
        let capacity = Capacity {
            gpus,
            cores: cores
                .parse()
                .map_err(|_| Failure::blocked(format!("Invalid CPU count in sinfo: {line}")))?,
            memory_mib: memory
                .parse()
                .map_err(|_| Failure::blocked(format!("Invalid memory in sinfo: {line}")))?,
        };
        if !p.nodes.contains(&capacity) {
            p.nodes.push(capacity);
        }
    }
    Ok((nodes, default))
}

fn memory_limits(nodes: &mut BTreeMap<String, Partition>) -> Result<(), Failure> {
    if let Some(scontrol) = on_path("scontrol") {
        let report = run(Command::new(scontrol).env("LC_ALL", "C").args([
            "--oneliner",
            "show",
            "partition",
        ]))?;
        if report.success {
            for line in report.out.lines() {
                let fields: BTreeMap<_, _> = line
                    .split_whitespace()
                    .filter_map(|pair| pair.split_once('='))
                    .collect();
                let Some(p) = fields
                    .get("PartitionName")
                    .and_then(|name| nodes.get_mut(*name))
                else {
                    continue;
                };
                let memory = |per_cpu, per_node| {
                    if let Some(n) = fields.get(per_cpu).and_then(|v| v.parse().ok()) {
                        Memory::PerCpu(n)
                    } else if let Some(n) = fields.get(per_node).and_then(|v| v.parse().ok()) {
                        Memory::PerNode(n)
                    } else {
                        Memory::Unspecified
                    }
                };
                p.default_memory = memory("DefMemPerCPU", "DefMemPerNode");
                p.max_memory = memory("MaxMemPerCPU", "MaxMemPerNode");
            }
        }
    }
    Ok(())
}

fn slurm_partitions(defaults: &[String]) -> Result<Option<Vec<Partition>>, Failure> {
    let Some(sinfo) = on_path("sinfo") else {
        return if on_path("sbatch").is_none() {
            Ok(None)
        } else {
            Err(Failure::blocked(
                "Slurm is installed, but Studio can't run sinfo there. Check your PATH on that computer, or set Session launcher under Advanced.",
            ))
        };
    };
    let info = run(Command::new(sinfo).env("LC_ALL", "C").args([
        "--local",
        "--noheader",
        "--exact",
        "--format=%P|%a|%G|%c|%m|%l|%L",
    ]))?;
    if !info.success {
        return Err(Failure::blocked(format!(
            "Slurm could not list the partitions: {}",
            info.err
        )));
    }
    let (mut nodes, default) = node_capacities(&info.out)?;
    memory_limits(&mut nodes)?;
    let account: Vec<_> = tomojax_jobs::slurm::resources(defaults)?
        .into_iter()
        .filter(|word| {
            word.starts_with("--account=")
                || word.starts_with("--qos=")
                || word.starts_with("--reservation=")
        })
        .collect();
    let mut partitions = Vec::new();
    let mut refusal = String::new();
    for (name, mut partition) in nodes {
        // Sinfo visibility alone does not test the user's account, QOS or GPU entitlement.
        // --test-only validates the request with Slurm without submitting a job.
        let mut allowed = |gpu: bool| -> Result<bool, Failure> {
            let mut cmd = tomojax_jobs::slurm::batch_command();
            cmd.env("LC_ALL", "C")
                .args(["--test-only", "--ntasks=1"])
                .args(&account)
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
        let gpu = partition.nodes.iter().any(|n| n.gpus > 0) && allowed(true)?;
        if cpu || gpu {
            partition.cpu = cpu;
            partition.gpu = gpu;
            partitions.push(partition);
        }
    }
    if partitions.is_empty() {
        return Err(Failure::blocked(format!(
            "Slurm lists no partitions this account can use. Check your allocation, or set Session launcher under Advanced. {refusal}"
        )));
    }
    partitions.sort_by_key(|p| p.name != default);
    Ok(Some(partitions))
}

fn visible_device(line: &str, mask: Option<&str>) -> bool {
    let Some((index, description)) = line.strip_prefix("GPU ").and_then(|s| s.split_once(':'))
    else {
        return false;
    };
    let uuid = description
        .rsplit_once("(UUID: ")
        .and_then(|(_, id)| id.strip_suffix(')'));
    mask.is_none_or(|list| {
        list.split(',').any(|entry| {
            let entry = entry.trim();
            entry == index
                || (entry.starts_with("GPU-") && uuid.is_some_and(|id| id.starts_with(entry)))
        })
    })
}

/// Refresh the site's scheduling limits without starting the Python executor.
pub fn inspect_site(probe_slurm: bool, defaults: &[String]) -> Result<Site, Failure> {
    let devices = if let Some(smi) = on_path("nvidia-smi") {
        let out = run(Command::new(smi).arg("-L"))?;
        let mask = env::var("CUDA_VISIBLE_DEVICES").ok();
        out.out
            .lines()
            .filter(|line| visible_device(line, mask.as_deref()))
            .map(str::to_owned)
            .collect()
    } else {
        Vec::new()
    };
    Ok(Site {
        checked_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
        partitions: if probe_slurm {
            slurm_partitions(defaults)?
        } else {
            None
        },
        devices,
    })
}

/// Called by the deployed worker on the data host.
pub fn inspect_host(python: Option<&str>, defaults: &[String]) -> Result<Discovery, Failure> {
    let home = env::var("HOME")
        .map_err(|_| Failure::blocked("The computer didn't report your home folder."))?;
    let environment = find_environment(Path::new(&home), python)?;
    Ok(Discovery {
        platform: format!("{} {}", env::consts::OS, env::consts::ARCH),
        home,
        environment,
        site: inspect_site(true, defaults)?,
    })
}

/// Deployment by digest and environment inspection are safe to repeat after a lost reply.
pub(super) fn discover(
    route: &command::Route<'_>,
    profile: &Profile,
    executable: impl Fn(&Profile) -> Result<String, Failure>,
) -> Result<String, Failure> {
    let mut failures = 0u32;
    loop {
        let result = executable(profile).and_then(|program| remote(route, profile, program));
        match result {
            Err(e) if e.status == super::Status::Transient => {
                let delay = super::supervisor::retry_delay(failures, fastrand::f64());
                failures = failures.saturating_add(1);
                eprintln!("{e} Retrying in {:.0} s…", delay.as_secs_f64().ceil());
                let deadline = Instant::now() + delay;
                while Instant::now() < deadline {
                    super::process::active()?;
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
            other => return other,
        }
    }
}

fn remote(
    route: &command::Route<'_>,
    profile: &Profile,
    program: String,
) -> Result<String, Failure> {
    let depth = profile.hops().len();
    let host = &profile.hops()[depth - 1];
    let run = |script, timeout| {
        let output = command::run_probe(
            &mut route.command(depth, script, true),
            timeout,
            Stage::Ssh(command::STARTUP),
            false,
            Stdio::null(),
        )
        .map_err(|e| route.classify(e, depth))?;
        if output.code == Some(255) {
            return Err(route.classify(Failure::ssh(&output.err), depth));
        }
        Ok(output)
    };
    let worker = quote(&program);
    let mut script = format!("exec {worker} discover");
    if profile.sbatch.is_some() || profile.python.is_some() {
        script.push(' ');
        script.push_str(&quote(profile.python.as_deref().unwrap_or("")));
        for option in profile.job_defaults()? {
            script.push(' ');
            script.push_str(&quote(&option));
        }
    }
    let output = run(script, Duration::from_secs(300))?;
    if output.success {
        return Ok(output.out);
    }
    if output.err.lines().last() == Some("expected worker mode: serve") {
        // Pre-discovery workers publish their own release in the MCP handshake.
        // Initializing MCP starts no executor and needs no Python environment.
        let initialize = serde_json::json!({"jsonrpc":"2.0", "id":1, "method":"initialize",
            "params":{"protocolVersion":"2025-06-18", "capabilities":{},
            "clientInfo":{"name":"TomoJAX Studio","version":TOMOJAX_VERSION}}});
        let initialized = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
        let probe = run(
            format!(
                "printf '%s\\n' {} {} | {worker} mcp",
                quote(&initialize.to_string()),
                quote(initialized)
            ),
            command::STARTUP,
        )?;
        let reply = probe
            .out
            .lines()
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .find(|v| v["id"] == 1);
        let release = reply
            .as_ref()
            .and_then(|v| v.pointer("/result/serverInfo/version")?.as_str());
        let version = release.map_or_else(
            || "an unknown version".to_owned(),
            |v| format!("version {v}"),
        );
        return Err(Failure::blocked(format!(
            "Studio's helper program on {host} is {version}, too old for this Studio ({TOMOJAX_VERSION}). Install the matching Studio release on this computer, or put tomojax-worker-linux-ARCH from release {TOMOJAX_VERSION} beside tomojax-worker, then reconnect."
        )));
    }
    Err(Failure::blocked(output.err).at(
        "Checking TomoJAX on the computer",
        host,
        "Check Python interpreter and Session launcher under Advanced.",
    ))
}
