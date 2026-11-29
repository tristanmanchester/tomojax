//! The site's advertised capacity and the allocation attached to a job or session.
mod memory;
pub use crate::session_resources::SessionLauncher;
pub use memory::{parse_slurm_gb, slurm_gb};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, io};

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default)]
pub struct Site {
    pub checked_at: u64,
    pub partitions: Option<Vec<Partition>>,
    pub devices: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default)]
pub struct Partition {
    pub name: String,
    pub cpu: bool,
    pub gpu: bool,
    pub nodes: Vec<Capacity>,
    pub max_minutes: Option<u32>,
    pub default_minutes: Option<u32>,
    pub default_memory: Memory,
    pub max_memory: Memory,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct Capacity {
    pub cores: u32,
    pub memory_mib: u64,
    pub gpus: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Memory {
    #[default]
    Unspecified,
    PerCpu(u64),
    PerNode(u64),
}

impl Memory {
    fn total(self, cores: u32) -> Option<u64> {
        match self {
            Self::PerCpu(mib) => Some(mib.saturating_mul(cores.into())),
            Self::PerNode(mib) => Some(mib),
            Self::Unspecified => None,
        }
        .filter(|n| *n > 0)
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Resources {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub partition: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpus: Option<u32>,
    /// GPU type requested by an existing Slurm profile (for example, a100).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cores: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_mib: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_minutes: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub additional: Vec<String>,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// Slurm accepts minutes, minutes:seconds, hours:minutes:seconds and day-prefixed limits.
pub fn minutes(text: &str) -> Option<u32> {
    let (days, rest) = text
        .split_once('-')
        .map_or((None, text), |(d, t)| (Some(d), t));
    let fields = rest
        .split(':')
        .map(str::parse::<u64>)
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    let (h, m, s) = match (days.is_some(), fields.as_slice()) {
        (false, [m]) => (0, *m, 0),
        (false, [m, s]) => (0, *m, *s),
        (true, [h]) => (*h, 0, 0),
        (true, [h, m]) => (*h, *m, 0),
        (_, [h, m, s]) => (*h, *m, *s),
        _ => return None,
    };
    let days: u64 = days.unwrap_or("0").parse().ok()?;
    let total =
        u128::from(days) * 1440 + u128::from(h) * 60 + u128::from(m) + u128::from(s.div_ceil(60));
    u32::try_from(total).ok()
}

fn memory_mib(value: &str) -> Option<u64> {
    let units = value.trim_end_matches(char::is_alphabetic);
    let n = units.parse::<u64>().ok()?;
    match value[units.len()..].to_ascii_uppercase().as_str() {
        "" | "M" => Some(n),
        "K" => Some(n.div_ceil(1024)),
        "G" => n.checked_mul(1024),
        "T" => n.checked_mul(1024 * 1024),
        _ => None,
    }
}

fn family(option: &str) -> &str {
    let key = option.split('=').next().unwrap_or(option);
    match key {
        "--mem-per-cpu" | "--mem-per-gpu" => "--mem",
        "--gres"
            if option
                .strip_prefix("--gres=")
                .is_some_and(|items| items.split(',').any(is_gpu)) =>
        {
            "--gpus"
        }
        "--gpus-per-task" | "--gpus-per-node" => "--gpus",
        other => other,
    }
}

fn is_gpu(item: &str) -> bool {
    item == "gpu" || item.starts_with("gpu:")
}

fn choices(option: &str) -> bool {
    matches!(
        family(option),
        "--partition" | "--mem" | "--cpus-per-task" | "--time" | "--gpus"
    )
}

/// Older profiles and wire clients supply Slurm words. Normalize aliases and replace
/// mutually exclusive requests before translating them to the shared resource record.
pub fn merged(base: &[String], overrides: &[String]) -> io::Result<Vec<String>> {
    let mut args = BTreeMap::new();
    for arg in crate::slurm::resources(base)?
        .into_iter()
        .chain(crate::slurm::resources(overrides)?)
    {
        if let Some(items) = arg.strip_prefix("--gres=") {
            let (gpu, other): (Vec<_>, Vec<_>) = items.split(',').partition(|item| is_gpu(item));
            for (key, group) in [("--gpus", gpu), ("--gres", other)] {
                if !group.is_empty() {
                    args.insert(key.to_owned(), format!("--gres={}", group.join(",")));
                }
            }
        } else {
            args.insert(family(&arg).to_owned(), arg);
        }
    }
    Ok(args.into_values().collect())
}

impl Partition {
    pub fn gpu_count(&self) -> u32 {
        if self.gpu {
            self.nodes.iter().map(|n| n.gpus).max().unwrap_or(1)
        } else {
            0
        }
    }
}

impl Resources {
    pub fn from_options(options: &[String]) -> io::Result<Self> {
        let mut r = Self::default();
        for arg in merged(&[], options)? {
            let (key, value) = arg.split_once('=').unwrap_or((&arg, ""));
            match key {
                "--partition" => r.partition = Some(value.to_owned()),
                "--cpus-per-task" => {
                    r.cores = Some(value.parse().map_err(|_| invalid("Invalid CPU count"))?)
                }
                "--time" if minutes(value).is_some() => r.time_minutes = minutes(value),
                "--mem" if memory_mib(value).is_some() => r.memory_mib = memory_mib(value),
                "--gres" | "--gpus" | "--gpus-per-node" | "--gpus-per-task" => {
                    let gpu = if key == "--gres" {
                        value.strip_prefix("gpu:")
                    } else {
                        Some(value)
                    };
                    let parsed = gpu.and_then(|value| {
                        let (kind, count) = value
                            .rsplit_once(':')
                            .map_or((None, value), |(k, n)| (Some(k), n));
                        if kind.is_some_and(|s| s.is_empty() || s.contains([',', ':'])) {
                            return None;
                        }
                        Some((kind, count.parse::<u32>().ok()?))
                    });
                    if let Some((kind, count)) = parsed {
                        r.gpus = Some(count);
                        r.gpu_type = kind.map(str::to_owned);
                    } else {
                        r.additional.push(arg);
                    }
                }
                _ => r.additional.push(arg),
            }
        }
        Ok(r)
    }

    pub fn schema() -> serde_json::Value {
        serde_json::json!(schemars::schema_for!(Resources))
    }

    pub fn parse_additional(text: &str) -> io::Result<Vec<String>> {
        shlex::split(text).ok_or_else(|| invalid("Unclosed quote in additional Slurm options."))
    }

    pub fn additional_text(&self) -> String {
        shlex::try_join(self.additional.iter().map(String::as_str)).unwrap_or_default()
    }

    pub fn arguments(&self) -> Vec<String> {
        let mut args = self.additional.clone();
        if let Some(p) = &self.partition {
            args.push(format!("--partition={p}"));
        }
        if let Some(n) = self.gpus.filter(|n| *n > 0) {
            args.push(match &self.gpu_type {
                Some(model) => format!("--gres=gpu:{model}:{n}"),
                None => format!("--gres=gpu:{n}"),
            });
        }
        if let Some(n) = self.cores {
            args.push(format!("--cpus-per-task={n}"));
        }
        if let Some(n) = self.memory_mib {
            args.push(format!("--mem={n}M"));
        }
        if let Some(n) = self.time_minutes {
            args.push(format!("--time={n}"));
        }
        let gres: Vec<_> = args
            .iter()
            .filter_map(|s| s.strip_prefix("--gres="))
            .collect();
        if gres.len() > 1 {
            let combined = format!("--gres={}", gres.join(","));
            args.retain(|s| !s.starts_with("--gres="));
            args.push(combined);
        }
        args
    }

    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        if let Some(p) = &self.partition {
            parts.push(p.clone());
        }
        if let Some(n) = self.gpus {
            parts.push(if n == 0 {
                "CPU only".into()
            } else {
                format!(
                    "{n} {}GPU{}",
                    self.gpu_type
                        .as_ref()
                        .map(|kind| format!("{kind} "))
                        .unwrap_or_default(),
                    if n == 1 { "" } else { "s" }
                )
            });
        }
        if let Some(n) = self.cores {
            parts.push(format!("{n} core{}", if n == 1 { "" } else { "s" }));
        }
        if let Some(n) = self.memory_mib {
            parts.push(format!("{} GB", slurm_gb(n)));
        }
        if let Some(n) = self.time_minutes {
            parts.push(format!("{n} min"));
        }
        if let Some(device) = &self.device {
            parts.push(device.clone());
        }
        parts.extend(self.additional.clone());
        parts.join(" · ")
    }
}

impl Site {
    pub fn resolve(&self, defaults: &[String], request: &Resources) -> io::Result<Resources> {
        let Some(parts) = &self.partitions else {
            if !request.arguments().is_empty()
                || request.gpus.is_some()
                || request.gpu_type.is_some()
            {
                return Err(invalid(
                    "This computer runs jobs directly. Slurm resources require a cluster connection.",
                ));
            }
            if let Some(device) = &request.device
                && !self.devices.contains(device)
            {
                return Err(invalid(format!(
                    "GPU {device} is unavailable on this computer."
                )));
            }
            return Ok(request.clone());
        };
        if request.device.is_some() {
            return Err(invalid("Choose a GPU count for a Slurm partition."));
        }
        if request.gpu_type.as_ref().is_some_and(|kind| {
            kind.is_empty()
                || kind
                    .chars()
                    .any(|c| !c.is_ascii_alphanumeric() && !matches!(c, '-' | '_' | '.'))
        }) {
            return Err(invalid("Enter a Slurm GPU type such as a100."));
        }
        let inherited = Resources::from_options(defaults)?;
        for arg in crate::slurm::resources(&request.additional)? {
            if choices(&arg) && !inherited.additional.contains(&arg) {
                return Err(invalid(format!(
                    "Set {arg} with the resource choices. Additional options accept other Slurm settings."
                )));
            }
        }
        let mut defaults = merged(defaults, &[])?;
        // Zero GPUs explicitly removes a legacy GPU request as well.
        if request.gpus == Some(0) {
            defaults.retain(|s| family(s) != "--gpus");
        }
        let mut r = Resources::from_options(&merged(&defaults, &request.arguments())?)?;
        if r.gpus != Some(0) && request.gpus != Some(0) {
            r.gpu_type = request
                .gpu_type
                .clone()
                .or(r.gpu_type)
                .or(inherited.gpu_type);
        }
        if r.gpu_type.is_some() && r.gpus.is_none() {
            r.gpus = Some(1);
        }
        if request.gpus == Some(0) {
            r.gpu_type = None;
        }
        let p = match &r.partition {
            Some(name) => parts.iter().find(|p| &p.name == name).ok_or_else(|| {
                invalid(format!("Partition {name} is unavailable to this account."))
            })?,
            None => parts
                .first()
                .ok_or_else(|| invalid("This account has no available Slurm partitions."))?,
        };
        p.allocate(r, request.gpus)
    }
}

impl Partition {
    fn allocate(&self, mut r: Resources, explicit_gpus: Option<u32>) -> io::Result<Resources> {
        r.partition = Some(self.name.clone());
        let inherited_gpu = r.additional.iter().any(|s| family(s) == "--gpus");

        let inherited_time = r.additional.iter().any(|s| family(s) == "--time");
        let gpus = explicit_gpus
            .or(r.gpus)
            .unwrap_or_else(|| u32::from(!self.cpu || inherited_gpu));
        let cores = *r.cores.get_or_insert(1);
        if !inherited_gpu {
            r.gpus = Some(gpus);
        }
        if (!self.gpu && gpus > 0) || gpus > self.gpu_count() {
            return Err(invalid(format!(
                "Partition {} offers at most {} GPUs per node; this job asks for {gpus}.",
                self.name,
                self.gpu_count()
            )));
        }
        if gpus == 0 && !self.cpu {
            return Err(invalid(format!(
                "Partition {} requires a GPU. Choose a GPU or another partition.",
                self.name
            )));
        }
        if cores == 0 {
            return Err(invalid("Request at least one CPU core."));
        }
        r.additional.retain(|arg| {
            let (per, count) = if let Some(value) = arg.strip_prefix("--mem-per-cpu=") {
                (value, cores)
            } else if let Some(value) = arg.strip_prefix("--mem-per-gpu=") {
                (value, gpus)
            } else {
                return true;
            };
            if let Some(total) = memory_mib(per).and_then(|m| m.checked_mul(count.into())) {
                r.memory_mib = Some(total);
                false
            } else {
                true
            }
        });
        let inherited_memory = r.additional.iter().any(|s| family(s) == "--mem");
        let max_mem = self.max_memory.total(cores);
        if !inherited_memory {
            let fallback = self.default_memory.total(cores).unwrap_or(2048);
            let node_max = self
                .nodes
                .iter()
                .filter(|n| n.cores >= cores && n.gpus >= gpus)
                .map(|n| n.memory_mib)
                .max();
            r.memory_mib.get_or_insert(
                fallback
                    .min(max_mem.unwrap_or(u64::MAX))
                    .min(node_max.unwrap_or(u64::MAX)),
            );
        }
        if let (Some(n), Some(max)) = (r.memory_mib, max_mem)
            && n > max
        {
            return Err(invalid(format!(
                "Partition {} allows {} GB for {cores} cores; this job asks for {} GB.",
                self.name,
                slurm_gb(max),
                slurm_gb(n)
            )));
        }
        if !self.nodes.is_empty()
            && !self.nodes.iter().any(|n| {
                cores <= n.cores
                    && gpus <= n.gpus
                    && r.memory_mib.unwrap_or(0) <= n.memory_mib
                    && (r.memory_mib != Some(0) || max_mem.is_none_or(|max| n.memory_mib <= max))
            })
        {
            return Err(invalid(format!(
                "No node in {} offers the requested cores, memory and GPUs together.",
                self.name
            )));
        }
        if !inherited_time {
            r.time_minutes.get_or_insert(
                self.default_minutes
                    .unwrap_or(60)
                    .min(self.max_minutes.unwrap_or(u32::MAX)),
            );
        }
        if let (Some(n), Some(max)) = (r.time_minutes, self.max_minutes)
            && (n == 0 || n > max)
        {
            return Err(invalid(format!(
                "Partition {} has a {max}-minute time limit; this job asks for {n} minutes.",
                self.name
            )));
        }
        Ok(r)
    }
}
