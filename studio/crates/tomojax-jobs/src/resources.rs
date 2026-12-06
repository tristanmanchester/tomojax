//! The site's advertised capacity and the allocation attached to a job or session.
mod memory;
mod recommend;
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

/// The one amount a refused request asks too much or too little of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Amount {
    Gpus,
    Cores,
    Memory,
    Time,
}

#[derive(Debug)]
struct Refused {
    amount: Amount,
    message: String,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Refused {}

fn refuse(amount: Amount, message: impl Into<String>) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        Refused {
            amount,
            message: message.into(),
        },
    )
}

/// Which amount a refusal from [`Site::resolve`] is about, when it is about one.
pub fn refused_amount(error: &io::Error) -> Option<Amount> {
    error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<Refused>())
        .map(|refused| refused.amount)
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

/// What a resource option sets, in the words of the resource choices.
fn choice_name(option: &str) -> &'static str {
    match family(option) {
        "--partition" => "the partition",
        "--mem" => "the memory",
        "--cpus-per-task" => "the CPU cores",
        "--time" => "the time limit",
        _ => "the GPUs",
    }
}

/// A Slurm time in minutes as people say it: "45 minutes", "2 hours", "1 day 6 hours".
pub fn duration(minutes: u32) -> String {
    let unit = |n: u32, name: &str| format!("{n} {name}{}", if n == 1 { "" } else { "s" });
    let (days, hours, mins) = (minutes / 1440, minutes / 60 % 24, minutes % 60);
    let parts: Vec<_> = [(days, "day"), (hours, "hour"), (mins, "minute")]
        .into_iter()
        .filter(|(n, _)| *n > 0)
        .map(|(n, name)| unit(n, name))
        .collect();
    if parts.is_empty() {
        unit(0, "minute")
    } else {
        parts.join(" ")
    }
}

fn cores(n: u32) -> String {
    format!("{n} CPU core{}", if n == 1 { "" } else { "s" })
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
    /// Give a solve the job's logical CUDA ordinals, after Slurm or the launcher
    /// has restricted visibility. A recipe with explicit placement retains it.
    pub(crate) fn apply_to(&self, operation: &mut serde_json::Value) {
        use serde_json::{Value, json};

        if let Some(record) = operation.get_mut("result").and_then(Value::as_object_mut) {
            record.insert("resources".into(), json!(self));
        }
        if operation["type"] == "branches" {
            if let Some(branches) = operation["branches"].as_object_mut() {
                for step in branches
                    .values_mut()
                    .filter_map(Value::as_array_mut)
                    .flatten()
                {
                    self.apply_to(step);
                }
            }
            return;
        }
        let count = self.gpus.unwrap_or(0);
        if count > 1
            && self.device.is_none()
            && operation["type"] == "reconstruct"
            && matches!(
                operation["method"].as_str(),
                None | Some("auto" | "fista" | "cgls")
            )
            && operation["devices"].is_null()
            && operation["config"]["devices"].is_null()
            && operation["config"]["stream"] != true
        {
            operation["devices"] =
                json!((0..count).map(|id| format!("gpu:{id}")).collect::<Vec<_>>());
        }
    }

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
        shlex::split(text)
            .ok_or_else(|| invalid("A quote in the other Slurm options is not closed."))
    }

    /// The options as typed: quoted only where a space or quote would split them.
    pub fn additional_text(&self) -> String {
        self.additional
            .iter()
            .map(|arg| {
                if arg.is_empty()
                    || arg.starts_with('#')
                    || arg.contains(|c: char| c.is_whitespace() || "'\"\\".contains(c))
                {
                    shlex::try_quote(arg).map_or_else(|_| arg.clone(), |q| q.into_owned())
                } else {
                    arg.clone()
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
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
            parts.push(format!("{p} partition"));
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
            parts.push(cores(n));
        }
        if let Some(n) = self.memory_mib {
            parts.push(format!("{} GB", slurm_gb(n)));
        }
        if let Some(n) = self.time_minutes {
            parts.push(duration(n));
        }
        if let Some(device) = &self.device {
            parts.push(device.clone());
        }
        // An option reads as words: --account=beamtime is "account beamtime".
        parts.extend(
            self.additional
                .iter()
                .map(|arg| arg.trim_start_matches('-').replacen('=', " ", 1)),
        );
        // Each part keeps its number and unit on one line: "16 GB", never "16 / GB".
        parts
            .iter()
            .map(|part| part.replace(' ', "\u{a0}"))
            .collect::<Vec<_>>()
            .join(" · ")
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
                    "This computer runs jobs itself, without Slurm, so it takes no partition, GPU count or Slurm options.",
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
            return Err(invalid(
                "A Slurm job asks for a number of GPUs, not a particular GPU.",
            ));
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
                    "{arg} sets {}, which has its own choice. Remove it from the other Slurm options.",
                    choice_name(&arg)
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
                invalid(format!(
                    "Your account cannot use partition {name}. Choose another partition."
                ))
            })?,
            None => parts.first().ok_or_else(|| {
                invalid("Your account cannot use any Slurm partition on this site.")
            })?,
        };
        p.allocate(r, request.gpus)
    }
}

impl Partition {
    fn too_many_gpus(&self, gpus: u32) -> io::Error {
        refuse(
            Amount::Gpus,
            if self.gpu {
                format!(
                    "The {} partition has at most {} GPUs on a node. This job asks for {gpus}.",
                    self.name,
                    self.gpu_count()
                )
            } else {
                format!(
                    "The {} partition has no GPUs. Choose CPU only, or a partition with GPUs.",
                    self.name
                )
            },
        )
    }

    fn too_long(&self, minutes: u32, max: u32) -> io::Error {
        refuse(
            Amount::Time,
            if minutes == 0 {
                "Enter a time limit of at least one minute.".to_owned()
            } else {
                format!(
                    "The {} partition has a time limit of {}. This job asks for {}.",
                    self.name,
                    duration(max),
                    duration(minutes)
                )
            },
        )
    }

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
            return Err(self.too_many_gpus(gpus));
        }
        if gpus == 0 && !self.cpu {
            return Err(refuse(
                Amount::Gpus,
                format!(
                    "The {} partition runs only GPU jobs. Ask for at least one GPU, or choose another partition.",
                    self.name
                ),
            ));
        }
        if cores == 0 {
            return Err(refuse(Amount::Cores, "Ask for at least one CPU core."));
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
            return Err(refuse(
                Amount::Memory,
                format!(
                    "The {} partition allows {} GB of memory with {}. This job asks for {} GB.",
                    self.name,
                    slurm_gb(max),
                    self::cores(cores),
                    slurm_gb(n)
                ),
            ));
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
                "No node in partition {} has this many CPU cores, this much memory and these GPUs together. Ask for less, or choose another partition.",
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
            return Err(self.too_long(n, max));
        }
        Ok(r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refusal_names_the_amount_it_is_about() {
        let site = Site {
            partitions: Some(vec![Partition {
                name: "gpu".into(),
                cpu: true,
                gpu: true,
                nodes: vec![Capacity {
                    cores: 32,
                    memory_mib: 256 * 1024,
                    gpus: 4,
                }],
                max_minutes: Some(120),
                max_memory: Memory::PerNode(64 * 1024),
                ..Default::default()
            }]),
            ..Default::default()
        };
        let refused = |request: Resources| {
            let error = site.resolve(&[], &request).unwrap_err();
            (refused_amount(&error), error.to_string())
        };
        let (amount, words) = refused(Resources {
            gpus: Some(5),
            ..Default::default()
        });
        assert_eq!(amount, Some(Amount::Gpus));
        assert!(words.contains("at most 4 GPUs"), "{words}");
        for (request, expected) in [
            (
                Resources {
                    cores: Some(0),
                    ..Default::default()
                },
                Amount::Cores,
            ),
            (
                Resources {
                    memory_mib: Some(128 * 1024),
                    ..Default::default()
                },
                Amount::Memory,
            ),
            (
                Resources {
                    time_minutes: Some(180),
                    ..Default::default()
                },
                Amount::Time,
            ),
        ] {
            assert_eq!(refused(request).0, Some(expected));
        }
        // A partition the account cannot use is no amount's fault.
        let (amount, _) = refused(Resources {
            partition: Some("other".into()),
            ..Default::default()
        });
        assert_eq!(amount, None);
    }

    #[test]
    fn solve_receives_the_allocation_and_an_explicit_device_choice_survives() {
        use serde_json::json;
        let four = Resources {
            gpus: Some(4),
            ..Default::default()
        };
        let request = json!({"type":"reconstruct","method":"fista","result":{"run_id":"run"}});
        let mut steps = json!({"type":"branches","branches":{"trial":[request.clone()]}});
        four.apply_to(&mut steps);
        let solve = &steps["branches"]["trial"][0];
        assert_eq!(
            solve["devices"],
            json!(["gpu:0", "gpu:1", "gpu:2", "gpu:3"])
        );
        assert_eq!(solve["result"]["resources"]["gpus"], 4);

        for mut operation in [
            json!({"type":"reconstruct","method":"fista","devices":["gpu:2"]}),
            json!({"type":"reconstruct","method":"cgls","config":{"type":"CGLSConfig","devices":["gpu:1"]}}),
            json!({"type":"reconstruct","method":"mlem"}),
            json!({"type":"reconstruct","method":"fista","config":{"type":"FISTAConfig","stream":true}}),
        ] {
            let original = operation.clone();
            four.apply_to(&mut operation);
            assert_eq!(operation, original);
        }
        for resources in [
            Resources::default(),
            Resources {
                gpus: Some(0),
                ..Default::default()
            },
            Resources {
                device: Some("selected".into()),
                ..Default::default()
            },
        ] {
            let mut operation = request.clone();
            resources.apply_to(&mut operation);
            assert!(operation["devices"].is_null());
        }
    }

    #[test]
    fn typed_options_read_back_as_written_and_split_the_same() {
        let args = [
            "--account=beamtime",
            "--qos=normal",
            "--comment=two words",
            "it's",
            "#x",
            "",
        ]
        .map(String::from)
        .to_vec();
        let r = Resources {
            additional: args.clone(),
            ..Default::default()
        };
        let text = r.additional_text();
        assert!(
            text.starts_with("--account=beamtime --qos=normal "),
            "{text}"
        );
        assert_eq!(Resources::parse_additional(&text).unwrap(), args);
    }

    #[test]
    fn a_summary_keeps_numbers_with_their_units_and_words_its_options() {
        let r = Resources {
            partition: Some("k11".into()),
            gpus: Some(2),
            memory_mib: Some(16 * 1024),
            additional: vec!["--account=beamtime".into()],
            ..Default::default()
        };
        assert_eq!(
            r.summary(),
            "k11\u{a0}partition · 2\u{a0}GPUs · 16\u{a0}GB · account\u{a0}beamtime"
        );
    }

    #[test]
    fn durations_read_as_people_say_them() {
        assert_eq!(duration(0), "0 minutes");
        assert_eq!(duration(1), "1 minute");
        assert_eq!(duration(45), "45 minutes");
        assert_eq!(duration(60), "1 hour");
        assert_eq!(duration(150), "2 hours 30 minutes");
        assert_eq!(duration(1440 + 360), "1 day 6 hours");
    }
}
