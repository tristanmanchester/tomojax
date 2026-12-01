//! Slurm commands are always scoped to the identity recorded before submission.
use crate::{
    script::Claim,
    state::{Account, Launch, matches_allocation},
};
use std::{
    env,
    io::{self, Write},
    path::Path,
    process::{Command, Stdio},
};

pub fn output(cmd: &mut Command) -> io::Result<String> {
    let out = cmd.output()?;
    if !out.status.success() {
        return Err(io::Error::other(format!(
            "{:?}: {}",
            cmd.get_program(),
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    String::from_utf8(out.stdout).map_err(io::Error::other)
}

pub fn cluster() -> io::Result<String> {
    output(Command::new("scontrol").args(["show", "config"]))?
        .lines()
        .filter_map(|line| line.split_once('='))
        .find(|(key, _)| key.trim() == "ClusterName")
        .map(|(_, name)| name.trim().to_string())
        .ok_or_else(|| io::Error::other("scontrol did not report ClusterName"))
}

pub(crate) fn option_parts(arg: &str) -> (&str, Option<&str>) {
    if let Some((key, value)) = arg.split_once('=') {
        return (key, Some(value));
    }
    if arg.starts_with('-')
        && !arg.starts_with("--")
        && let Some(short) = arg.get(..2)
        && arg.len() > 2
        && resource_name(short).is_some()
    {
        return (short, Some(&arg[2..]));
    }
    (arg, None)
}

pub(crate) fn resource_name(key: &str) -> Option<&'static str> {
    match key {
        "-p" | "--partition" => Some("partition"),
        "-q" | "--qos" => Some("qos"),
        "-A" | "--account" => Some("account"),
        "--reservation" => Some("reservation"),
        "-t" | "--time" => Some("time"),
        "-c" | "--cpus-per-task" => Some("cpus-per-task"),
        "--mem" => Some("mem"),
        "--mem-per-cpu" => Some("mem-per-cpu"),
        "--mem-per-gpu" => Some("mem-per-gpu"),
        "-G" | "--gpus" => Some("gpus"),
        "--gpus-per-node" => Some("gpus-per-node"),
        "--gpus-per-task" => Some("gpus-per-task"),
        "--gres" => Some("gres"),
        "-C" | "--constraint" => Some("constraint"),
        "-w" | "--nodelist" => Some("nodelist"),
        "-x" | "--exclude" => Some("exclude"),
        _ => None,
    }
}

pub fn resources(options: &[String]) -> io::Result<Vec<String>> {
    let mut args = options.iter().map(String::as_str);
    let mut result = Vec::new();
    while let Some(arg) = args.next() {
        let (key, value) = option_parts(arg);
        if matches!(key, "--exclusive" | "--nice") {
            result.push(arg.into());
            continue;
        }
        let opt = resource_name(key).ok_or_else(|| {
            io::Error::other(format!(
                "Studio cannot pass {arg} to Slurm. It passes account, QoS, reservation, constraint, node list, exclude, exclusive and nice options, and the resource choices."
            ))
        })?;
        let value = value
            .or_else(|| args.next())
            .filter(|v| !v.is_empty() && !v.starts_with('-'))
            .ok_or_else(|| io::Error::other(format!("{key} needs a value, as in {key}=value.")))?;
        result.push(format!("--{opt}={value}"));
    }
    Ok(result)
}

pub fn batch_command() -> Command {
    let mut command = Command::new("sbatch");
    // Connection options and our identity are the whole submission. Submit-host
    // defaults can otherwise silently make an array or move the job to a federation.
    for (name, _) in env::vars_os() {
        if name.as_encoded_bytes().starts_with(b"SBATCH_") || name == "SLURM_CLUSTERS" {
            command.env_remove(name);
        }
    }
    command
}

pub fn check_allocation(allocation: &crate::resources::Resources) -> io::Result<()> {
    output(
        batch_command()
            .arg("--test-only")
            .args(allocation.arguments())
            .args(["--ntasks=1", "--wrap=true"]),
    )
    .map(|_| ())
    .map_err(|e| io::Error::other(format!("Slurm would not accept these resources. {e}")))
}

/// How many seconds before its time limit Slurm warns a checkpointed job with TERM, so it
/// saves: five minutes, or a fifth of a shorter limit so the job keeps most of its time.
fn warning_seconds(limit_minutes: Option<u32>) -> u32 {
    limit_minutes.map_or(300, |minutes| (minutes * 12).clamp(1, 300))
}

/// The checkpointed job's TERM warning and its requeue.
fn checkpoint_options(limit_minutes: Option<u32>) -> [String; 2] {
    [
        format!("--signal=TERM@{}", warning_seconds(limit_minutes)),
        "--requeue".into(),
    ]
}

pub fn submit(claim: &Claim, dir: &Path, options: &[String], checkpoint: bool) -> io::Result<u64> {
    let mut command = batch_command();
    command
        .args(options)
        .args(["--parsable", "--ntasks=1", "--open-mode=append"])
        .arg(format!("--job-name={}", claim.name))
        .arg(format!("--output={}", dir.join("log.txt").display()));
    if checkpoint {
        let limit = claim
            .resources
            .as_ref()
            .and_then(|r| r.time_minutes)
            .or_else(|| {
                crate::resources::Resources::from_options(options)
                    .ok()?
                    .time_minutes
            });
        command.args(checkpoint_options(limit));
    }
    let mut script = format!(
        "#!/bin/sh\nsrun --ntasks=1 {} job {}\nstatus=$?\n",
        quote(&claim.worker)?,
        quote(dir)?
    );
    if checkpoint {
        script.push_str(&format!("if [ \"$status\" -eq 130 ] && [ ! -e {} ]; then\n  scontrol requeue \"$SLURM_JOB_ID\" || exit 1\n  exit 0\nfi\n",quote(&dir.join("cancel"))?));
    }
    script.push_str("exit \"$status\"\n");
    submit_script(command, &script)
}

fn quote(p: &Path) -> io::Result<String> {
    shlex::try_quote(
        p.to_str()
            .ok_or_else(|| io::Error::other("non-UTF8 job path"))?,
    )
    .map(|s| s.into_owned())
    .map_err(io::Error::other)
}

pub fn submit_array(
    claim: &Claim,
    dirs: &[std::path::PathBuf],
    checkpoint: bool,
    concurrency: std::num::NonZeroUsize,
) -> io::Result<u64> {
    let mut command = batch_command();
    command
        .args(
            claim
                .resources
                .as_ref()
                .expect("array allocation")
                .arguments(),
        )
        .args(["--parsable", "--ntasks=1", "--open-mode=append"])
        .arg(format!("--job-name={}", claim.name))
        .arg(format!("--array=0-{}%{concurrency}", dirs.len() - 1))
        .arg(format!(
            "--output={}",
            dirs[0].join("slurm-%A_%a.log").display()
        ));
    let mut script = String::from("#!/bin/sh\ncase \"$SLURM_ARRAY_TASK_ID\" in\n");
    for (index, dir) in dirs.iter().enumerate() {
        script.push_str(&format!("{index}) dir={} ;;\n", quote(dir)?));
    }
    script.push_str("*) exit 2 ;;\nesac\n");
    script.push_str(&format!(
        "srun --ntasks=1 {} job \"$dir\" >>\"$dir/log.txt\" 2>&1\nstatus=$?\n",
        quote(&claim.worker)?
    ));
    if checkpoint {
        command.args(checkpoint_options(
            claim.resources.as_ref().and_then(|r| r.time_minutes),
        ));
        script.push_str(concat!(
            "if [ \"$status\" -eq 130 ] && [ ! -e \"$dir/cancel\" ]; then\n",
            "  scontrol requeue \"${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}\" || exit 1\n",
            "  exit 0\nfi\n"
        ));
    }
    script.push_str("exit \"$status\"\n");
    submit_script(command, &script)
}

fn submit_script(mut command: Command, script: &str) -> io::Result<u64> {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let wrote = child
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(script.as_bytes());
    let out = child.wait_with_output()?;
    wrote?;
    if !out.status.success() {
        let reason = String::from_utf8_lossy(&out.stderr);
        // A transport timeout after acceptance is ambiguous. Only record failures
        // that the controller explicitly identified as invalid requests.
        let rejected = reason.lines().any(|line| {
            line.contains("Batch job submission failed: Invalid ")
                || line.contains(
                    "Batch job submission failed: Requested node configuration is not available",
                )
        });
        return Err(io::Error::new(
            if rejected {
                io::ErrorKind::InvalidInput
            } else {
                io::ErrorKind::Other
            },
            reason.trim().to_owned(),
        ));
    }
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .split(';')
        .next()
        .unwrap_or("")
        .parse()
        .map_err(io::Error::other)
}

#[derive(Debug)]
pub struct Report {
    pub account: Account,
    pub id: Option<u64>,
    pub detail: String,
}

fn scheduler(cmd: &str, claim: &Claim) -> Command {
    let mut command = Command::new(cmd);
    command
        .arg(format!(
            "--clusters={}",
            claim.cluster.as_deref().expect("Slurm claim has cluster")
        ))
        .arg(format!("--user={}", claim.user))
        .arg(format!("--name={}", claim.name));
    command
}

fn allocation_id(claim: &Claim, launch: Launch, id: &str, name: &str) -> Option<u64> {
    let id = match claim.array_task {
        Some(index) => {
            let (base, task) = id.split_once('_')?;
            if task.parse::<usize>().ok()? != index {
                return None;
            }
            base
        }
        None => id,
    };
    id.parse::<u64>()
        .ok()
        .filter(|id| matches_allocation(&claim.name, launch, name, *id))
}
pub fn lookup(claim: &Claim, launch: Launch) -> io::Result<Report> {
    let identify = |id: &str, name: &str| allocation_id(claim, launch, id, name);
    // Accounting can lag or contain the previous attempt of a requeued allocation.
    // Query it before the controller, so the controller's live phase always wins.
    let mut accounting = scheduler("sacct", claim);
    if let Launch::Accepted(id) = launch {
        // An allocation canceled while held has no eligible time. Some sites
        // omit it from time-range queries unless the ID is also supplied.
        accounting.arg(format!("--jobs={id}"));
    }
    let history = output(accounting.args([
        "-X",
        "-n",
        "-P",
        &format!("--starttime={}", claim.submitted),
        "-o",
        if claim.array_task.is_some() {
            "JobID%64,JobName%200,State"
        } else {
            "JobIDRaw,JobName%200,State"
        },
    ]));
    let mut queue = scheduler("squeue", claim);
    if claim.array_task.is_some() {
        queue.arg("--array");
    }
    let live = output(queue.args(["-h", "--states=all", "-o", "%i|%j|%T|%R|%S|%N"]))?;
    for line in live.lines() {
        let mut fields = line.trim().split('|');
        let Some(id) = identify(fields.next().unwrap_or(""), fields.next().unwrap_or("")) else {
            continue;
        };
        let phase = fields
            .next()
            .ok_or_else(|| io::Error::other("squeue omitted job state"))?;
        let account = match phase {
            "PENDING" | "SPECIAL_EXIT" | "REQUEUED" | "REQUEUE_FED" | "REQUEUE_HOLD"
            | "RESV_DEL_HOLD" => Account::Pending,
            // The batch shell exits with the runner's status: 0 only once it published.
            "COMPLETED" => Account::Finished,
            "CANCELLED" | "FAILED" | "TIMEOUT" | "OUT_OF_MEMORY" | "PREEMPTED" | "NODE_FAIL"
            | "BOOT_FAIL" | "DEADLINE" | "REVOKED" => Account::Absent { accounted: true },
            _ => Account::Allocated,
        };
        let reason = fields.next().unwrap_or("");
        let start = fields.next().unwrap_or("");
        let node = fields.next().unwrap_or("");
        let mut detail = describe(phase, reason, node);
        if phase == "PENDING"
            && let Some(minutes) = minutes_until(start, &now())
        {
            detail.push_str(&expected_start(minutes, start));
        }
        return Ok(Report {
            account,
            id: Some(id),
            detail,
        });
    }
    let history = history?;
    let detail = history
        .lines()
        .filter_map(|line| {
            let mut f = line.trim().split('|');
            identify(f.next()?, f.next()?)?;
            let phase = f.next()?.split_whitespace().next()?;
            matches!(
                phase,
                "COMPLETED"
                    | "CANCELLED"
                    | "FAILED"
                    | "TIMEOUT"
                    | "OUT_OF_MEMORY"
                    | "PREEMPTED"
                    | "NODE_FAIL"
                    | "BOOT_FAIL"
                    | "DEADLINE"
                    | "REVOKED"
            )
            .then_some(phase)
        })
        .next_back();
    Ok(Report {
        account: match detail {
            Some("COMPLETED") => Account::Finished,
            _ => Account::Absent {
                accounted: detail.is_some(),
            },
        },
        id: None,
        detail: detail.map_or_else(String::new, |phase| describe(phase, "", "")),
    })
}

/// Slurm's phase, reason and node list as a sentence for the person watching the job.
fn describe(phase: &str, reason: &str, node: &str) -> String {
    let known = |value: &str| !value.is_empty() && !matches!(value, "None" | "(null)" | "n/a");
    let on = |verb: &str| {
        if known(node) {
            format!("{verb} on {node}")
        } else {
            verb.to_owned()
        }
    };
    match phase {
        "PENDING" if known(reason.trim_matches(['(', ')'])) => {
            format!("Waiting in the Slurm queue: {}", waiting_for(reason))
        }
        "PENDING" => "Waiting in the Slurm queue".into(),
        "CONFIGURING" => on("Slurm is starting the allocation"),
        "RUNNING" => on("Running"),
        "COMPLETING" => on("Finishing"),
        "SUSPENDED" | "STOPPED" => "Suspended by Slurm".into(),
        "REQUEUED" | "REQUEUE_FED" | "REQUEUE_HOLD" | "SPECIAL_EXIT" => "Requeued by Slurm".into(),
        "RESV_DEL_HOLD" => "Held by Slurm after its reservation was deleted".into(),
        "COMPLETED" => "Slurm finished the job".into(),
        "CANCELLED" => "Slurm cancelled the job".into(),
        "FAILED" => "The Slurm job failed".into(),
        "TIMEOUT" => "Slurm stopped the job at its time limit".into(),
        "OUT_OF_MEMORY" => "Slurm stopped the job: out of memory".into(),
        "PREEMPTED" => "Slurm preempted the job".into(),
        "NODE_FAIL" => "The Slurm node running the job failed".into(),
        "BOOT_FAIL" => "The Slurm node failed to boot".into(),
        "DEADLINE" => "Slurm stopped the job at its deadline".into(),
        "REVOKED" => "Slurm revoked the job".into(),
        other => format!("Slurm reports {}", other.to_lowercase().replace('_', " ")),
    }
}

/// Slurm's reason a job waits (`squeue %R`, in parentheses), as words.
fn waiting_for(reason: &str) -> String {
    let reason = reason.trim_matches(['(', ')']);
    match reason {
        "Priority" => "other jobs are ahead of it".into(),
        "Resources" => "the nodes it asked for are busy".into(),
        "Dependency" => "it starts after another job".into(),
        "BeginTime" => "it has a later start time".into(),
        "JobHeldUser" | "JobHeldAdmin" => "held".into(),
        "PartitionTimeLimit" => "its time limit is longer than the partition allows".into(),
        "ReqNodeNotAvail" | "PartitionDown" | "PartitionInactive" | "NodeDown" => {
            "the nodes it needs are not available".into()
        }
        _ if reason.contains("Limit") => "your account is at one of its job limits".into(),
        other => other.to_owned(),
    }
}

/// " · likely to start in about N minutes", from Slurm's estimate; a start more than a day
/// away reads as its date and time (`start` is `squeue %S`, the cluster's local time).
fn expected_start(minutes: i64, start: &str) -> String {
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let date = || {
        let (date, time) = start.trim().split_once('T')?;
        let mut parts = date.split('-').skip(1).map(|p| p.parse::<usize>().ok());
        let (month, day) = (parts.next()??, parts.next()??);
        Some(format!(
            " · likely to start on {day} {} at {}",
            MONTHS.get(month.checked_sub(1)?)?,
            time.get(..5)?
        ))
    };
    match minutes {
        ..=1 => " · likely to start in a minute".into(),
        2..=90 => format!(" · likely to start in about {minutes} minutes"),
        91..=1440 => format!(" · likely to start in about {} hours", (minutes + 30) / 60),
        _ => date().unwrap_or_else(|| {
            format!(
                " · likely to start in about {} days",
                (minutes + 720) / 1440
            )
        }),
    }
}

/// Minutes from `now` to Slurm's expected start (`squeue %S`), both the cluster's
/// local `YYYY-MM-DDTHH:MM:SS`, so no time zone is needed.
fn minutes_until(start: &str, now: &str) -> Option<i64> {
    fn seconds(text: &str) -> Option<i64> {
        let (date, time) = text.trim().split_once('T')?;
        let mut d = date.split('-').map(|s| s.parse::<i64>().ok());
        let (y, m, day) = (d.next()??, d.next()??, d.next()??);
        let mut t = time.split(':').map(|s| s.parse::<i64>().ok());
        let (h, min, s) = (t.next()??, t.next()??, t.next()??);
        // Days from 1970-01-01 for a proleptic Gregorian date.
        let (y, m) = if m <= 2 { (y - 1, m + 9) } else { (y, m - 3) };
        let era = y.div_euclid(400);
        let year = y - era * 400;
        let day_of_year = (153 * m + 2) / 5 + day - 1;
        let days = era * 146_097 + year * 365 + year / 4 - year / 100 + day_of_year - 719_468;
        Some(days * 86_400 + h * 3600 + min * 60 + s)
    }
    let minutes = (seconds(start)? - seconds(now)?).div_euclid(60);
    (minutes >= 0).then_some(minutes)
}

/// This host's local time in Slurm's format.
fn now() -> String {
    output(Command::new("date").arg("+%Y-%m-%dT%H:%M:%S"))
        .map(|text| text.trim().to_owned())
        .unwrap_or_default()
}

pub fn withdraw(claim: &Claim, id: u64) -> io::Result<()> {
    output(
        scheduler("scancel", claim).arg("--ctld").arg(
            claim
                .array_task
                .map_or_else(|| id.to_string(), |task| format!("{id}_{task}")),
        ),
    )
    .map(drop)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_job_is_warned_late_enough_to_work_first() {
        assert_eq!(warning_seconds(Some(1)), 12);
        assert_eq!(warning_seconds(Some(10)), 120);
        assert_eq!(warning_seconds(Some(60)), 300);
        assert_eq!(warning_seconds(None), 300);
        assert_eq!(checkpoint_options(Some(1))[0], "--signal=TERM@12");
    }

    #[test]
    fn a_waiting_job_says_why_and_when_it_may_start() {
        assert_eq!(
            describe("PENDING", "(Priority)", ""),
            "Waiting in the Slurm queue: other jobs are ahead of it"
        );
        assert_eq!(
            describe("PENDING", "(QOSMaxJobsPerUserLimit)", ""),
            "Waiting in the Slurm queue: your account is at one of its job limits"
        );
        assert_eq!(
            describe("PENDING", "(None)", ""),
            "Waiting in the Slurm queue"
        );
        assert_eq!(
            minutes_until("2026-11-30T00:05:00", "2026-11-29T23:50:30"),
            Some(14)
        );
        assert_eq!(minutes_until("N/A", "2026-11-29T23:50:30"), None);
        assert_eq!(
            minutes_until("2026-11-29T23:00:00", "2026-11-29T23:50:30"),
            None
        );
        assert_eq!(
            expected_start(14, "2026-11-30T00:05:00"),
            " · likely to start in about 14 minutes"
        );
        assert_eq!(
            expected_start(200, "2026-11-30T03:11:00"),
            " · likely to start in about 3 hours"
        );
        // Issue 35: Slurm forecast 4 December for a four-GPU request.
        assert_eq!(
            expected_start(4 * 1440, "2026-12-04T14:20:07"),
            " · likely to start on 4 Dec at 14:20"
        );
    }
}
