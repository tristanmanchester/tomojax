//! Connection tools for an agent setting up or repairing a connection: run a command on the
//! far host, look at the host that installs TomoJAX, and queue a tiny test job. Each goes
//! through the login that is already open and never starts one: when it has expired, the
//! tool fails with `LoginNeeded` and Studio asks the person to log in.
use super::{
    Failure, Profile,
    command::{self, Output, Route, quote},
};
use serde_json::{Value, json};
use std::process::Stdio;
use std::time::{Duration, Instant};

/// Output kept from a command, so a runaway one cannot flood the agent.
const KEEP: usize = 64 << 10;
/// How long a test job may wait in the queue and run.
const TEST_JOB: Duration = Duration::from_secs(900);

/// Marks where the remote command's own error output begins: SSH's verbose log before it
/// repeats the command it sends.
const BEGIN: &str = "TomoJAX: output of the command follows";

/// The remote command's own error output, after the mark.
fn remote_errors(text: &str) -> String {
    let lines: Vec<&str> = text.lines().map(|l| l.trim_end_matches('\r')).collect();
    let start = lines.iter().rposition(|l| *l == BEGIN).map_or(0, |i| i + 1);
    lines[start..]
        .iter()
        .filter(|l| {
            !l.is_empty()
                && !["Transferred: ", "Bytes per second"]
                    .iter()
                    .any(|p| l.starts_with(p))
        })
        .copied()
        .collect::<Vec<_>>()
        .join("\n")
}

fn tail(text: &str) -> String {
    if text.len() <= KEEP {
        return text.to_owned();
    }
    let mut start = text.len() - KEEP;
    while !text.is_char_boundary(start) {
        start += 1;
    }
    format!("…{}", &text[start..])
}

/// Run `script` with `sh` on hop `depth` (1 is the first host), without a login prompt.
fn shell(
    route: &Route<'_>,
    depth: usize,
    script: String,
    timeout: Duration,
) -> Result<command::Output, Failure> {
    let script = format!("printf '%s\\n' '{BEGIN}' >&2; {script}");
    route.run(depth, script, timeout, Stdio::null())
}

/// What `--run`, `--test-job`, `--probe` or `--discover` reports about the far host, or
/// None for any other option.
pub(super) fn report(
    option: &str,
    script: Option<&str>,
    route: Option<&Route<'_>>,
    profile: &Profile,
    executable: impl Fn(&Profile) -> Result<String, Failure>,
) -> Result<Option<String>, Failure> {
    if !matches!(option, "--run" | "--test-job" | "--probe" | "--discover") {
        return Ok(None);
    }
    let route = route.ok_or_else(|| Failure::blocked("Enter a remote computer address."))?;
    let report = match (option, script) {
        ("--run", Some(script)) => run(route, profile, script)?,
        ("--test-job", _) => test_job(route, profile)?,
        _ => {
            if let Some(host) = profile.hops().last() {
                eprintln!("Checking Studio's helper program on {host}…");
            }
            let found = super::discovery::discover(route, profile, executable)?;
            if option == "--discover" {
                return Ok(Some(found));
            }
            let mut report: Value =
                serde_json::from_str(&found).map_err(|e| Failure::blocked(e.to_string()))?;
            report["install_host"] = install_host(route, profile)?;
            report
        }
    };
    Ok(Some(report.to_string()))
}

/// `command` on the far host, as the user, through the open login: its exit code and the
/// last 64 KiB of each output.
pub(super) fn run(route: &Route<'_>, profile: &Profile, script: &str) -> Result<Value, Failure> {
    let output = shell(
        route,
        profile.hops().len(),
        script.to_owned(),
        Duration::from_secs(300),
    )?;
    Ok(
        json!({"code": output.code, "stdout": tail(&output.out), "stderr": tail(&remote_errors(&output.err))}),
    )
}

/// What the first host offers for installing TomoJAX: uv on the path or as a module, Python,
/// and whether its home folder is the far host's.
pub(super) fn install_host(route: &Route<'_>, profile: &Profile) -> Result<Value, Failure> {
    let probe = r#"uv=$(command -v uv || true)
module=false
if [ -f /etc/profile.d/modules.sh ]; then . /etc/profile.d/modules.sh >/dev/null 2>&1 && module -t avail uv 2>&1 | grep -q '^uv' && module=true; fi
python=$(command -v python3 || true)
home=$(df -P "$HOME" 2>/dev/null | tail -n 1 | awk '{print $1}')
avail=$(df -Pk "$HOME" 2>/dev/null | tail -n 1 | awk '{print $4}')
# A shared volume's free space says nothing of the account's quota on it (1 GB at Diamond).
if command -v quota >/dev/null 2>&1; then
  room=$(quota -w 2>/dev/null | awk -v vol="${home%/*}/" 'index($1, vol) == 1 { limit = $4 > 0 ? $4 : $3; if (limit > 0) print limit - $2 }' | head -n 1)
  if [ -n "$room" ] && { [ -z "$avail" ] || [ "$room" -lt "$avail" ]; }; then avail=$room; fi
fi
printf '{"uv":"%s","uv_module":%s,"python3":"%s","home":"%s","home_device":"%s","home_free_kib":"%s"}\n' "$uv" "$module" "$python" "$HOME" "$home" "$avail"
"#;
    let hop = |depth: usize| -> Result<Value, Failure> {
        let output = shell(route, depth, probe.into(), Duration::from_secs(60))?;
        probe_report(&output, &profile.hops()[depth - 1])
    };
    let first = hop(1)?;
    let depth = profile.hops().len();
    let shared = if depth > 1 {
        let last = hop(depth)?;
        json!(first["home_device"] == last["home_device"] && first["home"] == last["home"])
    } else {
        json!(true)
    };
    let mut report = first;
    report["home_shared_with_data_host"] = shared;
    Ok(report)
}

/// The report a host's install probe printed last, or why there is none.
fn probe_report(output: &Output, host: &str) -> Result<Value, Failure> {
    output
        .out
        .lines()
        .rev()
        .find_map(|l| serde_json::from_str(l).ok().filter(Value::is_object))
        .ok_or_else(|| {
            let errors = remote_errors(&output.err);
            let said: Vec<&str> = errors.lines().rev().take(4).collect();
            let said = said.into_iter().rev().collect::<Vec<_>>().join(" ");
            let said = if said.is_empty() {
                String::new()
            } else {
                format!(" It said: {said}")
            };
            Failure::blocked(format!(
                "Studio couldn't find out what {host} has for installing TomoJAX.{said} \
                 Check that you can log in to {host} and run commands there, then try again."
            ))
        })
}

/// Queue a job that imports TomoJAX on a compute node and lists its devices, wait for it,
/// and read back what it printed. Without Slurm the same runs as a process on the host.
pub(super) fn test_job(route: &Route<'_>, profile: &Profile) -> Result<Value, Failure> {
    let python = profile.python().unwrap_or("python3");
    let check = format!(
        "{} -c {}",
        quote(python),
        quote(
            "import json, socket, time\nt = time.time()\nimport tomojax, jax\nprint(json.dumps({'node': socket.gethostname(), 'tomojax': tomojax.__version__, 'devices': [str(d) for d in jax.devices()], 'import_s': round(time.time() - t, 1)}))"
        )
    );
    let slurm = profile
        .site
        .as_ref()
        .and_then(|s| s.partitions.as_ref())
        .is_some();
    let script = if slurm {
        let site = profile
            .site
            .as_ref()
            .ok_or_else(|| Failure::blocked("No site"))?;
        let mut tiny = site.recommend(None, None).ok_or_else(|| {
            Failure::blocked("Your account has no Slurm partition that can run a job.")
        })?;
        tiny.cores = Some(2);
        tiny.memory_mib = Some(8 << 10);
        tiny.time_minutes = Some(10);
        let defaults = profile.job_defaults()?;
        let resources = site
            .resolve(&defaults, &tiny)
            .map_err(|e| Failure::blocked(e.to_string()))?;
        let options = command::shell_command(&resources.arguments());
        format!(
            r#"dir="${{HOME}}/.cache/tomojax"; mkdir -p "$dir"
out=$(mktemp "$dir/test-job-XXXXXX.out")
id=$(sbatch --parsable -J tj-test -o "$out" {options} --wrap {wrap}) || exit 3
echo "job $id" >&2
end=$(( $(date +%s) + {limit} ))
while squeue -h -j "$id" 2>/dev/null | grep -q .; do
    if [ "$(date +%s)" -ge "$end" ]; then scancel "$id"; echo "Still waiting after {limit} s; cancelled job $id." >&2; rm -f "$out"; exit 4; fi
    sleep 5
done
sleep 2
cat "$out"; rm -f "$out"
sacct -n -X -j "$id" -o State,Elapsed,NodeList 2>/dev/null | head -n 1 >&2
"#,
            wrap = quote(&check),
            limit = TEST_JOB.as_secs(),
        )
    } else {
        check
    };
    let started = Instant::now();
    let output = shell(
        route,
        profile.hops().len(),
        script,
        TEST_JOB + Duration::from_secs(60),
    )?;
    let reported = output
        .out
        .lines()
        .rev()
        .find_map(|l| serde_json::from_str::<Value>(l).ok());
    let mut result = json!({
        "ok": output.success && reported.is_some(),
        "queued": slurm,
        "seconds": started.elapsed().as_secs(),
        "scheduler": tail(&remote_errors(&output.err)),
    });
    match reported {
        Some(found) => result["found"] = found,
        None => result["output"] = json!(tail(&output.out)),
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_host_whose_install_probe_prints_no_report_is_an_error_naming_it() {
        let output = |out: &str, err: &str| Output {
            success: true,
            code: Some(0),
            out: out.into(),
            err: err.into(),
        };
        let error = probe_report(&output("", "bash: df: command not found\n"), "beamline")
            .unwrap_err()
            .to_string();
        assert!(error.contains("beamline"), "{error}");
        assert!(error.contains("df: command not found"), "{error}");
        let report = probe_report(&output("motd\n{\"home\":\"/home/a\"}\n", ""), "b").unwrap();
        assert_eq!(report["home"], "/home/a");
    }
}
