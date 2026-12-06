// Ported from T3 Code (MIT, © 2026 T3 Tools Inc.), packages/ssh/src/command.ts and tunnel.ts at d2c44031. See THIRD_PARTY_NOTICES.md.
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use super::diagnostics::{ARRIVED, Diagnostics, Stage};
use super::process::{Owned, login_lock, runtime_dir};
use super::{Failure, Profile, Status, auth};

pub(super) const STARTUP: Duration = Duration::from_secs(20);
const RECHECK: Duration = Duration::from_secs(10);
const LOGIN: Duration = Duration::from_secs(120);

pub(super) fn quote(arg: &str) -> String {
    format!("'{}'", arg.replace('\'', "'\\''"))
}
pub(super) fn shell_command(args: &[String]) -> String {
    args.iter()
        .map(|arg| quote(arg))
        .collect::<Vec<_>>()
        .join(" ")
}

pub(super) struct Output {
    pub success: bool,
    pub code: Option<i32>,
    pub out: String,
    pub err: String,
}
pub(super) fn probe(
    command: &mut Command,
    timeout: Duration,
    stage: Stage,
) -> Result<Output, Failure> {
    probe_with_progress(command, timeout, stage, false, Stdio::null(), false)
}

pub(super) fn probe_with_progress(
    command: &mut Command,
    timeout: Duration,
    stage: Stage,
    interactive: bool,
    input: Stdio,
    forward: bool,
) -> Result<Output, Failure> {
    let mut out = tempfile::tempfile()?;

    command
        .stdin(input)
        .stdout(out.try_clone()?)
        .stderr(Stdio::piped());
    let terminal;
    let mut child = Owned::spawn(command)?;
    terminal = if interactive {
        super::terminal::Terminal::lend(&child.0)?
    } else {
        None
    };
    let pipe = child
        .0
        .stderr
        .take()
        .ok_or_else(|| Failure::blocked("Missing command stderr"))?;
    let mut diagnostics = Diagnostics::new(pipe, stage, timeout, forward);
    let status = diagnostics.wait(&mut child, "The command did not finish")?;
    drop(terminal);
    let offset = out.metadata()?.len().saturating_sub(65536);
    out.seek(SeekFrom::Start(offset))?;
    let mut bytes = Vec::new();
    out.take(65536).read_to_end(&mut bytes)?;
    Ok(Output {
        success: status.success(),
        code: status.code(),
        out: String::from_utf8_lossy(&bytes).trim().to_owned(),
        err: String::from_utf8_lossy(&diagnostics.tail).trim().to_owned(),
    })
}

pub(super) struct Route<'a> {
    hops: &'a [String],
    options: Vec<String>,
    dir: PathBuf,
    key: String,
    jump: Option<Jump>,
}
// The local SSH client can answer challenges on the data host through a gateway.
struct Jump {
    socket: PathBuf,
    proxy: String,
}

fn settings(host: &str) -> Result<BTreeMap<String, String>, Failure> {
    let output = probe(
        Command::new("ssh").args(["-G", "--", host]),
        RECHECK,
        Stage::Local,
    )?;
    if !output.success {
        return Err(Failure::blocked(output.err));
    }
    let mut values = BTreeMap::new();
    for (key, value) in output
        .out
        .lines()
        .filter_map(|l| l.trim().split_once(char::is_whitespace))
    {
        values
            .entry(key.to_owned())
            .or_insert_with(|| value.trim().to_owned());
    }
    Ok(values)
}

// Newly opened masters should outlive a completed login only. Stop accepting
// new sessions on failure without interrupting existing users of a shared master.
#[derive(Default)]
struct ProvisionalMasters(Vec<Command>);
impl Drop for ProvisionalMasters {
    fn drop(&mut self) {
        for stop in self.0.iter_mut().rev() {
            let _ = stop
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
}

impl<'a> Route<'a> {
    pub fn resolve(profile: &'a Profile) -> Result<Option<Self>, Failure> {
        let hops = profile.hops();
        let Some(first) = hops.first() else {
            return Ok(None);
        };
        let resolved = settings(first)?;
        let values: BTreeMap<_, _> = resolved
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let dir = runtime_dir()?;
        let socket = values.get("controlpath").copied().filter(|p| *p != "none");
        let identity = ["hostname", "user", "port", "proxyjump", "proxycommand"]
            .map(|key| values.get(key).copied().unwrap_or(""));
        let fallback = format!("{first}\0{}", identity.join("\0"));
        let key = blake3::hash(socket.unwrap_or(&fallback).as_bytes()).to_hex()[..16].to_owned();
        let mut options = Vec::new();
        if socket.is_none() {
            options.extend(["-S".into(), dir.join(&key).to_string_lossy().into_owned()]);
        }
        if values
            .get("controlmaster")
            .is_none_or(|v| matches!(*v, "no" | "false"))
        {
            options.extend(["-o".into(), "ControlMaster=auto".into()]);
        }
        if values
            .get("controlpersist")
            .is_none_or(|v| matches!(*v, "no" | "0"))
        {
            options.extend(["-o".into(), "ControlPersist=8h".into()]);
        }
        let jump = if let Some(inner) = hops.get(1) {
            let config = settings(inner)?;
            let host = config.get("hostname").unwrap_or(inner);
            let port = config.get("port").map_or("22", String::as_str);
            let user = config.get("user").map_or("", String::as_str);
            let identity = format!("{key}\0{first}\0{inner}\0{host}\0{port}\0{user}");
            let hash = blake3::hash(identity.as_bytes()).to_hex();
            let mut proxy = [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
            ]
            .map(String::from)
            .to_vec();
            proxy.extend(options.clone());
            proxy.extend([
                "-W".into(),
                format!("[{host}]:{port}"),
                "--".into(),
                first.clone(),
            ]);
            Some(Jump {
                socket: dir.join(format!("via-{}", &hash[..16])),
                // OpenSSH expands percent tokens before passing this string to the shell.
                proxy: format!("ProxyCommand={}", shell_command(&proxy).replace('%', "%%")),
            })
        } else {
            None
        };
        Ok(Some(Self {
            hops,
            options,
            dir,
            key,
            jump,
        }))
    }

    fn args(batch: bool) -> Vec<String> {
        [
            "-v",
            "-T",
            "-o",
            if batch {
                "BatchMode=yes"
            } else {
                "BatchMode=no"
            },
            "-o",
            if batch {
                "StrictHostKeyChecking=yes"
            } else {
                "StrictHostKeyChecking=ask"
            },
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=15",
        ]
        .map(String::from)
        .into()
    }

    pub(super) fn command(&self, depth: usize, mut remote: String, batch: bool) -> Command {
        remote = format!("printf '%s\\n' '{ARRIVED}' >&2; {remote}");
        if depth == 2
            && let Some(jump) = &self.jump
            && (!batch || jump.socket.exists())
        {
            let mut command = Command::new("ssh");
            command
                .args(Self::args(batch))
                .arg("-S")
                .arg(&jump.socket)
                .args([
                    "-o",
                    "ControlMaster=auto",
                    "-o",
                    "ControlPersist=8h",
                    "-o",
                    &jump.proxy,
                    "--",
                    &self.hops[1],
                    &remote,
                ])
                .env("LC_ALL", "C");
            if batch {
                command.env("SSH_ASKPASS_REQUIRE", "never");
            }
            return command;
        }
        // A preconfigured gateway can itself own the key or SSH alias for the next hop.
        for hop in self.hops[1..depth].iter().rev() {
            let mut args = vec!["ssh".into()];
            args.extend(Self::args(true));
            args.extend(["--".into(), hop.clone(), remote]);
            remote = format!("LC_ALL=C exec {}", shell_command(&args));
        }
        let mut cmd = Command::new("ssh");
        cmd.args(Self::args(batch))
            .args(&self.options)
            .args(["--", &self.hops[0], &remote])
            .env("LC_ALL", "C");
        if batch {
            cmd.env("SSH_ASKPASS_REQUIRE", "never");
        }
        cmd
    }

    pub fn worker(&self, profile: &Profile, program: &str) -> Result<Command, Failure> {
        let mut args = vec![program.to_string()];
        args.extend(profile.worker_args()?);
        let exec = format!("LC_ALL=C exec {}", shell_command(&args));
        Ok(self.command(self.hops.len(), exec, true))
    }

    /// Run `script` on hop `depth` (1 is the first host) without a login prompt. SSH's own
    /// failure (exit 255) is an error; the script's is in the output.
    pub(super) fn run(
        &self,
        depth: usize,
        script: String,
        timeout: Duration,
        input: Stdio,
    ) -> Result<Output, Failure> {
        let output = probe_with_progress(
            &mut self.command(depth, script, true),
            timeout,
            Stage::Ssh(STARTUP),
            false,
            input,
            false,
        )
        .map_err(|e| self.classify(e, depth))?;
        if output.code == Some(255) {
            return Err(self.classify(Failure::ssh(output.err.trim()), depth));
        }
        Ok(output)
    }

    pub fn classify(&self, error: Failure, depth: usize) -> Failure {
        if !matches!(error.status, Status::Transient | Status::LoginNeeded) {
            return error;
        }
        let recheck = probe(
            &mut self.command(1, "true".into(), true),
            RECHECK,
            Stage::Ssh(RECHECK),
        );
        if recheck
            .as_ref()
            .is_err_and(|e| e.status == Status::Interrupted)
        {
            return Failure::interrupted();
        }
        let answered = recheck.as_ref().is_ok_and(|o| o.success);
        let refused = recheck.as_ref().is_ok_and(|o| auth::refused(&o.err));
        if error.status.needs_login() {
            if answered && depth > 1 {
                let host = &self.hops[depth - 1];
                return Failure::new(
                    Status::InnerRefusal,
                    format!("Log in to {host} to continue."),
                );
            }
            let host = &self.hops[0];
            let message = if depth == 1 || refused {
                format!("Log in to {host} to continue.")
            } else {
                "Log in to the connection to continue.".into()
            };
            return Failure::new(Status::LoginNeeded, message);
        }
        let observation = if answered {
            "answered"
        } else if refused {
            "requested a login"
        } else {
            "did not answer"
        };
        Failure::silent(format!(
            "{}. The gateway {observation} when Studio checked again.",
            error.message.trim_end_matches('.')
        ))
    }

    fn login_failure(&self, message: &str, depth: usize) -> Failure {
        let error = self.classify(Failure::ssh(message), depth);
        if error.status != Status::Blocked {
            return error.at(
                "SSH login",
                &self.hops[depth - 1],
                "Check the address and sign-in details, then reconnect.",
            );
        }
        Failure::new(
            error.status,
            format!("{}: {}", self.hops[depth - 1], error.message),
        )
    }

    fn control(&self, depth: usize, operation: &str) -> Command {
        let mut cmd = Command::new("ssh");
        if depth == 2
            && let Some(jump) = &self.jump
        {
            cmd.arg("-S").arg(&jump.socket);
        } else {
            cmd.args(&self.options);
        }
        cmd.args(["-O", operation, "--", &self.hops[depth - 1]]);
        cmd
    }

    pub fn login(&self, helper: Option<&Path>) -> Result<(), Failure> {
        let _lock = login_lock(&self.dir, &self.key, Instant::now() + LOGIN)?;
        let mut opened = ProvisionalMasters::default();
        for depth in 1..=self.hops.len() {
            // A gateway that reaches the next host by itself (a site key, Kerberos) needs
            // no second login, for a new connection as for a saved one.
            if depth == 2 && self.jump.as_ref().is_some_and(|j| !j.socket.exists()) {
                let nested = probe(
                    &mut self.command(depth, "true".into(), true),
                    STARTUP,
                    Stage::Ssh(STARTUP),
                )?;
                if nested
                    .err
                    .contains("REMOTE HOST IDENTIFICATION HAS CHANGED")
                {
                    return Err(self.login_failure(&nested.err, depth));
                }
                if nested.success {
                    eprintln!("{} answered", self.hops[1]);
                    continue;
                }
            }
            if !probe(&mut self.control(depth, "check"), RECHECK, Stage::Local)?.success {
                opened.0.push(self.control(depth, "stop"));
            }
            let mut command = self.command(depth, "true".into(), false);
            command
                .env("TOMOJAX_LOGIN_HOST", &self.hops[depth - 1])
                .env("TOMOJAX_LOGIN_HOP", depth.to_string())
                .env("TOMOJAX_LOGIN_HOPS", self.hops.len().to_string())
                .env("TOMOJAX_ASKPASS_RELAY", "1");
            auth::askpass(&mut command, helper);
            let output = probe_with_progress(
                &mut command,
                LOGIN,
                Stage::Ssh(LOGIN),
                helper.is_none() && std::env::var("SSH_ASKPASS_REQUIRE").as_deref() != Ok("force"),
                Stdio::null(),
                std::env::var_os("TOMOJAX_PROMPT_SOCKET").is_some(),
            )?;
            if !output.success {
                return Err(self.login_failure(&output.err, depth));
            }
            let checked = probe(&mut self.control(depth, "check"), RECHECK, Stage::Local)?;
            if !checked.success {
                return Err(Failure::blocked(format!(
                    "SSH logged in, but couldn't keep the connection open to reuse it: {}",
                    checked.err
                )));
            }
            eprintln!("{} answered", self.hops[depth - 1]);
        }
        opened.0.clear();
        Ok(())
    }
}
