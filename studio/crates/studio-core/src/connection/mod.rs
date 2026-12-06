// Ported from T3 Code (MIT, © 2026 T3 Tools Inc.), packages/ssh/src/errors.ts at d2c44031. See THIRD_PARTY_NOTICES.md.
//! Local and nested-SSH transports for a TomoJAX session worker.
mod auth;
mod command;
mod config;
mod deploy;
mod diagnostics;
mod discovery;
pub use deploy::worker_path;
pub use discovery::{Discovery, inspect_host, inspect_site};
pub mod process;
mod prompt;
pub use prompt::{Challenge, SshPrompt, relay_prompt};
mod registry;
pub use registry::Registry;
mod stream;
mod supervisor;
mod terminal;
mod tools;

pub use auth::{SetupReply, SetupStep, SetupTask};
pub use config::Profile;
use std::{fmt, io, path::Path, process::Command};
pub use supervisor::{Owner, State};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Status {
    Usage = 2,
    LoginNeeded = 3,
    Transient = 4,
    Blocked = 5,
    InnerRefusal = 6,
    Interrupted = 130,
}

impl Status {
    pub fn needs_login(self) -> bool {
        matches!(self, Self::LoginNeeded | Self::InnerRefusal)
    }
}

#[derive(Debug)]
pub struct Failure {
    pub status: Status,
    pub message: String,
}
impl Failure {
    fn new(status: Status, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
    fn silent(message: impl Into<String>) -> Self {
        Self::new(Status::Transient, message)
    }
    fn blocked(message: impl Into<String>) -> Self {
        Self::new(Status::Blocked, message)
    }
    fn interrupted() -> Self {
        Self::new(Status::Interrupted, "Connection cancelled")
    }
    /// Keep the stage and the complete remote diagnostic together. The session
    /// supervisor receives one stderr line per event, including at disconnect.
    fn at(self, stage: &str, host: &str, next: &str) -> Self {
        if self.status == Status::Interrupted || self.status.needs_login() {
            return self;
        }
        let detail = sentence(&self.message.lines().collect::<Vec<_>>().join(" "));
        Self::new(
            self.status,
            format!("{stage} on {host} failed. {detail} {next}")
                .trim_end()
                .to_owned(),
        )
    }
    /// "Studio couldn't `what`: the remote diagnostic. `next`", for a step that does
    /// something to the computer rather than checking it.
    fn couldnt(self, what: &str, next: &str) -> Self {
        if self.status == Status::Interrupted || self.status.needs_login() {
            return self;
        }
        let detail = sentence(&self.message.lines().collect::<Vec<_>>().join(" "));
        let said = if detail.is_empty() {
            ".".to_owned()
        } else {
            // "Disk quota exceeded" continues the sentence as "disk quota exceeded"; "SSH …"
            // keeps its capitals.
            let mut chars = detail.chars();
            let lower = match (chars.next(), chars.next()) {
                (Some(first), Some(second)) if second.is_lowercase() => {
                    first.to_lowercase().chain(detail.chars().skip(1)).collect()
                }
                _ => detail.clone(),
            };
            format!(": {}", lower.trim_end_matches('.'))
        };
        Self::new(
            self.status,
            format!("Studio couldn't {what}{said}. {next}")
                .trim_end()
                .to_owned(),
        )
    }
    fn ssh(message: &str) -> Self {
        if message
            .to_ascii_lowercase()
            .contains("remote host identification has changed")
        {
            return Self::blocked(changed_key(message));
        }
        if message.contains("administratively prohibited") {
            return Self::blocked(
                "The SSH gateway refused to pass the connection on to the computer. Ask your site for a gateway that allows it, or connect directly.",
            );
        }
        let status = if auth::refused(message) {
            Status::LoginNeeded
        } else {
            Status::Transient
        };
        Self::new(
            status,
            if message.is_empty() {
                "SSH disconnected before answering"
            } else {
                message
            },
        )
    }
}
/// A diagnostic line as a sentence, so the advice after it reads as a sentence too.
/// What to do when SSH refuses a computer whose key changed: the key it now sends, and the
/// command SSH gives for forgetting the old one, both from SSH's own report.
fn changed_key(report: &str) -> String {
    let fingerprint = report
        .split_whitespace()
        .find(|word| word.starts_with("SHA256:"))
        .map(|f| format!(" Its new key's fingerprint is {}.", f.trim_end_matches('.')));
    let forget = report
        .lines()
        .map(str::trim)
        .find(|line| line.starts_with("ssh-keygen "))
        .map_or_else(
            || "remove its old key from ~/.ssh/known_hosts".to_owned(),
            |command| format!("run {command}"),
        );
    format!(
        "It answered with a different key than before, so SSH stopped: another computer may be answering at its address.{} Ask your site whether the key changed. If it did, {forget} on this computer, then connect again.",
        fingerprint.unwrap_or_default()
    )
}

fn sentence(line: &str) -> String {
    let line = line.trim();
    if line.is_empty() || line.ends_with(['.', '!', '?', '…']) {
        line.to_owned()
    } else {
        format!("{line}.")
    }
}

/// Marks the final failure a setup run prints after its progress lines, so Studio shows
/// the failure without the progress.
pub const FAILURE_MARK: &str = "TomoJAX connection failed: ";

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.message.fmt(f)
    }
}
impl std::error::Error for Failure {}
impl From<io::Error> for Failure {
    fn from(e: io::Error) -> Self {
        Self::blocked(e.to_string())
    }
}

fn read_profile(name: &str, draft: bool) -> Result<Profile, Failure> {
    if !draft {
        return Profile::load(name);
    }
    let profile: Profile =
        serde_json::from_reader(io::stdin().lock()).map_err(|e| Failure::blocked(e.to_string()))?;
    profile.validate()?;
    Ok(profile)
}

/// Entry point of the dedicated `tomojax-worker connect` process. The worker
/// installer supplies the executable path on the selected machine. Login
/// requires no installation. Serve inherits stdin and relays binary stdout.
pub fn connect(
    args: &[String],
    executable: impl Fn(&Profile) -> Result<String, Failure>,
    askpass: Option<&Path>,
) -> Result<i32, Failure> {
    const DRAFTS: [&str; 6] = [
        "--login",
        "--discover",
        "--install-cpu",
        "--install-gpu",
        "--check",
        "--probe",
    ];
    const SAVED: [&str; 6] = [
        "--check",
        "--login",
        "--install",
        "--probe",
        "--test-job",
        "--save",
    ];
    let draft = matches!(args, [option, flag] if flag == "--profile-stdin" && DRAFTS.contains(&option.as_str()));
    let (name, option, script) = match args {
        [name] => (name, "", None),
        [option, flag] if draft => (flag, option.as_str(), None),
        [name, option] if SAVED.contains(&option.as_str()) => (name, option.as_str(), None),
        [name, option, script] if option == "--run" => (name, "--run", Some(script.as_str())),
        _ => {
            return Err(Failure::new(
                Status::Usage,
                "Usage: tomojax-worker connect NAME [--login | --check | --install | --probe | --test-job | --save | --run COMMAND]",
            ));
        }
    };
    if option == "--save" {
        return save(name);
    }
    process::handle_signals()?;
    let profile = read_profile(name, draft)?;
    let host = profile
        .hops()
        .last()
        .map_or("this computer", String::as_str);
    let route = command::Route::resolve(&profile).map_err(|e| {
        e.at(
            "Looking up the address",
            host,
            "Check the host and gateway addresses in Connections.",
        )
    })?;
    if option == "--login" {
        if let Some(route) = route {
            route.login(askpass)?;
        }
        return Ok(0);
    }
    if matches!(option, "--install" | "--install-gpu" | "--install-cpu") {
        return install(option, draft, &profile, route.as_ref());
    }
    if let Some(report) = tools::report(option, script, route.as_ref(), &profile, &executable)? {
        println!("{report}");
        return Ok(0);
    }
    if route.is_some() {
        eprintln!("Checking Studio's helper program on {host}…");
    }
    let program = executable(&profile)?;
    let mut command = if let Some(route) = &route {
        route.worker(&profile, &program)
    } else {
        let mut cmd = Command::new(program);
        cmd.args(profile.worker_args());
        cmd
    };
    match stream::session(
        &mut command,
        option == "--check",
        if route.is_some() {
            diagnostics::Stage::Ssh(command::STARTUP)
        } else {
            diagnostics::Stage::Local
        },
        command::STARTUP,
    ) {
        Err(e) if let Some(route) = route => Err(route.classify(e, profile.hops().len()).at(
            "Starting TomoJAX",
            host,
            "Check the connection settings, then retry.",
        )),
        other => other,
    }
}

/// Keep the profile that arrives on stdin, as the setup screen writes it, under `name`.
fn save(name: &str) -> Result<i32, Failure> {
    let profile = read_profile(name, true)?;
    let prior = Profile::load(name).ok();
    Profile::save(name, prior.as_ref(), &profile)?;
    println!("{}", serde_json::json!({"saved": name}));
    Ok(0)
}

/// Install this release on the first host and print its interpreter: as JSON for a draft
/// profile, as the profile's `python` line otherwise.
fn install(
    option: &str,
    draft: bool,
    profile: &Profile,
    route: Option<&command::Route<'_>>,
) -> Result<i32, Failure> {
    let login_host = profile
        .hops()
        .first()
        .map_or("this computer", String::as_str);
    let python = deploy::install(route, option != "--install-cpu", profile.envs.as_deref())
        // The installer's own diagnostic already names the alternatives.
        .map_err(|e| {
            e.couldnt(
                &format!("install TomoJAX {} on {login_host}", crate::TOMOJAX_VERSION),
                &format!("Choose an existing Python environment instead, or ask your site how {login_host} reaches the Python package index."),
            )
        })?;
    if draft {
        println!("{}", serde_json::Value::String(python));
    } else {
        println!("python = {}", toml::Value::String(python));
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_changed_key_is_shown_with_the_command_that_forgets_the_old_one() {
        let report = "WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!
The fingerprint for the ED25519 key sent by the remote host is
SHA256:gcp0O4oNHsCuFIeHSfNdNeb4JL/8w8Pq4Z3ZBoIitHQ.
Offending ED25519 key in /home/me/.ssh/known_hosts:3
  remove with:
  ssh-keygen -f '/home/me/.ssh/known_hosts' -R 'gateway.example'
Host key verification failed.";
        let failure = super::Failure::ssh(report);
        assert_eq!(failure.status, super::Status::Blocked);
        let words = failure.message;
        assert!(
            words.contains("fingerprint is SHA256:gcp0O4oNHsCuFIeHSfNdNeb4JL/8w8Pq4Z3ZBoIitHQ."),
            "{words}"
        );
        assert!(
            words.contains("run ssh-keygen -f '/home/me/.ssh/known_hosts' -R 'gateway.example' on this computer"),
            "{words}"
        );
        // A report without them still says what to do.
        let bare = super::Failure::ssh("WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!").message;
        assert!(
            bare.contains("remove its old key from ~/.ssh/known_hosts"),
            "{bare}"
        );
    }
}
