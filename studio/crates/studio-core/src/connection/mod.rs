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
    fn ssh(message: &str) -> Self {
        if message
            .to_ascii_lowercase()
            .contains("remote host identification has changed")
        {
            return Self::blocked(
                "The host key has changed. SSH stopped because another computer may be answering at this address. Verify the new fingerprint with your site administrator before updating the trusted key.",
            );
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
    let draft = matches!(args, [option, flag] if flag == "--profile-stdin" && matches!(option.as_str(), "--login" | "--discover" | "--install-cpu" | "--install-gpu"));
    let (name, option) = match args {
        [name] => (name, ""),
        [option, flag] if draft => (flag, option.as_str()),
        [name, option] if matches!(option.as_str(), "--check" | "--login" | "--install") => {
            (name, option.as_str())
        }
        _ => {
            return Err(Failure::new(
                Status::Usage,
                "Usage: tomojax-worker connect NAME [--login | --check | --install]",
            ));
        }
    };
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
        let login_host = profile.hops().first().map_or(host, String::as_str);
        let python = deploy::install(
            route.as_ref(),
            option != "--install-cpu",
            profile.envs.as_deref(),
        )
        .map_err(|e| {
            // The installer's own diagnostic already names the alternatives.
            e.at("Installing TomoJAX", login_host, "")
        })?;
        if draft {
            println!("{}", serde_json::Value::String(python));
            return Ok(0);
        }
        println!("python = {}", toml::Value::String(python));
        return Ok(0);
    }
    if let Some(host) = profile.hops().last() {
        eprintln!("Checking Studio's helper program on {host}…");
    }
    if option == "--discover" {
        let route = route.ok_or_else(|| Failure::blocked("Enter a remote computer address."))?;
        let report = discovery::discover(&route, &profile, executable)?;
        println!("{report}");
        return Ok(0);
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
