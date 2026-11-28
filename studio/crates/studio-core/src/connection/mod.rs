// Ported from T3 Code (MIT, © 2026 T3 Tools Inc.), packages/ssh/src/errors.ts at d2c44031. See THIRD_PARTY_NOTICES.md.
//! Local and nested-SSH transports for a TomoJAX session worker.
mod auth;
mod command;
mod config;
mod deploy;
mod diagnostics;
pub use deploy::worker_path;
pub mod process;
mod prompt;
pub use prompt::{Challenge, SshPrompt, relay_prompt};
mod registry;
pub use registry::Registry;
mod stream;
mod supervisor;
mod terminal;

pub use auth::Login;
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
    fn ssh(message: &str) -> Self {
        if message
            .to_ascii_lowercase()
            .contains("remote host identification has changed")
        {
            return Self::blocked(
                "The host key has changed. SSH stopped because another computer may be answering at this address. Verify the new fingerprint with your site administrator before updating the trusted key.",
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

/// Entry point of the dedicated `tomojax-worker connect` process. The worker
/// installer supplies the executable path on the selected machine. Login
/// requires no installation. Serve inherits stdin and relays binary stdout.
pub fn connect(
    args: &[String],
    executable: impl FnOnce(&Profile) -> Result<String, Failure>,
    askpass: Option<&Path>,
) -> Result<i32, Failure> {
    let draft = matches!(args, [option, flag] if flag == "--profile-stdin" && option == "--login");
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
    let profile: Profile = if draft {
        let profile: Profile = serde_json::from_reader(io::stdin().lock())
            .map_err(|e| Failure::blocked(e.to_string()))?;
        profile.validate()?;
        profile
    } else {
        Profile::load(name)?
    };
    let route = command::Route::resolve(&profile)?;
    if option == "--login" {
        if let Some(route) = route {
            route.login(askpass, !draft)?;
        }
        return Ok(0);
    }
    if option == "--install" {
        let python = deploy::install(route.as_ref())?;
        println!("python = {}", toml::Value::String(python));
        return Ok(0);
    }
    if let Some(host) = profile.hops().last() {
        eprintln!("Checking the worker on {host}…");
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
        Err(e) if let Some(route) = route => Err(route.classify(e, profile.hops().len())),
        other => other,
    }
}
