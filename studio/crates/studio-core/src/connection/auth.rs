// Ported from T3 Code (MIT, © 2026 T3 Tools Inc.), packages/ssh/src/auth.ts at d2c44031. See THIRD_PARTY_NOTICES.md.
use std::{path::Path, process::Command};

pub(super) fn askpass(command: &mut Command, helper: Option<&Path>) {
    if let Some(helper) = helper {
        command
            .env("SSH_ASKPASS", helper)
            .env("SSH_ASKPASS_REQUIRE", "force");
        if std::env::var_os("DISPLAY").is_none() {
            command.env("DISPLAY", "tomojax");
        }
    }
}

pub(super) fn refused(message: &str) -> bool {
    let message = message.to_ascii_lowercase();
    [
        "permission denied (",
        "authentication failed",
        "too many authentication failures",
        "host key verification failed",
        "remote host identification has changed",
    ]
    .iter()
    .any(|pattern| message.contains(pattern))
}

use super::{
    Discovery, Failure, Profile, Status,
    process::{own_group, terminate},
};
use std::{
    fs::File,
    io::{self, Seek},
    process::{Child, Stdio},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetupStep {
    Login,
    Discover,
    Install { gpu: bool },
}
pub enum SetupReply {
    LoggedIn,
    Discovered(Discovery),
    Installed(String),
}

pub struct SetupTask {
    pub step: SetupStep,
    child: Option<Child>,
    prompts: Option<super::prompt::Prompts>,
    answered_at: u64,
    diagnostics: File,
    output: File,
}
impl SetupTask {
    pub fn login(worker: &Path, name: &str, helper: &Path) -> Result<Self, Failure> {
        let mut command = Command::new(worker);
        command.args(["connect", name, "--login"]);
        Self::spawn(command, None, helper, SetupStep::Login)
    }

    pub fn draft(
        worker: &Path,
        profile: &Profile,
        helper: &Path,
        step: SetupStep,
    ) -> Result<Self, Failure> {
        let option = match step {
            SetupStep::Login => "--login",
            SetupStep::Discover => "--discover",
            SetupStep::Install { gpu: true } => "--install-gpu",
            SetupStep::Install { gpu: false } => "--install-cpu",
        };
        let mut command = Command::new(worker);
        command.args(["connect", option, "--profile-stdin"]);
        Self::spawn(command, Some(profile), helper, step)
    }

    fn spawn(
        mut command: Command,
        profile: Option<&Profile>,
        helper: &Path,
        step: SetupStep,
    ) -> Result<Self, Failure> {
        let diagnostics = tempfile::tempfile()?;
        let output = tempfile::tempfile()?;
        let input = if let Some(profile) = profile {
            let mut input = tempfile::tempfile()?;
            serde_json::to_writer(&input, profile).map_err(|e| Failure::blocked(e.to_string()))?;
            input.rewind()?;
            Stdio::from(input)
        } else {
            Stdio::null()
        };
        command
            .stdin(input)
            .stdout(output.try_clone()?)
            .stderr(diagnostics.try_clone()?);
        let prompts = if step == SetupStep::Login {
            askpass(&mut command, Some(helper));
            Some(super::prompt::Prompts::open(&mut command)?)
        } else {
            None
        };
        let child = own_group(&mut command).spawn()?;
        Ok(Self {
            child: Some(child),
            prompts,
            answered_at: 0,
            diagnostics,
            output,
            step,
        })
    }

    pub fn progress(&self) -> io::Result<String> {
        self.diagnostics_since(0, 65536)
    }

    fn diagnostics_since(&self, start: u64, limit: u64) -> io::Result<String> {
        // pread leaves the child's shared write offset untouched.
        use std::os::unix::fs::FileExt;
        let end = self.diagnostics.metadata()?.len();
        let begin = start.max(end.saturating_sub(limit));
        let mut bytes = vec![0; end.saturating_sub(begin) as usize];
        let size = self.diagnostics.read_at(&mut bytes, begin)?;
        Ok(String::from_utf8_lossy(&bytes[..size]).trim().into())
    }

    pub fn next_prompt(&mut self) -> Result<Option<super::SshPrompt>, Failure> {
        let reason = self.diagnostics_since(self.answered_at, 4096)?;
        match &mut self.prompts {
            Some(prompts) => prompts.poll(&reason),
            None => Ok(None),
        }
    }

    pub fn answer(&mut self, answer: &str) -> Result<(), Failure> {
        self.answered_at = self.diagnostics.metadata()?.len();
        self.prompts
            .as_mut()
            .ok_or_else(Failure::interrupted)?
            .answer(answer)
    }

    pub fn poll(&mut self) -> Result<Option<SetupReply>, Failure> {
        let Some(status) = self
            .child
            .as_mut()
            .ok_or_else(Failure::interrupted)?
            .try_wait()?
        else {
            return Ok(None);
        };
        if !status.success() {
            let kind = match status.code() {
                Some(3) => Status::LoginNeeded,
                Some(5) => Status::Blocked,
                Some(6) => Status::InnerRefusal,
                Some(130) => Status::Interrupted,
                _ => Status::Transient,
            };
            let diagnostic = self.progress()?;
            let detail = if matches!(self.step, SetupStep::Install { .. }) {
                diagnostic.lines().last().unwrap_or("").to_owned()
            } else {
                diagnostic
                    .rsplit_once("TomoJAX login failed: ")
                    .map_or(diagnostic.as_str(), |(_, detail)| detail)
                    .to_owned()
            };
            return Err(Failure::new(
                kind,
                if detail.is_empty() {
                    format!("The connection process ended with {status}. Try connecting again.")
                } else {
                    detail
                },
            ));
        }
        self.output.rewind()?;
        let invalid = |e: serde_json::Error| {
            Failure::blocked(format!(
                "The connection process returned an unreadable reply: {e}"
            ))
        };
        Ok(Some(match self.step {
            SetupStep::Login => SetupReply::LoggedIn,
            SetupStep::Discover => {
                SetupReply::Discovered(serde_json::from_reader(&self.output).map_err(invalid)?)
            }
            SetupStep::Install { .. } => {
                SetupReply::Installed(serde_json::from_reader(&self.output).map_err(invalid)?)
            }
        }))
    }
}
impl Drop for SetupTask {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take()
            && matches!(child.try_wait(), Ok(None))
        {
            // The UI releases its socket and secure field immediately. The reaper
            // waits for the connector to stop SSH and any provisional masters.
            super::process::request_termination(&child);
            std::thread::spawn(move || {
                let _ = terminate(&mut child);
            });
        }
    }
}
