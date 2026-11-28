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
    Failure, Profile,
    process::{own_group, terminate},
};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    process::{Child, ExitStatus, Stdio},
};

pub struct Login {
    child: Option<Child>,
    diagnostics: File,
    prompts: super::prompt::Prompts,
    answered_at: u64,
}
impl Login {
    pub fn start(worker: &Path, name: &str, helper: &Path) -> Result<Self, Failure> {
        let mut command = Command::new(worker);
        command.args(["connect", name, "--login"]);
        Self::spawn(command, None, helper)
    }

    pub fn draft(worker: &Path, profile: &Profile, helper: &Path) -> Result<Self, Failure> {
        let mut command = Command::new(worker);
        command.args(["connect", "--login", "--profile-stdin"]);
        Self::spawn(command, Some(profile), helper)
    }

    fn spawn(
        mut command: Command,
        profile: Option<&Profile>,
        helper: &Path,
    ) -> Result<Self, Failure> {
        let diagnostics = tempfile::tempfile()?;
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
            .stdout(Stdio::null())
            .stderr(diagnostics.try_clone()?);
        askpass(&mut command, Some(helper));
        let prompts = super::prompt::Prompts::open(&mut command)?;
        let child = own_group(&mut command).spawn()?;
        Ok(Self {
            child: Some(child),
            diagnostics,
            prompts,
            answered_at: 0,
        })
    }

    pub fn next_prompt(&mut self) -> Result<Option<super::SshPrompt>, Failure> {
        use std::os::unix::fs::FileExt;
        let end = self.diagnostics.metadata()?.len();
        let start = self.answered_at.max(end.saturating_sub(4096));
        let mut bytes = vec![0; end.saturating_sub(start) as usize];
        let n = self.diagnostics.read_at(&mut bytes, start)?;
        self.prompts.poll(&String::from_utf8_lossy(&bytes[..n]))
    }
    pub fn answer(&mut self, answer: &str) -> Result<(), Failure> {
        self.answered_at = self.diagnostics.metadata()?.len();
        self.prompts.answer(answer)
    }

    pub fn poll(&mut self) -> Result<Option<(ExitStatus, String)>, Failure> {
        let Some(status) = self
            .child
            .as_mut()
            .ok_or_else(Failure::interrupted)?
            .try_wait()?
        else {
            return Ok(None);
        };
        let offset = self.diagnostics.metadata()?.len().saturating_sub(65536);
        self.diagnostics.seek(SeekFrom::Start(offset))?;
        let mut bytes = Vec::new();
        self.diagnostics
            .by_ref()
            .take(65536)
            .read_to_end(&mut bytes)?;
        let log = String::from_utf8_lossy(&bytes);
        let detail = log
            .rsplit_once("TomoJAX login failed: ")
            .map_or(log.as_ref(), |(_, error)| error);
        Ok(Some((status, detail.trim().into())))
    }
}
impl Drop for Login {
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
