//! SSH tries the addresses of a destination in order. An address attempt is
//! progress; the worker's own startup budget begins on the last host.
use super::{
    Failure,
    command::STARTUP,
    process::{Owned, active},
};
use std::{
    io::{Read, Write},
    os::fd::{AsRawFd, RawFd},
    process::{ChildStderr, ExitStatus},
    time::{Duration, Instant},
};

pub(super) const ARRIVED: &str = "TomoJAX: SSH destination reached";
const TAIL: usize = 65536;

#[derive(Clone, Copy)]
pub(super) enum Stage {
    Local,
    // Maximum silence before we reach the last host.
    Ssh(Duration),
    Remote,
}

pub(super) struct Diagnostics {
    pipe: Option<ChildStderr>,
    stage: Stage,
    forward: bool,
    partial: Vec<u8>,
    pub tail: Vec<u8>,
    pub deadline: Option<Instant>,
    timeout: Duration,
}

impl Diagnostics {
    pub fn new(pipe: ChildStderr, stage: Stage, timeout: Duration, forward: bool) -> Self {
        Self {
            pipe: Some(pipe),
            stage,
            forward,
            partial: Vec::new(),
            tail: Vec::new(),
            deadline: Some(
                Instant::now()
                    + match stage {
                        Stage::Ssh(silence) => silence,
                        _ => timeout,
                    },
            ),
            timeout,
        }
    }

    fn line(&mut self, line: &[u8]) -> std::io::Result<()> {
        if !matches!(self.stage, Stage::Local) {
            // Ubuntu OpenSSH logs the server's keyboard-interactive name and
            // instructions at debug1. Preserve its words alongside ordinary stderr.
            for prefix in [
                b"debug1: input_userauth_info_req: kbd int inst: ".as_slice(),
                b"debug1: input_userauth_info_req: kbd int name: ",
            ] {
                if let Some(message) = line.strip_prefix(prefix) {
                    return self.record(message);
                }
            }
            let text = String::from_utf8_lossy(line);
            let text = text.trim_end();
            if let Some(debug) = text.strip_prefix("debug1: ") {
                if let Stage::Ssh(silence) = self.stage
                    && let Some(address) = debug.strip_prefix("Connecting to ")
                {
                    eprintln!("SSH is connecting to {address}");
                    // The recheck's round-trip budget can be as short as SSH's
                    // per-address timeout. Give SSH time to report its next attempt.
                    self.deadline = Some(Instant::now() + silence.max(STARTUP));
                }
                if let Stage::Ssh(silence) = self.stage
                    && debug == "Connection established."
                {
                    self.deadline = Some(Instant::now() + silence);
                }
                return Ok(());
            }
            if text == ARRIVED {
                if !matches!(self.stage, Stage::Ssh(_)) {
                    return Ok(());
                }
                self.stage = Stage::Remote;
                self.deadline = Some(Instant::now() + self.timeout);
                if self.forward {
                    eprintln!("SSH connected. Waiting for the worker to send ready…");
                }
                return Ok(());
            }
        }
        self.record(line)
    }

    fn record(&mut self, line: &[u8]) -> std::io::Result<()> {
        if self.forward {
            std::io::stderr().lock().write_all(line)?;
        }
        self.tail.extend_from_slice(line);
        self.tail.drain(..self.tail.len().saturating_sub(TAIL));
        Ok(())
    }

    // A persistent SSH master can inherit stderr. Once the foreground command
    // exits, drain its remaining diagnostics without waiting for the master's EOF.
    pub fn wait(&mut self, child: &mut Owned, message: &str) -> Result<ExitStatus, Failure> {
        loop {
            if let Some(status) = child.0.try_wait()? {
                while self.pipe.is_some() && self.poll_fds(-1, 0)?.1 {}
                return Ok(status);
            }
            self.check(message)?;
            self.poll(-1)?;
        }
    }

    /// Service stderr and return whether stdout can be read without blocking.
    pub fn poll(&mut self, stdout: RawFd) -> Result<bool, Failure> {
        Ok(self.poll_fds(stdout, 20)?.0)
    }

    fn poll_fds(&mut self, stdout: RawFd, timeout_ms: i32) -> Result<(bool, bool), Failure> {
        active()?;
        let stderr = self.pipe.as_ref().map_or(-1, AsRawFd::as_raw_fd);
        let mut fds = [stdout, stderr].map(|fd| libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        });
        // SAFETY: poll receives a live array of exactly two pollfd values.
        if unsafe { libc::poll(fds.as_mut_ptr(), 2, timeout_ms) } < 0 {
            let error = std::io::Error::last_os_error();
            if error.kind() != std::io::ErrorKind::Interrupted {
                return Err(error.into());
            }
            return Ok((false, false));
        }
        if fds[1].revents != 0
            && let Some(pipe) = &mut self.pipe
        {
            let mut buf = [0; 32768];
            let n = pipe.read(&mut buf)?;
            if n == 0 {
                self.pipe = None;
                let last = std::mem::take(&mut self.partial);
                self.line(&last)?;
            } else if matches!(self.stage, Stage::Local) {
                self.line(&buf[..n])?;
            } else {
                for part in buf[..n].split_inclusive(|&b| b == b'\n') {
                    self.partial.extend_from_slice(part);
                    if part.ends_with(b"\n") || self.partial.len() >= TAIL {
                        let mut line = std::mem::take(&mut self.partial);
                        self.line(&line)?;
                        line.clear();
                        self.partial = line;
                    }
                }
            }
        }
        Ok((fds[0].revents != 0, fds[1].revents != 0))
    }

    // Stdout and stderr are separate pipes; ready can be read before ARRIVED.
    pub fn ready(&mut self) {
        if matches!(self.stage, Stage::Ssh(_)) {
            self.stage = Stage::Remote;
        }
        self.deadline = None;
    }

    pub fn check(&self, message: &str) -> Result<(), Failure> {
        if self.deadline.is_some_and(|d| Instant::now() >= d) {
            return Err(Failure::silent(if matches!(self.stage, Stage::Ssh(_)) {
                "Timed out waiting for SSH to reach the destination".into()
            } else {
                format!("{message} within {} s", self.timeout.as_secs())
            }));
        }
        Ok(())
    }
}
