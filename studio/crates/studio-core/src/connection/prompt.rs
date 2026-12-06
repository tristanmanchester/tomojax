//! One private Unix socket per Studio login. OpenSSH invokes the worker as a
//! headless askpass relay. Only the challenge crosses into the UI model.
use super::{Failure, process::runtime_dir};
use serde::{Deserialize, Serialize};
use std::{
    env,
    io::{self, Read, Write},
    net::Shutdown,
    os::unix::net::{UnixListener, UnixStream},
    process::Command,
};
use zeroize::Zeroizing;

const SOCKET: &str = "TOMOJAX_PROMPT_SOCKET";
const MAX_FRAME: usize = 1024 * 1024;

#[derive(Serialize, Deserialize)]
struct Request {
    host: String,
    hop: usize,
    total: usize,
    question: String,
    hint: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Challenge {
    Trust(String),
    Confirm(String),
    Answer(String),
    Notice(String),
}

#[derive(Clone, Debug)]
pub struct SshPrompt {
    pub host: String,
    pub hop: usize,
    pub total: usize,
    pub challenge: Challenge,
    pub retry: Option<String>,
}

impl Request {
    fn prompt(self) -> SshPrompt {
        let fingerprint = self
            .question
            .starts_with("The authenticity of host ")
            .then(|| {
                self.question.lines().find_map(|line| {
                    let (_, value) = line.split_once(" key fingerprint is")?;
                    Some(
                        value
                            .trim_start_matches(':')
                            .trim()
                            .trim_end_matches('.')
                            .to_owned(),
                    )
                })
            })
            .flatten();
        let challenge = if let Some(key) = fingerprint {
            Challenge::Trust(key)
        } else if self.hint == "confirm" {
            Challenge::Confirm(self.question)
        } else if self.hint == "none" {
            Challenge::Notice(self.question)
        } else {
            Challenge::Answer(self.question)
        };
        SshPrompt {
            host: self.host,
            hop: self.hop,
            total: self.total,
            challenge,
            retry: None,
        }
    }
}

/// SSH owns stdin and stdout. The helper has no window and writes exactly one
/// answer to SSH. The private directory disappears when the attempt ends.
pub fn relay_prompt() -> io::Result<()> {
    let required = |name: &str| env::var(name).map_err(io::Error::other);
    let index =
        |name: &str| -> io::Result<usize> { required(name)?.parse().map_err(io::Error::other) };
    let request = Request {
        host: required("TOMOJAX_LOGIN_HOST")?,
        hop: index("TOMOJAX_LOGIN_HOP")?,
        total: index("TOMOJAX_LOGIN_HOPS")?,
        question: env::args().nth(1).unwrap_or_default(),
        hint: env::var("SSH_ASKPASS_PROMPT").unwrap_or_default(),
    };
    let mut stream = UnixStream::connect(required(SOCKET)?)?;
    serde_json::to_writer(&stream, &request)?;
    stream.shutdown(Shutdown::Write)?;
    let mut length = [0; 4];
    stream.read_exact(&mut length)?;
    let size = u32::from_be_bytes(length) as usize;
    if size > MAX_FRAME {
        return Err(io::Error::other("SSH response is too long"));
    }
    let mut answer = Zeroizing::new(vec![0; size]);
    stream.read_exact(&mut answer)?;
    let mut out = io::stdout().lock();
    out.write_all(&answer)?;
    out.write_all(b"\n")?;
    out.flush()
}

/// What a poll found: a new question, or why SSH asked the open question again.
#[derive(Debug)]
pub enum Prompted {
    Question(SshPrompt),
    /// SSH writes its reason (a refused password, a rejected code) to stderr, which reaches
    /// Studio through the connector and can arrive after the repeated question.
    Reason(String),
}

pub(super) struct Prompts {
    listener: UnixListener,
    _directory: tempfile::TempDir,
    receiving: Option<(UnixStream, Vec<u8>)>,
    answering: Option<UnixStream>,
    previous: Option<(String, Challenge)>,
    /// The open question is a repeat whose reason has not arrived yet.
    awaiting_reason: bool,
}

const ASKED_AGAIN: &str = "SSH asked again. Check your answer and try again.";

/// The last line SSH wrote since the previous answer, without the connector's own progress.
fn reason(diagnostic: &str) -> Option<&str> {
    diagnostic
        .lines()
        .rev()
        .find(|s| !s.trim().is_empty() && !s.starts_with("SSH ") && !s.ends_with(" answered"))
}

impl Prompts {
    pub fn open(command: &mut Command) -> Result<Self, Failure> {
        let directory = tempfile::Builder::new()
            .prefix("ask-")
            .tempdir_in(runtime_dir()?)?;
        let path = directory.path().join("s");
        let listener = UnixListener::bind(&path)?;
        listener.set_nonblocking(true)?;
        command.env(SOCKET, path);
        Ok(Self {
            listener,
            _directory: directory,
            receiving: None,
            answering: None,
            previous: None,
            awaiting_reason: false,
        })
    }

    /// Called on the Studio event loop. An incomplete request never blocks a frame.
    /// `diagnostic` is what SSH wrote to stderr since the last answer.
    pub fn poll(&mut self, diagnostic: &str) -> Result<Option<Prompted>, Failure> {
        if self.answering.is_some() {
            return Ok(match reason(diagnostic) {
                Some(reason) if self.awaiting_reason => {
                    self.awaiting_reason = false;
                    Some(Prompted::Reason(reason.to_owned()))
                }
                _ => None,
            });
        }
        if self.receiving.is_none() {
            match self.listener.accept() {
                Ok((stream, _)) => {
                    stream.set_nonblocking(true)?;
                    self.receiving = Some((stream, Vec::new()));
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(None),
                Err(e) => return Err(e.into()),
            }
        }
        let Some((stream, bytes)) = &mut self.receiving else {
            return Ok(None);
        };
        let mut buf = [0; 4096];
        loop {
            match stream.read(&mut buf) {
                Ok(0) => break,
                Ok(n) if bytes.len() + n <= MAX_FRAME => bytes.extend_from_slice(&buf[..n]),
                Ok(_) => return Err(Failure::blocked("SSH login prompt is too long")),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(None),
                Err(e) => return Err(e.into()),
            }
        }
        let Some((stream, bytes)) = self.receiving.take() else {
            return Ok(None);
        };
        let mut prompt = serde_json::from_slice::<Request>(&bytes)
            .map_err(|e| Failure::blocked(e.to_string()))?
            .prompt();
        if self
            .previous
            .as_ref()
            .is_some_and(|(host, q)| host == &prompt.host && q == &prompt.challenge)
        {
            let found = reason(diagnostic);
            self.awaiting_reason = found.is_none();
            prompt.retry = Some(found.unwrap_or(ASKED_AGAIN).to_owned());
        }
        self.previous = Some((prompt.host.clone(), prompt.challenge.clone()));
        self.answering = Some(stream);
        if matches!(prompt.challenge, Challenge::Notice(_)) {
            self.answer("")?;
        }
        Ok(Some(Prompted::Question(prompt)))
    }

    pub fn answer(&mut self, answer: &str) -> Result<(), Failure> {
        let mut stream = self
            .answering
            .take()
            .ok_or_else(|| Failure::blocked("This SSH question has ended"))?;
        self.awaiting_reason = false;
        if answer.len() > MAX_FRAME {
            return Err(Failure::blocked("SSH response is too long"));
        }
        stream.write_all(&(answer.len() as u32).to_be_bytes())?;
        stream.write_all(answer.as_bytes())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(command: &Command, question: &str) -> UnixStream {
        let socket = command
            .get_envs()
            .find_map(|(name, value)| (name == SOCKET).then_some(value).flatten())
            .unwrap();
        let stream = UnixStream::connect(socket).unwrap();
        let request = Request {
            host: "gateway".into(),
            hop: 1,
            total: 1,
            question: question.into(),
            hint: String::new(),
        };
        serde_json::to_writer(&stream, &request).unwrap();
        stream.shutdown(Shutdown::Write).unwrap();
        stream
    }

    fn question(prompts: &mut Prompts, diagnostic: &str) -> SshPrompt {
        for _ in 0..2000 {
            match prompts.poll(diagnostic).unwrap() {
                Some(Prompted::Question(prompt)) => return prompt,
                Some(Prompted::Reason(reason)) => panic!("reason {reason:?} before a question"),
                None => std::thread::sleep(std::time::Duration::from_millis(1)),
            }
        }
        panic!("no question arrived");
    }

    #[test]
    fn a_reason_that_arrives_after_the_repeated_question_fills_it_in_once() {
        let mut command = Command::new("ssh");
        let mut prompts = Prompts::open(&mut command).unwrap();
        let _first = ask(&command, "password:");
        assert_eq!(question(&mut prompts, "").retry, None);
        prompts.answer("wrong").unwrap();

        let _again = ask(&command, "password:");
        let repeated = question(&mut prompts, "");
        assert_eq!(repeated.retry.as_deref(), Some(ASKED_AGAIN));
        assert!(prompts.poll("SSH connecting to gateway").unwrap().is_none());
        let late = "SSH connecting to gateway\nPermission denied, please try again.";
        assert!(matches!(
            prompts.poll(late).unwrap(),
            Some(Prompted::Reason(r)) if r == "Permission denied, please try again."
        ));
        assert!(prompts.poll(late).unwrap().is_none());
        prompts.answer("still wrong").unwrap();

        let _third = ask(&command, "password:");
        let early = "Permission denied, please try again.";
        assert_eq!(question(&mut prompts, early).retry.as_deref(), Some(early));
        assert!(prompts.poll(early).unwrap().is_none());
    }
}
