//! The TomoJAX that the worker's Python would run, read in the background when the worker
//! starts.
//!
//! The worker and Studio are one release, so the executor and every job must run the
//! same TomoJAX. An older executor answers newer requests with errors about unknown
//! fields; this check stops that before any session or job starts, without holding up
//! the worker: it serves files and answers while Python is asked.
use std::io::Read;
use std::process::Stdio;
use std::sync::mpsc::SyncSender;
use std::time::{Duration, Instant};

use crate::Event;

/// Reads the installed distribution's metadata without importing TomoJAX, which would load JAX.
const PROBE: &str = "import importlib.metadata as m
try:
    print(m.version('tomojax'))
except m.PackageNotFoundError:
    print('')";

/// Ask `python` for its TomoJAX on another thread; the answer arrives as
/// [`Event::Environment`].
pub fn check(python: String, events: SyncSender<Event>) {
    std::thread::spawn(move || {
        let _ = events.send(Event::Environment(refusal(&python)));
    });
}

/// Why nothing may run with `python`, in words for the person who chose it: it has
/// another release's TomoJAX or none. None when it has this release's, and when it could
/// not be asked here: a session launcher may run it elsewhere, and an executor that cannot
/// start says why itself.
pub fn refusal(python: &str) -> Option<String> {
    let needed = studio_core::TOMOJAX_VERSION;
    match installed(python) {
        Ok(Some(version)) if version == needed => None,
        Ok(Some(version)) => Some(format!(
            "This connection's TomoJAX is {version} and Studio's is {needed}. Nothing runs until they match: install TomoJAX {needed} there, or choose an environment that has it. Environment: {python}"
        )),
        Ok(None) => Some(format!(
            "This connection's Python environment has no TomoJAX. Install TomoJAX {needed} there, or choose an environment that has it. Environment: {python}"
        )),
        Err(error) => {
            eprintln!("Could not ask {python} for its TomoJAX: {error}");
            None
        }
    }
}

fn installed(python: &str) -> Result<Option<String>, String> {
    // Started like a direct executor, so it dies with the worker. -P matches how the
    // executor starts, so a file in the working directory cannot shadow the metadata
    // module here either.
    let mut command = tomojax_jobs::guard::command(python).map_err(|e| e.to_string())?;
    command
        .args(["-P", "-c", PROBE])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = studio_core::connection::process::own_executor(&mut command)
        .spawn()
        .map_err(|e| e.to_string())?;
    // A cold network file system can take seconds to start Python.
    let deadline = Instant::now() + Duration::from_secs(60);
    let status = loop {
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err("it did not answer within 60 s".into());
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let mut out = String::new();
    let mut err = String::new();
    if let Some(mut stdout) = child.stdout.take() {
        stdout.read_to_string(&mut out).map_err(|e| e.to_string())?;
    }
    if let Some(mut stderr) = child.stderr.take() {
        let _ = stderr.read_to_string(&mut err);
    }
    if !status.success() {
        let last = err.lines().rev().find(|l| !l.trim().is_empty());
        return Err(last
            .unwrap_or("it exited without saying why")
            .trim()
            .to_owned());
    }
    let version = out.trim();
    Ok((!version.is_empty()).then(|| version.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Writes the script from a child shell. A file this test process held open for
    /// writing could be inherited by another test thread's spawn, and running it would
    /// then fail with "Text file busy".
    fn python(dir: &std::path::Path, body: &str) -> String {
        let path = dir.join("python");
        let mut shell = std::process::Command::new("sh")
            .args(["-c", "cat > \"$0\" && chmod 755 \"$0\""])
            .arg(&path)
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        shell
            .stdin
            .take()
            .unwrap()
            .write_all(format!("#!/bin/sh\n{body}\n").as_bytes())
            .unwrap();
        assert!(shell.wait().unwrap().success());
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn only_the_same_release_may_run() {
        let dir = tempfile::tempdir().unwrap();
        let needed = studio_core::TOMOJAX_VERSION;
        assert!(refusal(&python(dir.path(), &format!("echo {needed}"))).is_none());

        let older = python(dir.path(), "echo 1.0.0rc13");
        assert_eq!(
            refusal(&older).unwrap(),
            format!(
                "This connection's TomoJAX is 1.0.0rc13 and Studio's is {needed}. Nothing runs until they match: install TomoJAX {needed} there, or choose an environment that has it. Environment: {older}"
            )
        );

        let none = refusal(&python(dir.path(), "echo")).unwrap();
        assert!(
            none.starts_with("This connection's Python environment has no TomoJAX."),
            "{none}"
        );
    }

    #[test]
    fn a_python_that_cannot_be_asked_here_is_left_to_the_executor() {
        let dir = tempfile::tempdir().unwrap();
        assert!(refusal(&python(dir.path(), "echo 'bad interpreter' >&2; exit 1")).is_none());
        assert!(refusal("/nonexistent/bin/python").is_none());
    }
}
