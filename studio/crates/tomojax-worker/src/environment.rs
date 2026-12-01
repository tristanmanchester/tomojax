//! The TomoJAX that the worker's Python would run, read before anything starts it.
//!
//! The worker and Studio are one release, so the executor and every job must run the
//! same TomoJAX. An older executor answers newer requests with errors about unknown
//! fields; a check here stops that before any session or job starts.
use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Reads the installed distribution's metadata without importing TomoJAX, which would load JAX.
const PROBE: &str = "import importlib.metadata as m
try:
    print(m.version('tomojax'))
except m.PackageNotFoundError:
    print('')";

/// What the worker's Python environment holds.
pub struct Environment {
    pub python: String,
    /// The TomoJAX version installed there, if Python ran and found one.
    pub found: Option<String>,
    /// Why nothing may run there, in words for the person who chose the environment.
    pub refusal: Option<String>,
}

impl Environment {
    pub fn inspect(python: &str) -> Self {
        let needed = studio_core::TOMOJAX_VERSION;
        let (found, refusal) = match installed(python) {
            Ok(Some(version)) if version == needed => (Some(version), None),
            Ok(Some(version)) => (
                Some(version.clone()),
                Some(format!(
                    "The Python environment {python} has TomoJAX {version}, and this Studio needs TomoJAX {needed}. Install TomoJAX {needed} there or choose an environment that has it."
                )),
            ),
            Ok(None) => (
                None,
                Some(format!(
                    "The Python environment {python} has no TomoJAX. Install TomoJAX {needed} there or choose an environment that has it."
                )),
            ),
            Err(error) => (
                None,
                Some(format!(
                    "Studio could not run the Python environment {python} ({error}). Choose an environment with TomoJAX {needed}."
                )),
            ),
        };
        Self {
            python: python.into(),
            found,
            refusal,
        }
    }
}

fn installed(python: &str) -> Result<Option<String>, String> {
    // -P matches how the executor starts, so a file in the working directory cannot shadow
    // the metadata module here either.
    let mut child = Command::new(python)
        .args(["-P", "-c", PROBE])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    // A cold network file system can take seconds to start Python; one that never answers
    // is reported rather than holding the connection.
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
    use std::os::unix::fs::PermissionsExt;

    fn python(dir: &std::path::Path, body: &str) -> String {
        let path = dir.join("python");
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn only_the_same_release_may_run() {
        let dir = tempfile::tempdir().unwrap();
        let needed = studio_core::TOMOJAX_VERSION;
        let same = Environment::inspect(&python(dir.path(), &format!("echo {needed}")));
        assert_eq!(same.found.as_deref(), Some(needed));
        assert!(same.refusal.is_none());

        let older = Environment::inspect(&python(dir.path(), "echo 1.0.0rc13"));
        assert_eq!(older.found.as_deref(), Some("1.0.0rc13"));
        let refusal = older.refusal.unwrap();
        assert!(refusal.contains("has TomoJAX 1.0.0rc13"), "{refusal}");
        assert!(
            refusal.contains(&format!("needs TomoJAX {needed}")),
            "{refusal}"
        );

        let none = Environment::inspect(&python(dir.path(), "echo"));
        assert!(none.found.is_none());
        assert!(none.refusal.unwrap().contains("has no TomoJAX"));

        let broken =
            Environment::inspect(&python(dir.path(), "echo 'bad interpreter' >&2; exit 1"));
        assert!(broken.refusal.unwrap().contains("(bad interpreter)"));

        let missing = Environment::inspect("/nonexistent/bin/python");
        assert!(missing.refusal.unwrap().contains("could not run"));
    }
}
