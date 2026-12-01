use crate::{
    directory::read_files,
    executor::{ChildExecutor, Executor, clear_work},
    locks::{Machine, try_lock},
    log::Log,
    publication,
    script::{Claim, Launcher, host, job_id, prepare, read_claim, read_script},
    state::Outcome,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs,
    io::{self, ErrorKind},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};

const TICK: Duration = Duration::from_millis(100);
pub type Stored<'a> = dyn Fn(&Path) -> io::Result<Value> + 'a;

#[derive(PartialEq, Eq)]
enum Lifetime {
    Shared,
    Owned,
    Draining,
}

struct Attempt<'a> {
    dir: &'a Path,
    series_pause: Option<std::path::PathBuf>,
    stop: &'a AtomicBool,
    executor: &'a mut dyn Executor,
    log: &'a mut Log,
    number: u64,
    serial: u64,
    previews: u64,
    pending: BTreeSet<String>,
    lifetime: Lifetime,
    record_error: Option<io::Error>,
    handles: BTreeSet<String>,
    artifacts: BTreeSet<String>,
}

fn stopped() -> io::Error {
    io::Error::new(ErrorKind::Interrupted, "job stopped")
}

impl Attempt<'_> {
    fn stopping(&self) -> bool {
        self.stop.load(Ordering::Acquire) || self.dir.join("cancel").exists()
    }

    fn internal(&mut self, command: Value) -> io::Result<String> {
        self.serial += 1;
        let id = format!("@{}.{}.{}", job_id(self.dir)?, self.number, self.serial);
        self.executor.send(&json!({"id":id,"command":command}))?;
        self.pending.insert(id.clone());
        Ok(id)
    }

    fn next(&mut self) -> io::Result<Option<Value>> {
        let Some(row) = self.executor.receive(TICK)? else {
            return Ok(None);
        };
        if row.pointer("/record/event") == Some(&json!("preview")) {
            let tokens = publication::tokens(&row["record"]["arrays"]);
            self.artifacts.extend(tokens.iter().cloned());
            // A draining executor deletes its files as it shuts down, so a picture still in
            // the pipe may name files that are gone: a stopped job keeps no new pictures.
            if self.lifetime == Lifetime::Draining {
                return Ok(None);
            }
            self.previews += 1;
            if self.record_error.is_none() {
                self.record_error =
                    publication::preview(self.dir, self.number, self.previews, row).err();
            }
            for token in tokens {
                self.internal(json!({"type":"release","artifact":token}))?;
                self.artifacts.remove(&token);
            }
            return Ok(None);
        }
        if matches!(
            row["type"].as_str(),
            Some("result" | "error" | "protocol_error")
        ) && let Some(id) = row["request"].as_str()
        {
            self.pending.remove(id);
        }
        if self.record_error.is_none() {
            self.record_error = self.log.append(&row).err();
        }
        Ok(Some(row))
    }

    fn line(&mut self, line: &Value) -> io::Result<Value> {
        while crate::series::paused(self.dir, self.series_pause.as_deref())? {
            if self.stopping() {
                return Err(stopped());
            }
            thread::sleep(TICK);
        }
        if let Some(error) = self.record_error.take() {
            return Err(error);
        }
        if self.stopping() {
            return Err(stopped());
        }
        // `publish` is the runner's own mark of a line whose output is a result.
        let mut request = line.clone();
        if let Some(fields) = request.as_object_mut() {
            fields.remove("publish");
        }
        self.executor.send(&request)?;
        self.terminal(&line["id"], true)
    }

    fn terminal(&mut self, id: &Value, control: bool) -> io::Result<Value> {
        let mut cancel_sent = false;
        let mut paused = false;
        loop {
            if control && !cancel_sent {
                let pause = crate::series::paused(self.dir, self.series_pause.as_deref())?;
                let action = if self.stopping() || self.record_error.is_some() {
                    cancel_sent = true;
                    Some("cancel")
                } else if pause != paused {
                    paused = pause;
                    Some(if pause { "pause" } else { "resume" })
                } else {
                    None
                };
                if let Some(action) = action {
                    if self.lifetime == Lifetime::Owned && self.stop.load(Ordering::Acquire) {
                        self.lifetime = Lifetime::Draining;
                        self.internal(json!({"type":"shutdown"}))?;
                    } else {
                        self.internal(json!({"type":"control","action":action,"target":id}))?;
                    }
                }
            }
            let Some(row) = self.next()? else {
                continue;
            };
            if &row["request"] != id {
                continue;
            }
            match row["type"].as_str() {
                Some("error" | "protocol_error") => {
                    if let Some(error) = self.record_error.take() {
                        return Err(error);
                    }
                    if row["error"]["kind"] == "canceled" {
                        return Err(stopped());
                    }
                    let message = row["error"]["message"].as_str().or(row["message"].as_str());
                    return Err(io::Error::new(
                        if row["error"]["kind"] == "invalid_parameter" {
                            ErrorKind::InvalidInput
                        } else {
                            ErrorKind::Other
                        },
                        message
                            .map(str::to_owned)
                            .unwrap_or_else(|| row.to_string()),
                    ));
                }
                Some("result") => {
                    let result = &row["result"];
                    if let Some(handle) = result.pointer("/value/handle").and_then(Value::as_str) {
                        self.handles.insert(handle.into());
                    }
                    self.artifacts
                        .extend(publication::tokens(&result["info"]["arrays"]));
                    // Handle-bearing products can own additional artifacts; close retires those.
                    if result.pointer("/value/handle").is_none()
                        && result.pointer("/value/type") != Some(&json!("inspection"))
                    {
                        self.artifacts.extend(publication::tokens(&result["value"]));
                    }
                    if let Some(error) = self.record_error.take() {
                        return Err(error);
                    }
                    return Ok(result.clone());
                }
                _ => {}
            }
        }
    }

    fn execute(
        &mut self,
        lines: &[Value],
        resources: Option<&crate::resources::Resources>,
        stored: &Stored<'_>,
    ) -> io::Result<()> {
        let mut output = Value::Null;
        let last = lines.last().expect("validated nonempty script");
        let command = &last["command"];
        let mut results = Vec::new();
        for line in lines {
            output = self.line(line)?;
            if line["publish"] == true {
                results.push(publication::published(line, &output, stored)?);
            }
        }
        if !results.is_empty() {
            // A recipe run makes several results, each already in its own file.
            let mut receipt = json!({"results": results});
            if let Some(resources) = resources {
                receipt["resources"] = json!(resources);
            }
            if self.stopping() {
                return Err(stopped());
            }
            return publication::publish(self.dir, &receipt);
        }
        let product = &output["value"];
        if publication::needs_dataset_save(product) {
            if self.stopping() {
                return Err(stopped());
            }
            let handle = product["handle"]
                .as_str()
                .ok_or_else(|| io::Error::other("dataset missing handle"))?;
            let save=self.internal(json!({"type":"run","operation":{"type":"save","source":{"type":"member","handle":handle,"member":"self"},"path":self.dir.join("work/result/result.nxs"),"include_scan":product["type"]!="reconstruction"}}))?;
            let saved = self.terminal(&json!(save), true)?;
            if saved["value"]["type"] != "files" {
                return Err(io::Error::other("save did not return files"));
            }
        }
        let mut receipt = publication::receipt(self.dir, command, output, stored)?;
        if self.stopping() {
            return Err(stopped());
        }
        if let Some(resources) = resources {
            receipt["resources"] = json!(resources);
        }
        publication::publish(self.dir, &receipt)
    }

    fn release(&mut self) -> io::Result<()> {
        if self.lifetime == Lifetime::Draining {
            while !self.pending.is_empty() {
                self.next()?;
            }
            return Ok(());
        }
        let resources = std::mem::take(&mut self.artifacts)
            .into_iter()
            .map(|artifact| json!({"type":"release","artifact":artifact}))
            .chain(
                std::mem::take(&mut self.handles)
                    .into_iter()
                    .map(|handle| json!({"type":"close","handle":handle})),
            );
        let mut first = None;
        for command in resources {
            let result = self
                .internal(command)
                .and_then(|id| self.terminal(&json!(id), false));
            if let Err(e) = result {
                first.get_or_insert(e);
            }
        }
        while !self.pending.is_empty() {
            self.next()?;
        }
        first.map_or(Ok(()), Err)
    }
}

pub trait InlineSession: Send + Sync {
    /// Wait for exclusive use of the session, interruptibly. The returned stream owns the
    /// lease until drop, and its first record is the ready of the borrowed generation.
    fn acquire(&self, stopping: &dyn Fn() -> bool) -> io::Result<Box<dyn Executor + '_>>;
}

pub fn run_detached(dir: &Path, stored: &Stored<'_>) -> io::Result<i32> {
    let stop = Arc::new(AtomicBool::new(false));
    let signal = signal_hook::flag::register(signal_hook::consts::SIGTERM, Arc::clone(&stop))?;
    let status = run(dir, &stop, None, stored);
    signal_hook::low_level::unregister(signal);
    status
}

/// Whether a job that was stopped must end instead of being requeued: Slurm stopped it (a
/// person's cancel is a cancel) after its work began, and no checkpoint saved anything
/// during the attempt. A job stopped while it still waited for its executor never began,
/// so running it again repeats nothing.
fn stalled(
    launcher: Launcher,
    canceled: bool,
    began: bool,
    saves_before: &[u64],
    saves_after: &[u64],
) -> bool {
    launcher == Launcher::Slurm && !canceled && began && saves_after == saves_before
}

/// Why a job Slurm stopped ends instead of running again.
const STALLED: &str = "Slurm stopped this job before it saved any progress, as happens when its time limit is too short to finish one step of the work. Running it again would repeat that, so it has stopped. Raise the time limit and run it again.";

pub fn run(
    dir: &Path,
    stop: &AtomicBool,
    inline: Option<&dyn InlineSession>,
    stored: &Stored<'_>,
) -> io::Result<i32> {
    let claim = read_claim(dir)?;
    let Some(_lock) = try_lock(&dir.join("lock"))? else {
        return Err(io::Error::other("another runner owns this job"));
    };
    if dir.join("result/receipt.json").try_exists()? {
        return Ok(0);
    }
    let runner = json!({"host":host(),"pid":std::process::id(),"slurm_job_id":std::env::var("SLURM_JOB_ID").ok(),"started":std::time::SystemTime::now()});
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer(&mut temp, &runner)?;
    temp.persist(dir.join("runner.json"))?;
    let stopping = || stop.load(Ordering::Acquire) || dir.join("cancel").exists();
    let machine = (claim.launcher == Launcher::Process)
        .then(|| Machine::local()?.take_job(&stopping))
        .transpose();
    let session = inline.map(|s| s.acquire(&stopping)).transpose();
    let mut log = Log::open(dir)?;
    let saves = crate::script::checkpoint_saves(dir, claim.launcher)?;
    let number = read_files(dir)?.attempt + 1;
    log.append(&json!({"type":"attempt","number":number}))?;
    let mut began = false;
    let work = (|| {
        if let Err(e) = &machine {
            return Err(io::Error::new(e.kind(), e.to_string()));
        }
        let session = session?;
        if stopping() {
            return Err(stopped());
        }
        clear_work(dir)?;
        fs::create_dir_all(dir.join("work/result"))?;
        fs::create_dir_all(dir.join("work/session"))?;
        let mut executor = start_executor(dir, &claim, session)?;
        wait_ready(&mut *executor, &stopping, &mut log)?;
        // From here the attempt works on the script.
        began = true;
        run_script(dir, &claim, stop, executor, &mut log, number, stored)
    })();
    let cleanup = clear_work(dir);
    let stopped = |e: &io::Error| {
        e.kind() == ErrorKind::Interrupted
            || (e.kind() == ErrorKind::BrokenPipe && stop.load(Ordering::Acquire))
    };
    let result = match work.and(cleanup) {
        // Slurm requeues a stopped job to continue from its checkpoint. One that saved
        // nothing in this attempt would only repeat it, holding GPUs each time.
        Err(e)
            if stopped(&e)
                && stalled(
                    claim.launcher,
                    dir.join("cancel").exists(),
                    began,
                    &saves,
                    &crate::script::checkpoint_saves(dir, claim.launcher)?,
                ) =>
        {
            Err(io::Error::other(STALLED))
        }
        result => result,
    };
    let (status, outcome) = match &result {
        Ok(()) => (0, Outcome::Completed),
        Err(e) if stopped(e) => (130, Outcome::Stopped),
        Err(_) => (1, Outcome::Failed),
    };
    log.append(
        &json!({"type":"end","outcome":outcome,"message":result.err().map(|e|e.to_string())}),
    )?;
    drop(machine);
    Ok(status)
}

/// The executor a job's lines run in: the session it borrowed, or its own child started and
/// ready.
fn start_executor<'a>(
    dir: &Path,
    claim: &'a Claim,
    session: Option<Box<dyn Executor + 'a>>,
) -> io::Result<Box<dyn Executor + 'a>> {
    Ok(match session {
        Some(session) => Box::new(crate::inline_ids::InlineIds::new(session, &claim.name)),
        None if claim.launcher == Launcher::Inline => {
            return Err(io::Error::other("inline job has no session executor"));
        }
        None => Box::new(ChildExecutor::start(
            &claim.python,
            dir,
            claim.resources.as_ref(),
        )?),
    })
}

/// Wait for the executor's ready record, and log it.
fn wait_ready(
    executor: &mut dyn Executor,
    stopping: &dyn Fn() -> bool,
    log: &mut Log,
) -> io::Result<()> {
    loop {
        if stopping() {
            return Err(stopped());
        }
        if let Some(row) = executor.receive(TICK)? {
            if row["type"] != "ready" {
                return Err(io::Error::other("executor did not send ready"));
            }
            return log.append(&row);
        }
    }
}

fn run_script(
    dir: &Path,
    claim: &Claim,
    stop: &AtomicBool,
    mut executor: Box<dyn Executor + '_>,
    log: &mut Log,
    number: u64,
    stored: &Stored<'_>,
) -> io::Result<()> {
    let mut lines = read_script(dir)?;
    prepare(dir, claim.launcher, &mut lines)?;
    if let Some(resources) = &claim.resources {
        for line in &mut lines {
            if let Some(operation) = line.pointer_mut("/command/operation") {
                resources.apply_to(operation);
            }
        }
    }
    let mut attempt = Attempt {
        series_pause: crate::series::pause_marker(dir)?,
        dir,
        stop,
        executor: &mut *executor,
        log,
        number,
        serial: 0,
        previews: 0,
        pending: BTreeSet::new(),
        lifetime: if claim.launcher == Launcher::Inline {
            Lifetime::Shared
        } else {
            Lifetime::Owned
        },
        record_error: None,
        handles: BTreeSet::new(),
        artifacts: BTreeSet::new(),
    };
    let result = attempt.execute(&lines, claim.resources.as_ref(), stored);
    result.and(attempt.release())
}

#[cfg(test)]
mod stalled_tests {
    use super::*;

    /// Rows the executor answers with, in order.
    struct Scripted(std::collections::VecDeque<Value>);

    impl Executor for Scripted {
        fn send(&mut self, _: &Value) -> io::Result<()> {
            Ok(())
        }
        fn receive(&mut self, _: Duration) -> io::Result<Option<Value>> {
            Ok(self.0.pop_front())
        }
    }

    #[test]
    fn a_job_stopped_while_a_picture_is_in_the_pipe_stops_rather_than_fails() {
        let dir = tempfile::tempdir().unwrap();
        let job = dir.path().join("job-1");
        fs::create_dir(&job).unwrap();
        // Slurm's TERM arrives; the executor's last picture names a file it already deleted.
        let stop = AtomicBool::new(true);
        let missing = job.join("work/session/plane.npy");
        let mut executor = Scripted(
            [
                json!({"type": "progress", "request": "job-1.1", "record": {"event": "preview",
                    "arrays": {"plane": {"type": "npy", "path": missing, "artifact": "a1"}}}}),
                json!({"type": "error", "request": "job-1.1", "error": {"kind": "canceled"}}),
            ]
            .into(),
        );
        let mut log = Log::open(&job).unwrap();
        let mut attempt = Attempt {
            dir: &job,
            series_pause: None,
            stop: &stop,
            executor: &mut executor,
            log: &mut log,
            number: 1,
            serial: 0,
            previews: 0,
            pending: BTreeSet::new(),
            lifetime: Lifetime::Owned,
            record_error: None,
            handles: BTreeSet::new(),
            artifacts: BTreeSet::new(),
        };
        let error = attempt.terminal(&json!("job-1.1"), true).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Interrupted, "{error}");
        assert!(!job.join("preview").exists());
    }

    #[test]
    fn a_stopped_slurm_job_runs_again_only_after_saving_progress() {
        // Four attempts of a one-minute job, each stopped before its first save (rc15).
        assert!(stalled(Launcher::Slurm, false, true, &[0], &[0]));
        assert!(stalled(Launcher::Slurm, false, true, &[3], &[3]));
        // A save during the attempt is progress the next attempt resumes from.
        assert!(!stalled(Launcher::Slurm, false, true, &[3], &[4]));
        assert!(!stalled(Launcher::Slurm, false, true, &[3, 0], &[3, 1]));
        // Stopped while waiting for its executor, it never began: running again repeats nothing.
        assert!(!stalled(Launcher::Slurm, false, false, &[0], &[0]));
        // A cancel stays a cancel, and other launchers never requeue.
        assert!(!stalled(Launcher::Slurm, true, true, &[0], &[0]));
        assert!(!stalled(Launcher::Process, false, true, &[0], &[0]));
    }
}
