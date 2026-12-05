//! The four worker job commands. Each poll can complete a standing cancel.
use crate::{
    directory::{Submission, create_record, observation, optional, read_files},
    locks::held,
    log, publication,
    resources::{Resources, Site, merged},
    runner::{self, InlineSession},
    script::{
        Claim, Launcher, checkpoint_status, host, job_id, mark, prepare, publish_script, read_claim,
    },
    slurm::{self, Report},
    state::{Account, Launch, Outcome, State, needs_withdrawal, observed, still_finishing},
};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io,
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

pub type Stored = dyn Fn(&Path) -> io::Result<Value> + Send + Sync;

type SiteProbe = fn(Launcher, &[String]) -> io::Result<Site>;

pub struct Service {
    launcher: Launcher,
    python: PathBuf,
    worker: PathBuf,
    resources: Vec<String>,
    site: Mutex<Option<Site>>,
    probe: Option<SiteProbe>,
    inline: Arc<dyn InlineSession>,
    stored: Arc<Stored>,
    stop: Arc<AtomicBool>,
    tasks: Mutex<Vec<thread::JoinHandle<()>>>,
}

impl Service {
    pub fn new(
        launcher: Launcher,
        python: PathBuf,
        worker: PathBuf,
        options: &[String],
        inline: Arc<dyn InlineSession>,
        stored: Arc<Stored>,
    ) -> io::Result<Self> {
        if launcher == Launcher::Process && std::env::var_os("SLURM_JOB_ID").is_some() {
            return Err(io::Error::other(
                "use slurm jobs inside a Slurm allocation; detached processes end with the allocation",
            ));
        }
        Ok(Self {
            launcher,
            python,
            worker,
            resources: merged(&[], options)?,
            site: Default::default(),
            probe: None,
            inline,
            stored,
            stop: Arc::default(),
            tasks: Mutex::default(),
        })
    }

    pub fn defaults(&self) -> &[String] {
        &self.resources
    }

    pub fn with_site_probe(mut self, probe: SiteProbe) -> Self {
        self.probe = Some(probe);
        self
    }

    /// One worker serves one connection. Share its first successful probe across readers.
    pub fn site(&self) -> io::Result<Site> {
        let mut site = self.site.lock().unwrap();
        if let Some(site) = &*site {
            return Ok(site.clone());
        }
        let found = self
            .probe
            .ok_or_else(|| io::Error::other("Site discovery is unavailable"))?(
            self.launcher,
            &self.resources,
        )?;
        if self.launcher == Launcher::Slurm && found.partitions.is_none() {
            return Err(io::Error::other(
                "Slurm's sinfo command is missing on the computer this connection uses. Connect to the cluster's login node, or add Slurm's commands to the PATH there.",
            ));
        }
        *site = Some(found.clone());
        Ok(found)
    }

    pub fn submit(
        &self,
        dir: &Path,
        script: &[Value],
        options: &[String],
        request: Option<&Resources>,
        session: bool,
    ) -> io::Result<Value> {
        let dir = std::path::absolute(dir)?;
        if dir.join("launch").try_exists()? {
            publish_script(&dir, script)?;
            return status(&dir);
        }
        // Opening and inspecting always run in the session; work runs there when asked.
        let launcher = if session || !script.iter().any(|line| line["command"]["type"] == "run") {
            Launcher::Inline
        } else {
            self.launcher
        };
        let defaults = merged(&self.resources, options)?;
        let allocation = match (launcher, request) {
            (Launcher::Inline, Some(_)) => {
                return Err(io::Error::other(
                    "This operation runs in the interactive session.",
                ));
            }
            (_, Some(request)) => Some(self.site()?.resolve(&defaults, request)?),
            (Launcher::Slurm, None) => Some(Resources::from_options(&defaults)?),
            _ => None,
        };
        if launcher == Launcher::Slurm && request.is_some() {
            slurm::check_allocation(allocation.as_ref().expect("Slurm allocation"))?;
        }
        publish_script(&dir, script)?;
        let claim = self.claim(launcher, &dir, allocation)?;
        let checkpoint = !prepare(&dir, launcher, &mut script.to_vec())?.is_empty();
        if create_record(&dir.join("launch"), &claim)? {
            let response = if dir.join("cancel").try_exists()? {
                Some(Submission::Prevented)
            } else {
                match launcher {
                    Launcher::Inline => Some(match self.inline(&dir) {
                        Ok(()) => Submission::Accepted(std::process::id().into()),
                        Err(e) => Submission::Rejected(e.to_string()),
                    }),
                    Launcher::Process => Some(match detach(&claim.worker, &dir) {
                        Ok(id) => Submission::Accepted(id.into()),
                        Err(e) => Submission::Rejected(e.to_string()),
                    }),
                    Launcher::Slurm => match slurm::submit(
                        &claim,
                        &dir,
                        &claim
                            .resources
                            .as_ref()
                            .expect("Slurm allocation")
                            .arguments(),
                        checkpoint,
                    ) {
                        Ok(id) => Some(Submission::Accepted(id)),
                        Err(e)
                            if e.kind() == io::ErrorKind::InvalidInput
                                || e.kind() == io::ErrorKind::NotFound =>
                        {
                            Some(Submission::Rejected(e.to_string()))
                        }
                        Err(e) => {
                            create_record(&dir.join("submission-error.json"), &e.to_string())?;
                            None
                        }
                    },
                }
            };
            if let Some(response) = response {
                create_record(&dir.join("submission.json"), &response)?;
            }
        }
        status(&dir)
    }

    fn claim(
        &self,
        launcher: Launcher,
        dir: &Path,
        allocation: Option<Resources>,
    ) -> io::Result<Claim> {
        let cluster = (launcher == Launcher::Slurm)
            .then(slurm::cluster)
            .transpose()?;
        Ok(Claim {
            array_task: None,
            launcher,
            resources: allocation,
            // Scripts are client-named. Two projects may legitimately submit "run-1".
            // Keep lookup unambiguous even before the scheduler returns an ID.
            name: format!(
                "tj-{:.64}-{:016x}",
                job_id(dir)?,
                getrandom::u64().map_err(io::Error::other)?
            ),
            host: host(),
            user: slurm::output(Command::new("id").arg("-un"))?.trim().into(),
            cluster,
            python: self.python.clone(),
            worker: self.worker.clone(),
            submitted: slurm::output(Command::new("date").arg("+%Y-%m-%dT%H:%M:%S"))?
                .trim()
                .into(),
        })
    }

    pub fn submit_array(
        &self,
        tasks: &[PathBuf],
        request: Option<&Resources>,
        concurrency: std::num::NonZeroUsize,
    ) -> io::Result<Value> {
        if self.launcher != Launcher::Slurm || tasks.is_empty() {
            return Err(io::Error::other(
                "Choose Slurm and at least one scan for an array",
            ));
        }
        let allocation = match request {
            Some(r) => self.site()?.resolve(&self.resources, r)?,
            None => Resources::from_options(&self.resources)?,
        };
        slurm::check_allocation(&allocation)?;
        let mut dirs = Vec::with_capacity(tasks.len());
        let mut checkpoint = false;
        for dir in tasks {
            let dir = std::path::absolute(dir)?;
            if dirs.contains(&dir) {
                return Err(io::Error::other("Duplicate scan job directory"));
            }
            let mut script = crate::script::read_script(&dir)?;
            checkpoint |= !prepare(&dir, Launcher::Slurm, &mut script)?.is_empty();
            dirs.push(dir);
        }
        let mut claim = self.claim(Launcher::Slurm, &dirs[0], Some(allocation))?;
        for (i, dir) in dirs.iter().enumerate() {
            claim.array_task = Some(i);
            let recorded=create_record(&dir.join("launch"),&claim).and_then(|fresh|if fresh{Ok(())}else{Err(io::Error::other("A task already has a launch record. Check its progress before submitting another array."))});
            if let Err(e) = recorded {
                for owned in &dirs[..i] {
                    create_record(
                        &owned.join("submission.json"),
                        &Submission::Rejected(e.to_string()),
                    )?;
                }
                return Err(e);
            }
        }
        let response = match slurm::submit_array(&claim, &dirs, checkpoint, concurrency) {
            Ok(id) => Some(Submission::Accepted(id)),
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::InvalidInput
                ) =>
            {
                Some(Submission::Rejected(e.to_string()))
            }
            Err(e) => {
                for dir in &dirs {
                    create_record(&dir.join("submission-error.json"), &e.to_string())?;
                }
                None
            }
        };
        if let Some(response) = response {
            for dir in &dirs {
                create_record(&dir.join("submission.json"), &response)?;
            }
        }
        Ok(
            json!({"type":"jobs","jobs":dirs.iter().map(|d|json!({"directory":d})).collect::<Vec<_>>()}),
        )
    }

    fn inline(&self, dir: &Path) -> io::Result<()> {
        let session = self.inline.clone();
        let stored = self.stored.clone();
        let stop = self.stop.clone();
        let dir = dir.to_owned();
        let task = thread::Builder::new()
            .name("inline job".into())
            .spawn(move || {
                if let Err(e) = runner::run(&dir, &stop, Some(&*session), &*stored) {
                    eprintln!("inline job {}: {e}", dir.display());
                }
            })?;
        let mut tasks = self.tasks.lock().unwrap();
        tasks.retain(|task| !task.is_finished());
        tasks.push(task);
        Ok(())
    }

    pub fn stop_inline(&self) {
        self.stop.store(true, Ordering::Release);
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        self.stop_inline();
        for task in self.tasks.get_mut().unwrap().drain(..) {
            let _ = task.join();
        }
    }
}

fn detach(worker: &Path, dir: &Path) -> io::Result<u32> {
    let log = File::options()
        .append(true)
        .create(true)
        .open(dir.join("log.txt"))?;
    let mut cmd = Command::new(worker);
    cmd.arg("job")
        .arg(dir)
        .stdin(Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log);
    // SAFETY: setsid is a single syscall. The child leaves the worker's
    // process group and has no controlling terminal or inherited SSH pipes.
    unsafe {
        cmd.pre_exec(|| {
            rustix::process::setsid()?;
            Ok(())
        });
    }
    let mut child = cmd.spawn()?;
    let id = child.id();
    thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(id)
}

fn account(dir: &Path, claim: &Claim, launch: Launch) -> io::Result<Report> {
    if claim.launcher == Launcher::Slurm {
        return slurm::lookup(claim, launch);
    }
    if claim.host != host() {
        return Err(io::Error::other(format!(
            "job lock belongs to {}",
            claim.host
        )));
    }
    let held = held(&dir.join("lock"))?;
    Ok(Report {
        account: if held {
            Account::LocalLockHeld
        } else {
            Account::Absent { accounted: false }
        },
        id: None,
        detail: format!("Running on {}", claim.host),
    })
}

pub fn status(dir: &Path) -> io::Result<Value> {
    let mut withdrew = false;
    let mut warning = None;
    loop {
        let before = read_files(dir)?;
        let claim = optional(read_claim(dir))?;
        let report = match &claim {
            Some(_)
                if (before.receipt && !before.cancel)
                    || matches!(before.launch, Launch::Prevented | Launch::Rejected) =>
            {
                Report {
                    account: Account::Absent { accounted: false },
                    id: None,
                    detail: String::new(),
                }
            }
            Some(c) => account(dir, c, before.launch).unwrap_or_else(|e| Report {
                account: Account::Offline,
                id: None,
                detail: e.to_string(),
            }),
            None => Report {
                account: Account::Absent { accounted: false },
                id: None,
                detail: String::new(),
            },
        };
        let (after, message) = observation(dir)?;
        let Some(mut state) = observed(before, report.account, after) else {
            continue;
        };
        let finishing = still_finishing(state, after, report.account, Duration::ZERO)
            && still_finishing(state, after, report.account, gone_for(dir));
        if finishing {
            state = State::Running;
        }
        if after.launch == Launch::Claimed
            && let Some(id) = report.id
        {
            create_record(&dir.join("submission.json"), &Submission::Accepted(id))?;
            continue;
        }
        if !withdrew
            && needs_withdrawal(after, report.account)
            && let (Some(claim), Some(id)) = (&claim, report.id)
        {
            // The controller rechecks name, owner, cluster and ID at delivery.
            match slurm::withdraw(claim, id) {
                Ok(()) => mark(dir, "withdrawn")?,
                Err(e) => warning = Some(e.to_string()),
            }
            withdrew = true;
            continue;
        }
        let receipt = if state == State::Completed {
            Some(read_json(&dir.join("result/receipt.json"))?)
        } else {
            None
        };
        let checkpoint = claim
            .as_ref()
            .filter(|_| matches!(state, State::Failed | State::Canceled | State::Interrupted))
            .map(|c| checkpoint_status(dir, c.launcher))
            .transpose()?;
        let detail = if after.launch == Launch::Rejected {
            read_json(&dir.join("submission.json"))?["rejected"]
                .as_str()
                .unwrap_or("launch rejected")
                .to_string()
        } else if state == State::Failed
            && let Some(message) = message
        {
            message
        } else if state == State::Unknown
            && let Some(err) = optional(fs::read(dir.join("submission-error.json")))?
        {
            serde_json::from_slice(&err)?
        } else if state == State::Canceled && after.cancel {
            // Stopped at the person's request; Slurm's word is for cancellations they didn't make.
            "You stopped this run".into()
        } else if state == State::Running
            && (finishing
                || report.account == Account::Finished
                || after.end == Some(Outcome::Completed))
        {
            awaiting_files()
        } else {
            warning.unwrap_or(report.detail)
        };
        return Ok(
            json!({"directory":dir,"state":state,"cancel_requested":after.cancel,"pause_requested":crate::series::paused(dir,crate::series::pause_marker(dir)?.as_deref())?,"abandoned":after.abandoned,"receipt":receipt,"checkpoint":checkpoint,
            "resources":claim.as_ref().and_then(|c|c.resources.as_ref()),"launcher":claim.as_ref().map(|c|c.launcher),"job_name":claim.as_ref().map(|c|&c.name),"detail":detail}),
        );
    }
}

/// A finished job whose records have yet to show: its node writes them to a shared
/// filesystem, which can show them on the machine this worker runs on a minute or more later.
fn awaiting_files() -> String {
    let host = crate::script::host();
    let machine = host.split('.').next().unwrap_or(&host);
    format!(
        "finished; waiting for its result files to show in the job folder on {machine}, which a shared filesystem can take a minute or two to do"
    )
}

/// How long ago this worker first saw the job at `dir` gone from the scheduler with no
/// end record. Only this process's observations count: no clock but its own.
fn gone_for(dir: &Path) -> Duration {
    static FIRST_SEEN: std::sync::LazyLock<Mutex<std::collections::HashMap<PathBuf, Instant>>> =
        std::sync::LazyLock::new(Default::default);
    let mut seen = FIRST_SEEN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    seen.entry(dir.to_owned())
        .or_insert_with(Instant::now)
        .elapsed()
}

fn read_json(path: &Path) -> io::Result<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

pub fn jobs(root: &Path) -> io::Result<Vec<Value>> {
    let mut rows = Vec::new();
    if let Some(entries) = optional(fs::read_dir(root.join("jobs")))? {
        for entry in entries {
            let dir = entry?.path();
            if job_id(&dir).is_ok() && dir.join("script.jsonl").is_file() {
                rows.push(status(&dir)?);
            }
        }
    }
    rows.sort_by(|a, b| a["directory"].as_str().cmp(&b["directory"].as_str()));
    Ok(rows)
}

pub fn job(dir: &Path, offset: u64, limit: u64) -> io::Result<Value> {
    let mut row = status(dir)?;
    let (records, next) = log::page(dir, offset, limit)?;
    row["records"] = json!(records);
    row["offset"] = json!(next);
    row["preview"] = json!(publication::current_preview(dir)?);
    Ok(row)
}

pub fn control(dir: &Path, action: &str) -> io::Result<Value> {
    if !dir.join("script.jsonl").is_file() {
        return Err(io::Error::other("job does not exist"));
    }
    match action {
        "cancel" => mark(dir, "cancel")?,
        "abandon" => {
            if status(dir)?["state"] != "unknown" {
                return Err(io::Error::other("only an unknown job can be abandoned"));
            }
            mark(dir, "cancel")?;
            mark(dir, "abandoned")?;
        }
        "pause" | "resume" if read_claim(dir)?.launcher == Launcher::Inline => {
            if action == "pause" {
                mark(dir, "paused")?;
            } else {
                optional(fs::remove_file(dir.join("paused")))?;
            }
        }
        _ => {
            return Err(io::Error::other(
                "use cancel, abandon, or pause/resume for an inline job",
            ));
        }
    }
    status(dir)
}
