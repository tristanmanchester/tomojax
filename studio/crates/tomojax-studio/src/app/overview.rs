//! The whole project as a table: a row for each scan and a column for each result its
//! recipe makes. The run sentence runs everything not yet made over all of them, a queued
//! run as one Slurm array, and the scans that need a look stand out.
use super::*;
use std::collections::HashMap;
use studio_core::recipe::run::{Extent, Where};
use studio_core::series::{Member, Series};

/// What the largest branch of Overview's run needs, as the executor planned it: kept with
/// the request it answers, so a changed run asks again.
#[derive(Default)]
pub(crate) struct OverviewMemory {
    /// The request on its way, by its fingerprint.
    pub(crate) asked: Option<u64>,
    pub(crate) answer: Option<(u64, Result<crate::protocol::Memory, String>)>,
}

/// Where Overview's memory line stands.
pub(crate) enum Need {
    /// The largest branch's host and one-GPU bytes.
    Known(crate::protocol::Memory),
    Working,
    Failed(String),
    /// No executor that plans branches is open.
    NoSession,
}

/// How many scans of an Overview run Slurm runs at once.
pub(crate) const AT_ONCE: usize = 4;

/// One cell of the table: a scan's whole-scan result of one name.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Cell {
    /// The result, made.
    Ready(String),
    /// Being made, this far, or waiting to start (`None`).
    Making(Option<f32>),
    /// Being made when Studio last heard, which it has not since the project opened.
    LastSeen,
    /// Its run failed, with what it said.
    Failed(String),
    /// Only trials of a part of the scan exist, the largest in words.
    Part(String),
    NotMade,
    /// The scan's recipe does not make a result of this name.
    NotInRecipe,
}

impl AppState {
    /// The scans Overview covers: the ticked scans, or every scan.
    pub(crate) fn overview_scans(&self) -> Vec<String> {
        if let compare::Ticked::Scans(scans) = self.ticked() {
            return scans;
        }
        let Some(project) = &self.project else {
            return vec![];
        };
        let mut scans: Vec<&Asset> = project
            .document
            .assets
            .iter()
            .filter(|a| scan_runs_recipe(a))
            .collect();
        scans.sort_by_key(|a| a.created);
        scans.into_iter().map(|a| a.id.clone()).collect()
    }

    /// The names of the results the scans' recipes make, in the order they first appear.
    pub(crate) fn overview_columns(&self, scans: &[String]) -> Vec<String> {
        let mut names: Vec<String> = vec![];
        let Some(project) = &self.project else {
            return names;
        };
        for scan in scans.iter().filter_map(|id| project.document.asset(id)) {
            let Some(recipe) = self.scan_recipe(scan) else {
                continue;
            };
            for combination in recipe.combinations() {
                let name = recipe.name(&combination);
                if !names.contains(&name) {
                    names.push(name);
                }
            }
        }
        names
    }

    /// The key of each whole-scan result `scan`'s recipe makes, by the result's name in the
    /// recipe as it is now. A result is matched to its column by key: names follow the
    /// recipe's shape, so a result named when a step had one way keeps its place after a
    /// second way renames the column.
    pub(crate) fn overview_keys(&self, scan: &Asset) -> HashMap<String, String> {
        let Ok(runs) = self.sentence_for(
            vec![scan.id.clone()],
            Extent::Whole,
            None,
            self.ui.overview_place,
        ) else {
            return HashMap::new();
        };
        runs.iter()
            .filter_map(|run| self.expansion(run, scan, "overview").ok())
            .flat_map(|e| e.results)
            .map(|r| (r.name, r.key))
            .collect()
    }

    /// Where a scan's result of `name` stands; `keys` are the scan's from `overview_keys`.
    pub(crate) fn overview_cell(
        &self,
        scan: &Asset,
        name: &str,
        keys: &HashMap<String, String>,
    ) -> Cell {
        let Some(key) = keys.get(name) else {
            return Cell::NotInRecipe;
        };
        let Some(project) = &self.project else {
            return Cell::NotMade;
        };
        let doc = &project.document;
        let results: Vec<&Asset> = doc
            .assets
            .iter()
            .filter(|a| a.parent.as_deref() == Some(scan.id.as_str()))
            .collect();
        if let Some(made) = results
            .iter()
            .find(|a| a.made.as_ref().is_some_and(|m| m.key() == *key))
        {
            return Cell::Ready(made.id.clone());
        }
        let jobs = || {
            doc.jobs
                .iter()
                .rev()
                .filter(|j| j.planned.iter().any(|p| p.key == *key))
        };
        if let Some(job) = jobs().find(|j| j.status.active()) {
            if self.job_unconfirmed(job) {
                return Cell::LastSeen;
            }
            return Cell::Making(
                (job.status == project::JobStatus::Running).then_some(job.progress.unwrap_or(0.)),
            );
        }
        if let Some(job) = jobs().next()
            && matches!(
                job.status,
                project::JobStatus::Failed | project::JobStatus::Interrupted
            )
        {
            return Cell::Failed(
                job.error
                    .clone()
                    .unwrap_or_else(|| "The run stopped before it finished".into()),
            );
        }
        // A trial of part of the scan with the same settings: its key over the whole scan.
        let part = results.iter().find_map(|a| {
            let mut record = a.made.clone()?;
            let extent = std::mem::replace(&mut record.extent, Extent::Whole);
            (record.key() == *key).then_some(extent)
        });
        match part {
            Some(extent) => Cell::Part(format!("{} only", extent.words(false))),
            None => Cell::NotMade,
        }
    }

    /// The scans that need a look, by id, and why: a run that did not finish, a scan that
    /// stopped early or turned through less than its neighbours, or a centre unlike theirs,
    /// as a series reviews its scans, here over the scans in the order they were taken.
    pub(crate) fn needs_a_look(&self, scans: &[String]) -> HashMap<String, String> {
        let Some(project) = &self.project else {
            return HashMap::new();
        };
        let mut all = Series::new(project.data_root().to_owned().into(), None);
        all.members = scans
            .iter()
            .map(|scan| Member {
                scan: scan.clone(),
                excluded: false,
                modified_ms: None,
                awaiting_run: false,
                accepted: None,
            })
            .collect();
        let runs = all.runs(&project.document);
        all.review(&runs)
            .into_iter()
            .map(|concern| {
                let reason = match concern.target {
                    Some(target) if concern.reason.starts_with("Centre") => format!(
                        "{}: column {} where they are near {}",
                        concern.reason,
                        crate::ui::compact_number(
                            runs[concern.index]
                                .and_then(|j| j.found.column)
                                .unwrap_or(target)
                        ),
                        crate::ui::compact_number(target)
                    ),
                    _ => concern.reason.to_owned(),
                };
                (scans[concern.index].clone(), reason)
            })
            .collect()
    }

    /// Run the sentence over the Overview's scans, making only what is not made yet. In the
    /// queue at a Slurm site the scans run as one array, a few at a time.
    pub(crate) fn start_overview_run(&mut self) -> Result<(), String> {
        let place = self.ui.overview_place;
        if place == Where::Session && !self.model.backend.ready {
            self.want_session();
        }
        let mut queued = vec![];
        let mut results = 0;
        for run in self.overview_runs()? {
            let (run, jobs) = self.run_jobs(run)?;
            if jobs.is_empty() {
                continue;
            }
            results += jobs.iter().map(|j| j.planned.len()).sum::<usize>();
            queued.extend(self.submit_run(run, jobs)?);
        }
        if queued.is_empty() {
            self.model.status = "Everything this run asks for is made already.".into();
            return Ok(());
        }
        if place == Where::Queue && self.launcher() == Some("slurm") {
            let at_once =
                std::num::NonZeroUsize::new(AT_ONCE).unwrap_or(std::num::NonZeroUsize::MIN);
            self.jobs.arrays.push((queued.clone(), at_once));
        }
        self.model.status = format!(
            "Making {results} result{} over {} scan{}.",
            if results == 1 { "" } else { "s" },
            queued.len(),
            if queued.len() == 1 { "" } else { "s" }
        );
        self.ui.activity.follow(queued);
        self.refresh_model();
        Ok(())
    }

    /// Overview's runs: each scan's recipe over the whole scan, through every step.
    fn overview_runs(&self) -> Result<Vec<studio_core::recipe::run::Run>, String> {
        self.sentence_for(
            self.overview_scans(),
            Extent::Whole,
            None,
            self.ui.overview_place,
        )
    }

    /// Each result Overview's run would make, as the steps to plan its memory: keyed by scan
    /// and result key, so several scans go in one request.
    fn overview_branches(&self) -> Result<std::collections::BTreeMap<String, Vec<Value>>, String> {
        let known = self.known_keys();
        let doc = &self.project.as_ref().ok_or("Open a project")?.document;
        let mut out = std::collections::BTreeMap::new();
        for run in self.overview_runs()? {
            for id in &run.scans {
                let scan = doc.asset(id).ok_or("A scan is missing")?;
                for (key, steps) in self.expansion(&run, scan, "memory")?.branches() {
                    if !known.contains(&key) {
                        out.insert(format!("{id}/{key}"), steps);
                    }
                }
            }
        }
        Ok(out)
    }

    fn plans_branches(&self) -> bool {
        let capabilities = &self.model.backend.capabilities;
        self.model.backend.ready
            && ["plan", "fit_store"]
                .iter()
                .all(|c| capabilities.iter().any(|have| have == c))
    }

    /// Ask the executor what Overview's run needs, once for each run it would be.
    pub(crate) fn poll_overview_memory(&mut self) -> bool {
        if self.ui.workspace != Workspace::Overview
            || self.overview_memory.asked.is_some()
            || !self.plans_branches()
        {
            return false;
        }
        let Ok(branches) = self.overview_branches() else {
            return false;
        };
        let request =
            json!({"type": "plan", "operation": {"type": "branches", "branches": branches}});
        let fingerprint = {
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            request.to_string().hash(&mut hasher);
            hasher.finish()
        };
        if self
            .overview_memory
            .answer
            .as_ref()
            .is_some_and(|(asked, _)| *asked == fingerprint)
        {
            return false;
        }
        if branches.is_empty() {
            let nothing = crate::protocol::Memory {
                host_bytes: 0,
                device_bytes: 0,
            };
            self.overview_memory.answer = Some((fingerprint, Ok(nothing)));
            return true;
        }
        let pending = durable::Pending::Memory(fingerprint);
        match self.send(request, pending) {
            Ok(_) => self.overview_memory.asked = Some(fingerprint),
            Err(error) => self.overview_memory.answer = Some((fingerprint, Err(error))),
        }
        true
    }

    /// The executor's reply to Overview's memory plan.
    pub(super) fn overview_memory_reply(&mut self, asked: u64, result: ResultValue) {
        let answer = match result {
            ResultValue::Output(output) => match output.value {
                crate::protocol::Product::Branches {
                    host_bytes,
                    device_bytes,
                    ..
                } => Ok(crate::protocol::Memory {
                    host_bytes,
                    device_bytes,
                }),
                _ => Err("TomoJAX answered the memory plan with something else.".into()),
            },
            _ => Err("TomoJAX answered the memory plan with something else.".into()),
        };
        self.overview_memory_answered(asked, answer);
    }

    /// The executor's answer about Overview's run.
    pub(crate) fn overview_memory_answered(
        &mut self,
        fingerprint: u64,
        answer: Result<crate::protocol::Memory, String>,
    ) {
        if self.overview_memory.asked == Some(fingerprint) {
            self.overview_memory.asked = None;
        }
        self.overview_memory.answer = Some((fingerprint, answer));
    }

    /// What the largest branch of Overview's run needs, or where finding out stands.
    pub(crate) fn overview_need(&self) -> Need {
        if !self.plans_branches() {
            return Need::NoSession;
        }
        match &self.overview_memory.answer {
            _ if self.overview_memory.asked.is_some() => Need::Working,
            Some((_, Ok(memory))) => Need::Known(*memory),
            Some((_, Err(error))) => Need::Failed(error.clone()),
            None => Need::Working,
        }
    }

    /// What an Overview run would make: how many results over how many scans, and about how
    /// many bytes.
    pub(crate) fn overview_preview(&self) -> Result<(usize, usize, scans::Writes), String> {
        let known = self.known_keys();
        let doc = &self.project.as_ref().ok_or("Open a project")?.document;
        let (mut results, mut scans, mut writes) = (0, 0, scans::Writes::default());
        for run in self.overview_runs()? {
            for id in &run.scans {
                let scan = doc.asset(id).ok_or("A scan is missing")?;
                let new: Vec<_> = self
                    .expansion(&run, scan, "preview")?
                    .results
                    .into_iter()
                    .filter(|r| !known.contains(&r.key))
                    .collect();
                if !new.is_empty() {
                    scans += 1;
                }
                results += new.len();
                writes += new
                    .iter()
                    .filter_map(|r| scans::result_bytes(scan, r, self.known_centre(scan)))
                    .sum();
            }
        }
        Ok((results, scans, writes))
    }
}
