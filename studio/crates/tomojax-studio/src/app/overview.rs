//! The whole project as a table: a row for each scan and a column for each result its
//! recipe makes. The run sentence runs everything not yet made over all of them, a queued
//! run as one Slurm array, and the scans that need a look stand out.
use super::*;
use std::collections::HashMap;
use studio_core::recipe::run::{Extent, Where};
use studio_core::series::{Member, Series};

/// How many scans of an Overview run Slurm runs at once.
pub(crate) const AT_ONCE: usize = 4;

/// One cell of the table: a scan's whole-scan result of one name.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Cell {
    /// The result, made.
    Ready(String),
    /// Being made, this far, or waiting to start (`None`).
    Making(Option<f32>),
    /// Its run failed, with what it said.
    Failed(String),
    /// Only trials of a part of the scan exist, the largest in words.
    Part(String),
    NotMade,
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

    /// Where a scan's result of `name` stands.
    pub(crate) fn overview_cell(&self, scan: &Asset, name: &str) -> Cell {
        let rows: Vec<_> = self
            .scan_results(scan)
            .into_iter()
            .filter(|r| compare::short_name(&r.name, &scan.name) == name)
            .collect();
        let whole: Vec<_> = rows.iter().filter(|r| r.extent.is_whole()).collect();
        if let Some(made) = whole.iter().find_map(|r| r.asset.clone()) {
            return Cell::Ready(made);
        }
        if let Some(job) = whole.iter().find_map(|r| r.job.as_ref()).and_then(|id| {
            self.project
                .as_ref()?
                .document
                .jobs
                .iter()
                .find(|j| &j.id == id)
        }) {
            return Cell::Making(
                (job.status == project::JobStatus::Running).then_some(job.progress.unwrap_or(0.)),
            );
        }
        if let Some(failed) = self.failed_whole(scan, name) {
            return Cell::Failed(failed);
        }
        match rows.iter().find(|r| r.asset.is_some()) {
            Some(part) => Cell::Part(format!("{} only", part.extent.words(part.rows))),
            None => Cell::NotMade,
        }
    }

    /// Why the last run of the whole scan for this result failed, when it did and nothing
    /// has made it since.
    fn failed_whole(&self, scan: &Asset, name: &str) -> Option<String> {
        let doc = &self.project.as_ref()?.document;
        let job = doc
            .jobs
            .iter()
            .rev()
            .filter(|j| j.inputs.first().is_some_and(|i| i.asset == scan.id))
            .find(|j| {
                j.planned
                    .iter()
                    .any(|p| p.extent == Extent::Whole && p.name == name)
            })?;
        matches!(
            job.status,
            project::JobStatus::Failed | project::JobStatus::Interrupted
        )
        .then(|| {
            job.error
                .clone()
                .unwrap_or_else(|| "The run stopped before it finished".into())
        })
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

    /// What an Overview run would make: how many results over how many scans, and about how
    /// many bytes.
    pub(crate) fn overview_preview(&self) -> Result<(usize, usize, u64), String> {
        let known = self.known_keys();
        let doc = &self.project.as_ref().ok_or("Open a project")?.document;
        let (mut results, mut scans, mut bytes) = (0, 0, 0);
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
                bytes += new
                    .iter()
                    .filter_map(|r| scans::result_bytes(scan, r))
                    .sum::<u64>();
            }
        }
        Ok((results, scans, bytes))
    }
}
