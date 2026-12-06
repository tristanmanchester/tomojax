//! The Scans page's run: which recipe, how much of each scan, how far through the recipe,
//! and where it runs; and what each scan's runs have made.
use super::recipes::RecipeAction;
use super::*;
use std::collections::BTreeSet;
use studio_core::recipe::expand::{Expansion, Made, Planned, Target, expand, operation_title};
use studio_core::recipe::record::MadeStep;
use studio_core::recipe::run::{Extent, Run, Where};
use studio_core::recipe::{RUN, Recipe};
use studio_core::resources::Resources;

/// How much of each scan a run makes, as the sentence's first dial chooses it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Amount {
    Whole,
    #[default]
    Middle,
    Every,
    Range,
}

impl Amount {
    pub const ALL: [Self; 4] = [Self::Middle, Self::Every, Self::Range, Self::Whole];

    pub fn words(self) -> &'static str {
        match self {
            Self::Middle => "the middle",
            Self::Every => "every",
            Self::Range => "slices",
            Self::Whole => "the whole scan",
        }
    }

    /// What the choice runs on, for its menu entry.
    pub fn meaning(self) -> &'static str {
        match self {
            Self::Middle => "A few slices at the centre of the height: quick to check",
            Self::Every => "Slices spaced evenly through the height",
            Self::Range => "The slices from one row to another",
            Self::Whole => "Every slice: the full volume",
        }
    }
}

/// The run sentence as the person sets it.
pub struct RunDraft {
    pub amount: Amount,
    /// The middle's count, the stride, or the range's first slice.
    pub first: rune::TextEdit,
    /// The range's last slice.
    pub last: rune::TextEdit,
    /// The step every branch stops after; `None` goes through the whole recipe.
    pub stop_after: Option<String>,
    pub place: Where,
}

impl Default for RunDraft {
    fn default() -> Self {
        Self {
            amount: Amount::Middle,
            first: rune::TextEdit::new("20"),
            last: rune::TextEdit::new("40"),
            stop_after: None,
            place: Where::Session,
        }
    }
}

/// What the person does on the Scans page.
#[derive(Clone, Debug)]
pub enum RunAction {
    /// The scan picks this recipe for its runs.
    PickRecipe(String),
    /// A copy of the scan's recipe, picked by the scan and opened to change.
    NewRecipe,
    SetAmount(Amount),
    StopAfter(Option<String>),
    SetPlace(Where),
    Start,
    /// Show a result on its page.
    Open(String),
    /// Run the whole scan with the settings that made this result.
    WholeLike(String),
    /// Make the settings that made this result its scan's recipe.
    AdoptSettings(String),
    /// Ask whether to delete this result and its file; `None` keeps it.
    AskDelete(Option<String>),
    /// Delete this result and its file.
    Delete(String),
}

/// What Run would make now: the new results, how many asked for are made already, and
/// about how many bytes the new ones take.
pub struct RunPreview {
    pub planned: Vec<Planned>,
    /// Asked for and made already.
    pub existing: usize,
    /// Asked for and being made by a job now.
    pub coming: usize,
    pub writes: Writes,
}

/// About how much a run writes. A full turn of a parallel scan reconstructs slices wide
/// enough to hold the circle its rotation axis sweeps, wider the further the axis sits from
/// the detector's middle; before any run has found the axis that width is unknown, and the
/// size is the least the run writes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Writes {
    pub bytes: u64,
    pub at_least: bool,
}

impl Writes {
    /// "about 76 MB", or "at least 33 MB".
    pub(crate) fn words(self) -> String {
        format!(
            "{} {}",
            if self.at_least { "at least" } else { "about" },
            crate::ui::files::file_size(self.bytes)
        )
    }
}

impl std::ops::AddAssign for Writes {
    fn add_assign(&mut self, other: Self) {
        self.bytes += other.bytes;
        self.at_least |= other.at_least;
    }
}

impl std::iter::Sum for Writes {
    fn sum<I: Iterator<Item = Self>>(all: I) -> Self {
        all.fold(Self::default(), |mut sum, one| {
            sum += one;
            sum
        })
    }
}

/// One row of a scan's results: made, or still being made by a job.
pub struct ResultRow {
    /// The row's key on screen, from its name, so an agent can say which row it means.
    pub key: String,
    pub name: String,
    pub extent: Extent,
    pub rows: bool,
    pub stopped_after: Option<String>,
    pub asset: Option<String>,
    pub job: Option<String>,
    pub made: Option<u64>,
    pub bytes: Option<u64>,
}

impl AppState {
    pub(crate) fn run_action(&mut self, action: RunAction) -> Result<(), String> {
        match action {
            RunAction::PickRecipe(recipe) => {
                let scans = self.run_scans();
                let project = self.project.as_mut().ok_or("Open a project")?;
                for id in scans {
                    if let Some(scan) = project.document.asset_mut(&id) {
                        scan.recipe = Some(recipe.clone());
                    }
                }
                self.ui.run.stop_after = None;
                self.mark_dirty();
            }
            RunAction::NewRecipe => {
                let current = self
                    .page_scan()
                    .and_then(|scan| self.scan_recipe(scan))
                    .ok_or("Choose a scan first")?
                    .id
                    .clone();
                self.recipe_edit(RecipeAction::Show(current))?;
                self.recipe_edit(RecipeAction::Duplicate)?;
                let copy = self.shown_recipe().ok_or("Make a recipe first")?.id.clone();
                self.run_action(RunAction::PickRecipe(copy))?;
            }
            RunAction::SetAmount(amount) => self.ui.run.amount = amount,
            RunAction::StopAfter(step) => self.ui.run.stop_after = step,
            RunAction::SetPlace(place) => self.ui.run.place = place,
            RunAction::Start => self.start_run()?,
            RunAction::Open(id) => self.show_result(id),
            RunAction::WholeLike(id) => self.run_whole_like(&id)?,
            RunAction::AdoptSettings(id) => self.adopt_settings(&id)?,
            RunAction::AskDelete(id) => self.ui.confirm_remove = id,
            RunAction::Delete(id) => self.delete_result(&id)?,
        }
        Ok(())
    }

    /// The scan the Scans page shows: the active item, or the scan a result was made from.
    pub(crate) fn page_scan(&self) -> Option<&Asset> {
        let doc = &self.project.as_ref()?.document;
        let active = doc.asset(self.model.active_asset.as_ref()?)?;
        if super::scan_runs_recipe(active) {
            return Some(active);
        }
        doc.asset(active.parent.as_ref()?)
            .filter(|a| super::scan_runs_recipe(a))
    }

    /// The scans a run applies to: the ticked scans, else the page's scan.
    pub(crate) fn run_scans(&self) -> Vec<String> {
        let Some(project) = &self.project else {
            return vec![];
        };
        let ticked: Vec<String> = project
            .document
            .assets
            .iter()
            .filter(|a| self.model.selected_assets.contains(&a.id) && super::scan_runs_recipe(a))
            .map(|a| a.id.clone())
            .collect();
        if ticked.len() > 1 {
            return ticked;
        }
        self.page_scan()
            .map(|s| vec![s.id.clone()])
            .unwrap_or_default()
    }

    /// The recipe a scan's runs use: its own pick, else the project's first.
    pub(crate) fn scan_recipe(&self, scan: &Asset) -> Option<&Recipe> {
        let recipes = &self.project.as_ref()?.document.recipes;
        scan.recipe
            .as_ref()
            .and_then(|id| recipes.iter().find(|r| &r.id == id))
            .or_else(|| recipes.first())
    }

    /// The extent the sentence asks for, or why it is not a valid one.
    pub(crate) fn run_extent(&self) -> Result<Extent, String> {
        let number = |edit: &rune::TextEdit, what: &str| -> Result<u32, String> {
            edit.text
                .trim()
                .parse::<u32>()
                .ok()
                .filter(|n| *n > 0 || what == "first slice")
                .ok_or_else(|| format!("Enter the {what} as a whole number"))
        };
        Ok(match self.ui.run.amount {
            Amount::Whole => Extent::Whole,
            Amount::Middle => Extent::Middle {
                count: number(&self.ui.run.first, "number of slices")?,
            },
            Amount::Every => Extent::Every {
                stride: number(&self.ui.run.first, "step between slices")?,
            },
            Amount::Range => {
                let start = number(&self.ui.run.first, "first slice")?;
                let last = number(&self.ui.run.last, "last slice")?;
                if last < start {
                    return Err("The last slice comes before the first".into());
                }
                Extent::Range {
                    start,
                    stop: last + 1,
                }
            }
        })
    }

    /// Whether the executor keeps fits and writes records into result files (protocol E4).
    pub(crate) fn fit_store(&self) -> bool {
        self.model
            .backend
            .capabilities
            .iter()
            .any(|c| c == "fit_store")
    }

    /// The keys of results that exist or are being made, so a run makes only what is new.
    pub(super) fn known_keys(&self) -> std::collections::BTreeSet<String> {
        let Some(project) = &self.project else {
            return Default::default();
        };
        let doc = &project.document;
        let coming = doc
            .jobs
            .iter()
            .filter(|j| j.status.active())
            .flat_map(|j| j.planned.iter().map(|p| p.key.clone()));
        self.made_keys().into_iter().chain(coming).collect()
    }

    /// The keys of the results the project holds.
    fn made_keys(&self) -> std::collections::BTreeSet<String> {
        let Some(project) = &self.project else {
            return Default::default();
        };
        project
            .document
            .assets
            .iter()
            .filter_map(|a| a.made.as_ref().map(|m| m.key()))
            .collect()
    }

    /// The runs the sentence asks for: one for each recipe the scans it applies to pick.
    /// The step to stop after carries over to another recipe by its operation.
    fn sentence(&self) -> Result<Vec<Run>, String> {
        let page = self.page_scan().and_then(|s| self.scan_recipe(s));
        let stop = self
            .ui
            .run
            .stop_after
            .as_ref()
            .and_then(|id| page?.step(id))
            .map(|s| s.operation.clone());
        self.sentence_for(
            self.run_scans(),
            self.run_extent()?,
            stop.as_deref(),
            self.ui.run.place,
        )
    }

    /// Runs over `scans`, one for each recipe they pick: `extent` of each, stopping after
    /// the step that does `stop`, if any.
    pub(super) fn sentence_for(
        &self,
        scans: Vec<String>,
        extent: Extent,
        stop: Option<&str>,
        place: Where,
    ) -> Result<Vec<Run>, String> {
        let doc = &self.project.as_ref().ok_or("Open a project")?.document;
        let stop_operation = stop;
        let mut runs: Vec<Run> = vec![];
        for id in scans {
            let scan = doc.asset(&id).ok_or("A scan is missing")?;
            let recipe = self
                .scan_recipe(scan)
                .ok_or("Make a recipe for this scan first")?;
            if let Some(run) = runs.iter_mut().find(|r| r.recipe.id == recipe.id) {
                run.scans.push(id);
                continue;
            }
            let stop = stop_operation.and_then(|op| {
                recipe
                    .steps
                    .iter()
                    .find(|s| s.operation == op)
                    .map(|s| s.id.clone())
            });
            runs.push(Run::new(recipe, vec![id], extent, stop, place));
        }
        if runs.is_empty() {
            return Err("Select a scan to run".into());
        }
        Ok(runs)
    }

    /// The whole of a scan through the whole recipe it picks, in the queue: what a series
    /// runs on each of its scans.
    pub(crate) fn whole_run(&self, id: &str) -> Result<Run, String> {
        let scan = self
            .project
            .as_ref()
            .and_then(|p| p.document.asset(id))
            .ok_or("A scan is missing")?;
        let recipe = self
            .scan_recipe(scan)
            .ok_or("Make a recipe for this scan first")?;
        Ok(Run::new(
            recipe,
            vec![id.to_owned()],
            Extent::Whole,
            None,
            Where::Queue,
        ))
    }

    /// What `run` makes of one scan, under job `job`.
    pub(super) fn expansion(
        &self,
        run: &Run,
        scan: &Asset,
        job: &str,
    ) -> Result<Expansion, String> {
        let project = self.project.as_ref().ok_or("Open a project")?;
        // Opening and correcting need no geometry; aligning and reconstructing do.
        if needs_geometry(run)
            && let Some(missing) = super::scan_facts::geometry_missing(scan)
        {
            // Over several scans the message names the one it is about.
            return Err(if run.scans.len() > 1 {
                format!("{}: {missing}", scan.name)
            } else {
                missing.to_owned()
            });
        }
        let mut input = project.capture(&scan.id)?;
        input.open_parameters = scan.opened();
        let root = project.data_root().to_owned();
        let taken = |path: &str| {
            project
                .document
                .assets
                .iter()
                .any(|a| root.join(a.path.lexical()).to_string_lossy() == path)
        };
        let others = self.scan_made(&scan.id);
        let centre = pinned_words(scan, &input.open_parameters);
        expand(
            run,
            &Target {
                job,
                input: &input,
                results: &root,
                fit_store: self.fit_store(),
                taken: &taken,
                others: &others,
                centre,
            },
        )
    }

    /// The scan's results, made or being made, oldest first: a new one is named apart from them.
    fn scan_made(&self, scan: &str) -> Vec<Made> {
        let Some(project) = &self.project else {
            return vec![];
        };
        let doc = &project.document;
        let scan_asset = doc.asset(scan);
        let centre = |open: &Value| scan_asset.and_then(|s| pinned_words(s, open));
        let done = |steps: &[MadeStep]| -> Vec<MadeStep> {
            steps
                .iter()
                .filter(|s| !s.settings.is_null())
                .cloned()
                .collect()
        };
        let made = doc
            .assets
            .iter()
            .filter(|a| a.parent.as_deref() == Some(scan))
            .filter_map(|a| {
                let record = a.made.as_ref()?;
                Some(Made {
                    name: a.name.clone(),
                    extent: record.extent,
                    done: done(&record.steps),
                    centre: centre(&record.source.open),
                })
            });
        let coming = doc
            .jobs
            .iter()
            .filter(|j| j.status.active() && j.inputs.iter().any(|i| i.asset == scan))
            .flat_map(|j| {
                let open = j.inputs.first().map(|i| &i.open_parameters);
                j.planned.iter().map(move |p| (p, open))
            })
            .map(|(p, open)| Made {
                name: p.name.clone(),
                extent: p.extent,
                done: done(&p.steps),
                centre: open.and_then(&centre),
            });
        made.chain(coming).collect()
    }

    /// The results a run of the sentence would make over the scans it applies to, and how
    /// many of those exist already.
    pub(crate) fn run_preview(&self) -> Result<RunPreview, String> {
        let (known, made) = (self.known_keys(), self.made_keys());
        let doc = &self.project.as_ref().ok_or("Open a project")?.document;
        let mut preview = RunPreview {
            planned: vec![],
            existing: 0,
            coming: 0,
            writes: Writes::default(),
        };
        for run in self.sentence()? {
            for id in &run.scans {
                let scan = doc.asset(id).ok_or("A scan is missing")?;
                for result in self.expansion(&run, scan, "preview")?.results {
                    if made.contains(&result.key) {
                        preview.existing += 1;
                    } else if known.contains(&result.key) {
                        preview.coming += 1;
                    } else {
                        if let Some(writes) = result_bytes(scan, &result, self.known_centre(scan)) {
                            preview.writes += writes;
                        }
                        preview.planned.push(result);
                    }
                }
            }
        }
        Ok(preview)
    }

    /// Ask for the run: one job for each scan, making only results that do not exist yet.
    fn start_run(&mut self) -> Result<(), String> {
        // A run in the session starts it when there is none; its jobs wait for it.
        if self.ui.run.place == Where::Session && !self.model.backend.ready {
            self.want_session();
        }
        let mut asked = vec![];
        for run in self.sentence()? {
            let (run, jobs) = self.run_jobs(run)?;
            if !jobs.is_empty() {
                asked.push((run, jobs));
            }
        }
        if asked.is_empty() {
            self.model.status = "Every result this run asks for is made already.".into();
            return Ok(());
        }
        let results: usize = asked
            .iter()
            .flat_map(|(_, jobs)| jobs)
            .map(|j| j.planned.len())
            .sum();
        for (run, jobs) in asked {
            self.submit_run(run, jobs)?;
        }
        self.model.status = match results {
            1 => "Making 1 result.".into(),
            n => format!("Making {n} results."),
        };
        // The Scans page shows its run's progress and failure itself, so Activity stays shut.
        self.refresh_model();
        Ok(())
    }

    /// One job for each of a run's scans, each making only the results not made or being
    /// made already; a scan with nothing new to make has no job.
    pub(crate) fn run_jobs(&self, mut run: Run) -> Result<(Run, Vec<project::Job>), String> {
        let known = self.known_keys();
        let project = self.project.as_ref().ok_or("Open a project")?;
        let mut jobs = vec![];
        for id in &run.scans {
            let scan = project.document.asset(id).ok_or("A scan is missing")?;
            let mut input = project.capture(id)?;
            input.open_parameters = scan.opened();
            let mut job = project::Job::new(RUN, json!({}), vec![input]);
            let expansion = self
                .expansion(&run, scan, &job.id)?
                .only(|r| !known.contains(&r.key));
            if expansion.results.is_empty() {
                continue;
            }
            job.name = format!("Run · {}", scan.name);
            job.recipe_name = Some(run.recipe.name.clone());
            job.run = Some(run.id.clone());
            job.planned = expansion.results;
            let session = run.place == Where::Session;
            job.script = Some(project::script::Script {
                lines: expansion.lines,
                session,
                resources: if session {
                    None
                } else {
                    self.job_resources(RUN)?
                },
                ..Default::default()
            });
            jobs.push(job);
        }
        run.jobs = jobs.iter().map(|j| j.id.clone()).collect();
        Ok((run, jobs))
    }

    /// Keep the run in the project and submit its jobs.
    pub(crate) fn submit_run(
        &mut self,
        run: Run,
        jobs: Vec<project::Job>,
    ) -> Result<Vec<String>, String> {
        self.project
            .as_mut()
            .ok_or("Open a project")?
            .document
            .runs
            .push(run);
        self.capture_jobs(jobs)
    }

    /// A scan's results, newest first: those made, then those its jobs are making.
    pub(crate) fn scan_results(&self, scan: &Asset) -> Vec<ResultRow> {
        let Some(project) = &self.project else {
            return vec![];
        };
        let doc = &project.document;
        let mut rows: Vec<ResultRow> = vec![];
        for job in doc
            .jobs
            .iter()
            .rev()
            .filter(|j| j.inputs.first().is_some_and(|i| i.asset == scan.id))
        {
            for planned in &job.planned {
                let asset = planned.asset.as_ref().and_then(|id| doc.asset(id));
                if planned.asset.is_some() && asset.is_none() {
                    // A result that was deleted is gone from the list.
                    continue;
                }
                if planned.asset.is_none() && !job.status.active() {
                    // A run that ended without making it made nothing; the run card says why.
                    continue;
                }
                let rows_of = ends_corrected(&planned.steps);
                rows.push(ResultRow {
                    key: String::new(),
                    name: asset.map_or_else(|| planned.name.clone(), |a| a.name.clone()),
                    extent: planned.extent,
                    rows: rows_of,
                    stopped_after: planned.stopped_after.clone(),
                    asset: planned.asset.clone(),
                    job: planned.asset.is_none().then(|| job.id.clone()),
                    made: asset.map(|a| a.created),
                    bytes: asset.and_then(super::result::result_size),
                });
            }
        }
        // Results from before recipes were lists keep their record but no plan.
        for asset in doc
            .assets
            .iter()
            .filter(|a| a.parent.as_deref() == Some(scan.id.as_str()))
        {
            let Some(made) = &asset.made else {
                continue;
            };
            if rows
                .iter()
                .any(|r| r.asset.as_deref() == Some(asset.id.as_str()))
            {
                continue;
            }
            rows.push(ResultRow {
                key: String::new(),
                name: asset.name.clone(),
                extent: made.extent,
                rows: false,
                stopped_after: None,
                asset: Some(asset.id.clone()),
                job: None,
                made: Some(asset.created),
                bytes: super::result::result_size(asset),
            });
        }
        let mut seen = std::collections::HashMap::<String, usize>::new();
        for row in &mut rows {
            let slug = slug(&row.name);
            let count = seen.entry(slug.clone()).or_default();
            *count += 1;
            row.key = match *count {
                1 => slug,
                n => format!("{slug}-{n}"),
            };
        }
        rows
    }
}

impl AppState {
    /// What else the scan list holds under the scan: results made outside its recipe, by
    /// One operation or brought in, which carry no record of a run.
    pub(crate) fn other_results(&self, scan: &Asset) -> Vec<&Asset> {
        let Some(project) = &self.project else {
            return vec![];
        };
        project
            .document
            .assets
            .iter()
            .filter(|a| a.parent.as_deref() == Some(scan.id.as_str()) && a.made.is_none())
            .collect()
    }

    /// The scan's last run, by job id, and why it ended without making its results, when
    /// it did.
    pub(crate) fn last_run_failure(&self, scan: &Asset) -> Option<(String, String)> {
        let job = self
            .project
            .as_ref()?
            .document
            .jobs
            .iter()
            .rev()
            .filter(|j| !j.planned.is_empty())
            .find(|j| j.inputs.first().is_some_and(|i| i.asset == scan.id))?;
        matches!(
            job.status,
            project::JobStatus::Failed | project::JobStatus::Interrupted
        )
        .then(|| {
            // A run opened with no geometry, of a file that records none, failed for that:
            // said from Studio's own record of the run, not from TomoJAX's wording.
            let undeclared = job
                .inputs
                .first()
                .is_some_and(|i| !i.open_parameters["geometry"]["kind"].is_string())
                && super::scan_facts::records_no_geometry(scan);
            let reason = if undeclared {
                "no geometry was chosen for this scan, and its file records none. Choose it under Geometry in What was read, then run again.".into()
            } else {
                job.error
                    .clone()
                    .unwrap_or_else(|| "it stopped before it finished".into())
            };
            (job.id.clone(), reason)
        })
    }

    /// How long the last finished run like the sentence's took for the page's scan, in ms:
    /// one that asked for the same results on the same resources, the time limit aside. The
    /// time limit decides when Slurm stops a run, not how fast it goes, and changing it is
    /// exactly when this is wanted.
    pub(crate) fn last_run_ms(&self, resources: Option<&Resources>) -> Option<u64> {
        let scan = self.page_scan()?;
        let run = self
            .sentence()
            .ok()?
            .into_iter()
            .find(|r| r.scans.contains(&scan.id))?;
        let asked: BTreeSet<String> = self
            .expansion(&run, scan, "estimate")
            .ok()?
            .results
            .into_iter()
            .map(|p| p.key)
            .collect();
        self.project
            .as_ref()?
            .document
            .jobs
            .iter()
            .rev()
            .filter(|j| j.operation == RUN && j.status == project::JobStatus::Completed)
            .filter(|j| j.inputs.first().is_some_and(|i| i.asset == scan.id))
            .find_map(|job| {
                let made: BTreeSet<String> = job.planned.iter().map(|p| p.key.clone()).collect();
                let ran = job.script.as_ref()?.resources.as_ref();
                (made == asked && pace(ran) == pace(resources))
                    .then(|| job.finished?.checked_sub(job.started?))
                    .flatten()
                    .filter(|ms| *ms > 0)
            })
    }
}

/// The resources that decide how fast a run goes: all but its time limit.
fn pace(resources: Option<&Resources>) -> Option<Resources> {
    resources.cloned().map(|r| Resources {
        time_minutes: None,
        ..r
    })
}

/// A warning when the last run like this took longer than the time limit asked for now.
pub(crate) fn over_time_limit(
    last_run_ms: Option<u64>,
    resources: Option<&Resources>,
) -> Option<String> {
    let limit = f64::from(resources?.time_minutes?) * 60.;
    let took = last_run_ms? as f64 / 1000.;
    let time = crate::ui::time_left;
    (took > limit).then(|| {
        format!(
            "The last run like this took about {}, longer than the {} time limit. Slurm would stop this run before it finishes; raise the time limit.",
            time(took),
            time(limit)
        )
    })
}

/// Whether a result stops at a correction, which makes detector rows rather than slices.
fn ends_corrected(steps: &[studio_core::recipe::record::MadeStep]) -> bool {
    steps
        .iter()
        .rev()
        .find(|s| !s.settings.is_null())
        .is_some_and(|s| studio_core::recipe::Group::of(&s.operation).corrects())
}

/// About how many bytes a planned result of `scan` takes as 32-bit values: detector rows of
/// every view when it stops at a correction, else slices as TomoJAX sizes them, after its
/// steps have binned, cropped and selected the frames. Slices are as wide as the detector,
/// or for a full turn of a parallel scan as wide as the circle the rotation axis at detector
/// column `centre` sweeps.
pub(super) fn result_bytes(scan: &Asset, planned: &Planned, centre: Option<f64>) -> Option<Writes> {
    let shape = &scan.projections()?.shape;
    let [mut views, mut rows, mut columns] =
        [*shape.first()?, *shape.get(1)?, *shape.get(2)?].map(|n| n as u64);
    let mut centre = centre;
    for step in &planned.steps {
        let settings = &step.settings;
        if let Some(factor) = settings["binning"].as_u64().filter(|f| *f > 1) {
            rows /= factor;
            columns /= factor;
            centre = centre.map(|c| (c + 0.5) / factor as f64 - 0.5);
        }
        let range = |key: &str| {
            let range = settings[key].as_array()?;
            Some((range.first()?.as_u64()?, range.get(1)?.as_u64()?))
        };
        let span = |key: &str| range(key).map(|(first, end)| end.saturating_sub(first));
        if step.operation == "crop" {
            rows = span("rows").map_or(rows, |n| n.min(rows));
            columns = span("cols").map_or(columns, |n| n.min(columns));
            if let Some((first, _)) = range("cols") {
                centre = centre.map(|c| c - first as f64);
            }
        }
        if let Some(kept) = settings["views"]
            .as_array()
            .filter(|_| step.operation == "select")
        {
            views = kept.len() as u64;
        }
    }
    let rows = match planned.extent {
        Extent::Whole => rows,
        Extent::Middle { count } => u64::from(count).min(rows),
        Extent::Every { stride } => rows.div_ceil(u64::from(stride.max(1))),
        Extent::Range { start, stop } => u64::from(stop.saturating_sub(start)).min(rows),
    };
    if ends_corrected(&planned.steps) {
        return Some(Writes {
            bytes: 4 * rows * views * columns,
            at_least: false,
        });
    }
    let (width, at_least) = match (parallel_full_turn(scan), centre) {
        (false, _) => (columns, false),
        (true, None) => (columns, true),
        (true, Some(centre)) => {
            let offset = ((columns as f64 - 1.) / 2. - centre).abs();
            ((columns as f64 + 2. * offset).ceil() as u64, false)
        }
    };
    Some(Writes {
        bytes: 4 * rows * width * width,
        at_least,
    })
}

/// Whether `scan` is a parallel scan whose angles go all the way round, which TomoJAX
/// reconstructs on a grid that holds the whole circle its axis sweeps.
fn parallel_full_turn(scan: &Asset) -> bool {
    let geometry = scan.load_settings()["geometry"]["kind"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| super::scan_facts::recorded_geometry(scan).map(str::to_owned));
    let angles = &scan.inspection["angles"];
    let (Some(coverage), Some(count)) = (angles["coverage"].as_f64(), angles["count"].as_u64())
    else {
        return false;
    };
    let degrees = if angles["units"]
        .as_str()
        .is_some_and(|u| u.starts_with("rad"))
    {
        coverage.to_degrees()
    } else {
        coverage
    };
    // Evenly spaced views stop one step short of the turn they close.
    geometry.as_deref() == Some("parallel")
        && count >= 3
        && degrees * count as f64 / (count - 1) as f64 >= 359.5
}

/// The centre of rotation `open` pins `scan` to, in words: "centre at column 150".
fn pinned_words(scan: &Asset, open: &Value) -> Option<String> {
    let offset = open["geometry"]["detector_center"][0].as_f64()?;
    let (columns, pitch) = super::scan_facts::detector_columns(scan)?;
    Some(format!(
        "centre at column {}",
        crate::ui::column((columns as f64 - 1.) / 2. - offset / pitch)
    ))
}

/// A name as a key: lower case, with each run of other characters made one dash.
pub(crate) fn slug(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        if c.is_alphanumeric() {
            out.extend(c.to_lowercase());
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_end_matches('-').to_owned()
}

/// How far through its recipe a result went, when it went through every step.
pub(crate) const WHOLE_RECIPE: &str = "Whole recipe";

/// "Whole recipe", or the step a result stops after.
pub(crate) fn how_far(row: &ResultRow) -> String {
    row.stopped_after.as_ref().map_or_else(
        || WHOLE_RECIPE.into(),
        |step| format!("Stopped after {step}"),
    )
}

/// A recipe step's title, as the sentence and the chips say it.
pub(crate) fn step_title(operation: &str) -> String {
    operation_title(operation)
}

/// Whether `run` aligns or reconstructs, as far as it goes: those need the scan's geometry.
fn needs_geometry(run: &Run) -> bool {
    let mut steps = vec![];
    for step in run.recipe.steps.iter().filter(|s| s.on) {
        steps.push(step);
        if run.stop_after.as_deref() == Some(step.id.as_str()) {
            break;
        }
    }
    steps.iter().any(|step| {
        matches!(step.operation.as_str(), "align" | "reconstruct")
            && step
                .ways
                .iter()
                .any(|w| w.on && !matches!(w.doing, studio_core::recipe::Doing::Skip))
    })
}
