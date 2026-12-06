//! Folder discovery runs on the data host. Watchers only submit newly discovered scans.
use super::*;
use std::collections::BTreeSet;
use studio_core::{
    engine::FileReads,
    series::{Member, Series},
    worker_path::WorkerPath,
};

pub(crate) const PAGE: usize = 24;

#[derive(Default)]
pub(crate) struct SeriesView {
    pub active: Option<String>,
    pub expanded: BTreeSet<String>,
    pub selected: BTreeSet<usize>,
    pub anchor: usize,
    pub page: usize,
    pub metric: usize,
    pub sinogram: bool,
    pub reviewing: bool,
    pub thumbs: HashMap<String, rune::Pixels>,
    tried: BTreeSet<String>,
    next_watch: Option<Instant>,
    observed: HashMap<String, BTreeMap<WorkerPath, (u64, Option<u64>)>>,
}

impl SeriesView {
    pub(crate) fn thumbnail_id<'a>(
        &self,
        member: &'a Member,
        job: Option<&'a project::Job>,
    ) -> &'a str {
        if !self.sinogram
            && let Some(result) = job.and_then(|j| j.result.as_deref())
        {
            result
        } else {
            &member.scan
        }
    }
    pub(crate) fn visible(&self, series: &Series, runs: &[Option<&project::Job>]) -> Vec<usize> {
        if self.reviewing {
            series.review(runs).iter().map(|c| c.index).collect()
        } else {
            (0..series.members.len()).collect()
        }
    }
}

#[derive(Default)]
pub(super) struct Discovery {
    scans: Vec<Discovered>,
    observed: BTreeMap<WorkerPath, (u64, Option<u64>)>,
    errors: Vec<String>,
}

struct Discovered {
    path: WorkerPath,
    modified_ms: Option<u64>,
    header: local::HeaderMetadata,
}

impl AppState {
    pub(crate) fn active_series(&self) -> Option<&Series> {
        let id = self.series.active.as_ref()?;
        self.project
            .as_ref()?
            .document
            .series
            .iter()
            .find(|s| &s.id == id)
    }
    pub(crate) fn show_series(&mut self, id: &str) {
        self.ui.workspace = Workspace::Scans;
        self.series = SeriesView {
            expanded: std::mem::take(&mut self.series.expanded),
            observed: std::mem::take(&mut self.series.observed),
            active: Some(id.into()),
            ..Default::default()
        };
        self.series.selected.insert(0);
    }
    pub(super) fn add_series(&mut self, folder: WorkerPath) -> Result<(), String> {
        let recipe = self.active_scan().and_then(|s| s.recipe.clone());
        let project = self.project.as_mut().ok_or("Open a project")?;
        let id = if let Some(s) = project.document.series.iter().find(|s| s.folder == folder) {
            s.id.clone()
        } else {
            let series = Series::new(folder, recipe);
            let id = series.id.clone();
            project.document.series.push(series);
            self.mark_dirty();
            id
        };
        self.show_series(&id);
        self.discover(&id, false)
    }
    fn discover(&mut self, id: &str, watch: bool) -> Result<(), String> {
        if self.local_job(id) {
            return Ok(());
        }
        let files = self.file_reads().ok_or("Connect to the scans first")?;
        let project = self.project.as_ref().ok_or("Open a project")?;
        let series = project
            .document
            .series
            .iter()
            .find(|s| s.id == id)
            .ok_or("Choose a series")?;
        let folder = series.folder.clone();
        let known = series
            .members
            .iter()
            .filter_map(|m| project.document.asset(&m.scan))
            .map(|a| project.resolve(&a.path))
            .collect();
        let previously_seen =
            watch.then(|| self.series.observed.get(id).cloned().unwrap_or_default());
        let key = id.to_owned();
        self.spawn_local(Some(id.into()), move |cancel| {
            let result = discover_files(files, &folder, &known, previously_seen.as_ref(), &cancel);
            LocalEvent::FilePanel(files::FileReply::Series(key, watch, result))
        });
        Ok(())
    }
    pub(super) fn apply_discovery(
        &mut self,
        id: &str,
        watch: bool,
        discovery: Discovery,
    ) -> Result<(), String> {
        let project = self.project.as_mut().ok_or("Open a project")?;
        let root = project.data_root().to_owned();
        let Some(index) = project.document.series.iter().position(|s| s.id == id) else {
            return Ok(());
        };
        if watch && !project.document.series[index].watch {
            return Ok(());
        }
        let recipe = project.document.series[index].recipe.clone();
        self.series.observed.insert(id.into(), discovery.observed);
        if let Some(first) = discovery.errors.first() {
            self.model.error = Some(format!(
                "Could not read {} files. {first}",
                discovery.errors.len()
            ));
        }
        let mut added = false;
        for row in discovery.scans {
            let path = project.stored_path(row.path.lexical());
            let scan = if let Some(a) = project.document.assets.iter_mut().find(|a| a.path == path)
            {
                a.recipe.clone_from(&recipe);
                a.id.clone()
            } else {
                let mut asset = Asset::at(row.path, false, false);
                asset.path = path;
                asset.recipe.clone_from(&recipe);

                let (kind, arrays, report) = row.header;
                asset.register_read(&kind, arrays, &root);
                asset.take_inspection(report);
                let scan = asset.id.clone();
                project.document.assets.push(asset);
                scan
            };
            let members = &mut project.document.series[index].members;
            if !members.iter().any(|m| m.scan == scan) {
                members.push(Member {
                    scan,
                    modified_ms: row.modified_ms,
                    awaiting_run: watch,
                    ..Default::default()
                });
                added = true;
            }
        }
        let series = &project.document.series[index];
        let paused = series.paused;
        let concurrency = series.concurrency;
        let awaiting: Vec<_> = series
            .members
            .iter()
            .zip(series.runs(&project.document))
            .filter(|(m, j)| m.awaiting_run && !m.excluded && j.is_none())
            .map(|(m, _)| m.scan.clone())
            .collect();
        if added {
            self.mark_dirty();
        }
        if watch && !paused && !awaiting.is_empty() {
            self.queue_series(id, &awaiting, concurrency)?;
        }
        Ok(())
    }

    pub(crate) fn choose_series_scan(&mut self, index: usize, shift: bool) {
        let Some(series) = self.active_series() else {
            return;
        };
        let Some(project) = self.project.as_ref() else {
            return;
        };
        let total = series.members.len();
        let mut visible = self.series.visible(series, &series.runs(&project.document));
        if !visible.contains(&index) {
            self.series.reviewing = false;
            visible = (0..total).collect();
        }
        let Some(at) = visible.iter().position(|&i| i == index) else {
            return;
        };
        self.series.selected.clear();
        if shift && let Some(anchor) = visible.iter().position(|&i| i == self.series.anchor) {
            self.series
                .selected
                .extend(&visible[at.min(anchor)..=at.max(anchor)]);
        } else {
            self.series.selected.insert(index);
            self.series.anchor = index;
        }
        self.series.page = at / PAGE;
    }

    pub(crate) fn review_next(&mut self) {
        let Some(series) = self.active_series() else {
            return;
        };
        let Some(project) = self.project.as_ref() else {
            return;
        };
        let next = series
            .review(&series.runs(&project.document))
            .first()
            .map(|c| c.index);
        self.series.reviewing = next.is_some();
        self.series.page = 0;
        if let Some(index) = next {
            self.choose_series_scan(index, false);
        }
    }

    /// The scan after (or before) the shown one among those that need a look, round the end.
    pub(crate) fn review_step(&mut self, forward: bool) {
        let Some(series) = self.active_series() else {
            return;
        };
        let Some(project) = self.project.as_ref() else {
            return;
        };
        let review: Vec<usize> = series
            .review(&series.runs(&project.document))
            .iter()
            .map(|c| c.index)
            .collect();
        let at = review.iter().position(|&i| i == self.series.anchor);
        let next = match (at, forward) {
            (None, _) => review.first(),
            (Some(at), true) => review.get((at + 1) % review.len()),
            (Some(at), false) => review.get((at + review.len() - 1) % review.len()),
        };
        if let Some(&index) = next {
            self.choose_series_scan(index, false);
        }
    }

    pub(crate) fn review_decision(&mut self, action: &str) -> Result<(), String> {
        let series = self.active_series().ok_or("Choose a series")?;
        let id = series.id.clone();
        let doc = &self.project.as_ref().ok_or("Open a project")?.document;
        let runs = series.runs(doc);
        let i = self.series.anchor;
        let member = series.members.get(i).ok_or("Select a scan")?;
        let scan_id = member.scan.clone();
        let decisions: Vec<_> = self
            .series
            .selected
            .iter()
            .filter_map(|&idx| {
                let member = series.members.get(idx)?;
                let run = runs[idx].map(|j| j.id.clone());
                Some((member.scan.clone(), run))
            })
            .collect();
        if action == "pin" {
            let target = series
                .review(&runs)
                .into_iter()
                .find(|c| c.index == i)
                .and_then(|c| c.target)
                .ok_or("Nearby scans have no measured centre")?;
            let scan = doc.asset(&scan_id).ok_or("Scan is missing")?;
            let detector = runs[i]
                .and_then(|j| j.found.detector)
                .ok_or("This run has no detector calibration")?;
            // A pinned centre is the scan's own; runs then do not fit it.
            let mut load = scan.load_settings();
            if !load["geometry"].is_object() {
                load["geometry"] = json!({});
            }
            load["geometry"]["detector_center"] = json!(detector.centre_at(target));
            let scan = self
                .project
                .as_mut()
                .ok_or("Open a project")?
                .document
                .asset_mut(&scan_id)
                .ok_or("Scan is missing")?;
            scan.load = load;
        }
        let series = self
            .project
            .as_mut()
            .ok_or("Open a project")?
            .document
            .series
            .iter_mut()
            .find(|s| s.id == id)
            .ok_or("Choose a series")?;
        for (scan, run) in decisions {
            if let Some(member) = series.members.iter_mut().find(|m| m.scan == scan) {
                member.excluded = action == "exclude";
                member.accepted = if action == "include" { None } else { run };
            }
        }
        self.mark_dirty();
        self.review_next();
        Ok(())
    }

    pub(crate) fn changed_scans(&self) -> Vec<String> {
        let Some(series) = self.active_series() else {
            return vec![];
        };
        let Some(project) = self.project.as_ref() else {
            return vec![];
        };
        series
            .members
            .iter()
            .zip(series.runs(&project.document))
            .filter_map(|(m, run)| {
                if m.excluded || run.is_some_and(|j| j.status.active()) {
                    return None;
                }
                // A scan has changed when its recipe would now make a result its runs
                // have not made.
                if run.is_none() {
                    return Some(m.scan.clone());
                }
                let run = self.whole_run(&m.scan).ok()?;
                let (_, jobs) = self.run_jobs(run).ok()?;
                (!jobs.is_empty()).then(|| m.scan.clone())
            })
            .collect()
    }

    pub(crate) fn queue_series(
        &mut self,
        series: &str,
        ids: &[String],
        concurrency: std::num::NonZeroUsize,
    ) -> Result<(), String> {
        if !self.model.backend.ready && !self.detached_jobs() {
            return Err("Connect to TomoJAX before running the series".into());
        }
        let mut queued = vec![];
        for id in ids {
            let (run, mut jobs) = self.run_jobs(self.whole_run(id)?)?;
            for job in &mut jobs {
                job.series = Some(series.to_owned());
            }
            queued.extend(self.submit_run(run, jobs)?);
        }
        if let Some(project) = &mut self.project {
            let mut consumed = false;
            for member in project
                .document
                .series
                .iter_mut()
                .flat_map(|s| &mut s.members)
            {
                if member.awaiting_run && ids.contains(&member.scan) {
                    member.awaiting_run = false;
                    consumed = true;
                }
            }
            if consumed {
                self.mark_dirty();
            }
        }
        let ids = queued;
        if self.launcher() == Some("slurm") && !ids.is_empty() {
            self.jobs.arrays.push((ids.clone(), concurrency));
        }
        self.model.status = format!("Queued {} scans", ids.len());
        Ok(())
    }

    pub(crate) fn change_series_recipe(&mut self, recipe: String) {
        let Some(id) = self.series.active.clone() else {
            return;
        };
        let Some(project) = self.project.as_mut() else {
            return;
        };
        let doc = &mut project.document;
        let Some(series) = doc.series.iter_mut().find(|s| s.id == id) else {
            return;
        };
        series.recipe = Some(recipe.clone());
        let scans: Vec<_> = series.members.iter().map(|m| m.scan.clone()).collect();
        for id in scans {
            if let Some(a) = doc.asset_mut(&id) {
                a.recipe = Some(recipe.clone());
            }
        }
        self.mark_dirty();
    }

    pub(crate) fn adjust_series_concurrency(&mut self, raise: bool) {
        if let Some(series) = self.project.as_mut().and_then(|p| {
            p.document
                .series
                .iter_mut()
                .find(|s| Some(&s.id) == self.series.active.as_ref())
        }) {
            let n = series.concurrency.get();
            if let Some(n) =
                std::num::NonZeroUsize::new(if raise { n.saturating_add(1) } else { n - 1 })
            {
                series.concurrency = n;
                self.mark_dirty();
            }
        }
    }
    pub(crate) fn pause_series(&mut self) -> Result<(), String> {
        let series = self.active_series().ok_or("Choose a series")?;
        if self
            .pending
            .values()
            .any(|p| matches!(p,Pending::SeriesPause(id,_) if id==&series.id))
        {
            return Ok(());
        }
        let root = self
            .project
            .as_ref()
            .ok_or("Open a project")?
            .data_root()
            .join("jobs");
        let pending = Pending::SeriesPause(series.id.clone(), !series.paused);
        self.send(
            json!({"type":"series_control","jobs":root,"series":series.id,"paused":!series.paused}),
            pending,
        )?;
        Ok(())
    }
    /// Start or stop watching a series' folder for new scans.
    pub(crate) fn toggle_watch(&mut self, id: &str) {
        if let Some(s) = self
            .project
            .as_mut()
            .and_then(|p| p.document.series.iter_mut().find(|s| s.id == id))
        {
            s.watch = !s.watch;
            self.series.next_watch = None;
            self.mark_dirty();
        }
    }
    fn poll_thumbnails(&mut self) {
        if !self.model.backend.ready || self.local_job("series-thumbnail") {
            return;
        }
        let Some(series) = self.active_series() else {
            return;
        };
        let Some(project) = self.project.as_ref() else {
            return;
        };
        let runs = series.runs(&project.document);
        let indices = self.series.visible(series, &runs);
        let sinogram = self.series.sinogram;
        let next = indices
            .into_iter()
            .skip(self.series.page * PAGE)
            .take(PAGE)
            .find_map(|i| {
                let member = &series.members[i];
                let id = self.series.thumbnail_id(member, runs[i]);
                let key = format!("{id}/{sinogram}");
                if self.series.tried.contains(&key) {
                    return None;
                }
                let captured = project.capture(id).ok()?;
                let keys = if sinogram {
                    &["projections", "counts"][..]
                } else {
                    &["volume", "projections", "counts"][..]
                };
                let descriptor = keys.iter().find_map(|k| captured.arrays.get(*k))?.clone();
                Some((key, descriptor))
            });
        let Some((id, d)) = next else { return };
        let axis = usize::from(sinogram);
        let Some(files) = self.file_reads() else {
            return;
        };
        self.series.tried.insert(id.clone());
        self.spawn_local(Some("series-thumbnail".into()), move |_| {
            let image = crate::imaging::read_preview_plane(
                &files,
                &d,
                axis,
                d.shape.get(axis).copied().unwrap_or(0) / 2,
                96,
            )
            .ok()
            .map(|p| {
                let [lo, hi] = p.statistics.window;
                let rgba = p
                    .values
                    .iter()
                    .flat_map(|v| {
                        let gray = (255. * ((v - lo) / (hi - lo)).clamp(0., 1.)) as u8;
                        [gray, gray, gray, 255]
                    })
                    .collect();
                let pixels = rune::Pixels::new();
                pixels.set(p.shape[1] as u32, p.shape[0] as u32, rgba);
                pixels
            });
            LocalEvent::SeriesThumbnail(id, image)
        });
    }
    pub(super) fn poll_series(&mut self) {
        self.poll_thumbnails();
        if !self.model.backend.ready || self.series.next_watch.is_some_and(|t| Instant::now() < t) {
            return;
        }
        self.series.next_watch = Some(Instant::now() + Duration::from_secs(10));
        let ids: Vec<_> = self
            .project
            .iter()
            .flat_map(|p| &p.document.series)
            .filter(|s| s.watch)
            .map(|s| s.id.clone())
            .collect();
        for id in ids {
            if let Err(e) = self.discover(&id, true) {
                self.model.error = Some(e)
            }
        }
    }
}

fn discover_files(
    files: FileReads,
    folder: &WorkerPath,
    known: &BTreeSet<WorkerPath>,
    previous: Option<&BTreeMap<WorkerPath, (u64, Option<u64>)>>,
    cancel: &local::Cancellation,
) -> Result<Discovery, String> {
    let mut discovery = Discovery::default();
    let mut after = None;
    loop {
        let list = files.list(Some(folder), after.as_deref(), 256)?;
        for entry in list.entries {
            check_cancel(cancel)?;
            let path = folder.join(&entry.name);
            if entry.kind != "file" || known.contains(&path) {
                continue;
            }
            let extension = path
                .lexical()
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            if !entry.hdf5
                && !matches!(
                    extension.as_str(),
                    "xtekct" | "txrm" | "txm" | "par" | "log" | "edf" | "tif" | "tiff"
                )
            {
                continue;
            }
            let modified_ms = entry.modified.map(|v| (v * 1000.) as u64);
            let stamp = (entry.size, modified_ms);
            discovery.observed.insert(path.clone(), stamp);
            if previous.is_some_and(|seen| seen.get(&path) != Some(&stamp)) {
                continue;
            }
            match scan_header(&files, &path, cancel) {
                Ok(Some(header)) => discovery.scans.push(Discovered {
                    path,
                    modified_ms,
                    header,
                }),
                Ok(None) => {}
                Err(error) => discovery.errors.push(format!("{path}: {error}")),
            }
        }
        after = list.after;
        if after.is_none() {
            break;
        }
    }
    discovery.scans.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(discovery)
}

fn scan_header(
    files: &FileReads,
    path: &WorkerPath,
    cancel: &local::Cancellation,
) -> Result<Option<local::HeaderMetadata>, String> {
    let header = match local::stored(Some(files.clone()), path.lexical(), None, None, cancel)? {
        Some(header) => Some(header),
        None => {
            let ResultValue::Output(result) =
                files.request_cancelable(json!({"type":"inspect","path":path}), cancel)?
            else {
                return Err("Expected a scan inspection".into());
            };
            let Product::Inspection { report } = &result.value else {
                return Err("Expected a scan inspection".into());
            };
            if report.pointer("/projection/found").and_then(Value::as_bool) != Some(true) {
                return Ok(None);
            }
            local::stored(
                Some(files.clone()),
                path.lexical(),
                None,
                Some(report),
                cancel,
            )?
        }
    };
    Ok(header.filter(|(kind, _, _)| matches!(kind.as_str(), "scan" | "frames" | "simulation")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watching_adds_each_scan_once_and_queues_only_the_new_members() {
        let root = tempfile::tempdir().unwrap();
        let mut state = AppState::init();
        let mut project = Project::open(root.path(), true).unwrap();
        let mut series = Series::new("/data".into(), None);
        series.watch = true;
        let id = series.id.clone();
        project.document.series.push(series);
        state.project = Some(project);
        state.model.backend.ready = true;
        let found = |names: &[&str]| Discovery {
            scans: names
                .iter()
                .map(|p| Discovered {
                    path: WorkerPath::from(*p),
                    modified_ms: Some(1_700_000_000_000),
                    header: ("scan".into(), Default::default(), Value::Null),
                })
                .collect(),
            ..Default::default()
        };
        state
            .apply_discovery(&id, false, found(&["/data/a.nxs"]))
            .unwrap();
        state
            .apply_discovery(&id, true, found(&["/data/a.nxs", "/data/b.nxs"]))
            .unwrap();
        state
            .apply_discovery(&id, true, found(&["/data/b.nxs"]))
            .unwrap();
        let mut project = state.project.take().unwrap();
        project.flush().unwrap();
        drop(project);
        let project = Project::open(root.path(), false).unwrap();
        let series = &project.document.series[0];
        assert_eq!(series.members.len(), 2);
        assert_eq!(project.document.jobs.len(), 1);
        let run = &project.document.jobs[0];
        assert_eq!(run.series.as_deref(), Some(id.as_str()));
        assert_eq!(run.inputs[0].asset, series.members[1].scan);
        assert_eq!(run.inputs[0].path.name(), "b.nxs");
        assert!(!series.members[1].awaiting_run);
    }
}
