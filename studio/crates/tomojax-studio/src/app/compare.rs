//! Comparing results: up to eight of one scan, or the same result across ticked scans. They
//! share one slice, one zoom and one display window, so only what made them differs.
use super::*;
use crate::ui::model::{COMPARE_SLOT, COMPARED};

/// How long Flip through shows each result while playing.
pub(crate) const FLIP_EVERY: Duration = Duration::from_millis(700);

/// What the ticks in the list ask to compare.
#[derive(Debug, PartialEq)]
pub(crate) enum Ticked {
    /// Fewer than two items are ticked.
    Nothing,
    /// Results, in project order.
    Results(Vec<String>),
    /// Scans, in project order.
    Scans(Vec<String>),
}

impl AppState {
    /// What is ticked, as something to compare.
    pub(crate) fn ticked(&self) -> Ticked {
        let Some(project) = &self.project else {
            return Ticked::Nothing;
        };
        let ticked: Vec<&Asset> = project
            .document
            .assets
            .iter()
            .filter(|a| self.model.selected_assets.contains(&a.id))
            .collect();
        if ticked.len() < 2 {
            return Ticked::Nothing;
        }
        let ids = |list: &[&Asset]| list.iter().map(|a| a.id.clone()).collect();
        if ticked
            .iter()
            .all(|a| a.volume().is_some() && !scan_runs_recipe(a))
        {
            Ticked::Results(ids(&ticked))
        } else if ticked.iter().all(|a| scan_runs_recipe(a)) {
            Ticked::Scans(ids(&ticked))
        } else {
            Ticked::Nothing
        }
    }

    /// The names of the results the ticked scans have made, most common first: the ones a
    /// comparison across them can show.
    pub(crate) fn names_across(&self, scans: &[String]) -> Vec<(String, usize)> {
        let mut counts: Vec<(String, usize)> = vec![];
        for scan in scans {
            for name in self.result_names(scan) {
                match counts.iter_mut().find(|(n, _)| *n == name) {
                    Some((_, count)) => *count += 1,
                    None => counts.push((name, 1)),
                }
            }
        }
        // A stable sort keeps the first scan's order among equally common names.
        counts.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
        counts
    }

    /// A scan's results that can be looked at, by name without the scan's own name.
    fn result_names(&self, scan: &str) -> Vec<String> {
        let Some(project) = &self.project else {
            return vec![];
        };
        let Some(parent) = project.document.asset(scan) else {
            return vec![];
        };
        project
            .document
            .assets
            .iter()
            .filter(|a| a.parent.as_deref() == Some(scan) && a.volume().is_some())
            .map(|a| short_name(&a.name, &parent.name))
            .collect()
    }

    /// The scan's newest result of that name.
    fn scan_result(&self, scan: &str, name: &str) -> Option<String> {
        let project = self.project.as_ref()?;
        let parent = project.document.asset(scan)?;
        project
            .document
            .assets
            .iter()
            .rev()
            .filter(|a| a.parent.as_deref() == Some(scan) && a.volume().is_some())
            .find(|a| short_name(&a.name, &parent.name) == name)
            .map(|a| a.id.clone())
    }

    /// Follow the ticks: two or more results, or scans with results, are compared; anything
    /// else ends a comparison.
    pub(super) fn follow_ticks(&mut self) {
        let compared = match self.ticked() {
            Ticked::Results(ids) => ids,
            // On Overview, ticked scans narrow the table instead.
            Ticked::Scans(_) if self.ui.workspace == Workspace::Overview => return,
            Ticked::Scans(scans) => {
                let names = self.names_across(&scans);
                let name = self
                    .ui
                    .compare_name
                    .clone()
                    .filter(|n| names.iter().any(|(name, _)| name == n))
                    .or_else(|| names.first().map(|(n, _)| n.clone()));
                self.ui.compare_name.clone_from(&name);
                name.map(|name| {
                    scans
                        .iter()
                        .filter_map(|scan| self.scan_result(scan, &name))
                        .collect()
                })
                .unwrap_or_default()
            }
            Ticked::Nothing => vec![],
        };
        if compared.len() >= 2 {
            self.show_compared(compared);
        } else if self.ui.workspace == Workspace::Compare {
            self.model.compared.clear();
            self.ui.compare_playing = None;
            self.set_workspace(Workspace::Scans);
        }
    }

    /// Compare these results, in this order; past eight, the first eight.
    pub(crate) fn compare_results(&mut self, ids: Vec<String>) -> Result<(), String> {
        if ids.len() < 2 {
            return Err("Comparing needs two results or more".into());
        }
        self.model.selected_assets = ids.iter().cloned().collect();
        self.show_compared(ids);
        self.refresh_model();
        self.refresh_images();
        Ok(())
    }

    fn show_compared(&mut self, mut ids: Vec<String>) {
        ids.truncate(COMPARED);
        if self.model.compared != ids {
            self.ui.compare_flip = 0;
            self.ui.compare_pair = [0, 1];
            self.model.compared = ids;
        }
        if self.ui.workspace != Workspace::Compare {
            self.set_workspace(Workspace::Compare);
        }
    }

    /// The display window the compared results share: the applied one, else the span of each
    /// result's own automatic window, so Auto clips none of them more than it would alone.
    pub(crate) fn compare_window(&self) -> Option<[f32; 2]> {
        self.window.applied().or_else(|| {
            (0..self.model.compared.len())
                .filter_map(|place| self.imaging.plane(Self::compare_slot(place)))
                .map(|data| data.statistics.window)
                .reduce(|[low, high], [l, h]| [low.min(l), high.max(h)])
        })
    }

    /// The imaging slot of the compared result at `place`.
    pub(crate) fn compare_slot(place: usize) -> u32 {
        COMPARE_SLOT + place as u32
    }

    /// Whether the compared result at `place` holds no slice at the shown place, as a trial
    /// of a few slices does away from them.
    pub(crate) fn compared_slice_missing(&self, place: usize) -> bool {
        let axis = self.ui.compare_plane.axis().unwrap_or(0);
        let slices = self.compared_slices(axis, self.ui.display.indices[axis]);
        matches!(slices.get(place), Some(None))
    }

    /// Step Flip through while it plays; true when it stepped.
    /// How far the difference reaches either side of zero: its display window is
    /// symmetric, so its scale runs from minus this to this.
    pub(crate) fn difference_reach(&self) -> Option<f32> {
        let (_, data) = self.difference.as_ref()?;
        Some(
            data.statistics
                .min
                .abs()
                .max(data.statistics.max.abs())
                .max(f32::EPSILON),
        )
    }

    pub(crate) fn step_flip(&mut self) -> bool {
        let Some(since) = self.ui.compare_playing else {
            return false;
        };
        if since.elapsed() < FLIP_EVERY || self.model.compared.is_empty() {
            return false;
        }
        self.ui.compare_flip = (self.ui.compare_flip + 1) % self.model.compared.len();
        self.ui.compare_playing = Some(Instant::now());
        true
    }
}

/// A result's name as it reads under its scan: without the scan's name in front.
pub(crate) fn short_name(name: &str, scan: &str) -> String {
    name.strip_prefix(scan)
        .and_then(|rest| rest.strip_prefix(" · "))
        .filter(|rest| !rest.is_empty())
        .unwrap_or(name)
        .to_owned()
}
