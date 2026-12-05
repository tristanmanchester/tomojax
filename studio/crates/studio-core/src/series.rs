//! Ordered scans from one acquisition folder and the decisions made during review.
use crate::{
    project::{Document, Job, JobStatus, new_id},
    recipe::RUN,
    worker_path::WorkerPath,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Series {
    pub id: String,
    pub folder: WorkerPath,
    pub members: Vec<Member>,
    pub recipe: Option<String>,
    pub watch: bool,
    pub paused: bool,
    pub concurrency: std::num::NonZeroUsize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Member {
    pub scan: String,
    pub excluded: bool,
    pub modified_ms: Option<u64>,
    #[serde(default)]
    pub awaiting_run: bool,
    /// Acceptance applies to this run only.
    pub accepted: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Measurements {
    pub column: Option<f64>,
    pub detector: Option<Detector>,
    pub views: Option<u64>,
    pub coverage: Option<f64>,
    pub partial: bool,
}

/// Native detector sampling from the open result. Alignment reports physical offsets on
/// this detector even though its result contains a pose table instead of the projections.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Detector {
    width: u64,
    pitch: f64,
    vertical: f64,
}

impl Detector {
    pub fn centre_at(&self, column: f64) -> [f64; 2] {
        [
            ((self.width as f64 - 1.) / 2. - column) * self.pitch,
            self.vertical,
        ]
    }
}

impl Measurements {
    pub fn observe(&mut self, result: &Value) {
        let product = &result["value"];
        if !matches!(
            product["type"].as_str(),
            Some("frames" | "scan" | "alignment" | "reconstruction")
        ) {
            return;
        }
        let geometry = &result["info"]["summary"]["geometry"];
        if self.detector.is_none() {
            self.detector = ["counts", "projections"].iter().find_map(|k| {
                let d = product.get(*k)?;
                Some(Detector {
                    width: d["shape"].as_array()?.last()?.as_u64()?,
                    pitch: d["axes"].as_array()?.last()?["coordinates"]["spacing"]
                        .as_f64()?
                        .abs(),
                    vertical: geometry["center_uv"][1].as_f64()?,
                })
            });
        }
        // Only an alignment finds the centre; any other product reports the centre it was
        // given, the detector's middle when the file records none.
        if product["type"] == "alignment"
            && let (Some(d), Some(offset)) = (self.detector, geometry["center_uv"][0].as_f64())
        {
            self.column = Some((d.width as f64 - 1.) / 2. - offset / d.pitch);
        }
        self.views = geometry["views"].as_u64().or(self.views);
        let angles = &geometry["angle_range_degree"];
        if let (Some(lo), Some(hi)) = (angles[0].as_f64(), angles[1].as_f64()) {
            self.coverage = Some(hi - lo);
        }
        self.partial |= geometry["frame_records"].is_object();
    }
}

impl Series {
    pub fn new(folder: WorkerPath, recipe: Option<String>) -> Self {
        Self {
            id: new_id("series"),
            folder,
            members: vec![],
            recipe,
            watch: false,
            paused: false,
            concurrency: std::num::NonZeroUsize::MIN.saturating_add(3),
        }
    }
    pub fn runs<'a>(&self, doc: &'a Document) -> Vec<Option<&'a Job>> {
        let mut latest = std::collections::HashMap::new();
        for job in doc.jobs.iter().filter(|job| job.operation == RUN) {
            if let Some(input) = job.inputs.first() {
                latest.insert(input.asset.as_str(), job);
            }
        }
        self.members
            .iter()
            .map(|m| latest.get(m.scan.as_str()).copied())
            .collect()
    }
    /// Compare with up to two included, measured scans on either side in acquisition order.
    pub fn review(&self, runs: &[Option<&Job>]) -> Vec<Concern> {
        let mut concerns = vec![];
        for (index, member) in self.members.iter().enumerate() {
            let Some(job) = runs[index] else { continue };
            if member.excluded || job.status.active() || member.accepted.as_ref() == Some(&job.id) {
                continue;
            }
            let measured = |i: usize| {
                runs[i]
                    .filter(|j| !self.members[i].excluded && j.status == JobStatus::Completed)
                    .map(|j| &j.found)
            };
            let neighbours: Vec<_> = (0..index)
                .rev()
                .filter_map(measured)
                .take(2)
                .chain((index + 1..runs.len()).filter_map(measured).take(2))
                .collect();
            let mut columns: Vec<_> = neighbours.iter().filter_map(|m| m.column).collect();
            let missing = missing_fraction(&job.found, &neighbours);
            let target = median(&mut columns);
            let deviation = target
                .zip(job.found.column)
                .map(|(a, b)| (a - b).abs())
                .unwrap_or_default();
            let spread = target
                .and_then(|t| {
                    median(&mut columns.iter().map(|v| (v - t).abs()).collect::<Vec<_>>())
                })
                .unwrap_or_default();
            let (priority, reason, score) = if job.status != JobStatus::Completed {
                (2, "Run did not finish", 0.)
            } else if job.found.partial {
                (1, "Acquisition stopped early", missing.unwrap_or(0.))
            } else if let Some(fraction) = missing {
                (
                    1,
                    "Fewer views and less rotation than nearby scans",
                    fraction,
                )
            } else if columns.len() >= 2 && deviation > (3. * spread).max(1.) {
                (0, "Centre differs from nearby scans", deviation)
            } else {
                continue;
            };
            concerns.push(Concern {
                index,
                reason,
                target,
                score,
                priority,
            });
        }
        concerns.sort_by(|a, b| {
            b.priority
                .cmp(&a.priority)
                .then_with(|| b.score.total_cmp(&a.score))
        });
        concerns
    }
}

// A shorter scan must fall below the full range of its neighbours in both measures.
// Allow a one-view difference between inclusive and exclusive angular endpoints.
fn missing_fraction(scan: &Measurements, neighbours: &[&Measurements]) -> Option<f64> {
    let comparisons: Vec<_> = neighbours
        .iter()
        .filter_map(|m| Some((m.views?, m.coverage?)))
        .collect();
    if comparisons.len() < 2 {
        return None;
    }
    let min_views = comparisons.iter().map(|(v, _)| *v).min()?;
    let min_arc = comparisons.iter().map(|(_, c)| *c).min_by(f64::total_cmp)?;
    let views = scan.views?;
    let arc = scan.coverage?;
    (views.saturating_add(1) < min_views && min_arc - arc > min_arc / min_views as f64)
        .then(|| 1. - arc / min_arc)
}

pub struct Concern {
    pub index: usize,
    pub reason: &'static str,
    pub target: Option<f64>,
    priority: u8,
    score: f64,
}

pub fn median(values: &mut [f64]) -> Option<f64> {
    values.sort_by(f64::total_cmp);
    let last = values.len().checked_sub(1)?;
    Some((values[last / 2] + values[values.len() / 2]) / 2.)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn centre_uses_the_detector_pitch_and_reports_short_acquisitions() {
        let mut found = Measurements::default();
        found.observe(&json!({"value":{"type":"frames","counts":{"shape":[160,10,100],"axes":[{"coordinates":{"spacing":0.5}}]}},"info":{"summary":{"geometry":{"center_uv":[0.,3.]}}}}));
        // Opening the scan finds no centre: its middle is only where it starts.
        assert_eq!(found.column, None);
        found.observe(&json!({"value":{"type":"alignment"},"info":{"summary":{"geometry":{"center_uv":[2.,3.],"angle_range_degree":[1.,160.],"views":160,"frame_records":{}}}}}));
        assert_eq!(found.column, Some(45.5));
        assert_eq!(found.detector.unwrap().centre_at(45.5), [2., 3.]);
        assert_eq!(found.coverage, Some(159.));
        assert!(found.partial);
    }
    #[test]
    fn review_ignores_accepted_runs_and_ranks_the_largest_disagreement_first() {
        let mut series = Series::new("/data".into(), None);
        let jobs: Vec<_> = [10., 10., 15., 10., 10., 6., 10., 10.]
            .into_iter()
            .enumerate()
            .map(|(i, column)| {
                series.members.push(Member {
                    scan: i.to_string(),
                    ..Default::default()
                });
                let mut job = Job::new(RUN, Value::Null, vec![]);
                job.status = JobStatus::Completed;
                job.found.column = Some(column);
                job
            })
            .collect();
        let runs: Vec<_> = jobs.iter().map(Some).collect();
        assert_eq!(
            series
                .review(&runs)
                .iter()
                .map(|c| c.index)
                .collect::<Vec<_>>(),
            [2, 5]
        );
        series.members[2].accepted = Some(jobs[2].id.clone());
        assert_eq!(series.review(&runs)[0].index, 5);
    }
}
