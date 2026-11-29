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
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Member {
    pub scan: String,
    pub excluded: bool,
    /// Acceptance applies to this run only.
    pub accepted: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Measurements {
    pub column: Option<f64>,
    pub views: Option<u64>,
    pub coverage: Option<f64>,
    pub partial: bool,
}

impl Measurements {
    pub fn from_result(result: &Value) -> Option<Self> {
        if !matches!(
            result["value"]["type"].as_str(),
            Some("alignment" | "scan" | "frames" | "reconstruction")
        ) {
            return None;
        }
        let geometry = &result["info"]["summary"]["geometry"];
        let arrays = &result["info"]["arrays"];
        let detector = ["projections", "counts"]
            .iter()
            .find_map(|key| arrays.get(*key));
        let column = detector.and_then(|d| {
            let width = d["shape"].as_array()?.last()?.as_u64()?;
            let pitch = d["axes"].as_array()?.last()?["coordinates"]["spacing"]
                .as_f64()?
                .abs();
            let column = (width as f64 - 1.) / 2. + geometry["center_uv"][0].as_f64()? / pitch;
            column.is_finite().then_some(column)
        });
        let angles = &geometry["angle_range_degree"];
        Some(Self {
            column,
            views: geometry["views"].as_u64(),
            coverage: angles[0]
                .as_f64()
                .zip(angles[1].as_f64())
                .map(|(a, b)| b - a),
            partial: geometry["frame_records"].is_object(),
        })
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
            let neighbours = |i: usize| {
                (!self.members[i].excluded)
                    .then_some(runs[i]?)
                    .filter(|j| j.status == JobStatus::Completed)?
                    .found
                    .column
            };
            let mut columns: Vec<_> = (0..index)
                .rev()
                .filter_map(neighbours)
                .take(2)
                .chain((index + 1..runs.len()).filter_map(neighbours).take(2))
                .collect();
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
            let reason = if job.status != JobStatus::Completed {
                "Run did not finish"
            } else if job.found.partial {
                "Acquisition stopped early"
            } else if columns.len() >= 2 && deviation > (3. * spread).max(1.) {
                "Centre differs from nearby scans"
            } else {
                continue;
            };
            concerns.push(Concern {
                index,
                reason,
                target,
                deviation,
            });
        }
        concerns.sort_by(|a, b| b.deviation.total_cmp(&a.deviation));
        concerns
    }
}

pub struct Concern {
    pub index: usize,
    pub reason: &'static str,
    pub target: Option<f64>,
    deviation: f64,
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
        let value = json!({"value":{"type":"alignment"},"info":{"summary":{"geometry":{"center_uv":[2.,0.],"angle_range_degree":[1.,160.],"views":160,"frame_records":{}}},"arrays":{"projections":{"shape":[160,10,100],"axes":[{"coordinates":{"spacing":0.5}}]}}}});
        let found = Measurements::from_result(&value).unwrap();
        assert_eq!(found.column, Some(53.5));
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
