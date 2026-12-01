//! The run summary's Size and Takes: a value worked out from what TomoJAX has checked or
//! from a finished run, or plain words saying what would make it known.
use super::*;
use crate::project::{Asset, JobStatus};
use studio_core::resources::Resources;

/// A known value, or why it is not known yet.
pub(super) type Estimate = Result<String, &'static str>;

/// The volume a run writes: its 32-bit bytes, and its grid in the order the Reconstruct
/// plan shows it (x × y × z).
pub(super) fn size(state: &AppState, steps: &[(Step, Value)]) -> Estimate {
    let dimensions = state.planned_run_grid().or_else(|| {
        let (_, params) = steps.iter().find(|(s, _)| *s == Step::Reconstruct)?;
        let grid = &params["grid"];
        Some([
            grid["nx"].as_u64()?,
            grid["ny"].as_u64()?,
            grid["nz"].as_u64()?,
        ])
    });
    let [nx, ny, nz] = dimensions.ok_or("Known once the run is planned")?;
    Ok(format!(
        "{} · {nx} × {ny} × {nz}",
        crate::ui::files::file_size(4 * nx * ny * nz)
    ))
}

/// How long the last completed run of the same recipe, input and resources took, in ms. The
/// time limit is left out of the comparison: it decides when Slurm stops a run, not how fast
/// the run goes, and changing it is exactly when this estimate is needed.
pub(super) fn last_run_ms(
    state: &AppState,
    scan: &Asset,
    steps: &[(Step, Value)],
    resources: &Result<Option<Resources>, String>,
) -> Option<u64> {
    let params = studio_core::recipe::run_parameters(steps);
    let opened = crate::app::recipe::effective_open(scan);
    state
        .project
        .iter()
        .flat_map(|p| p.document.jobs.iter().rev())
        .find_map(|job| {
            let input = job.inputs.first()?;
            if job.status != JobStatus::Completed
                || job.operation != RUN
                || job.parameters != params
                || input.asset != scan.id
                || input.open_parameters != opened
                || pace(&job.script.as_ref()?.resources) != pace(resources.as_ref().ok()?)
            {
                return None;
            }
            job.finished?.checked_sub(job.started?).filter(|ms| *ms > 0)
        })
}

/// The resources that decide how fast a run goes: all but its time limit.
fn pace(resources: &Option<Resources>) -> Option<Resources> {
    resources.clone().map(|resources| Resources {
        time_minutes: None,
        ..resources
    })
}

pub(super) fn takes(
    state: &AppState,
    scan: &Asset,
    steps: &[(Step, Value)],
    resources: &Result<Option<Resources>, String>,
) -> Estimate {
    last_run_ms(state, scan, steps, resources)
        .map(|ms| {
            format!(
                "About {}, as last time",
                crate::ui::format::time_left(ms as f64 / 1000.)
            )
        })
        .ok_or("Known after a run like this")
}

/// The Run panel's warning row when a run like this outlasted the time limit asked for now.
pub(super) fn time_limit_warning(
    state: &AppState,
    scan: &Asset,
    steps: &[(Step, Value)],
    resources: &Result<Option<Resources>, String>,
) -> Option<El> {
    let limit = over_time_limit(
        last_run_ms(state, scan, steps, resources),
        resources.as_ref().ok().and_then(Option::as_ref),
    )?;
    Some(
        row()
            .key("run-over-time-limit")
            .role("alert")
            .gap(7.)
            .pt(4.)
            .items_start()
            .child(icon(Icon::Alert, 14., warning()).mt(1.))
            .child(label(limit, 11.5, warning()).wrap().grow(1.).min_w(0.)),
    )
}

/// A warning when the last run like this took longer than the time limit asked for now.
fn over_time_limit(last_run_ms: Option<u64>, resources: Option<&Resources>) -> Option<String> {
    let limit = f64::from(resources?.time_minutes?) * 60.;
    let took = last_run_ms? as f64 / 1000.;
    let time = crate::ui::format::time_left;
    (took > limit).then(|| {
        format!(
            "The last run like this took about {}, longer than the {} time limit. Slurm would stop this run before it finishes; raise the time limit under Change.",
            time(took),
            time(limit)
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn run_estimates_use_the_output_grid_and_the_last_matching_recipe() {
        let (_dir, mut state) = crate::ui::tests::viewing_state();
        let grid = json!({"grid":{"nx":2,"ny":3,"nz":7}});
        assert_eq!(
            size(&state, &[(Step::Reconstruct, grid)]),
            Ok("168 bytes · 2 × 3 × 7".into())
        );
        let project = state.project.as_mut().unwrap();
        let scan = project.document.assets[0].clone();
        let steps = studio_core::recipe::steps_to_run(&scan.kind, |_| json!({}));
        let mut job = crate::project::Job::new(
            RUN,
            studio_core::recipe::run_parameters(&steps),
            vec![project.capture(&scan.id).unwrap()],
        );
        job.script =
            Some(crate::project::script::Script::build(&job, false, String::new(), None).unwrap());
        job.inputs[0].open_parameters = crate::app::recipe::effective_open(&scan);
        job.status = JobStatus::Completed;
        job.started = Some(10000);
        job.finished = Some(130000);
        project.document.jobs.push(job);
        assert_eq!(
            takes(&state, &scan, &steps, &Ok(None)),
            Ok("About 2 min, as last time".into())
        );
        assert_eq!(
            takes(&state, &scan, &[], &Ok(None)),
            Err("Known after a run like this")
        );
    }

    #[test]
    fn shortening_only_the_time_limit_keeps_the_estimate_and_warns() {
        let (_dir, mut state) = crate::ui::tests::viewing_state();
        let project = state.project.as_mut().unwrap();
        let scan = project.document.assets[0].clone();
        let steps = studio_core::recipe::steps_to_run(&scan.kind, |_| json!({}));
        let asked = |minutes| Resources {
            gpus: Some(1),
            cores: Some(8),
            time_minutes: Some(minutes),
            ..Default::default()
        };
        let mut job = crate::project::Job::new(
            RUN,
            studio_core::recipe::run_parameters(&steps),
            vec![project.capture(&scan.id).unwrap()],
        );
        let mut script = crate::project::script::Script::build(&job, false, String::new(), None);
        script.as_mut().unwrap().resources = Some(asked(60));
        job.script = Some(script.unwrap());
        job.inputs[0].open_parameters = crate::app::recipe::effective_open(&scan);
        job.status = JobStatus::Completed;
        job.started = Some(0);
        job.finished = Some(3 * 60 * 1000);
        project.document.jobs.push(job);
        let one_minute = Ok(Some(asked(1)));
        assert_eq!(
            takes(&state, &scan, &steps, &one_minute),
            Ok("About 3 min, as last time".into())
        );
        assert!(time_limit_warning(&state, &scan, &steps, &one_minute).is_some());
        // Another size of request is another kind of run.
        let other = Ok(Some(Resources {
            cores: Some(16),
            ..asked(1)
        }));
        assert!(takes(&state, &scan, &steps, &other).is_err());
    }

    #[test]
    fn a_run_longer_than_its_time_limit_is_flagged_before_it_starts() {
        let hour = Resources {
            time_minutes: Some(60),
            ..Default::default()
        };
        let warning = over_time_limit(Some(20 * 3600 * 1000), Some(&hour)).unwrap();
        assert!(
            warning.contains("about 20 h, longer than the 1.0 h time limit"),
            "{warning}"
        );
        assert_eq!(over_time_limit(Some(59 * 60 * 1000), Some(&hour)), None);
        assert_eq!(over_time_limit(None, Some(&hour)), None);
        assert_eq!(
            over_time_limit(Some(20 * 3600 * 1000), Some(&Resources::default())),
            None
        );
    }
}
