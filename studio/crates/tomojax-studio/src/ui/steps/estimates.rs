use super::*;
use crate::project::{Asset, JobStatus};
use studio_core::resources::Resources;

pub(super) fn size(state: &AppState, steps: &[(Step, Value)]) -> String {
    let dimensions = state.planned_run_grid().or_else(|| {
        let (_, params) = steps.iter().find(|(s, _)| *s == Step::Reconstruct)?;
        let grid = &params["grid"];
        Some([
            grid["nx"].as_u64()?,
            grid["ny"].as_u64()?,
            grid["nz"].as_u64()?,
        ])
    });
    dimensions
        .and_then(|dims| dims.into_iter().try_fold(4u64, u64::checked_mul))
        .map_or_else(
            || "No reconstruction grid yet".into(),
            |bytes| format!("{} of volume data", crate::ui::files::file_size(bytes)),
        )
}

pub(super) fn takes(
    state: &AppState,
    scan: &Asset,
    steps: &[(Step, Value)],
    resources: &Result<Option<Resources>, String>,
) -> String {
    let params = studio_core::recipe::run_parameters(steps);
    let opened = crate::app::recipe::effective_open(scan);
    let duration = state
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
                || job.script.as_ref()?.resources != *resources.as_ref().ok()?
            {
                return None;
            }
            job.finished?.checked_sub(job.started?).filter(|ms| *ms > 0)
        });
    duration.map_or_else(
        || "No timing from a matching run yet".into(),
        |ms| {
            format!(
                "About {} (last matching run)",
                crate::ui::format::time_left(ms as f64 / 1000.)
            )
        },
    )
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
            "168 bytes of volume data"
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
            "About 2 min (last matching run)"
        );
        assert_eq!(
            takes(&state, &scan, &[], &Ok(None)),
            "No timing from a matching run yet"
        );
    }
}
