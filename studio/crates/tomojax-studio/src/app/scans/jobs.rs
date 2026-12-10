//! Build and submit jobs from the same scan inputs used to expand a run.
use super::*;

impl AppState {
    /// One job for each of a run's scans, each making only the results not made or being
    /// made already; a scan with nothing new to make has no job.
    pub(crate) fn run_jobs(&self, run: Run) -> Result<(Run, Vec<project::Job>), String> {
        let project = self.project.as_ref().ok_or("Open a project")?;
        let scans = run
            .scans
            .iter()
            .map(|id| project.document.asset(id).ok_or("A scan is missing"))
            .collect::<Result<Vec<_>, _>>()?;
        self.run_jobs_on(run, &scans)
    }

    pub(in crate::app) fn run_jobs_on(
        &self,
        mut run: Run,
        scans: &[&Asset],
    ) -> Result<(Run, Vec<project::Job>), String> {
        let known = self.known_keys();
        let mut jobs = vec![];
        for scan in scans {
            let mut job = project::Job::new(RUN, json!({}), vec![]);
            let (expansion, input) = self.expand_scan(&run, scan, &job.id)?;
            let expansion = expansion.only(|r| !known.contains(&r.key));
            if expansion.results.is_empty() {
                continue;
            }
            job.inputs.push(input);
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
}
