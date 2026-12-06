//! A result's own page: what it is, what made it (read from the result's record, so it stays
//! right after the recipe changes or goes), and what to do next: run the whole scan the same
//! way, take its settings as the scan's recipe, or delete it with its file.
use super::*;
use studio_core::recipe::Recipe;
use studio_core::recipe::run::{Extent, Run, Where};

impl AppState {
    /// The active item when it is a result a run made, with the record of what made it.
    pub(crate) fn shown_result(&self) -> Option<&Asset> {
        let id = self.model.active_asset.as_ref()?;
        let asset = self.project.as_ref()?.document.asset(id)?;
        asset.made.as_ref().map(|_| asset)
    }

    /// The scan a result was made from.
    pub(crate) fn result_scan(&self, result: &Asset) -> Option<&Asset> {
        self.project
            .as_ref()?
            .document
            .asset(result.parent.as_deref()?)
    }

    /// The recipe that made `result`, named as the result reads under its scan.
    fn made_recipe(&self, result: &Asset) -> Result<Recipe, String> {
        let record = result
            .made
            .as_ref()
            .ok_or("This result has no record of what made it")?;
        let scan = self
            .result_scan(result)
            .ok_or("The scan this result was made from is no longer in the project")?;
        Ok(record.recipe(&compare::short_name(&result.name, &scan.name)))
    }

    /// A run of the whole scan with exactly the settings that made `id`, in the queue.
    pub(crate) fn whole_like(&self, id: &str) -> Result<Run, String> {
        let result = self.asset(id)?;
        let scan = result.parent.clone().ok_or("This result has no scan")?;
        Ok(Run::new(
            &self.made_recipe(result)?,
            vec![scan],
            Extent::Whole,
            None,
            Where::Queue,
        ))
    }

    /// What the whole scan like `id` takes: about how long, from an earlier run that made
    /// the same result, and about how many bytes it writes.
    pub(crate) fn whole_like_cost(&self, id: &str) -> (Option<u64>, Option<scans::Writes>) {
        let Ok(run) = self.whole_like(id) else {
            return (None, None);
        };
        let Some(scan) = self
            .project
            .as_ref()
            .and_then(|p| p.document.asset(&run.scans[0]))
        else {
            return (None, None);
        };
        let Ok(expansion) = self.expansion(&run, scan, "estimate") else {
            return (None, None);
        };
        let writes: scans::Writes = expansion
            .results
            .iter()
            .filter_map(|r| scans::result_bytes(scan, r, self.known_centre(scan)))
            .sum();
        let keys: std::collections::BTreeSet<&str> =
            expansion.results.iter().map(|r| r.key.as_str()).collect();
        let took = self.project.as_ref().and_then(|p| {
            p.document
                .jobs
                .iter()
                .rev()
                .filter(|j| j.status == project::JobStatus::Completed)
                .filter(|j| j.planned.iter().any(|r| keys.contains(r.key.as_str())))
                .find_map(|j| j.finished?.checked_sub(j.started?))
        });
        (took, Some(writes).filter(|w| w.bytes > 0))
    }

    /// Queue the whole scan like `id`; when that result exists already, show it.
    pub(crate) fn run_whole_like(&mut self, id: &str) -> Result<(), String> {
        let (run, jobs) = self.run_jobs(self.whole_like(id)?)?;
        if jobs.is_empty() {
            let made = self.whole_like(id).ok().and_then(|run| {
                let scan = self.project.as_ref()?.document.asset(&run.scans[0])?;
                let key = self.expansion(&run, scan, "find").ok()?.results.pop()?.key;
                self.result_by_key(&key).map(|a| a.id.clone())
            });
            match made {
                Some(made) => {
                    self.model.status = "The whole scan is made like this already.".into();
                    self.show_result(made);
                }
                None => self.model.status = "The whole scan like this is being made.".into(),
            }
            return Ok(());
        }
        let queued = self.submit_run(run, jobs)?;
        self.model.status = "Making the whole scan like this.".into();
        self.ui.activity.follow(queued);
        self.refresh_model();
        Ok(())
    }

    /// Make the settings that made `id` the recipe its scan runs: a recipe already in the
    /// project with the same steps, or a new one.
    pub(crate) fn adopt_settings(&mut self, id: &str) -> Result<(), String> {
        let result = self.asset(id)?;
        let recipe = self.made_recipe(result)?;
        let scan = result.parent.clone().ok_or("This result has no scan")?;
        let project = self.project.as_mut().ok_or("Open a project")?;
        let same = |r: &Recipe| {
            r.steps.len() == recipe.steps.len()
                && r.steps.iter().zip(&recipe.steps).all(|(a, b)| {
                    a.on && a.operation == b.operation
                        && a.ways.iter().filter(|w| w.on).count() == 1
                        && a.ways.iter().find(|w| w.on).map(|w| &w.doing) == Some(&b.ways[0].doing)
                })
        };
        let (recipe_id, name) = match project.document.recipes.iter().find(|r| same(r)) {
            Some(r) => (r.id.clone(), r.name.clone()),
            None => {
                let ids = (recipe.id.clone(), recipe.name.clone());
                project.document.recipes.push(recipe);
                ids
            }
        };
        let scan = project
            .document
            .asset_mut(&scan)
            .ok_or("The scan this result was made from is no longer in the project")?;
        scan.recipe = Some(recipe_id);
        self.model.status = format!("{} now runs the recipe {name}.", scan.name);
        self.mark_dirty();
        Ok(())
    }

    /// Delete a result and its file. At a remote computer the file goes through its
    /// TomoJAX, which deletes only inside the project's results folder.
    pub(crate) fn delete_result(&mut self, id: &str) -> Result<(), String> {
        let project = self.project.as_ref().ok_or("Open a project")?;
        let asset = project
            .document
            .asset(id)
            .ok_or("That result is no longer in the project")?;
        if !asset.is_result() {
            return Err("Only results are deleted; remove a scan from the project instead".into());
        }
        if project
            .document
            .jobs
            .iter()
            .any(|job| job.status.active() && job.inputs.iter().any(|input| input.asset == id))
        {
            return Err("A queued or running run uses this result. Cancel that run first.".into());
        }
        let path = project.resolve(&asset.path);
        self.ui.confirm_remove = None;
        if self.remote_project().is_some() {
            let files = self
                .engine
                .owner()
                .and_then(|owner| owner.engine().map(Engine::files))
                .ok_or("Connect to the computer that holds this result to delete it")?;
            let command = json!({
                "type": "project_results", "action": "delete",
                "path": path, "project": project.document.id,
            });
            let id = id.to_owned();
            self.spawn_local(None, move |_| {
                LocalEvent::Deleted(id, files.request(command).map(|_| ()))
            });
            return Ok(());
        }
        let file = path.lexical();
        if !file.starts_with(project.data_root()) {
            return Err(format!(
                "{} is not in this project's folder, so Studio leaves it where it is. Remove the result from the project instead.",
                file.display()
            ));
        }
        match std::fs::remove_file(file) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("Could not delete {}: {e}", file.display())),
        }
        self.deleted(id.to_owned(), Ok(()));
        Ok(())
    }

    /// The file is gone: the result leaves the project.
    pub(super) fn deleted(&mut self, id: String, result: Result<(), String>) {
        if let Err(error) = result {
            self.model.error = Some(format!("The result was not deleted: {error}"));
            return;
        }
        let name = self
            .project
            .as_ref()
            .and_then(|p| p.document.asset(&id))
            .map(|a| a.name.clone())
            .unwrap_or_default();
        let mut tx = rune::Tx::default();
        self.dispatch(UiAction::RemoveAsset(id), &mut tx);
        self.model.status = format!("Deleted {name}.");
    }

    fn asset(&self, id: &str) -> Result<&Asset, String> {
        self.project
            .as_ref()
            .and_then(|p| p.document.asset(id))
            .ok_or_else(|| "That result is no longer in the project".to_owned())
    }

    /// Show a result on its page.
    pub(crate) fn show_result(&mut self, id: String) {
        self.model.selected_assets = [id.clone()].into();
        self.activate(id);
        self.set_workspace(Workspace::Explore);
    }
}

/// About how many bytes a result takes as 32-bit values.
pub(crate) fn result_size(asset: &Asset) -> Option<u64> {
    asset
        .volume()
        .or(asset.projections())
        .map(|v| 4 * v.shape.iter().product::<usize>() as u64)
}
