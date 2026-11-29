use super::*;
use crate::recipe::{RUN, ScanRecipe, Step};

impl Job {
    /// Submit the same captured inputs and settings under a fresh job ID.
    pub fn resubmit(&self) -> Self {
        let mut job = Self::new(
            &self.operation,
            self.parameters.clone(),
            self.inputs.clone(),
        );
        job.recipe_name.clone_from(&self.recipe_name);
        job
    }

    pub fn ran_step(&self, step: Step) -> Option<&Value> {
        self.parameters["steps"]
            .as_array()?
            .iter()
            .find(|s| s["operation"] == step.operation())
            .and_then(|s| s.get("parameters"))
    }
}

impl Document {
    /// The submitted pipeline that produced this result, including its original input.
    pub fn recipe_run(&self, result: &str) -> Option<(&Job, &CapturedInput)> {
        let job = self
            .jobs
            .iter()
            .find(|j| j.operation == RUN && j.result.as_deref() == Some(result))?;
        Some((job, job.inputs.first()?))
    }

    /// Fork the run's settings into an independently editable scan entry backed by the same file.
    pub fn fork_variant(&mut self, result: &str) -> Result<String, String> {
        let (job, input) = self
            .recipe_run(result)
            .ok_or("This volume has no recorded recipe run")?;
        let mut variant = self
            .asset(&input.asset)
            .ok_or("The source scan is no longer in this project")?
            .clone();
        let parent = if variant.variant_of.is_some() {
            variant.parent.clone().unwrap_or_else(|| variant.id.clone())
        } else {
            variant.id.clone()
        };
        let mut recipe = ScanRecipe::default();
        for step in Step::ALL.into_iter().filter(|s| s.runs()) {
            // A missing alignment step explicitly means off, even when the default fits the centre.
            let values = job
                .ran_step(step)
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            recipe.set(step, values, None);
        }
        variant.kind.clone_from(&input.kind);
        variant.open_parameters = input.open_parameters.clone();
        if let Some(geometry) = variant
            .open_parameters
            .as_object_mut()
            .and_then(|v| v.remove("geometry"))
        {
            recipe.edits.insert(
                Step::Load.operation().into(),
                serde_json::json!({"geometry":geometry}),
            );
        }
        variant.recipe = recipe;
        variant.variant_of = Some(result.into());
        variant.parent = Some(parent);
        variant.provenance = None;
        variant.id = new_id("variant");
        variant.created = now_ms();
        let mut number = 1;
        loop {
            variant.name = format!("Variant {number}");
            if !self
                .assets
                .iter()
                .any(|a| a.parent == variant.parent && a.name == variant.name)
            {
                break;
            }
            number += 1;
        }
        let id = variant.id.clone();
        self.assets.push(variant);
        Ok(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn variants_keep_the_submitted_recipe_across_reopen_and_later_edits() {
        let root = tempfile::tempdir().unwrap();
        let mut doc = Document::new(root.path());
        let mut scan = Asset::input(root.path().join("scan.nxs"), false);
        let input = CapturedInput::from_asset(&scan, root.path());
        let mut job = Job::new(
            RUN,
            json!({"steps":[{"operation":"reconstruct","parameters":{"method":"cgls"}}]}),
            vec![input],
        );
        job.inputs[0].open_parameters = json!({"geometry":{"kind":"lamino","tilt":30.0}});
        job.recipe_name = Some("Foam".into());
        job.result = Some("volume".into());
        scan.recipe
            .edits
            .insert("reconstruct".into(), json!({"method":"fbp"}));
        doc.assets.push(scan.clone());
        doc.jobs.push(job);
        let first = doc.fork_variant("volume").unwrap();
        let second = doc.fork_variant("volume").unwrap();
        let doc: Document = serde_json::from_value(serde_json::to_value(doc).unwrap()).unwrap();
        let variant = doc.asset(&first).unwrap();
        assert_ne!(variant.name, doc.asset(&second).unwrap().name);
        assert_eq!(variant.variant_of.as_deref(), Some("volume"));
        assert_eq!(variant.parent.as_ref(), Some(&scan.id));
        assert_eq!(
            variant.recipe.settings(Step::Load, None)["geometry"]["tilt"],
            30.0
        );
        assert_eq!(
            variant.recipe.settings(Step::Reconstruct, None)["method"],
            "cgls"
        );
        assert_eq!(variant.recipe.settings(Step::Align, None), json!({}));
        assert_eq!(doc.asset(&scan.id).unwrap().recipe, scan.recipe);
        assert_eq!(
            doc.recipe_run("volume").unwrap().0.recipe_name.as_deref(),
            Some("Foam")
        );
    }
}
