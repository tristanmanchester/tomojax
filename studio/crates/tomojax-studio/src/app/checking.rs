//! The detector images, flagged views and held-out score for the open volume.
use super::*;
use crate::imaging::{ColorMap, DisplaySettings};
use crate::previews::PreviewKind;
use crate::volume::RenderItem;
use std::collections::BTreeSet;
use studio_core::recipe::RUN;

#[derive(Default)]
pub(crate) struct Check {
    asset: Option<String>,
    pub index: usize,
    pub flags: BTreeSet<usize>,
    shown: Option<(String, usize)>,
}

impl Check {
    pub(super) fn toggle_flag(&mut self) {
        if !self.flags.remove(&self.index) {
            self.flags.insert(self.index);
        }
    }
}

impl AppState {
    pub(crate) fn checked_product(&self) -> Option<&Product> {
        let current = self.previews.current(PreviewKind::Check)?;
        (Some(&current.input.asset) == self.model.active_asset.as_ref())
            .then_some(&current.output.value)
    }

    pub(super) fn poll_check(&mut self) -> bool {
        let asset = (self.ui.workspace == Workspace::Explore
            && self.ui.volume_mode == VolumeMode::Check
            && self.active_volume().is_some())
        .then(|| self.model.active_asset.clone())
        .flatten();
        if asset != self.check.asset {
            self.previews.clear(PreviewKind::Check);
            self.previews.clear(PreviewKind::Score);
            self.previews.clear(PreviewKind::Omitted);
            self.check = Check {
                asset: asset.clone(),
                ..Default::default()
            };
            for slot in 50..53 {
                self.imaging.clear(slot);
            }
        }
        let Some(id) = asset else { return false };
        if self.previews.status(PreviewKind::Check).phase == crate::previews::PreviewPhase::Idle
            && let Err(error) = self.request_volume_check(&id)
        {
            self.model.error = Some(error);
        }
        let Some(current) = self.previews.current(PreviewKind::Check) else {
            return false;
        };
        let key = (current.request.clone(), self.check.index);
        if self.check.shown.as_ref() == Some(&key) {
            return false;
        }
        let Product::VolumeCheck {
            measured,
            predicted,
            difference,
            ..
        } = &current.output.value
        else {
            return false;
        };
        let planes = [measured.clone(), predicted.clone(), difference.clone()];
        for (slot, plane) in (50..53).zip(planes) {
            if let Err(error) = self.view_plane(slot, plane, 0, self.check.index, 512) {
                self.model.error = Some(error);
            }
        }
        self.check.shown = Some(key);
        true
    }

    fn request_volume_check(&mut self, id: &str) -> Result<(), String> {
        let project = self.project.as_ref().ok_or("Open a project first.")?;
        let input = project.capture(id)?;
        let mut options = json!({});
        let parent = project
            .document
            .asset(id)
            .and_then(|asset| asset.parent.as_deref())
            .and_then(|parent| project.capture(parent).ok());
        let scan = match self.volume_recipe() {
            Ok((scan, steps)) => {
                for step in steps {
                    match step["operation"].as_str() {
                        Some("correct") => {
                            options["correct"] = step["parameters"].clone();
                            options["correct"]["type"] = json!("correct");
                        }
                        Some("select") => options["kept"] = step["parameters"]["views"].clone(),
                        _ => {}
                    }
                }
                Some(scan)
            }
            Err(_) => parent,
        };
        if let Some(scan) = scan {
            let mut open = scan.open_parameters;
            open["type"] = json!("open");
            open["path"] = json!(scan.path);
            open["kind"] = json!(scan.kind);
            options["acquisition"] = open;
        }
        self.previews.request(PreviewKind::Check, input, options)?;
        Ok(())
    }

    pub(crate) fn check_reach(&self) -> Option<f32> {
        let data = self
            .imaging
            .plane(52)
            .filter(|p| p.index == self.check.index)?;
        Some(
            data.statistics
                .min
                .abs()
                .max(data.statistics.max.abs())
                .max(f32::EPSILON),
        )
    }

    pub(super) fn check_render_items(&self) -> Vec<RenderItem> {
        let window = self.imaging.plane(50).map(|p| p.statistics.window);
        (50..53)
            .filter_map(|mark| {
                let data = self.imaging.plane(mark)?.clone();
                if data.index != self.check.index {
                    return None;
                }
                let window = if mark == 52 {
                    self.check_reach().map(|r| [-r, r])
                } else {
                    window
                };
                Some(RenderItem::Plane {
                    mark,
                    data,
                    display: DisplaySettings {
                        window,
                        colormap: if mark == 52 {
                            ColorMap::Residual
                        } else {
                            ColorMap::Gray
                        },
                        ..Default::default()
                    },
                })
            })
            .collect()
    }

    fn volume_job(&self) -> Option<&project::Job> {
        let id = self.model.active_asset.as_ref()?;
        self.project
            .as_ref()?
            .document
            .jobs
            .iter()
            .find(|j| j.result.as_ref() == Some(id))
    }

    fn volume_recipe(&self) -> Result<(project::CapturedInput, Vec<Value>), String> {
        let job = self
            .volume_job()
            .ok_or("This project has no recorded recipe for this volume.")?;
        let input = job
            .inputs
            .first()
            .ok_or("This run has no recorded scan.")?
            .clone();
        let steps = match job.operation.as_str() {
            RUN => job.parameters["steps"]
                .as_array()
                .cloned()
                .ok_or("This recipe has no steps.")?,
            "reconstruct" => vec![json!({"operation":"reconstruct","parameters": job.parameters})],
            _ => return Err("This volume has no recorded reconstruction settings.".into()),
        };
        Ok((input, steps))
    }

    pub(super) fn check_variant(&mut self) -> Result<(), String> {
        let (input, mut steps) = self.volume_recipe()?;
        let Some(Product::VolumeCheck { rms, .. }) = self.checked_product() else {
            return Err("Wait for the projection check.".into());
        };
        exclude_flagged(&mut steps, rms.len(), &self.check.flags)?;
        let mut job = project::Job::new(RUN, json!({"steps":steps}), vec![input]);
        job.name = format!(
            "Reconstruct without {} flagged {}",
            self.check.flags.len(),
            if self.check.flags.len() == 1 {
                "view"
            } else {
                "views"
            }
        );
        let ids = self.capture_jobs(vec![job])?;
        self.ui.activity.follow(ids);
        self.model.status = "Queued the variant without the flagged views.".into();
        Ok(())
    }

    pub(crate) fn has_volume_recipe(&self) -> bool {
        self.volume_job()
            .is_some_and(|j| matches!(j.operation.as_str(), RUN | "reconstruct"))
    }

    pub(crate) fn volume_has_omissions(&self) -> bool {
        self.volume_job()
            .and_then(|j| j.parameters["steps"].as_array())
            .is_some_and(|steps| steps.iter().any(|s| s["operation"] == "select"))
    }

    pub(super) fn score_volume(&mut self) -> Result<(), String> {
        let (input, steps) = self.volume_recipe()?;
        let mut options = json!({});
        if let Some(select) = steps.iter().find(|s| s["operation"] == "select") {
            let id = self.model.active_asset.as_ref().ok_or("Choose a volume.")?;
            let volume = self
                .project
                .as_ref()
                .ok_or("Open a project.")?
                .capture(id)?;
            options["volume"] = json!({"type":"path","path":volume.path});
            options["kept"] = select["parameters"]["views"].clone();
            for step in steps {
                match step["operation"].as_str() {
                    Some("correct") => options["correct"] = step["parameters"].clone(),
                    Some("align") => {
                        let mut alignment = step["parameters"].clone();
                        if let Some(m) = alignment.as_object_mut() {
                            m.remove("checkpoint");
                        }
                        alignment["type"] = json!("align");
                        options["alignment"] = alignment;
                    }
                    _ => {}
                }
            }
            self.previews
                .request(PreviewKind::Omitted, input, options)?;
            return Ok(());
        }
        let mut candidate = Value::Null;
        for step in steps {
            let mut params = step["parameters"].clone();
            match step["operation"].as_str() {
                Some("correct") => {
                    if params["binning"].as_u64().unwrap_or(1) != 1 {
                        return Err("Held-out scoring needs the native detector grid.".into());
                    }
                    if params["flat_weights"].as_str().unwrap_or("views") != "views"
                        || params["epsilon"].as_f64().unwrap_or(1e-6) != 1e-6
                    {
                        return Err("Held-out refitting needs the default flat and dark calibration settings.".into());
                    }
                    if !params["corrections"].is_null() {
                        options["corrections"] = params["corrections"].clone();
                    }
                }
                Some(op @ ("align" | "reconstruct")) => {
                    if let Some(map) = params.as_object_mut() {
                        map.remove("checkpoint");
                    }
                    if !params.is_object() {
                        params = json!({});
                    }
                    params["type"] = json!(op);
                    if op == "align" || candidate.is_null() {
                        candidate = params;
                    } else {
                        options["reference"] = params;
                    }
                }
                _ => {
                    return Err(
                        "Held-out scoring needs an acquisition before view selection.".into(),
                    );
                }
            }
        }
        options["candidates"] = json!([candidate]);
        self.previews.request(PreviewKind::Score, input, options)?;
        Ok(())
    }
}

fn exclude_flagged(
    steps: &mut Vec<Value>,
    count: usize,
    flags: &BTreeSet<usize>,
) -> Result<(), String> {
    if flags.is_empty() || flags.len() >= count {
        return Err("Flag at least one view and keep at least one view.".into());
    }
    let index = steps
        .iter()
        .position(|s| s["operation"] != "correct")
        .unwrap_or(steps.len());
    let mut views: Vec<usize> = (0..count).collect();
    if steps.get(index).is_some_and(|s| s["operation"] == "select") {
        views = serde_json::from_value(steps.remove(index)["parameters"]["views"].clone())
            .map_err(|e| e.to_string())?;
    }
    if views.len() != count {
        return Err("The saved selection differs from this volume's views.".into());
    }
    let kept: Vec<_> = views
        .into_iter()
        .enumerate()
        .filter_map(|(i, v)| (!flags.contains(&i)).then_some(v))
        .collect();
    steps.insert(
        index,
        json!({"operation":"select","parameters":{"views":kept}}),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn check_variant_retains_original_view_indices_across_runs() {
        let mut steps = vec![
            json!({"operation":"correct"}),
            json!({"operation":"align"}),
            json!({"operation":"reconstruct"}),
        ];
        exclude_flagged(&mut steps, 5, &BTreeSet::from([1, 3])).unwrap();
        exclude_flagged(&mut steps, 3, &BTreeSet::from([1])).unwrap();
        assert_eq!(steps[1]["parameters"]["views"], json!([0, 4]));
        assert_eq!(steps[2]["operation"], "align");
    }
}
