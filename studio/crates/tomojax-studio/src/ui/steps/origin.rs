//! A volume's recipe comes from the submitted job, so later scan edits cannot change it.
use super::*;

pub fn variant_banner(state: &AppState) -> Option<El> {
    let result = state.recipe_scan()?.variant_of.as_deref()?;
    let name = state
        .project
        .as_ref()?
        .document
        .asset(result)
        .map_or("the original volume", |volume| volume.name.as_str());
    Some(
        row()
            .key("variant-banner")
            .role("status")
            .w_full()
            .px(10.)
            .py(7.)
            .gap(8.)
            .items_center()
            .radius(6.)
            .fill(sage())
            .child(icon(Icon::Recipe, 14., forest()))
            .child(
                label(
                    format!("Editing a new variant. Running saves a new volume and keeps {name}."),
                    12.,
                    ink(),
                )
                .grow(1.)
                .min_w(0.)
                .wrap(),
            ),
    )
}

pub fn result_strip(state: &AppState) -> Option<El> {
    let doc = &state.project.as_ref()?.document;
    let volume = doc.asset(state.model.active_asset.as_deref()?)?;
    let (job, input) = doc.recipe_run(&volume.id)?;
    let source_available = doc.asset(&input.asset).is_some();
    let strip = cards(|step| {
        let settings = job.ran_step(step).unwrap_or(&Value::Null);
        let words = match step {
            // A raw stack's views leave out the flats and darks its image key marks.
            Step::Load => doc
                .asset(&input.asset)
                .and_then(|scan| scan.inspection.pointer("/flats_darks/sample_count"))
                .and_then(Value::as_u64)
                .map(|views| views as usize)
                .or_else(|| {
                    input
                        .arrays
                        .get("projections")
                        .or_else(|| input.arrays.get("counts"))
                        .and_then(|a| a.shape.first().copied())
                })
                .map_or_else(
                    || "Scan opened".into(),
                    |views| format!("{views} views read"),
                ),
            Step::Correct => correction_words(&input.kind, settings),
            Step::Align => fit_words(&settings["fit"]),
            Step::Reconstruct => crate::operations::method_name(
                volume
                    .method
                    .as_deref()
                    .or_else(|| settings["method"].as_str())
                    .unwrap_or("auto"),
            ),
            Step::Export => "Volume saved".into(),
        };
        step_card(
            step,
            false,
            StepState::Done,
            words,
            source_available.then_some(UiAction::EditResultStep(step)),
        )
    });
    let mut caption = format!("Made from {}", input.name);
    let mut spans = vec![rune::Span::new("Made from ".len(), caption.len()).mono()];
    if let Some(recipe) = &job.recipe_name {
        caption.push_str(" with recipe ");
        let start = caption.len();
        caption.push_str(recipe);
        spans.push(rune::Span::new(start, caption.len()).bold());
    }
    if let Ok(ms) = i64::try_from(job.finished.unwrap_or(volume.created))
        && let Ok(ts) = jiff::Timestamp::from_millisecond(ms)
    {
        caption.push_str(" on ");
        let start = caption.len();
        caption.push_str(&ts.strftime("%-d %b %Y at %H:%M UTC").to_string());
        spans.push(rune::Span::new(start, caption.len()).mono());
    }
    let hint = if source_available {
        "Choose a step to edit a new variant."
    } else {
        "The source scan has been removed."
    };
    caption.push_str(". ");
    caption.push_str(hint);
    Some(
        col()
            .key("result-recipe")
            .gap(6.)
            .w_full()
            .child(strip)
            .child(
                row()
                    .items_center()
                    .gap(7.)
                    .child(icon(Icon::Recipe, 14., muted()))
                    .child(
                        rune::rich(caption, spans)
                            .key("made-from")
                            .font(type_style(11.5, 400.))
                            .color(muted())
                            .wrap()
                            .grow(1.)
                            .min_w(0.),
                    ),
            ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::{Asset, CapturedInput, Job};
    use crate::ui::tests::{click, find, runtime, viewing_state};
    use serde_json::json;

    #[test]
    fn clicking_a_volume_step_opens_a_separate_variant_with_the_submitted_fit() {
        let (dir, mut state) = viewing_state();
        state.set_workspace(Workspace::Explore);
        state.model.backend.ready = true;
        std::fs::write(dir.path().join("scan.nxs"), []).unwrap();
        let result = state.model.active_asset.clone().unwrap();
        let scan = Asset::input(dir.path().join("scan.nxs"), false);
        let input = CapturedInput::from_asset(&scan, dir.path());
        let mut job = Job::new(
            RUN,
            json!({"steps":[{"operation":"align","parameters":{"fit":"translations"}}]}),
            vec![input],
        );
        job.result = Some(result.clone());
        job.recipe_name = Some("Drift".into());
        let doc = &mut state.project.as_mut().unwrap().document;
        doc.assets.push(scan.clone());
        doc.jobs.push(job);
        let mut rt = runtime(state, (1440., 1000.));
        assert!(
            find(&rt, "made-from")
                .text
                .unwrap()
                .starts_with("Made from scan with recipe Drift on ")
        );
        click(&mut rt, "step-align");
        let variant = rt.state.recipe_scan().unwrap();
        assert_eq!(variant.variant_of.as_ref(), Some(&result));
        assert_eq!(variant.parent.as_ref(), Some(&scan.id));
        assert_eq!(rt.state.align_fit(), ["translations"]);
        assert_eq!(rt.state.current_step(), Some(Step::Align));
        assert_eq!(rt.state.model.selected_assets.len(), 1);
        assert_eq!(
            find(&rt, "run-recipe").label.as_deref(),
            Some("Run as a new variant")
        );
        let variant_id = rt.state.recipe_scan().unwrap().id.clone();
        click(&mut rt, "align-preset-centre-only");
        // The inspector slides in when the volume opens as a variant.
        rt.frame(0.5);
        click(&mut rt, "run-recipe");
        let doc = &rt.state.project.as_ref().unwrap().document;
        let new_job = doc.jobs.last().unwrap();
        assert_eq!(new_job.inputs[0].asset, variant_id);
        assert_eq!(new_job.ran_step(Step::Align).unwrap()["fit"], "center");
        assert_eq!(
            doc.recipe_run(&result)
                .unwrap()
                .0
                .ran_step(Step::Align)
                .unwrap()["fit"],
            "translations"
        );
        assert!(doc.asset(&result).is_some());
    }
}
