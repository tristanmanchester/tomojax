//! A failed run says why in Studio's words when Studio's own record of it shows the cause.
use super::tests::{find, last_job, runtime, scans_state};

#[test]
fn a_run_that_failed_for_want_of_a_geometry_says_so_plainly() {
    let (_dir, mut state) = scans_state();
    let id = state.model.active_asset.clone().unwrap();
    let doc = &mut state.project.as_mut().unwrap().document;
    doc.asset_mut(&id).unwrap().inspection = serde_json::json!({
        "geometry": {"found": false, "type": null},
        "loading": {"geometry": "not_recorded"},
    });
    // Parallel is chosen, so a run can start.
    doc.asset_mut(&id).unwrap().load = serde_json::json!({"geometry": {"kind": "parallel"}});
    let mut rt = runtime(state, (1540., 1100.));
    rt.update(|s, tx| {
        s.dispatch(
            crate::ui::model::UiAction::Run(crate::app::scans::RunAction::Start),
            tx,
        );
    });
    assert_eq!(rt.state.model.error, None, "{}", rt.state.model.status);
    let job = last_job(&rt).id;
    // A run from before Studio asked: opened with no geometry, refused by TomoJAX.
    rt.update(|s, _| {
        let doc = &mut s.project.as_mut().unwrap().document;
        let failed = doc.job_mut(&job).unwrap();
        failed.status = crate::project::JobStatus::Failed;
        failed.error =
            Some("alignment requires declared acquisition geometry: pass geometry=...".into());
        if let Some(open) = failed.inputs[0].open_parameters.as_object_mut() {
            open.remove("geometry");
        }
        doc.asset_mut(&id).unwrap().load = serde_json::Value::Null;
        s.refresh_model();
    });
    rt.frame(1. / 60.);
    let note = find(&rt, "run-failed");
    let words = rt
        .elements()
        .iter()
        .filter_map(|e| e.text.clone())
        .find(|t| t.starts_with("The last run failed"))
        .unwrap_or_default();
    assert!(note.rect[2] > 0.);
    assert!(
        words.contains("no geometry was chosen for this scan"),
        "{words}"
    );
    assert!(!words.contains("geometry="), "{words}");
}
