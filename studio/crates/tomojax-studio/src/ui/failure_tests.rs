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

/// A scan shown before its file is read, and then read as recording no geometry, has none
/// chosen for it: what was shown meanwhile is not taken for the person's choice.
#[test]
fn a_geometry_shown_before_the_file_is_read_is_not_taken_for_a_choice() {
    use crate::app::scan_facts::geometry_missing;
    let (_dir, mut state) = scans_state();
    let id = state.model.active_asset.clone().unwrap();
    state
        .project
        .as_mut()
        .unwrap()
        .document
        .asset_mut(&id)
        .unwrap()
        .inspection = serde_json::Value::Null;
    let mut rt = runtime(state, (1540., 1100.));
    rt.update(|s, _| {
        s.poll();
    });
    rt.frame(1. / 60.);
    // TomoJAX's reading arrives: the file records no rotation axis.
    rt.update(|s, _| {
        s.project
            .as_mut()
            .unwrap()
            .document
            .asset_mut(&id)
            .unwrap()
            .take_inspection(serde_json::json!({"loading": {"geometry": "not_recorded"}}));
        s.poll();
    });
    rt.frame(1. / 60.);
    let scan = rt.state.page_scan().unwrap().clone();
    assert!(
        scan.load_settings()["geometry"]["kind"].is_null(),
        "{}",
        scan.load
    );
    assert!(geometry_missing(&scan).is_some());
    assert_eq!(rt.state.ui.geometry.kind, "");
}

/// Before TomoJAX has read a scan's file, nothing is known of its geometry: none is shown
/// as the file's or chosen, and a run leaves it to TomoJAX's reading of the file.
#[test]
fn a_scan_not_read_yet_shows_no_geometry_as_the_files() {
    use crate::app::scan_facts::{geometry_missing, recorded_geometry};
    let (_dir, mut state) = scans_state();
    let id = state.model.active_asset.clone().unwrap();
    let doc = &mut state.project.as_mut().unwrap().document;
    doc.asset_mut(&id).unwrap().inspection = serde_json::Value::Null;
    let mut rt = runtime(state, (1540., 1100.));
    rt.frame(1. / 60.);
    let scan = rt.state.page_scan().unwrap().clone();
    assert_eq!(recorded_geometry(&scan), None);
    assert_eq!(geometry_missing(&scan), None);
    assert_eq!(rt.state.ui.geometry.shown(None), "");
    let read = find(&rt, "load-facts").text.unwrap_or_default();
    assert!(!read.contains("From the file"), "{read}");
}
