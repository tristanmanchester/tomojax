//! Overview's memory line and the record of a result made in another project.
use super::model::Workspace;
use super::tests::{runtime, viewing_state};
use crate::protocol::Memory;

fn outline(rt: &rune::Runtime<crate::AppState>) -> String {
    crate::agent::tree::outline(&rt.accessibility_json(), true)
}

#[test]
fn overview_says_what_the_largest_scan_needs_once_the_executor_has_planned_it() {
    let (_dir, mut state) = viewing_state();
    state.ui.workspace = Workspace::Overview;
    let mut rt = runtime(state, (1540., 980.));
    assert!(
        outline(&rt).contains("shows while a session is open"),
        "{}",
        outline(&rt)
    );

    rt.update(|s, _| {
        s.model.backend.ready = true;
        s.model.backend.capabilities = vec!["plan".into(), "fit_store".into()];
        s.overview_memory.asked = Some(7);
    });
    rt.frame(1. / 60.);
    assert!(outline(&rt).contains("Working out how much memory each scan needs"));

    rt.update(|s, _| {
        s.overview_memory_answered(
            7,
            Ok(Memory {
                host_bytes: 4_756_070_400,
                device_bytes: 2_494_464_000,
            }),
        )
    });
    rt.frame(1. / 60.);
    let tree = outline(&rt);
    assert!(
        tree.contains("The largest scan needs about 4.4 GB of memory and 2.3 GB on one GPU."),
        "{tree}"
    );
}

#[test]
fn a_result_made_in_another_project_shows_its_record_and_where_it_came_from() {
    let (_dir, mut state) = viewing_state();
    let record = serde_json::from_value(serde_json::json!({
        "run_id": "run-1",
        "steps": [{"operation": "reconstruct", "way": "Fourier", "settings": {"method": "fbp"}}],
        "extent": {"type": "whole"},
        "source": {"path": "/dls/k11/k11-52567.nxs", "name": "k11-52567", "open": {}},
        "devices": ["cuda:0"],
    }))
    .unwrap();
    let doc = &mut state.project.as_mut().unwrap().document;
    doc.assets[0].made = Some(record);
    state.ui.workspace = Workspace::Explore;
    state.ui.inspector_open = true;
    let rt = runtime(state, (1540., 980.));
    let tree = outline(&rt);
    assert!(
        tree.contains("Made from k11-52567, which is not in this project."),
        "{tree}"
    );
    assert!(tree.contains("Fourier"), "{tree}");
    // Its scan is not here, so nothing offers to run it again.
    assert!(!tree.contains("Run the whole scan like this"), "{tree}");
    assert!(!tree.contains("Use these settings as the recipe"), "{tree}");
}

#[test]
fn memory_reads_in_the_unit_a_job_asks_for() {
    assert_eq!(super::overview::gigabytes(3 << 20), "3 MB");
    assert_eq!(super::overview::gigabytes(4_756_070_400), "4.4 GB");
    assert_eq!(super::overview::gigabytes(57 << 30), "57 GB");
}
