//! Overview matches each result to its column by what made it, not by its name.
use super::model::Workspace;
use super::tests::{click, last_job, runtime, scans_state};
use crate::app::overview::Cell;
use studio_core::recipe::{Doing, Way};

#[test]
fn a_trial_keeps_its_column_after_a_second_way_renames_it() {
    let (_dir, state) = scans_state();
    let mut rt = runtime(state, (1540., 980.));
    click(&mut rt, "run-start");
    assert_eq!(rt.state.model.error, None);
    let job = last_job(&rt);
    let planned = job.planned.last().unwrap().clone();
    assert!(
        !planned.extent.is_whole(),
        "the Scans page starts with a trial"
    );
    rt.update(|s, _| {
        let doc = &mut s.project.as_mut().unwrap().document;
        let scan = doc.assets[0].clone();
        let mut made = scan.clone();
        made.id = "made-1".into();
        // Named when every step had one way: after the recipe.
        made.name.clone_from(&planned.name);
        made.parent = Some(scan.id.clone());
        made.made = Some(job.record(&planned));
        doc.assets.push(made);
        // A second way on the last step names the columns by their ways.
        let recipe = scan
            .recipe
            .clone()
            .unwrap_or_else(|| doc.recipes[0].id.clone());
        let recipe = doc.recipes.iter_mut().find(|r| r.id == recipe).unwrap();
        let step = recipe.steps.last_mut().unwrap();
        step.ways.push(Way::new(
            "Second way",
            Doing::Settings(serde_json::json!({"method": "fbp"})),
        ));
    });
    let state = &rt.state;
    let scan = state.project.as_ref().unwrap().document.assets[0].clone();
    let columns = state.overview_columns(std::slice::from_ref(&scan.id));
    assert!(columns.len() >= 2, "{columns:?}");
    assert!(!columns.contains(&planned.name), "{columns:?}");
    let keys = state.overview_keys(&scan);
    let cells: Vec<Cell> = columns
        .iter()
        .map(|c| state.overview_cell(&scan, c, &keys))
        .collect();
    let trial = Cell::Part(format!("{} only", planned.extent.words(false)));
    assert_eq!(
        cells.iter().filter(|c| **c == trial).count(),
        1,
        "{cells:?}"
    );
    assert!(
        cells.iter().all(|c| *c == trial || *c == Cell::NotMade),
        "{cells:?}"
    );
    rt.update(|s, _| s.ui.workspace = Workspace::Overview);
    rt.frame(1. / 60.);
    let tree = rt.accessibility_json().to_string();
    assert!(tree.contains(&format!("Second way of {}: not made", scan.name)));
}
