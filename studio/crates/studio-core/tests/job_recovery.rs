//! Exercise receipt replay against the project writer and the on-disk manifest.
use proptest::prelude::*;
use serde_json::json;
use std::path::Path;
use studio_core::project::{Asset, Job, JobStatus, Project, receipt::Reading, script::Script};

fn submit(p: &mut Project, op: &str, params: serde_json::Value, inputs: &[String]) -> String {
    let inputs = inputs.iter().map(|i| p.capture(i).unwrap()).collect();
    let mut job = Job::new(op, params, inputs);
    let intent = job.inputs.first().map(|i| {
        let a = p.document.asset_mut(&i.asset).unwrap();
        a.intent += 1;
        a.intent
    });
    let mut script = Script::build(&job, String::new()).unwrap();
    script.intent = intent;
    job.script = Some(script);
    let id = job.id.clone();
    p.document.jobs.push(job);
    id
}
fn row(p: &Project, id: &str, output: serde_json::Value) -> Reading {
    let mut receipt = output;
    receipt["manifest"] = json!({"operation":"open","parameters":{},"inputs":[]});
    serde_json::from_value(json!({"directory":p.job_directory(id),"launcher":"process","state":"completed","detail":"","cancel_requested":false,"receipt":receipt,"offset":87})).unwrap()
}
fn product(p: &Project, id: &str) -> Reading {
    row(
        p,
        id,
        json!({"type":"dataset","product":"simulation","path":p.job_directory(id).join("result/result.nxs"),"arrays":{}}),
    )
}

#[test]
fn kill_before_and_after_the_capture_and_adoption_saves() {
    const FLAG: &str = "TOMOJAX_JOB_SAVE_BOUNDARY";
    if let Ok(boundary) = std::env::var(FLAG) {
        let path = std::env::var_os("TOMOJAX_JOB_TEST_PROJECT").unwrap();
        let mut p = Project::open(Path::new(&path), true).unwrap();
        p.flush().unwrap();
        let id = submit(&mut p, "simulate", json!({}), &[]);
        if boundary != "capture-before" {
            p.changed().unwrap();
            p.flush().unwrap();
            if boundary.starts_with("adopt") {
                let row = product(&p, &id);
                p.apply_job(&id, 0, &row, None).unwrap();
                if boundary == "adopt-after" {
                    p.changed().unwrap();
                    p.flush().unwrap();
                }
            }
        }
        // Terminate without Project::drop or a graceful Studio shutdown.
        std::process::exit(23);
    }
    for boundary in [
        "capture-before",
        "capture-after",
        "adopt-before",
        "adopt-after",
    ] {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("project");
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "kill_before_and_after_the_capture_and_adoption_saves",
            ])
            .env(FLAG, boundary)
            .env("TOMOJAX_JOB_TEST_PROJECT", &path)
            .status()
            .unwrap();
        assert_eq!(child.code(), Some(23));
        let mut p = Project::open(&path, false).unwrap();
        if boundary == "capture-before" {
            assert!(p.document.jobs.is_empty());
            continue;
        }
        let id = p.document.jobs[0].id.clone();
        assert_eq!(
            p.document.assets.len(),
            usize::from(boundary == "adopt-after")
        );
        for _ in 0..2 {
            let offset = p.document.jobs[0].script.as_ref().unwrap().offset;
            let row = product(&p, &id);
            p.apply_job(&id, offset, &row, None).unwrap();
            p.changed().unwrap();
            p.flush().unwrap();
            drop(p);
            p = Project::open(&path, false).unwrap();
        }
        assert_eq!(p.document.assets.len(), 1);
        assert_eq!(p.document.jobs[0].status, JobStatus::Completed);
        assert_eq!(
            p.document.jobs[0].result.as_ref(),
            Some(&p.document.assets[0].id)
        );
    }
}

fn calibration(project: &mut Project, id: &str) {
    let reading = row(project, id, json!({"type":"source","product":"frames"}));
    project.apply_job(id, 0, &reading, None).unwrap();
}

fn exercise_recovery(steps: Vec<u8>, reverse: bool) {
    let tmp = tempfile::tempdir().unwrap();
    let mut p = Project::open(tmp.path(), true).unwrap();
    let source = Asset::input("raw.h5".into(), false);
    let asset = source.id.clone();
    p.document.assets.push(source);
    let input = std::slice::from_ref(&asset);
    let inspect = submit(&mut p, "inspect", json!({}), input);
    p.document
        .asset_mut(&asset)
        .unwrap()
        .relink("new.h5".into(), tmp.path());
    let older = submit(&mut p, "open", json!({"flats":900}), input);
    let later = submit(&mut p, "open", json!({"flats":1000}), input);
    let sim = submit(&mut p, "simulate", json!({}), &[]);
    p.changed().unwrap();
    p.flush().unwrap();

    for event in steps {
        match event {
            0 => calibration(&mut p, &later),
            1 => calibration(&mut p, &older),
            2 => {
                let stale = row(
                    &p,
                    &inspect,
                    json!({
                        "type":"report", "product":"inspection", "report":{"report":{"source":"stale"}}
                    }),
                );
                p.apply_job(&inspect, 0, &stale, None).unwrap();
            }
            3 => {
                let reading = product(&p, &sim);
                p.apply_job(&sim, 0, &reading, None).unwrap();
            }
            4 => {
                p.changed().unwrap();
                p.flush().unwrap();
            }
            _ => {
                drop(p);
                p = Project::open(tmp.path(), false).unwrap();
            }
        }
        let source = p.document.asset(&asset).unwrap();
        assert!(source.inspection.is_null());
        assert_ne!(source.open_parameters, json!({"flats":900}));
    }
    let order = if reverse {
        [&later, &older]
    } else {
        [&older, &later]
    };
    for id in order {
        calibration(&mut p, id);
    }
    let reading = product(&p, &sim);
    p.apply_job(&sim, 0, &reading, None).unwrap();
    assert_eq!(
        p.document.asset(&asset).unwrap().open_parameters,
        json!({"flats":1000})
    );
    assert_eq!(p.document.assets.len(), 2);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    #[test]
    fn repeated_pages_and_autosaves_keep_the_latest_intent(
        steps in prop::collection::vec(0u8..6, 1..40),
        reverse in any::<bool>(),
    ) {
        exercise_recovery(steps, reverse);
    }
}

/// A run's job publishes several results; each becomes an asset with the record of what made
/// it, including what its alignment found.
#[test]
fn a_runs_results_become_assets_with_their_records() {
    use studio_core::recipe::expand::{Target, expand};
    use studio_core::recipe::run::{Extent, Run, Where};
    use studio_core::recipe::{Doing, Recipe, Way};
    let dir = tempfile::tempdir().unwrap();
    let mut p = Project::open(dir.path(), true).unwrap();
    let scan = Asset::input(dir.path().join("scan.nxs"), false);
    let scan_id = scan.id.clone();
    p.document.assets.push(scan);
    let mut recipe = Recipe::usual();
    recipe.steps[2].ways = vec![
        Way::new("Fourier", Doing::Settings(json!({"method": "fourier"}))),
        Way::new("SIRT", Doing::Settings(json!({"method": "sirt"}))),
    ];
    let run = Run::new(
        &recipe,
        vec![scan_id.clone()],
        Extent::Middle { count: 4 },
        None,
        Where::Session,
    );
    let input = p.capture(&scan_id).unwrap();
    let mut job = Job::new(studio_core::recipe::RUN, json!({}), vec![input.clone()]);
    let root = p.data_root().to_owned();
    let taken = |_: &str| false;
    let expansion = expand(
        &run,
        &Target {
            job: &job.id,
            input: &input,
            results: &root,
            fit_store: false,
            taken: &taken,
            others: &[],
            centre: None,
        },
    )
    .unwrap();
    job.run = Some(run.id.clone());
    job.planned = expansion.results.clone();
    job.script = Some(Script {
        lines: expansion.lines.clone(),
        ..Script::default()
    });
    let id = job.id.clone();
    p.document.jobs.push(job);
    let align = expansion
        .lines
        .iter()
        .find(|l| l["id"].as_str().unwrap().ends_with("-align"))
        .unwrap()["id"]
        .clone();
    let mut results: Vec<_> = expansion
        .results
        .iter()
        .map(|planned| json!({"line": planned.line, "type": "dataset", "product": "reconstruction", "method": "fourier",
            "path": planned.path, "arrays": {}, "manifest": {"operation": "reconstruct", "parameters": {}, "inputs": []}}))
        .collect();
    // An executor that keeps records says what made the first result itself (protocol E4).
    let first = &expansion.results[0];
    results[0]["made"] = json!({"run_id": run.id, "steps": first.steps, "key": first.key,
        "extent": first.extent, "source": {"path": input.path, "name": input.name, "open": input.open_parameters},
        "found": {}, "versions": {"tomojax": "1.0.0rc17"}, "devices": ["cuda:1"],
        "resources": null, "started": 1000, "took": 159000});
    let reading: Reading = serde_json::from_value(json!({
        "directory": p.job_directory(&id), "launcher": "inline", "state": "completed", "detail": "",
        "cancel_requested": false, "offset": 10, "receipt": {"results": results},
        "records": [
            {"type": "ready", "versions": {"tomojax": "1.0.0rc15"}, "devices": [{"name": "cuda:0"}]},
            {"type": "result", "request": align, "result": {"info": {"summary": {"center": 1281.4}}}},
        ],
    }))
    .unwrap();
    // The job ran for a minute and its receipt is read later, as after a reconnect.
    let job = p.document.jobs.iter_mut().find(|j| j.id == id).unwrap();
    (job.started, job.finished) = (Some(1000), Some(61_000));
    p.apply_job(&id, 0, &reading, None).unwrap();
    let made: Vec<_> = p
        .document
        .assets
        .iter()
        .filter(|a| a.made.is_some())
        .collect();
    assert_eq!(made.len(), 2);
    assert_eq!(made[0].name, "Fourier");
    assert_eq!(made[1].name, "SIRT");
    assert_eq!(made[0].parent.as_deref(), Some(scan_id.as_str()));
    assert!(
        made[0]
            .path
            .lexical()
            .ends_with(format!("{}/Fourier_4-slices.nxs", input.name))
    );
    let kept = made[0].made.as_ref().unwrap();
    assert_eq!(
        (kept.took, kept.devices.as_slice()),
        (Some(159000), &["cuda:1".to_owned()][..])
    );
    assert_eq!(
        kept.key(),
        first.key,
        "the executor's record keeps Studio's key"
    );
    let record = made[1].made.as_ref().unwrap();
    assert_eq!(record.run_id, run.id);
    assert_eq!(record.extent, Extent::Middle { count: 4 });
    assert_eq!(record.versions["tomojax"], "1.0.0rc15");
    assert_eq!(record.devices, ["cuda:0"]);
    assert_eq!(
        record.took,
        Some(60_000),
        "the run's minute, not until the receipt was read"
    );
    assert_eq!(record.found[align.as_str().unwrap()]["center"], 1281.4);
    let job = p.document.jobs.iter().find(|j| j.id == id).unwrap();
    assert_eq!(job.planned[1].asset.as_deref(), Some(made[1].id.as_str()));
    assert_eq!(job.result.as_deref(), Some(made[1].id.as_str()));
}

#[test]
fn a_result_added_from_elsewhere_keeps_the_record_of_what_made_it() {
    let tmp = tempfile::tempdir().unwrap();
    let mut p = Project::open(tmp.path(), true).unwrap();
    let file = Asset::input("elsewhere.nxs".into(), false);
    let asset = file.id.clone();
    p.document.assets.push(file);
    let inspect = submit(&mut p, "inspect", json!({}), std::slice::from_ref(&asset));
    let open = json!({"geometry": {"kind": "parallel", "tilt": null}, "pixel_size": [1, 1]});
    let made = json!({
        "run_id": "run-1",
        "key": "f".repeat(64),
        "steps": [{"operation": "reconstruct", "way": "Fourier", "settings": {"method": "fbp"}}],
        "extent": {"type": "whole"},
        "source": {"path": "/dls/k11/k11-52567.nxs", "name": "k11-52567", "open": open},
        "found": {}, "versions": {"tomojax": "1.0.0"}, "devices": ["cuda:0"],
        "resources": null, "started": 1, "took": 2,
    });
    let reading = row(
        &p,
        &inspect,
        json!({"type": "report", "product": "inspection",
            "report": {"report": {"record": {"made": made}}}}),
    );
    p.apply_job(&inspect, 0, &reading, None).unwrap();
    let record = p
        .document
        .asset(&asset)
        .unwrap()
        .made
        .clone()
        .expect("its record");
    assert_eq!(record.source.name, "k11-52567");
    // The settings the scan was opened with come back exactly, explicit nulls included.
    assert_eq!(record.source.open, open);
    assert_eq!(record.devices, ["cuda:0"]);
}
