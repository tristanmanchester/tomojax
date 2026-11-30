//! The README and docs pictures of Studio, from a real project on the watch movement.
//!
//! `tools/studio_gallery.py` writes the scan and runs this with `TOMOJAX_GALLERY` set to
//! `[scan, project, out_dir, size, scale]`. The first run makes the project as a person
//! would: it imports the scan, switches on two corrections, and runs the recipe once without
//! alignment and once fitting everything. Later runs reopen the finished project. Each
//! picture opens the project afresh with a live worker, sets up its view, waits until every
//! image on screen has arrived at the size it is drawn, and is captured.
use std::sync::Arc;

use rune::{Env, Runtime, Tx};
use studio_core::recipe::{RUN, Step};

use super::*;
use crate::ui::model::{CompareMode, InspectTool, PlaneKind, UiAction, VolumeMode, Workspace};

const EVERYTHING: [&str; 5] = ["center", "tilt", "roll", "translations", "rotations"];
/// Slice indices (z, y, x) through the balance wheel's hairspring and staff.
const BALANCE: [usize; 3] = [88, 225, 270];
/// The clip box's corners on the coronal plane, as fractions of the image: every column, and
/// the lower three fifths of the layers, which leaves out the bridges over the train.
const CLIP: [[f32; 2]; 2] = [[0., 0.4], [1., 1.]];
/// Opacity at the low, middle and high ends of the display window.
const OPACITY: [f32; 3] = [0., 0.15, 1.];
/// The 3D view's azimuth and elevation in degrees.
const CAMERA: [f32; 2] = [35., 50.];

struct Gallery {
    python: PathBuf,
    project: PathBuf,
    out: PathBuf,
    size: String,
    scale: String,
}

/// The project's scan and the volumes its two recipe runs made, oldest first.
struct Made {
    scan: String,
    unaligned: String,
    aligned: String,
}

#[test]
#[ignore = "builds the watch project with a real worker; tools/studio_gallery.py runs it"]
fn watch_gallery() {
    let Some(settings) = std::env::var_os("TOMOJAX_GALLERY") else {
        return;
    };
    let (scan, project, out, size, scale): (PathBuf, PathBuf, PathBuf, String, String) =
        serde_json::from_str(settings.to_str().unwrap()).unwrap();
    let python =
        PathBuf::from(std::env::var_os("TOMOJAX_TEST_PYTHON").expect("set TOMOJAX_TEST_PYTHON"));
    let gallery = Gallery {
        python,
        project,
        out,
        size,
        scale,
    };
    if gallery.made().is_none() {
        gallery.build(&scan);
    }
    let only = std::env::var("TOMOJAX_GALLERY_ONLY")
        .ok()
        .filter(|o| !o.is_empty());
    for (name, scene) in SCENES {
        if only
            .as_deref()
            .is_some_and(|o| !o.split(',').any(|n| n == *name))
        {
            continue;
        }
        let made = gallery.made().expect("the project holds both runs");
        let mut runtime = gallery.open();
        scene(&mut runtime, &made);
        let path = gallery.out.join(format!("{name}.png"));
        eprintln!("gallery: capturing {name}");
        crate::app::tests::capture_native_viewport(
            runtime.state,
            &path,
            &gallery.size,
            &gallery.scale,
        );
    }
}

type Scene = (&'static str, fn(&mut Runtime<AppState>, &Made));

/// Each picture, named as `docs/images/studio-NAME.webp`.
const SCENES: &[Scene] = &[
    ("process", correct),
    ("align", align),
    ("explore-both", |rt, made| {
        explore(rt, made, VolumeMode::Both)
    }),
    ("explore-3d", |rt, made| {
        explore(rt, made, VolumeMode::ThreeD)
    }),
    ("explore-planes", |rt, made| {
        explore(rt, made, VolumeMode::Planes)
    }),
    ("compare", compare),
];

impl Gallery {
    fn logical_size(&self) -> (f32, f32) {
        let (w, h) = self.size.split_once('x').unwrap();
        (w.parse().unwrap(), h.parse().unwrap())
    }

    /// Opens the project as Studio does at launch, with TomoJAX ready.
    fn open(&self) -> Runtime<AppState> {
        let mut state = AppState::init();
        state.demo = Demo::Off;
        state.startup_input = None;
        state
            .open_project(&self.project, !self.project.exists())
            .unwrap();
        state.engine = session::Session::local(
            Engine::spawn_through(&self.python, &[], Arc::new(|| {})).unwrap(),
        );
        let scale: f32 = self.scale.parse().unwrap();
        let mut runtime = Runtime::new(
            state,
            crate::ui::view,
            self.logical_size(),
            Env::new(false, scale),
        );
        settle(&mut runtime, "TomoJAX", 300, |s| {
            s.model.backend.ready && s.metadata_pending == 0
        });
        runtime
    }

    /// The scan and both volumes, once both runs have finished.
    fn made(&self) -> Option<Made> {
        let manifest = std::fs::read(self.project.join(project::MANIFEST)).ok()?;
        let document: project::Document = serde_json::from_slice(&manifest).ok()?;
        let runs: Vec<_> = document
            .jobs
            .iter()
            .filter(|j| j.operation == RUN && j.status == project::JobStatus::Completed)
            .collect();
        let [unaligned, aligned] = runs.as_slice() else {
            return None;
        };
        Some(Made {
            scan: unaligned.inputs[0].asset.clone(),
            unaligned: unaligned.result.clone()?,
            aligned: aligned.result.clone()?,
        })
    }

    /// Imports the scan and runs its recipe twice, as a person would in Process.
    fn build(&self, scan: &Path) {
        if self.project.exists() {
            std::fs::remove_dir_all(&self.project).unwrap();
        }
        let mut rt = self.open();
        rt.update(|s, _| s.import_paths(vec![scan.to_path_buf()]));
        settle(&mut rt, "import", 300, |s| {
            s.metadata_pending == 0
                && s.project
                    .as_ref()
                    .and_then(|p| p.document.assets.first())
                    .is_some_and(recipe::runs_recipe)
        });
        let id = rt.state.project.as_ref().unwrap().document.assets[0]
            .id
            .clone();
        select(&mut rt, &id);
        act(&mut rt, UiAction::ShowStep(Step::Correct));
        // The two switches under Steps: Remove zingers and Suppress rings, at their defaults.
        rt.update(|s, _| {
            s.set_operation(
                "correct",
                Some(&json!({"corrections": [
                    {"type": "Zingers", "threshold": 0.1, "size": 3},
                    {"type": "Rings"},
                ]})),
            )
        });
        // FISTA-TV as in examples/render_watch.py: a light TV weight keeps the hairspring.
        act(&mut rt, UiAction::ShowStep(Step::Reconstruct));
        rt.update(|s, _| {
            s.set_operation(
                "reconstruct",
                Some(
                    &json!({"method": "fista", "iterations": 60, "tv_weight": 1e-5,
                             "nonnegative": true, "warm_start": true}),
                ),
            )
        });
        for (name, fit) in [("Not aligned", &[][..]), ("Aligned", &EVERYTHING[..])] {
            // A finished run opens its volume, so go back to the scan as a person would.
            select(&mut rt, &id);
            act(&mut rt, UiAction::ShowStep(Step::Align));
            act(
                &mut rt,
                UiAction::SetAlignFit(fit.iter().map(|p| (*p).to_owned()).collect()),
            );
            act(&mut rt, UiAction::RunRecipe);
            settle(&mut rt, name, 3600, |s| {
                s.project
                    .as_ref()
                    .unwrap()
                    .document
                    .jobs
                    .iter()
                    .all(|job| !job.status.active())
                    && s.metadata_pending == 0
            });
            let job = rt
                .state
                .project
                .as_ref()
                .unwrap()
                .document
                .jobs
                .last()
                .unwrap()
                .clone();
            assert_eq!(job.status, project::JobStatus::Completed, "{:?}", job.error);
            let result = job.result.expect("the run made a volume");
            rt.update(|s, tx| {
                s.ui.rename_asset = Some(result);
                s.ui.rename_draft = rune::TextEdit::new(name);
                s.dispatch(UiAction::RenameResult, tx);
            });
        }
        rt.update(|s, _| s.flush_workspace().unwrap());
        rt.state.shutdown();
    }
}

/// Polls the app and lays it out at the capture size until `done`, asking for each image at
/// the size its pane draws it, as the window's compositor does.
fn settle(rt: &mut Runtime<AppState>, what: &str, seconds: u64, done: impl Fn(&AppState) -> bool) {
    let until = Instant::now() + Duration::from_secs(seconds);
    let mut quiet = 0;
    let mut report = Instant::now() + Duration::from_secs(20);
    loop {
        rt.update(|s, _| {
            s.poll();
        });
        rt.frame(1. / 60.);
        let sizes: Vec<(u32, f32)> = rt
            .effect_slots()
            .map(|slot| (slot.mark, slot.rect[2].max(slot.rect[3])))
            .collect();
        rt.update(|s, _| {
            s.render_panes(&sizes);
        });
        rt.frame(1. / 60.);
        assert!(
            rt.state.model.error.is_none(),
            "{what}: {:?}",
            rt.state.model.error
        );
        // Images settle once nothing is loading or refining for a few frames in a row.
        let saved = rt.state.model.project.as_ref().is_none_or(|p| !p.saving);
        quiet = if done(&rt.state) && !rt.state.model.render_loading && saved {
            quiet + 1
        } else {
            0
        };
        if quiet > 30 {
            return;
        }
        assert!(
            Instant::now() < until,
            "{what} timed out: {:?}",
            rt.state.model.jobs
        );
        if Instant::now() >= report {
            report += Duration::from_secs(20);
            let preview = rt
                .state
                .model
                .preview
                .as_ref()
                .map(|p| (&p.operation, p.phase, p.has_image, &p.message));
            eprintln!(
                "gallery: waiting on {what}: {preview:?}; {}",
                rt.state.model.status
            );
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn act(rt: &mut Runtime<AppState>, action: UiAction) {
    rt.update(|s, tx: &mut Tx| s.dispatch(action, tx));
    assert!(rt.state.model.error.is_none(), "{:?}", rt.state.model.error);
}

fn select(rt: &mut Runtime<AppState>, id: &str) {
    act(
        rt,
        UiAction::SelectAsset {
            id: id.to_owned(),
            extend: false,
        },
    );
}

/// Process on the Correct step: the middle slice before and after the corrections.
fn correct(rt: &mut Runtime<AppState>, made: &Made) {
    select(rt, &made.scan);
    act(rt, UiAction::ShowStep(Step::Correct));
    act(rt, UiAction::SetMainView(PlaneKind::Axial));
    settle(rt, "corrected slice", 600, |s| {
        s.previews
            .current(crate::previews::PreviewKind::Corrections)
            .is_some_and(|p| p.parameters["reconstruct_slice"] == true)
            && s.split.is_some()
    });
    // Closer in on the rings, which circle the rotation axis under the dividing line.
    act(rt, UiAction::FitView);
    act(
        rt,
        UiAction::Zoom {
            factor: 2.2,
            at: [0.5, 0.5],
        },
    );
    settle(rt, "zoomed preview", 120, |s| s.split.is_some());
}

/// The Align step fitting everything, previewed on a binned copy.
fn align(rt: &mut Runtime<AppState>, made: &Made) {
    select(rt, &made.scan);
    act(rt, UiAction::ShowStep(Step::Align));
    act(rt, UiAction::FitView);
    act(rt, UiAction::PreviewBinned);
    settle(rt, "align preview", 1200, |s| {
        s.model
            .preview
            .as_ref()
            .is_some_and(|p| p.operation == "align_preview" && p.has_image)
    });
}

/// The aligned volume in Explore: the planes cross at the balance staff, and the 3D view
/// shows the movement with its bridges clipped away by a box drawn on the coronal plane.
fn explore(rt: &mut Runtime<AppState>, made: &Made, mode: VolumeMode) {
    act(rt, UiAction::SetWorkspace(Workspace::Explore));
    select(rt, &made.aligned);
    act(rt, UiAction::ClearMeasurements);
    act(rt, UiAction::SetVolumeMode(VolumeMode::Both));
    // Zoom and pan are saved with the project, and a box drawn on a plane is placed through
    // them, so start from the fitted view.
    act(rt, UiAction::FitView);
    for (axis, index) in BALANCE.into_iter().enumerate() {
        act(rt, UiAction::SetSlice { axis, index });
    }
    let planes = |s: &AppState| {
        [PlaneKind::Axial, PlaneKind::Coronal, PlaneKind::Sagittal]
            .iter()
            .all(|p| s.imaging.plane(p.mark()).is_some())
    };
    settle(rt, "planes", 600, planes);
    if mode != VolumeMode::Planes {
        act(rt, UiAction::SetInspectTool(InspectTool::Region));
        act(
            rt,
            UiAction::MeasureDrag {
                plane: PlaneKind::Coronal,
                start: CLIP[0],
                end: CLIP[1],
                finished: true,
            },
        );
        act(rt, UiAction::SetInspectTool(InspectTool::Navigate));
        act(rt, UiAction::SetOnlyBox(true));
        act(rt, UiAction::SetOpacityCurve(Some(OPACITY)));
        rt.update(|s, _| [s.ui.display.azimuth, s.ui.display.elevation] = CAMERA);
    }
    act(rt, UiAction::SetVolumeMode(mode));
    match mode {
        VolumeMode::ThreeD => act(
            rt,
            UiAction::Zoom {
                factor: 2.4,
                at: [0.5, 0.5],
            },
        ),
        VolumeMode::Both => act(
            rt,
            UiAction::Zoom {
                factor: 1.6,
                at: [0.5, 0.5],
            },
        ),
        _ => {}
    }
    settle(rt, "volume", 600, move |s| {
        mode == VolumeMode::Planes || s.imaging.volume(PlaneKind::Volume.mark()).is_some()
    });
}

/// Compare: the same slice before and after alignment, side by side.
fn compare(rt: &mut Runtime<AppState>, made: &Made) {
    act(rt, UiAction::SetWorkspace(Workspace::Compare));
    act(rt, UiAction::SetCompareLeft(made.unaligned.clone()));
    act(rt, UiAction::SetCompareRight(made.aligned.clone()));
    act(rt, UiAction::ComparePlane(PlaneKind::Axial));
    act(rt, UiAction::CompareMode(CompareMode::Pair));
    act(
        rt,
        UiAction::SetSlice {
            axis: 0,
            index: BALANCE[0],
        },
    );
    settle(rt, "comparison", 600, |s| {
        s.model.comparison_planes.iter().all(Option::is_some)
    });
    // Close in on the balance wheel, a third of the way across and down the slice.
    act(rt, UiAction::FitView);
    act(
        rt,
        UiAction::Zoom {
            factor: 2.,
            at: [0.3, 0.3],
        },
    );
    settle(rt, "zoomed comparison", 600, |s| {
        s.model.comparison_planes.iter().all(Option::is_some)
    });
}
