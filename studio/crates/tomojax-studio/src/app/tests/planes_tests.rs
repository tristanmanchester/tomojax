use super::*;
use rune::{Env, Runtime};

fn window(mut state: AppState) -> Runtime<AppState> {
    state.refresh_model();
    state.preload_planes();
    let mut rt = Runtime::new(state, crate::ui::view, (1440., 900.), Env::new(false, 1.));
    for _ in 0..3 {
        rt.frame(1. / 60.);
    }
    rt
}

fn rect(rt: &Runtime<AppState>, key: &str) -> [f32; 4] {
    rt.elements()
        .into_iter()
        .find(|e| e.key.as_deref() == Some(key))
        .unwrap_or_else(|| panic!("missing {key}"))
        .rect
}

#[test]
fn planes_show_registered_scales_and_read_the_selected_box() {
    let directory = tempfile::tempdir().unwrap();
    let asset = ramp_volume(directory.path(), "ramp", 4);
    let mut state = AppState::init();
    state.project = Some(Project::open(directory.path(), true).unwrap());
    state.model.active_asset = Some(asset.id.clone());
    state.project.as_mut().unwrap().document.assets.push(asset);
    state.ui.workspace = Workspace::Explore;
    state.ui.main_view = PlaneKind::Coronal;
    let mut rt = window(state);
    for key in [
        "scale-bar-9",
        "scale-bar-1",
        "scale-bar-3",
        "plane-box-values",
        "volume-cursor",
    ] {
        assert!(rect(&rt, key)[2] > 0.);
    }
    let stats = rt.state.plane_box.stats.as_ref().unwrap();
    assert_eq!((stats.sampled_pixels, stats.mean), (1, 1.));
    assert!(
        rt.elements()
            .iter()
            .any(|e| e.text.as_deref() == Some("0 mm, 0 mm, 0 mm"))
    );
    rt.state.ui.inspect_tool = InspectTool::Region;
    let [x, y, w, h] = rect(&rt, "scientific-canvas-9");
    let (cx, cy, r) = (x + w / 2., y + h / 2., w.min(h) / 4.);
    rt.pointer_move(cx - r, cy - r);
    rt.pointer_down(cx - r, cy - r);
    rt.pointer_move(cx + r, cy + r);
    rt.pointer_up(cx + r, cy + r);
    rt.frame(1. / 60.);
    let stats = rt.state.plane_box.stats.as_ref().unwrap();
    assert_eq!((stats.sampled_pixels, stats.mean, stats.std), (4, 1.5, 0.5));
}
