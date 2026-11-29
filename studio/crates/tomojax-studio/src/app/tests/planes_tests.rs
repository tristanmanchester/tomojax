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

#[test]
fn dragging_the_recipe_curtain_moves_the_split_in_correct_and_align() {
    for (operation, view) in [
        ("correct", PlaneKind::Sinogram),
        ("correct", PlaneKind::Axial),
        ("align", PlaneKind::Axial),
    ] {
        let (directory, mut state) = registered_projection_fixture();
        let mut descriptor = state.active_projections().unwrap().clone();
        state.ui.workspace = Workspace::Prepare;
        state.ui.operation = operation.into();
        state.ui.main_view = view;
        if view == PlaneKind::Axial {
            use npyz::WriterBuilder;
            let path = directory.path().join("slice.npy");
            let mut writer = npyz::WriteOptions::new()
                .default_dtype()
                .shape(&[5, 8])
                .writer(std::fs::File::create(&path).unwrap())
                .begin_nd()
                .unwrap();
            for i in 0..40 {
                writer.push(&(i as f32)).unwrap();
            }
            writer.finish().unwrap();
            descriptor.storage =
                serde_json::from_value(json!({"type":"npy", "path":path})).unwrap();
            descriptor.shape.remove(0);
            descriptor.axes.remove(0);
            descriptor.axes[0].name = "y".into();
            descriptor.axes[1].name = "x".into();
            descriptor.fixed = serde_json::from_value(
                json!([{"name":"z","frame":"sample","unit":"mm","coordinate":1.0,"index":1}]),
            )
            .unwrap();
        }
        state.preview_context.active = Some(if operation == "align" {
            crate::previews::PreviewKind::Align
        } else {
            crate::previews::PreviewKind::Corrections
        });
        let mut before = descriptor.clone();
        let crate::protocol::Storage::Npy { path, .. } = &mut before.storage else {
            unreachable!()
        };
        let mut bytes = std::fs::read(&*path).unwrap();
        let start = 10 + u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        for pixel in bytes[start..].as_chunks_mut::<4>().0 {
            let v = f32::from_le_bytes(*pixel);
            pixel.copy_from_slice(&(-v).to_le_bytes());
        }
        let raw = directory.path().join("before.npy");
        std::fs::write(&raw, bytes).unwrap();
        *path = raw.display().to_string();
        before.unit = "count".into();
        before.domain = "counts".into();
        state.preview_context.shown = super::super::previewing::Shown::Result {
            request: "preview".into(),
            arrays: [("before".into(), before), ("after".into(), descriptor)].into(),
        };
        let mut rt = window(state);
        let [x, y, w, h] = rect(&rt, "scientific-canvas-12");
        if operation == "correct" {
            for tab in ["view-slice", "view-sinogram", "view-frames"] {
                assert!(rect(&rt, tab)[2] > 0.);
            }
        }
        let original = rt.state.split.as_ref().unwrap().1.values.clone();
        let at = [x + w / 2., y + h / 2.];
        rt.pointer_move(at[0], at[1]);
        rt.pointer_down(at[0], at[1]);
        rt.pointer_move(at[0] + w / 5., at[1]);
        rt.pointer_up(at[0] + w / 5., at[1]);
        rt.frame(1. / 60.);
        assert!(rt.state.ui.compare_split > 0.65);
        assert_ne!(rt.state.split.as_ref().unwrap().1.values, original);
        if operation == "correct" && view == PlaneKind::Sinogram {
            rt.state.ui.volume_mode = VolumeMode::ThreeD;
            let [x, y, w, h] = rect(&rt, "view-slice");
            rt.pointer_down(x + w / 2., y + h / 2.);
            rt.pointer_up(x + w / 2., y + h / 2.);
            rt.frame(1. / 60.);
            assert_eq!(rt.state.ui.main_view, PlaneKind::Axial);
        }
    }
}
