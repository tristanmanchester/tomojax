use super::*;
use crate::protocol::ArrayDescriptor;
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

fn curtain_arrays(
    directory: &Path,
    mut descriptor: ArrayDescriptor,
    view: PlaneKind,
) -> BTreeMap<String, ArrayDescriptor> {
    use crate::protocol::Coordinates;
    use npyz::WriterBuilder;
    // Detector previews contain only the requested row or frame of the acquisition.
    match view {
        PlaneKind::Sinogram => {
            descriptor.shape[1] = 1;
            descriptor.axes[1].coordinates = Coordinates::Uniform {
                origin: 0.,
                spacing: 1.,
            };
        }
        PlaneKind::Projection => {
            descriptor.shape[0] = 1;
            descriptor.axes[0].coordinates = Coordinates::Uniform {
                origin: 45.,
                spacing: 45.,
            };
        }
        PlaneKind::Axial => {
            descriptor.shape.remove(0);
            descriptor.axes.remove(0);
            for (axis, name) in descriptor.axes.iter_mut().zip(["y", "x"]) {
                axis.name = name.into();
                axis.frame = "volume".into();
            }
            descriptor.fixed = serde_json::from_value(
                json!([{"name":"z","frame":"volume","unit":"mm","coordinate":1.0,"index":1}]),
            )
            .unwrap();
            descriptor.unit = "1/mm".into();
            descriptor.domain = "attenuation".into();
        }
        _ => unreachable!(),
    }
    let shape: Vec<_> = descriptor.shape.iter().map(|&n| n as u64).collect();
    ["before", "after"]
        .map(|side| {
            let path = directory.join(format!("{side}.npy"));
            let mut writer = npyz::WriteOptions::new()
                .default_dtype()
                .shape(&shape)
                .writer(std::fs::File::create(&path).unwrap())
                .begin_nd()
                .unwrap();
            for i in 0..descriptor.shape.iter().product::<usize>() {
                let col = i % 8;
                let value = if side == "before" { 7 - col } else { col };
                writer.push(&(value as f32)).unwrap();
            }
            writer.finish().unwrap();
            let mut array = descriptor.clone();
            array.storage = serde_json::from_value(json!({"type":"npy", "path":path})).unwrap();
            if side == "before" && view != PlaneKind::Axial {
                array.unit = "count".into();
                array.domain = "counts".into();
            }
            (side.into(), array)
        })
        .into()
}

#[test]
fn dragging_the_recipe_curtain_moves_the_split_in_correct_and_align() {
    for (operation, view) in [
        ("correct", PlaneKind::Sinogram),
        ("correct", PlaneKind::Projection),
        ("correct", PlaneKind::Axial),
        ("align", PlaneKind::Axial),
    ] {
        let (directory, mut state) = registered_projection_fixture();
        let arrays = curtain_arrays(
            directory.path(),
            state.active_projections().unwrap().clone(),
            view,
        );
        state.ui.workspace = Workspace::Prepare;
        state.ui.operation = operation.into();
        state.ui.main_view = view;
        state.ui.display.projection_index = 1;
        state.preview_context.active = Some(if operation == "align" {
            crate::previews::PreviewKind::Align
        } else {
            crate::previews::PreviewKind::Corrections
        });
        state.preview_context.shown = super::super::previewing::Shown::Result {
            request: "preview".into(),
            arrays,
        };
        let mut rt = window(state);
        let [x, y, w, h] = rect(&rt, "scientific-canvas-12");
        if operation == "correct" {
            for tab in ["view-slice", "view-sinogram", "view-frames"] {
                assert!(rect(&rt, tab)[2] > 0.);
            }
        }
        let original = &rt.state.split.as_ref().unwrap().1.values;
        assert_eq!(&original[..8], &[7., 6., 5., 4., 4., 5., 6., 7.]);
        let at = [x + w / 2., y + h / 2.];
        rt.pointer_move(at[0], at[1]);
        rt.pointer_down(at[0], at[1]);
        rt.pointer_move(at[0] + w / 5., at[1]);
        rt.pointer_up(at[0] + w / 5., at[1]);
        rt.frame(1. / 60.);
        assert!(rt.state.ui.compare_split > 0.65);
        let moved = &rt.state.split.as_ref().unwrap().1.values;
        // Column 4 now shows Before; the outer columns still show their original sides.
        assert_eq!([moved[0], moved[4], moved[7]], [7., 3., 7.]);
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
