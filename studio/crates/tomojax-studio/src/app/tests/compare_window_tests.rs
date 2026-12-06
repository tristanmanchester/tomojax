use super::*;

/// A two-slice volume whose slices hold `offset + scale * i` for the pixel numbered i.
fn spread_volume(directory: &Path, name: &str, offset: f32, scale: f32) -> Asset {
    use std::io::Write;
    let mut asset = ramp_volume(directory, name, 2);
    let path = directory.join(format!("{name}.npy"));
    let header = std::fs::read(&path).unwrap();
    let start = header.len() - 2 * 16 * 4;
    let mut file = std::fs::File::create(&path).unwrap();
    file.write_all(&header[..start]).unwrap();
    for _ in 0..2 {
        for i in 0..16 {
            file.write_all(&(offset + scale * i as f32).to_le_bytes())
                .unwrap();
        }
    }
    asset.name = name.into();
    asset
}

/// Results compared side by side share one display window. Auto spans each result's own
/// automatic window, so a result with a wider range is not clipped to a narrower one's.
#[test]
fn auto_in_a_comparison_suits_every_compared_result() {
    let directory = tempfile::tempdir().unwrap();
    let narrow = spread_volume(directory.path(), "automatic", -1., 0.2);
    let wide = spread_volume(directory.path(), "fista", -2., 0.4);
    let mut state = AppState::init();
    state.project = Some(Project::open(directory.path(), true).unwrap());
    state.model.compared = vec![narrow.id.clone(), wide.id.clone()];
    state.project.as_mut().unwrap().document.assets = vec![narrow, wide];
    state.ui.workspace = Workspace::Compare;
    state.ui.display.indices[0] = 1;
    state.refresh_images();
    let slots = [0, 1].map(AppState::compare_slot);
    drive(&mut state, |state| {
        slots
            .iter()
            .all(|&slot| state.imaging.plane(slot).is_some_and(|p| p.lossless))
    });
    let [narrow, wide] = slots.map(|slot| state.imaging.plane(slot).unwrap().statistics.window);
    assert!(
        wide[0] < narrow[0] && narrow[1] < wide[1],
        "{narrow:?} {wide:?}"
    );

    state.dispatch(UiAction::AutoWindow, &mut rune::Tx::default());
    let window = state.current_window().unwrap();
    assert_eq!(window, [wide[0].min(narrow[0]), wide[1].max(narrow[1])]);
}
