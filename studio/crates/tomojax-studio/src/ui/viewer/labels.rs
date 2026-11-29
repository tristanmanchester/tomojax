use super::{AppState, PlaneKind};

pub(super) fn plane_title(state: &AppState, kind: PlaneKind) -> &'static str {
    use studio_core::recipe::Step;
    // A recipe step names its slice for what it shows there.
    let step = crate::ui::steps::shows_recipe(state)
        .then(|| state.current_step())
        .flatten();
    match (kind, step) {
        (PlaneKind::Axial, Some(Step::Align)) => "Result",
        (PlaneKind::Axial, Some(_)) => "Slice",
        (PlaneKind::Projection, _) if state.shows_stored_frames() => "Detector frame",
        _ => kind.title(),
    }
}

pub(super) fn axes_label(state: &AppState, kind: PlaneKind) -> String {
    if kind == PlaneKind::Volume {
        return String::new();
    }
    state
        .model
        .planes
        .get(&kind)
        .filter(|p| p.axes.iter().all(|name| !name.is_empty()))
        .map(|p| {
            let axis = |s: &str| match s {
                "u" => "detector column".into(),
                "v" => "detector row".into(),
                "view" => "view".into(),
                "frame" => "frame".into(),
                _ => s.to_uppercase(),
            };
            format!("{} × {}", axis(&p.axes[1]), axis(&p.axes[0]))
        })
        .unwrap_or_default()
}
