//! A volume: three planes, the 3D view, both, or the volume checked against its data.
use rune::{El, col, el, row};

use super::super::{controls::*, model::*, tokens::*};
use super::footer::image_footer;
use super::labels::{axes_label, plane_title};
use super::{image, image_toolbar};
use crate::AppState;

/// Whether the viewer shows the active item as a volume, with its view modes.
pub(crate) fn shows_volume(state: &AppState) -> bool {
    state.ui.workspace == Workspace::Explore
        && state.model.preview.is_none()
        && state
            .model
            .active()
            .is_some_and(|asset| asset.kind == AssetKind::Volume)
}

/// The mode shown: the 3D view alone whenever it is the main view outside Both.
fn mode_of(state: &AppState) -> VolumeMode {
    match (state.ui.volume_mode, state.ui.main_view) {
        (VolumeMode::Planes, PlaneKind::Volume) => VolumeMode::ThreeD,
        (VolumeMode::ThreeD, plane) if plane != PlaneKind::Volume => VolumeMode::Planes,
        (mode, _) => mode,
    }
}

/// Planes, 3D, Both and Check against data, beside the volume's name.
pub(super) fn modes(state: &AppState) -> El {
    let three_d = state
        .model
        .planes
        .get(&PlaneKind::Volume)
        .is_some_and(|p| p.available);
    let mut group = row()
        .key("volume-modes")
        .role("radiogroup")
        .label("View")
        .gap(2.)
        .padding(2.)
        .radius(7.)
        .fill(panel());
    for (mode, title, enabled) in [
        (VolumeMode::Planes, "Planes", true),
        (VolumeMode::ThreeD, "3D", three_d),
        (VolumeMode::Both, "Both", three_d),
        (VolumeMode::Check, "Check against data", true),
    ] {
        let selected = mode_of(state) == mode;
        group = group.child(
            el().key(format!("volume-mode-{}", mode.key()))
                .role("radio")
                .label(title)
                .checked(selected)
                .focusable(enabled)
                .disabled(!enabled)
                .h(30.)
                .px(12.)
                .center()
                .radius(5.)
                .fill(if selected { paper() } else { panel() })
                .hover(forest().alpha(0.06))
                .focus_ring(1.5, 1., forest())
                .opacity(if enabled { 1. } else { 0.4 })
                .on_press_tx(move |s: &mut AppState, tx| {
                    if enabled {
                        s.dispatch(UiAction::SetVolumeMode(mode), tx)
                    }
                })
                .child(strong(title, 12., if selected { ink() } else { muted() })),
        );
    }
    group
}

/// The volume in the chosen mode.
pub(super) fn body(state: &AppState) -> El {
    match mode_of(state) {
        VolumeMode::Planes => planes(state),
        VolumeMode::ThreeD => pane(
            state,
            PlaneKind::Volume,
            image(state, PlaneKind::Volume, 8, true),
            true,
        ),
        VolumeMode::Both => both(state),
        VolumeMode::Check => super::check::view(state),
    }
}

/// The plane chosen large, the other two beside it; clicking one moves the others there.
fn planes(state: &AppState) -> El {
    let main = match state.ui.main_view {
        kind @ (PlaneKind::Axial | PlaneKind::Coronal | PlaneKind::Sagittal) => kind,
        _ => PlaneKind::Axial,
    };
    let others = [PlaneKind::Axial, PlaneKind::Coronal, PlaneKind::Sagittal]
        .into_iter()
        .filter(|k| *k != main);
    let mut side = col().grow(1.).h_full().min_w(0.).gap(12.);
    for kind in others {
        side = side.child(side_pane(state, kind));
    }
    row()
        .key("volume-planes")
        .grow(1.)
        .min_h(180.)
        .w_full()
        .gap(12.)
        .child(pane(state, main, image(state, main, 9, true), true).grow(1.5))
        .child(side)
}

/// Three planes and the 3D view, two by two.
fn both(state: &AppState) -> El {
    let cell = |content: El| content.grow(1.).min_w(0.).min_h(0.);
    row()
        .key("volume-both")
        .grow(1.)
        .min_h(180.)
        .w_full()
        .gap(12.)
        .child(
            col()
                .grow(1.)
                .min_w(0.)
                .h_full()
                .gap(12.)
                .child(cell(side_pane(state, PlaneKind::Axial)))
                .child(cell(side_pane(state, PlaneKind::Sagittal))),
        )
        .child(
            col()
                .grow(1.)
                .min_w(0.)
                .h_full()
                .gap(12.)
                .child(cell(side_pane(state, PlaneKind::Coronal)))
                .child(cell(pane(
                    state,
                    PlaneKind::Volume,
                    image(state, PlaneKind::Volume, 8, true),
                    false,
                ))),
        )
}

/// A plane beside the large one: it follows the crosshair, and its own slider moves it.
fn side_pane(state: &AppState, kind: PlaneKind) -> El {
    pane(state, kind, image(state, kind, kind.mark(), false), false)
}

/// A dark pane: its name and axes, the image, then its slider.
fn pane(state: &AppState, kind: PlaneKind, picture: El, main: bool) -> El {
    let header = if main {
        image_toolbar(state, kind)
    } else {
        let mut header = row()
            .h(38.)
            .w_full()
            .px(12.)
            .gap(8.)
            .items_center()
            .fill(canvas_bg());
        if let Some(axis) = kind.axis() {
            header = header.child(el().size(9., 9.).radius(2.).fill(super::axis(axis)));
        }
        header = header
            .child(strong(plane_title(state, kind), 12., canvas_ink()))
            .child(label(axes_label(state, kind), 11., canvas_muted()).truncate())
            .child(spacer());
        if kind != PlaneKind::Volume {
            header = header.child(tinted_icon_button(
                &format!("enlarge-{}", kind.title().to_lowercase()),
                &format!("Show the {} plane large", kind.title().to_lowercase()),
                Icon::Fit,
                true,
                canvas_muted(),
                move |s, tx| s.dispatch(UiAction::SetMainView(kind), tx),
            ));
        }
        header
    };
    col()
        .key(format!(
            "pane-{}",
            kind.title().to_lowercase().replace(' ', "-")
        ))
        .min_w(0.)
        .min_h(0.)
        .grow(1.)
        .radius(10.)
        .clip_rounded(10.)
        .fill(canvas_bg())
        .child(header)
        .child(picture)
        .child(image_footer(state, kind, main))
}

/// A 1, 2 or 5 times power-of-ten length in the horizontal axis's registered units.
pub(super) fn scale_bar(
    state: &AppState,
    kind: PlaneKind,
    mark: u32,
    fit: super::Fit,
    main: bool,
) -> Option<El> {
    let [width, _] = rune::memo::layout_size(&format!("scientific-canvas-{mark}"))?;
    let data = state.imaging.plane(kind.mark())?;
    let axis = &data.axes[1];
    let span = data.source_shape[1] as f64 * axis.spacing.abs() / data.stride as f64;
    let zoom = if main { state.ui.display.zoom } else { 1. };
    let points = width * (fit.to_pane([1., 0.])[0] - fit.to_pane([0.; 2])[0]) * zoom;
    let target = span * f64::from((width * 0.25).min(80.) / points);
    if !(target > 0. && target.is_finite()) {
        return None;
    }
    let decade = 10_f64.powf(target.log10().floor());
    let length = [5., 2., 1.]
        .into_iter()
        .map(|v| v * decade)
        .find(|v| *v <= target)?;
    let caption = format!(
        "{} {}",
        super::super::compact_number(length),
        super::super::unit_name(&axis.unit)
    );
    Some(
        col()
            .key(format!("scale-bar-{mark}"))
            .gap(3.)
            .padding(5.)
            .fill(canvas_bg().alpha(0.8))
            .child(number(caption, 11., canvas_ink()))
            .child(
                el().w((length / span * f64::from(points)) as f32)
                    .h(2.)
                    .fill(canvas_ink()),
            )
            .pin(None, None, Some(8.), Some(8.))
            .inert(),
    )
}
