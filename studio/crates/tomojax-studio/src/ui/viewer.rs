//! Image-led exploration. The compositor owns all scientific pixels and GPU work.
mod drag;
mod empty;
pub(super) mod fit;
pub(crate) mod footer;
mod keyboard;
mod labels;
mod marks;
mod segments;
mod volume;
mod zoom;
pub(crate) use volume::shows_volume;
pub(super) mod wheel;
use empty::empty_project;
use fit::{Fit, drawn};
pub(crate) use footer::image_footer;
use labels::{axes_label, plane_title};
use marks::{cursor_lines, measurements};
use rune::{El, PointerButton, Shape, canvas, col, el, row};
pub(crate) use segments::{Segment, canvas_segments};
pub(crate) use zoom::zoom_controls;

use super::{controls::*, model::*, tokens::*};
use crate::AppState;

pub fn workspace(state: &AppState) -> El {
    if state.model.assets.is_empty() {
        return empty_project(state);
    }
    if state.ui.workspace == Workspace::Compare {
        return super::compare::page(state);
    }
    let mut center = col()
        .key("image-workspace")
        .w_full()
        .h_full()
        .min_w(0.)
        .min_h(0.)
        .padding(20.)
        .gap(14.);
    center = center.child(heading(state));
    if state.stack_question()
        && let Some(count) = state
            .stack_asset()
            .and_then(|a| a.inspection["image_count"].as_u64())
    {
        center = center.child(help(format!("Image {} of {count}", count / 2 + 1)));
    }
    if shows_volume(state) {
        return center.child(volume::body(state));
    }
    let kind = state.ui.main_view;
    let main = col()
        .grow(1.)
        .min_w(0.)
        .min_h(180.)
        .radius(10.)
        .clip_rounded(10.)
        .fill(canvas_bg())
        .child(image_toolbar(state, kind))
        .child(image(
            state,
            kind,
            if kind == PlaneKind::Volume { 8 } else { 9 },
            true,
        ))
        .child(image_footer(state, kind, true));
    center = center.child(main);
    if let Some(strip) = linked_views(state, kind) {
        center = center.child(strip);
    }
    center
}

/// Thumbnails of the other views of the item, when it has more than one.
fn linked_views(state: &AppState, kind: PlaneKind) -> Option<El> {
    let candidates = if state
        .model
        .planes
        .get(&PlaneKind::Axial)
        .is_some_and(|p| p.available)
    {
        vec![
            PlaneKind::Axial,
            PlaneKind::Coronal,
            PlaneKind::Sagittal,
            PlaneKind::Projection,
            PlaneKind::Sinogram,
        ]
    } else {
        vec![PlaneKind::Projection, PlaneKind::Sinogram]
    };
    let mut strip = row()
        .key("linked-views")
        .gap(10.)
        .h(142.)
        .min_h(112.)
        .w_full();
    let mut count = 0;
    for thumb in candidates {
        if state.model.planes.get(&thumb).is_none_or(|p| !p.available) {
            continue;
        }
        count += 1;
        let selected = thumb == kind;
        strip = strip.child(
            col()
                .key(format!("thumbnail-{thumb:?}"))
                .role("button")
                .label(format!("Explore {} view", plane_title(state, thumb)))
                .focusable(true)
                .focus_selected(selected)
                .grow(1.)
                .min_w(0.)
                .h_full()
                .radius(7.)
                .clip_rounded(7.)
                .fill(canvas_bg())
                .focus_ring(2., 2., forest())
                .border(if selected { 2. } else { 0. }, forest())
                .on_press_tx(move |s: &mut AppState, tx| {
                    s.dispatch(UiAction::SetMainView(thumb), tx)
                })
                .child(image(state, thumb, thumb.mark(), false))
                .child(
                    col()
                        .h(39.)
                        .w_full()
                        .px(10.)
                        .justify_center()
                        .fill(sage())
                        .child(
                            strong(plane_title(state, thumb), 11., forest())
                                .shrink()
                                .min_w(0.)
                                .truncate()
                                .help(axes_label(state, thumb)),
                        )
                        .child(number(
                            state.model.planes.get(&thumb).map_or(String::new(), |p| {
                                format!("{} / {}", p.index + 1, p.count)
                            }),
                            11.,
                            muted(),
                        )),
                ),
        );
    }
    (count > 1).then_some(strip)
}

/// What the heading says under an item's name: its method, size, voxel pitch.
fn details(state: &AppState, asset: &AssetView) -> Vec<String> {
    let mut details = Vec::new();
    // A run's result says how much of which scan it is, and how far it went.
    if let Some(result) = state.shown_result().filter(|r| r.id == asset.id)
        && let (Some(record), Some(scan)) = (&result.made, state.result_scan(result))
    {
        let row = state
            .scan_results(scan)
            .into_iter()
            .find(|r| r.asset.as_deref() == Some(result.id.as_str()));
        let rows = row.as_ref().is_some_and(|r| r.rows);
        details.push(format!("{} of {}", record.extent.words(rows), scan.name));
        if let Some(row) = &row {
            details.push(crate::app::scans::how_far(row).to_lowercase());
        }
    }
    if let Some(method) = asset.method.as_deref().map(crate::operations::method_name)
        && !asset.name.split(" · ").any(|part| part == method)
    {
        details.push(method);
    }
    let dimensions = [PlaneKind::Sagittal, PlaneKind::Coronal, PlaneKind::Axial]
        .map(|plane| state.model.planes.get(&plane).map_or(0, |p| p.count));
    if asset.kind == AssetKind::Volume && dimensions.iter().all(|&n| n > 0) {
        details.push(format!(
            "{} × {} × {} voxels",
            dimensions[0], dimensions[1], dimensions[2]
        ));
    } else if asset.kind == AssetKind::Scan
        && let [views, rows, columns] = asset.shape[..]
    {
        // Projection stacks are (view, v, u), as `tomojax inspect` reports them.
        let stored = state.shows_stored_frames();
        let views = if stored {
            views
        } else {
            state.sample_views(views)
        };
        let frames = match (stored, views == 1) {
            (true, true) => "frame",
            (true, false) => "frames",
            (false, true) => "view",
            (false, false) => "views",
        };
        details.push(format!("{views} {frames} of {rows} × {columns} pixels"));
    } else if !asset.shape.is_empty() {
        details.push(
            asset
                .shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(" × "),
        );
    }
    // A file with no pixel size measures in pixels, so its voxels are 1 px by definition.
    let unmeasured = asset.units == "pixel" && asset.voxel_pitch == Some([1.; 3]);
    if let Some([x, y, z]) = asset.voxel_pitch.filter(|_| !unmeasured) {
        let (scale, unit) = crate::ui::format::length_scale(x.max(y).max(z), &asset.units);
        let pitch = if x == y && y == z {
            compact_number(x * scale)
        } else {
            format!(
                "{} × {} × {}",
                compact_number(x * scale),
                compact_number(y * scale),
                compact_number(z * scale)
            )
        };
        // "128 × 128 × 128 voxels of 1 mm": the grid and its pitch read as one fact.
        match details.last_mut() {
            Some(grid) if grid.ends_with(" voxels") => {
                grid.push_str(&format!(" of {pitch} {unit}"))
            }
            _ => details.push(format!("Voxels of {pitch} {unit}")),
        }
    }
    if asset.simulated {
        details.push("simulated".into());
    }
    details
}

fn heading(state: &AppState) -> El {
    let Some(asset) = state.model.active() else {
        return col()
            .min_h(60.)
            .child(strong("Select a scan or result", 23., ink()));
    };
    let details = details(state, asset);
    let mut title = row().w_full().gap(14.).items_center().child(
        col()
            .gap(6.)
            .grow(1.)
            .min_w(0.)
            .child(strong(&asset.name, 24., ink()).truncate().help(&asset.name))
            .child(
                label(details.join("  ·  "), 11.5, muted())
                    .truncate()
                    .help(&asset.description),
            ),
    );
    if shows_volume(state) {
        title = title.child(volume::modes(state));
    }
    if asset.missing {
        title = title.child(
            action_button(
                "relink-active",
                "Reconnect file…",
                false,
                true,
                UiAction::RelinkAsset(asset.id.clone()),
            )
            .child(icon(Icon::Link, 14., muted())),
        );
    } else if !asset.status.is_empty() {
        title = title.child(
            row()
                .gap(7.)
                .items_center()
                .child(status_dot(forest()))
                .child(label(&asset.status, 11., forest())),
        );
    }
    title.min_h(58.)
}

fn image_toolbar(state: &AppState, kind: PlaneKind) -> El {
    let caption = axes_label(state, kind);
    let mut toolbar = row()
        .h(42.)
        .w_full()
        .px(14.)
        .gap(10.)
        .items_center()
        .fill(canvas_bg())
        .child(strong(plane_title(state, kind), 12., canvas_ink()))
        .child(
            label(caption, 11., canvas_muted())
                .grow(1.)
                .min_w(0.)
                .truncate(),
        );
    let volume_available = state
        .model
        .planes
        .get(&PlaneKind::Volume)
        .is_some_and(|p| p.available);
    // A volume's modes sit beside its name.
    if volume_available && !shows_volume(state) {
        let volume = kind == PlaneKind::Volume;
        toolbar = toolbar.child(canvas_segments(vec![
            Segment::new(
                "show-volume",
                "3D",
                volume,
                UiAction::SetMainView(PlaneKind::Volume),
            ),
            Segment::new(
                "show-slice",
                "Slice",
                !volume,
                UiAction::SetMainView(PlaneKind::Axial),
            ),
        ]));
    }
    toolbar
        .child(tinted_icon_button(
            "undo-view",
            "Undo display change",
            Icon::Undo,
            state.model.can_undo,
            canvas_muted(),
            |s, tx| s.dispatch(UiAction::Undo, tx),
        ))
        .child(tinted_icon_button(
            "redo-view",
            "Redo display change",
            Icon::Redo,
            state.model.can_redo,
            canvas_muted(),
            |s, tx| s.dispatch(UiAction::Redo, tx),
        ))
        .child(zoom_controls(state))
}

/// What a pane shows in place of an image, and why. `loading` is a compared result whose
/// slice is on its way.
fn unavailable(
    state: &AppState,
    kind: PlaneKind,
    comparison: bool,
    place: usize,
    loading: bool,
) -> El {
    let message = if state.data_offline() {
        "Not connected"
    } else if comparison && state.compared_slice_missing(place) {
        "Not in this result"
    } else if state.model.render_loading || (comparison && loading) {
        "Loading image…"
    } else if state.model.active().is_some_and(|a| a.missing) {
        "Scan file not found"
    } else if state.reading_active() {
        "Reading the file…"
    } else if kind == PlaneKind::Volume {
        "No volume"
    } else {
        "Nothing selected"
    };
    col()
        .center()
        .gap(12.)
        .padding(24.)
        .max_w(400.)
        .child(icon(
            if kind == PlaneKind::Volume {
                Icon::Cube
            } else {
                Icon::Layers
            },
            28.,
            canvas_muted(),
        ))
        .child(
            label(message, 13., canvas_muted())
                .wrap()
                .align(rune::Align::Center),
        )
}

pub fn image(state: &AppState, kind: PlaneKind, mark: u32, interactive: bool) -> El {
    let comparison = state.ui.workspace == Workspace::Compare
        && (mark == DIFFERENCE_SLOT || mark >= COMPARE_SLOT);
    // Difference reads its first result's slice.
    let place = match mark {
        DIFFERENCE_SLOT => state.ui.compare_pair[0],
        mark => mark.saturating_sub(COMPARE_SLOT) as usize,
    };
    let info = if comparison {
        state
            .model
            .comparison_planes
            .get(place)
            .and_then(Option::as_ref)
    } else {
        state.model.planes.get(&kind)
    };
    let available =
        info.is_some_and(|p| p.available) && (mark != DIFFERENCE_SLOT || state.difference_ready());
    let mut area = el()
        .key(format!("canvas-area-{mark}"))
        .grow(1.)
        .min_w(0.)
        .min_h(0.)
        .w_full()
        .center()
        .fill(canvas_bg())
        .clip_rounded(0.);
    if !available {
        return area.child(unavailable(state, kind, comparison, place, info.is_some()));
    }
    let mut surface = el()
        .key(format!("scientific-canvas-{mark}"))
        .role("image")
        .label(format!("{} image", kind.title()))
        .effect(mark)
        .fill(canvas_bg());
    // The pane fills its area, so a zoomed image spreads over all of it.
    surface = surface.w_full().h_full();
    let fit = match info {
        Some(p) if kind != PlaneKind::Volume => Fit::new(
            rune::memo::layout_size(&format!("scientific-canvas-{mark}")),
            p.aspect(),
        ),
        _ => Fit::WHOLE,
    };
    surface = overlays(state, surface, kind, fit, interactive, comparison);
    surface = drag::attach(state, surface, (kind, mark, fit), comparison, interactive);
    area = area.child(surface);
    if shows_volume(state)
        && kind.axis().is_some()
        && let Some(bar) = volume::scale_bar(state, kind, mark, fit, interactive)
    {
        area = area.child(bar);
    }
    if (interactive || shows_volume(state))
        && let Some(readout) = state.probe_text(mark, kind)
    {
        area = area.child(
            number(readout, 11., canvas_ink())
                .padding(6.)
                .fill(canvas_bg())
                .pin(Some(10.), None, None, Some(10.))
                .inert(),
        );
    }
    freshness(state, area, interactive && kind != PlaneKind::Volume)
}

fn overlays(
    state: &AppState,
    mut surface: El,
    kind: PlaneKind,
    fit: Fit,
    interactive: bool,
    comparison: bool,
) -> El {
    if comparison {
        surface = surface.child(cursor_lines(
            fit,
            state.ui.compare_cursor,
            state.ui.display.zoom,
            state.ui.display.pan,
            [kind.axis().unwrap_or(0); 2],
        ));
    }
    if !comparison
        && state.ui.display.crosshair
        && kind.axis().is_some()
        && state
            .model
            .active()
            .is_some_and(|asset| asset.kind == AssetKind::Volume)
    {
        surface = surface.child(crosshair(state, fit, kind, interactive));
    }
    if !comparison && kind.axis().is_some() {
        surface = surface.child(measurements(state, fit, kind, interactive));
    }
    surface
}

fn freshness(state: &AppState, mut area: El, interactive: bool) -> El {
    if state.data_offline() {
        return area.child(
            label("Not connected", 12., canvas_ink())
                .padding(7.)
                .fill(canvas_bg())
                .pin(Some(12.), Some(10.), None, None),
        );
    }
    if interactive && state.model.render_loading {
        area = area.child(
            label("Refining preview…", 11., canvas_ink())
                .px(10.)
                .py(7.)
                .fill(canvas_bg().alpha(0.85))
                .radius(4.)
                .pin(Some(12.), Some(10.), None, None),
        );
    }
    area
}

fn crosshair(state: &AppState, fit: Fit, kind: PlaneKind, interactive: bool) -> El {
    let dims = [PlaneKind::Axial, PlaneKind::Coronal, PlaneKind::Sagittal]
        .map(|plane| state.model.planes.get(&plane).map_or(0, |p| p.count));
    if dims.contains(&0) {
        return el().inert();
    }
    let fractions = std::array::from_fn::<_, 3, _>(|i| {
        (state.ui.display.indices[i] as f32 + 0.5) / dims[i] as f32
    });
    let Some(info) = state.model.planes.get(&kind) else {
        return el().inert();
    };
    let index = |name: &str| ["z", "y", "x"].iter().position(|&axis| axis == name);
    let (Some(x), Some(y)) = (index(&info.axes[1]), index(&info.axes[0])) else {
        return el().inert();
    };
    let zoom = if interactive {
        state.ui.display.zoom
    } else {
        1.
    };
    let pan = if interactive {
        state.ui.display.pan
    } else {
        [0.; 2]
    };
    cursor_lines(fit, [fractions[x], fractions[y]], zoom, pan, [x, y])
}
/// A scan's frames as read from its file, with a slider through them.
pub(crate) fn frames(state: &AppState) -> El {
    col()
        .key("scan-frames")
        .w_full()
        .radius(8.)
        .clip_rounded(8.)
        .fill(canvas_bg())
        .child(el().w_full().h(200.).child(image(
            state,
            PlaneKind::Projection,
            PlaneKind::Projection.mark(),
            false,
        )))
        .child(image_footer(state, PlaneKind::Projection, false))
}
